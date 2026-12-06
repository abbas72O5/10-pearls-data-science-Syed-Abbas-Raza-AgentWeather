"""Data and forecast-error drift detection with persisted events."""

from __future__ import annotations

import logging
import math
import os
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

from .. import config
from ..store.hopsworks_client import (
    connect_feature_store,
    connect_model_registry,
    get_drift_logs_feature_group,
    get_forecast_ledger_feature_group,
    get_weather_feature_group,
    insert_drift_logs,
    read_drift_logs,
    read_forecast_ledger,
    read_weather_history,
)

logger = logging.getLogger(__name__)

_DATA_DRIFT_COLUMNS = (
    "aqi",
    "temp_c",
    "precip_1h_mm",
    "rain_prob",
    "humidity",
    "uv_index",
    "wind_speed_kmh",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "so2",
    "co",
)
_MODEL_DRIFT_METRICS = {
    "aqi": ("aqi", "target_aqi", 1.0),
    "temp_c": ("temp_c", "target_temp_c", 1.0),
    "precip_mm": ("precip_1h_mm", "target_precip_mm", 1.0),
    "rain_prob": ("rain_flag", config.RAIN_OCCURRENCE_LABEL, 100.0),
    "humidity": ("humidity", "target_humidity", 1.0),
    "uv_index": ("uv_index", "target_uv_index", 1.0),
    "wind_speed_kmh": ("wind_speed_kmh", "target_wind_speed", 1.0),
}


def _numeric_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns:
        return np.array([], dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    """Calculate PSI using shared histogram boundaries and smoothed counts."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI requires non-empty finite reference and current values")
    combined = np.concatenate((reference, current))
    edges = np.histogram_bin_edges(combined, bins=bins)
    if len(edges) < 2 or edges[0] == edges[-1]:
        return 0.0
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    observed = np.histogram(current, bins=edges)[0].astype(float)
    smoothing = 0.5
    expected = (expected + smoothing) / (expected.sum() + smoothing * len(expected))
    observed = (observed + smoothing) / (observed.sum() + smoothing * len(observed))
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Compare selected live feature distributions to the training reference."""
    events: list[dict[str, Any]] = []
    for column in _DATA_DRIFT_COLUMNS:
        reference_values = _numeric_values(reference, column)
        current_values = _numeric_values(current, column)
        if len(reference_values) < 2 or len(current_values) < 2:
            continue
        psi = population_stability_index(reference_values, current_values)
        if psi >= config.DATA_PSI_THRESHOLD:
            events.append(
                {
                    "metric": column,
                    "drift_type": "data_psi",
                    "score": psi,
                    "threshold": config.DATA_PSI_THRESHOLD,
                }
            )
        ks_pvalue = float(ks_2samp(reference_values, current_values).pvalue)
        if ks_pvalue <= config.DATA_KS_PVALUE_THRESHOLD:
            events.append(
                {
                    "metric": column,
                    "drift_type": "data_ks",
                    "score": ks_pvalue,
                    "threshold": config.DATA_KS_PVALUE_THRESHOLD,
                }
            )
    return events


def detect_model_drift(
    history: pd.DataFrame,
    ledger: pd.DataFrame,
    model_registry: Any,
) -> list[dict[str, Any]]:
    """Compare recent completed forecast MAE with its registered validation MAE."""
    if history.empty or ledger.empty or "timestamp_utc" not in history:
        return []
    actuals = history.copy()
    actuals["timestamp_utc"] = pd.to_datetime(
        actuals["timestamp_utc"], utc=True, errors="coerce"
    )
    actuals = actuals.dropna(subset=["timestamp_utc"])
    if actuals.empty:
        return []
    latest = actuals["timestamp_utc"].max()
    recent_start = latest - pd.Timedelta(hours=24)
    actuals = actuals.loc[
        (actuals["timestamp_utc"] > recent_start)
        & (actuals["timestamp_utc"] <= latest)
    ].copy()
    if actuals.empty:
        return []
    actuals = actuals.set_index("timestamp_utc")

    predictions = ledger.copy()
    if not {"metric", "forecast", "forecast_time", "model_name"}.issubset(
        predictions.columns
    ):
        return []
    predictions["forecast_time"] = pd.to_datetime(
        predictions["forecast_time"], utc=True, errors="coerce"
    )
    predictions["forecast"] = pd.to_numeric(
        predictions["forecast"], errors="coerce"
    )
    predictions = predictions.dropna(subset=["forecast_time", "forecast"])
    predictions = predictions.loc[
        (predictions["forecast_time"] > recent_start)
        & (predictions["forecast_time"] <= latest)
        & (predictions["model_name"] != "naive_persistence")
    ]

    events: list[dict[str, Any]] = []
    for metric, (actual_column, target, actual_scale) in _MODEL_DRIFT_METRICS.items():
        if actual_column == "rain_flag" and actual_column not in actuals.columns:
            if "precip_1h_mm" not in actuals.columns:
                continue
            actual_series = (
                pd.to_numeric(actuals["precip_1h_mm"], errors="coerce") > 0.1
            ).astype(float) * actual_scale
        elif actual_column in actuals.columns:
            actual_series = pd.to_numeric(actuals[actual_column], errors="coerce")
            if actual_column == "rain_flag":
                actual_series = actual_series * actual_scale
        else:
            continue

        metric_predictions = predictions.loc[predictions["metric"] == metric].copy()
        if metric_predictions.empty:
            continue
        metric_predictions = metric_predictions.set_index("forecast_time")
        joined = metric_predictions.join(actual_series.rename("actual"), how="inner")
        joined = joined.dropna(subset=["actual", "forecast"])
        if joined.empty:
            continue

        for model_name, model_predictions in joined.groupby("model_name"):
            metadata = model_registry.get_best_model(
                name=str(model_name),
                metric="rmse",
                direction="min",
            )
            if metadata is None or not isinstance(metadata.training_metrics, Mapping):
                continue
            validation_mae = metadata.training_metrics.get("mae")
            if validation_mae is None:
                continue
            validation_mae = float(validation_mae)
            if not math.isfinite(validation_mae) or validation_mae < 0:
                continue
            validation_mae *= actual_scale
            recent_mae = float(
                np.mean(
                    np.abs(
                        model_predictions["forecast"].to_numpy(dtype=float)
                        - model_predictions["actual"].to_numpy(dtype=float)
                    )
                )
            )
            ratio = recent_mae / max(validation_mae, 1e-6)
            if ratio >= config.MODEL_DRIFT_RATIO_THRESHOLD:
                events.append(
                    {
                        "metric": metric,
                        "drift_type": "model_recent_mae_ratio",
                        "score": ratio,
                        "threshold": config.MODEL_DRIFT_RATIO_THRESHOLD,
                        "recent_mae": recent_mae,
                        "validation_mae": validation_mae,
                        "target": target,
                    }
                )
    return events


def dispatch_training_workflow(
    token: str | None,
    repository: str | None,
    drift_id: str,
) -> tuple[bool, str]:
    """Request a training workflow run, returning an explicit action status."""
    if not token or not repository:
        logger.error("Drift detected but GitHub dispatch credentials are not configured")
        return False, "workflow_dispatch_not_configured"
    parts = repository.strip().split("/", maxsplit=1)
    if len(parts) != 2 or not all(parts):
        logger.error("Drift detected but GITHUB_REPOSITORY is not owner/name")
        return False, "workflow_dispatch_invalid_repository"
    owner, name = (quote(part, safe="") for part in parts)
    url = (
        f"https://api.github.com/repos/{owner}/{name}/actions/workflows/"
        "training_pipeline.yml/dispatches"
    )
    try:
        response = requests.post(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            json={
                "ref": os.getenv("GITHUB_REF_NAME", "main"),
                "inputs": {
                    "reason": "Automated drift threshold exceeded",
                    "drift_id": drift_id,
                },
            },
            timeout=15,
        )
    except requests.RequestException as exc:
        logger.error("Training workflow dispatch failed (%s)", type(exc).__name__)
        return False, f"workflow_dispatch_error_{type(exc).__name__}"
    if response.status_code != 204:
        logger.error(
            "Training workflow dispatch returned HTTP %d",
            response.status_code,
        )
        return False, f"workflow_dispatch_http_{response.status_code}"
    return True, "training_workflow_dispatched"


def _has_recent_training_dispatch(
    drift_logs: pd.DataFrame,
    now: datetime | None = None,
) -> bool:
    """Prevent persistent hourly drift from enqueuing repeated training runs."""
    if drift_logs.empty or not {"event_time", "action_taken"}.issubset(
        drift_logs.columns
    ):
        return False
    recent = drift_logs.loc[
        drift_logs["action_taken"] == "training_workflow_dispatched"
    ]
    if recent.empty:
        return False
    event_times = pd.to_datetime(recent["event_time"], utc=True, errors="coerce")
    current_time = pd.Timestamp(now or datetime.now(timezone.utc))
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")
    cutoff = current_time - pd.Timedelta(
        hours=config.DRIFT_DISPATCH_COOLDOWN_HOURS
    )
    return bool((event_times >= cutoff).any())


def run_drift_check(
    feature_store: Any | None = None,
    model_registry: Any | None = None,
) -> dict[str, Any]:
    """Detect drift against stored history, persist events, and dispatch training."""
    store = feature_store if feature_store is not None else connect_feature_store()
    weather_group = get_weather_feature_group(store)
    history = read_weather_history(weather_group)
    if "city" in history.columns:
        history = history.loc[history["city"] == config.CITY_NAME].copy()
    if "timestamp_utc" not in history.columns:
        raise ValueError("Weather Feature Group is missing timestamp_utc")
    if history.empty:
        return {"drift_events": [], "action_taken": "insufficient_history"}
    history = history.sort_values("timestamp_utc").reset_index(drop=True)
    if len(history) < 48:
        return {"drift_events": [], "action_taken": "insufficient_history"}

    current = history.tail(24)
    prior_history = history.iloc[:-24]
    reference = prior_history.iloc[: max(2, int(len(prior_history) * 0.8))]
    feature_columns = [
        column
        for column in _DATA_DRIFT_COLUMNS
        if column in reference.columns and column in current.columns
    ]
    events = detect_data_drift(
        reference.loc[:, feature_columns],
        current.loc[:, feature_columns],
    )

    registry = (
        model_registry if model_registry is not None else connect_model_registry()
    )
    ledger_group = get_forecast_ledger_feature_group(store)
    ledger = read_forecast_ledger(ledger_group)
    events.extend(detect_model_drift(history, ledger, registry))
    if not events:
        return {"drift_events": [], "action_taken": "no_drift"}

    occurred_at = datetime.now(timezone.utc)
    rows = [
        {
            "drift_id": str(uuid.uuid4()),
            "event_time": occurred_at,
            "metric": event["metric"],
            "drift_type": event["drift_type"],
            "score": event["score"],
            "threshold": event["threshold"],
            "action_taken": "pending",
        }
        for event in events
    ]
    drift_group = get_drift_logs_feature_group(store)
    previous_logs = read_drift_logs(drift_group)
    if _has_recent_training_dispatch(previous_logs, occurred_at):
        dispatched = False
        action = "training_dispatch_suppressed_recent"
    else:
        dispatched, action = dispatch_training_workflow(
            config.GITHUB_TOKEN,
            config.GITHUB_REPOSITORY,
            rows[0]["drift_id"],
        )
    for row in rows:
        row["action_taken"] = action
    insert_drift_logs(rows, drift_group)
    logger.info(
        "Detected and logged %d drift event(s); training dispatch status: %s",
        len(events),
        action,
    )
    return {
        "drift_events": events,
        "action_taken": action,
        "workflow_dispatched": dispatched,
    }

