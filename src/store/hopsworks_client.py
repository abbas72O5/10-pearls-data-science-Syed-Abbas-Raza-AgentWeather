"""Hopsworks access for AgentWeather weather features."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pandas as pd

from .. import config

WEATHER_FEATURE_PRIMARY_KEY = ["city"]
WEATHER_FEATURE_EVENT_TIME = "event_time"


def _connect_project() -> Any:
    if not config.HOPSWORKS_API_KEY:
        raise ValueError("HOPSWORKS_API_KEY is required to connect to Hopsworks")
    if not config.HOPSWORKS_PROJECT:
        raise ValueError("HOPSWORKS_PROJECT is required to connect to Hopsworks")

    import hopsworks

    return hopsworks.login(
        project=config.HOPSWORKS_PROJECT,
        api_key_value=config.HOPSWORKS_API_KEY,
        engine="python",
    )


def connect_feature_store() -> Any:
    """Authenticate with Hopsworks and return the configured feature store."""
    project = _connect_project()
    return project.get_feature_store()


def connect_model_registry() -> Any:
    """Authenticate with Hopsworks and return the configured model registry."""
    project = _connect_project()
    return project.get_model_registry()


def register_model_if_improved(
    model_registry: Any,
    model_name: str,
    model_directory: str,
    metrics: Mapping[str, float],
    description: str,
) -> Any | None:
    """Register a new model version only when validation RMSE improves."""
    challenger_rmse = metrics.get("rmse")
    if challenger_rmse is None or challenger_rmse < 0:
        raise ValueError("Model registration requires a non-negative RMSE")

    champion = model_registry.get_best_model(
        name=model_name,
        metric="rmse",
        direction="min",
    )
    if champion is not None:
        champion_metrics = champion.training_metrics
        champion_rmse = champion_metrics.get("rmse")
        if champion_rmse is None:
            raise ValueError(
                f"Registered champion {model_name!r} has no RMSE metric"
            )
        if float(challenger_rmse) >= float(champion_rmse):
            return None

    model = model_registry.python.create_model(
        name=model_name,
        metrics=dict(metrics),
        description=description,
    )
    return model.save(model_directory)


def get_weather_feature_group(feature_store: Any | None = None) -> Any:
    """Get or create the versioned weather feature group."""
    if feature_store is None:
        feature_store = connect_feature_store()
    return feature_store.get_or_create_feature_group(
        name=config.WEATHER_FEATURE_GROUP,
        version=config.FEATURE_GROUP_VERSIONS[config.WEATHER_FEATURE_GROUP],
        primary_key=WEATHER_FEATURE_PRIMARY_KEY,
        event_time=WEATHER_FEATURE_EVENT_TIME,
        description="Hourly fused weather and air-quality observations and features.",
    )


def read_weather_history(
    feature_group: Any,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
) -> pd.DataFrame:
    """Read weather feature history in pandas form, optionally time-bounded."""
    read_options: dict[str, int] = {}
    if start_time_ms is not None:
        read_options["start_time"] = start_time_ms
    if end_time_ms is not None:
        read_options["end_time"] = end_time_ms

    history = feature_group.read(dataframe_type="pandas", **read_options)
    if not isinstance(history, pd.DataFrame):
        raise TypeError("Hopsworks weather feature read did not return a pandas DataFrame")
    return history


def _serialize_station_names(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return value


def _prepare_feature_frame(
    features: pd.DataFrame | Mapping[str, Any],
) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        frame = features.copy()
    else:
        frame = pd.DataFrame([dict(features)])
    if frame.empty:
        raise ValueError("Cannot insert an empty weather feature frame")

    required_columns = {"city", "timestamp_utc", WEATHER_FEATURE_EVENT_TIME}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Weather feature rows are missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if frame["city"].isna().any() or frame[WEATHER_FEATURE_EVENT_TIME].isna().any():
        raise ValueError("city and event_time must not contain missing values")

    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="raise")
    frame["timestamp_utc"] = timestamps.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    frame[WEATHER_FEATURE_EVENT_TIME] = pd.to_numeric(
        frame[WEATHER_FEATURE_EVENT_TIME],
        errors="raise",
    ).astype("int64")
    if "aqicn_station_names" in frame.columns:
        frame["aqicn_station_names"] = frame["aqicn_station_names"].map(
            _serialize_station_names
        )
    return frame


def insert_weather_features(
    features: pd.DataFrame | Mapping[str, Any],
    feature_group: Any,
    wait: bool = True,
) -> tuple[Any, Any]:
    """Upsert one or more hourly weather feature rows."""
    frame = _prepare_feature_frame(features)
    return feature_group.insert(frame, operation="upsert", wait=wait)
