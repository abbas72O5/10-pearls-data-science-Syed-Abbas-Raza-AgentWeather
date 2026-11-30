"""Load champion models and generate hourly forecast horizons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .. import config
from .train import LSTMForecaster

FORECAST_HORIZON_HOURS = 24
_TARGET_METRICS = {
    "target_aqi": "aqi",
    "target_temp_c": "temp_c",
    "target_precip_mm": "precip_mm",
    config.RAIN_OCCURRENCE_LABEL: "rain_prob",
    "target_humidity": "humidity",
    "target_uv_index": "uv_index",
    "target_wind_speed": "wind_speed_kmh",
    "target_wind_dir_sin": "wind_dir_sin",
    "target_wind_dir_cos": "wind_dir_cos",
}


def _model_bundle_path(download_path: str | Path) -> Path:
    path = Path(download_path)
    if path.is_file():
        return path
    bundle_path = path / "model.joblib"
    if bundle_path.is_file():
        return bundle_path
    matches = list(path.glob("**/model.joblib"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Expected one model.joblib in downloaded model path: {path}")


def load_champion_bundle(
    model_registry: Any,
    target: str,
) -> tuple[dict[str, Any], str, int] | None:
    """Download and validate the best registered model bundle for a target."""
    model_name = f"agentweather_{target}"
    metadata = model_registry.get_best_model(
        name=model_name,
        metric="rmse",
        direction="min",
    )
    if metadata is None:
        return None

    bundle_path = _model_bundle_path(metadata.download())
    bundle = joblib.load(bundle_path)
    required_keys = {
        "target",
        "family",
        "model",
        "feature_columns",
        "feature_medians",
    }
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise ValueError(
            f"Model bundle for {model_name!r} is missing: "
            + ", ".join(sorted(missing_keys))
        )
    if bundle["target"] != target:
        raise ValueError(
            f"Registered model {model_name!r} contains target {bundle['target']!r}"
        )
    return bundle, model_name, int(metadata.version)


def _feature_matrix(
    bundle: dict[str, Any],
    history: pd.DataFrame,
) -> np.ndarray:
    feature_columns = list(bundle["feature_columns"])
    missing = set(feature_columns).difference(history.columns)
    if missing:
        raise ValueError(
            "Stored weather features are missing model inputs: "
            + ", ".join(sorted(missing))
        )
    matrix = history.loc[:, feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )
    medians = pd.Series(bundle["feature_medians"], dtype="float64").reindex(
        feature_columns
    )
    if medians.isna().any():
        raise ValueError("Model bundle has no training median for every input feature")
    values = matrix.fillna(medians).to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Forecast input features contain non-finite values")
    return values


def _predict_bundle(
    bundle: dict[str, Any],
    history: pd.DataFrame,
    target_times: pd.DatetimeIndex,
) -> np.ndarray:
    family = bundle["family"]
    model = bundle["model"]

    if family == "prophet":
        dates = pd.DataFrame(
            {
                "ds": target_times.tz_convert("UTC").tz_localize(None),
            }
        )
        return model.predict(dates)["yhat"].to_numpy(dtype=float)

    matrix = _feature_matrix(bundle, history)
    source_matrix = matrix[-FORECAST_HORIZON_HOURS:]
    if len(source_matrix) != FORECAST_HORIZON_HOURS:
        raise ValueError("At least 24 hourly feature rows are required for prediction")

    if family == "random_forest_classifier":
        positive_class = np.flatnonzero(model.classes_ == 1)
        if not len(positive_class):
            return np.zeros(FORECAST_HORIZON_HOURS, dtype=float)
        return model.predict_proba(source_matrix)[:, positive_class[0]].astype(float)
    if family == "random_forest_regressor":
        return np.asarray(model.predict(source_matrix), dtype=float)
    if family == "pytorch_lstm":
        if not isinstance(model, LSTMForecaster):
            raise TypeError("PyTorch LSTM bundle contains an unsupported model object")
        import torch

        sequence_length = model.sequence_length
        if len(matrix) < sequence_length + FORECAST_HORIZON_HOURS - 1:
            raise ValueError(
                f"PyTorch LSTM needs at least "
                f"{sequence_length + FORECAST_HORIZON_HOURS - 1} hourly rows"
            )
        scaled = model.input_scaler.transform(matrix)
        end_indices = range(len(matrix) - FORECAST_HORIZON_HOURS, len(matrix))
        sequences = np.stack(
            [
                scaled[index - sequence_length + 1 : index + 1]
                for index in end_indices
            ]
        ).astype(np.float32)
        model.network.eval()
        with torch.no_grad():
            scaled_predictions = model.network(torch.from_numpy(sequences)).numpy()
        return model.target_scaler.inverse_transform(scaled_predictions).ravel()
    raise ValueError(f"Unsupported registered model family: {family!r}")


def _persistence_value(history: pd.DataFrame, target: str) -> float:
    latest = history.iloc[-1]
    if target == config.RAIN_OCCURRENCE_LABEL:
        if "rain_flag" in history.columns and pd.notna(latest["rain_flag"]):
            return float(latest["rain_flag"])
        precipitation = latest.get("precip_1h_mm")
        if pd.isna(precipitation):
            raise ValueError("Cannot calculate rain persistence without precipitation")
        return float(float(precipitation) > 0.1)

    source_columns = {
        "target_aqi": "aqi",
        "target_temp_c": "temp_c",
        "target_precip_mm": "precip_1h_mm",
        "target_humidity": "humidity",
        "target_uv_index": "uv_index",
        "target_wind_speed": "wind_speed_kmh",
    }
    if target in {"target_wind_dir_sin", "target_wind_dir_cos"}:
        if "wind_deg" in history.columns and pd.notna(latest.get("wind_deg")):
            radians = np.deg2rad(float(latest["wind_deg"]))
            return float(
                np.sin(radians) if target.endswith("sin") else np.cos(radians)
            )
        source = "wind_dir_sin" if target.endswith("sin") else "wind_dir_cos"
    else:
        source = source_columns.get(target)
    value = latest.get(source) if source is not None else None
    if value is None or pd.isna(value):
        raise ValueError(f"Cannot calculate persistence forecast for {target!r}")
    return float(value)


def _constrain_forecast(target: str, values: np.ndarray) -> np.ndarray:
    bounds = {
        "target_aqi": (0.0, 500.0),
        "target_precip_mm": (0.0, None),
        config.RAIN_OCCURRENCE_LABEL: (0.0, 1.0),
        "target_humidity": (0.0, 100.0),
        "target_uv_index": (0.0, None),
        "target_wind_speed": (0.0, None),
        "target_wind_dir_sin": (-1.0, 1.0),
        "target_wind_dir_cos": (-1.0, 1.0),
    }
    lower, upper = bounds.get(target, (None, None))
    return np.clip(values, lower, upper)


def build_forecast_rows(
    history: pd.DataFrame,
    model_registry: Any,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Generate ledger rows for all configured targets over the next 24 hours."""
    if history.empty or "timestamp_utc" not in history.columns:
        raise ValueError("Forecasting requires stored rows with timestamp_utc")
    ordered = history.copy()
    ordered["timestamp_utc"] = pd.to_datetime(
        ordered["timestamp_utc"],
        utc=True,
        errors="raise",
    )
    ordered = ordered.sort_values("timestamp_utc").reset_index(drop=True)
    latest_time = ordered["timestamp_utc"].iloc[-1]
    expected_recent = pd.date_range(
        end=latest_time,
        periods=FORECAST_HORIZON_HOURS,
        freq="h",
    )
    recent = ordered.loc[ordered["timestamp_utc"].isin(expected_recent)].copy()
    if len(recent) != FORECAST_HORIZON_HOURS:
        raise ValueError("Forecast input is missing one or more of the latest 24 hours")
    if not recent["timestamp_utc"].reset_index(drop=True).equals(
        pd.Series(expected_recent, name="timestamp_utc")
    ):
        raise ValueError("Forecast input timestamps are not hourly and ordered")

    target_times = pd.date_range(
        start=latest_time + pd.Timedelta(hours=1),
        periods=FORECAST_HORIZON_HOURS,
        freq="h",
    )
    forecasts: dict[str, list[float]] = {}
    model_metadata: dict[str, tuple[str, str, int | None]] = {}

    for target, metric in _TARGET_METRICS.items():
        champion = load_champion_bundle(model_registry, target)
        if champion is None:
            values = np.full(
                FORECAST_HORIZON_HOURS,
                _persistence_value(ordered, target),
                dtype=float,
            )
            model_name = "naive_persistence"
            model_family = "naive_persistence"
            model_version = None
        else:
            bundle, model_name, model_version = champion
            values = _predict_bundle(bundle, ordered, target_times)
            model_family = str(bundle["family"])
        values = _constrain_forecast(target, np.asarray(values, dtype=float))
        if target == config.RAIN_OCCURRENCE_LABEL:
            values = values * 100.0
        if len(values) != FORECAST_HORIZON_HOURS or not np.isfinite(values).all():
            raise ValueError(f"Model {model_name!r} returned invalid {metric} forecasts")
        forecasts[metric] = [float(value) for value in values]
        model_metadata[metric] = (model_name, model_family, model_version)

    wind_sin = np.asarray(forecasts["wind_dir_sin"], dtype=float)
    wind_cos = np.asarray(forecasts["wind_dir_cos"], dtype=float)
    forecasts["wind_direction_deg"] = (
        (np.degrees(np.arctan2(wind_sin, wind_cos)) + 360.0) % 360.0
    ).astype(float).tolist()
    model_metadata["wind_direction_deg"] = (
        "derived_wind_direction",
        "derived",
        None,
    )

    rows = []
    for metric, values in forecasts.items():
        model_name, model_family, model_version = model_metadata[metric]
        for forecast_hour, (forecast_time, value) in enumerate(
            zip(target_times, values),
            start=1,
        ):
            rows.append(
                {
                    "run_id": run_id,
                    "metric": metric,
                    "forecast_hour": forecast_hour,
                    "forecast": float(value),
                    "forecast_time": forecast_time,
                    "model_name": model_name,
                    "model_family": model_family,
                    "model_version": model_version,
                }
            )
    return rows, forecasts
