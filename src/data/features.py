"""Causal feature engineering and 24-hour forecast target generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_FEATURE_METRICS = (
    "aqi",
    "temp_c",
    "precip_1h_mm",
    "rain_prob",
    "humidity",
    "uv_index",
    "pressure_hpa",
    "wind_speed_kmh",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "so2",
    "co",
)
LAG_HOURS = (1, 3, 6, 12, 24)
ROLLING_HOURS = (6, 24)
RATE_OF_CHANGE_HOURS = (1, 3)

_TARGET_SOURCE_COLUMNS = {
    "target_aqi": "aqi",
    "target_temp_c": "temp_c",
    "target_precip_mm": "precip_1h_mm",
    "target_humidity": "humidity",
    "target_uv_index": "uv_index",
    "target_wind_speed": "wind_speed_kmh",
}


def _hourly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if "timestamp_utc" not in frame.columns:
        raise ValueError("frame must contain timestamp_utc")
    if frame.empty:
        return frame.copy()

    result = frame.copy()
    timestamps = pd.to_datetime(result["timestamp_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("timestamp_utc contains invalid values")
    result["timestamp_utc"] = timestamps.dt.floor("h")
    if result["timestamp_utc"].duplicated().any():
        raise ValueError("frame must have at most one row per UTC hour")
    result = result.sort_values("timestamp_utc").reset_index(drop=True)
    if len(result) > 1:
        differences = result["timestamp_utc"].diff().iloc[1:]
        if not differences.eq(pd.Timedelta(hours=1)).all():
            raise ValueError("frame must be aligned to a continuous hourly timeline")
    return result


def add_engineered_features(
    frame: pd.DataFrame,
    metrics: tuple[str, ...] = DEFAULT_FEATURE_METRICS,
) -> pd.DataFrame:
    """Add causal time, wind-vector, lag, rolling, and rate-of-change features."""
    result = _hourly_frame(frame)
    if result.empty:
        return result

    timestamps = result["timestamp_utc"]
    hour_angle = 2 * np.pi * timestamps.dt.hour / 24
    month_angle = 2 * np.pi * (timestamps.dt.month - 1) / 12
    generated_features: dict[str, pd.Series] = {
        "hour_sin": pd.Series(np.sin(hour_angle), index=result.index),
        "hour_cos": pd.Series(np.cos(hour_angle), index=result.index),
        "month_sin": pd.Series(np.sin(month_angle), index=result.index),
        "month_cos": pd.Series(np.cos(month_angle), index=result.index),
        "day_of_week": timestamps.dt.dayofweek.astype("int8"),
    }

    if "wind_deg" in result.columns:
        wind_direction = pd.to_numeric(result["wind_deg"], errors="coerce")
        wind_radians = np.deg2rad(wind_direction)
        generated_features["wind_dir_sin"] = pd.Series(
            np.sin(wind_radians),
            index=result.index,
        )
        generated_features["wind_dir_cos"] = pd.Series(
            np.cos(wind_radians),
            index=result.index,
        )

    for metric in metrics:
        if metric not in result.columns:
            continue
        values = pd.to_numeric(result[metric], errors="coerce")
        result[metric] = values
        for lag in LAG_HOURS:
            generated_features[f"{metric}_lag_{lag}h"] = values.shift(lag)
        for window in ROLLING_HOURS:
            rolling = values.rolling(window=window, min_periods=1)
            generated_features[f"{metric}_rolling_mean_{window}h"] = rolling.mean()
            generated_features[f"{metric}_rolling_std_{window}h"] = rolling.std()
        for hours in RATE_OF_CHANGE_HOURS:
            generated_features[f"{metric}_roc_{hours}h"] = values.diff(
                periods=hours
            ) / hours

    result = result.drop(
        columns=[name for name in generated_features if name in result.columns]
    )
    return pd.concat(
        [result, pd.DataFrame(generated_features, index=result.index)],
        axis=1,
    )


def add_forecast_targets(
    frame: pd.DataFrame,
    horizon_hours: int = 24,
) -> pd.DataFrame:
    """Attach observed targets from exactly ``horizon_hours`` later.

    Rain probability is a classifier output, so only its binary occurrence
    label is created here; the probability is produced at forecast time.
    """
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be positive")
    result = _hourly_frame(frame)
    if result.empty:
        return result

    for target, source in _TARGET_SOURCE_COLUMNS.items():
        if source in result.columns:
            values = pd.to_numeric(result[source], errors="coerce")
            result[target] = values.shift(-horizon_hours)
        else:
            result[target] = np.nan
    result["target_rain_prob"] = np.nan

    if "wind_deg" in result.columns:
        direction = pd.to_numeric(result["wind_deg"], errors="coerce")
        radians = np.deg2rad(direction)
        result["target_wind_dir_sin"] = np.sin(radians).shift(-horizon_hours)
        result["target_wind_dir_cos"] = np.cos(radians).shift(-horizon_hours)
    else:
        result["target_wind_dir_sin"] = np.nan
        result["target_wind_dir_cos"] = np.nan

    if "rain_flag" in result.columns:
        occurrence = pd.to_numeric(result["rain_flag"], errors="coerce").shift(
            -horizon_hours
        )
    else:
        precipitation = pd.to_numeric(
            result["target_precip_mm"],
            errors="coerce",
        )
        occurrence = (precipitation > 0.1).astype("Int64").mask(
            precipitation.isna()
        )
    result["target_rain_occurrence"] = occurrence.astype("Int64")
    return result


def prepare_modeling_frame(
    frame: pd.DataFrame,
    horizon_hours: int = 24,
    metrics: tuple[str, ...] = DEFAULT_FEATURE_METRICS,
) -> pd.DataFrame:
    """Create engineered features and shifted targets from aligned observations."""
    features = add_engineered_features(frame, metrics=metrics)
    return add_forecast_targets(features, horizon_hours=horizon_hours)
