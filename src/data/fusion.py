"""Fusion and hourly alignment for live weather observations."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from .. import config

logger = logging.getLogger(__name__)

WEATHER_FIELDS = (
    "temp_c",
    "humidity",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_deg",
    "precip_1h_mm",
    "weather_main",
)
AIR_FIELDS = (
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "so2",
    "co",
    "ow_aqi_1_to_5",
)
AQICN_FIELDS = ("aqi", "aqicn_station_count", "aqicn_station_names")
OPENMETEO_FIELDS = ("uv_index", "rain_prob")
RAW_FEATURE_COLUMNS = (
    "city",
    "timestamp_utc",
    "event_time",
    "imputed_flag",
    *WEATHER_FIELDS,
    *AIR_FIELDS,
    *AQICN_FIELDS,
    *OPENMETEO_FIELDS,
)
NUMERIC_OBSERVATION_FIELDS = {
    "temp_c",
    "humidity",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_deg",
    "precip_1h_mm",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
    "so2",
    "co",
    "ow_aqi_1_to_5",
    "aqi",
    "aqicn_station_count",
    "uv_index",
    "rain_prob",
}


def _utc_hour(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("timestamp must be a valid datetime")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.floor("h")


def _copy_fields(
    record: dict[str, Any],
    source: Mapping[str, Any] | None,
    fields: tuple[str, ...],
) -> None:
    if source is None:
        return
    for field in fields:
        if field in source:
            record[field] = source[field]


def fuse_live_observations(
    weather: Mapping[str, Any] | None,
    air: Mapping[str, Any] | None,
    aqicn: Mapping[str, Any] | None,
    openmeteo: Mapping[str, Any] | None,
    observed_at: datetime | pd.Timestamp | None = None,
    city: str | None = None,
) -> dict[str, Any] | None:
    """Combine successful live source results into one UTC-hour city record."""
    sources = (weather, air, aqicn, openmeteo)
    if not any(source is not None for source in sources):
        logger.warning("No live weather sources returned data")
        return None

    timestamp = _utc_hour(observed_at or datetime.now(timezone.utc))
    record: dict[str, Any] = {
        "city": city or config.CITY_NAME,
        "timestamp_utc": timestamp,
        "event_time": timestamp.value // 1_000_000,
        "imputed_flag": 0,
    }
    _copy_fields(record, weather, WEATHER_FIELDS)
    _copy_fields(record, air, AIR_FIELDS)
    _copy_fields(record, aqicn, AQICN_FIELDS)
    _copy_fields(record, openmeteo, OPENMETEO_FIELDS)
    return record


def _same_hour_medians(
    frame: pd.DataFrame,
    numeric_columns: list[str],
) -> dict[str, dict[int, float]]:
    medians: dict[str, dict[int, float]] = {}
    if "timestamp_utc" not in frame.columns:
        return medians

    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    valid_timestamps = timestamps.notna()
    if not valid_timestamps.any():
        return medians

    hours = timestamps[valid_timestamps].dt.hour
    for column in numeric_columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame.loc[valid_timestamps, column], errors="coerce")
        grouped = values.groupby(hours).median().dropna()
        medians[column] = {int(hour): float(value) for hour, value in grouped.items()}
    return medians


def _missing_runs(mask: list[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for position, is_missing in enumerate(mask):
        if is_missing and start is None:
            start = position
        elif not is_missing and start is not None:
            runs.append((start, position - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _fill_numeric_gaps(
    values: pd.Series,
    column: str,
    same_hour_medians: dict[str, dict[int, float]],
) -> pd.Series:
    result = pd.to_numeric(values, errors="coerce").astype("float64")
    missing = result.isna().tolist()
    hour_medians = same_hour_medians.get(column, {})

    for start, end in _missing_runs(missing):
        gap_length = end - start + 1
        has_left = start > 0 and pd.notna(result.iloc[start - 1])
        has_right = end + 1 < len(result) and pd.notna(result.iloc[end + 1])

        if gap_length <= 3 and has_left and has_right:
            left = float(result.iloc[start - 1])
            right = float(result.iloc[end + 1])
            step = (right - left) / (gap_length + 1)
            for offset, position in enumerate(range(start, end + 1), start=1):
                result.iloc[position] = left + step * offset
            continue

        previous = float(result.iloc[start - 1]) if has_left else None
        for position in range(start, end + 1):
            if previous is not None:
                result.iloc[position] = previous
                continue
            hour = result.index[position].hour
            fallback = hour_medians.get(hour)
            if fallback is not None:
                result.iloc[position] = fallback
    return result


def align_and_impute(
    frame: pd.DataFrame,
    historical_reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a continuous UTC-hour frame with bounded interpolation and fills.

    Internal gaps of at most three hours are linearly interpolated. Longer gaps
    are forward-filled, with same-hour medians used when no earlier value exists.
    """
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
        raise ValueError("frame must have at most one record per UTC hour")
    result = result.sort_values("timestamp_utc").set_index("timestamp_utc")

    grid = pd.date_range(result.index[0], result.index[-1], freq="h", tz="UTC")
    data_columns = [
        column
        for column in result.columns
        if column not in {"city", "event_time", "imputed_flag"}
    ]
    numeric_columns = [
        column
        for column in data_columns
        if column in NUMERIC_OBSERVATION_FIELDS or is_numeric_dtype(result[column])
    ]
    original_rows = result.reindex(grid)
    missing_values = original_rows[data_columns].isna().any(axis=1)
    if "imputed_flag" in result.columns:
        missing_values |= pd.to_numeric(
            original_rows["imputed_flag"],
            errors="coerce",
        ).fillna(0).astype(bool)

    reference = historical_reference if historical_reference is not None else frame
    same_hour_medians = _same_hour_medians(reference, numeric_columns)
    if historical_reference is not None:
        input_medians = _same_hour_medians(frame, numeric_columns)
        for column, medians in input_medians.items():
            same_hour_medians.setdefault(column, {}).update(
                {
                    hour: value
                    for hour, value in medians.items()
                    if hour not in same_hour_medians.get(column, {})
                }
            )

    aligned = original_rows.copy()
    for column in numeric_columns:
        aligned[column] = _fill_numeric_gaps(
            aligned[column],
            column,
            same_hour_medians,
        )
    for column in data_columns:
        if column not in numeric_columns:
            aligned[column] = aligned[column].ffill()

    if "city" in aligned.columns:
        aligned["city"] = aligned["city"].ffill().bfill().fillna(config.CITY_NAME)
    else:
        aligned["city"] = config.CITY_NAME

    aligned["event_time"] = grid.asi8 // 1_000_000
    aligned["imputed_flag"] = missing_values.astype("int8")
    aligned.index.name = "timestamp_utc"
    return aligned.reset_index()
