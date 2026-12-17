"""Hourly live-data ingestion, feature generation, and Hopsworks upsert."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .. import config
from ..data.features import add_engineered_features, add_forecast_targets
from ..data.fetchers import (
    fetch_aqicn_city_median,
    fetch_openmeteo_current_uv_and_precip,
    fetch_openweather_air,
    fetch_openweather_current,
)
from ..data.fusion import RAW_FEATURE_COLUMNS, align_and_impute, fuse_live_observations
from ..store.hopsworks_client import (
    connect_feature_store,
    get_weather_feature_group,
    insert_weather_features,
    read_weather_history,
)

logger = logging.getLogger(__name__)
HISTORY_LOOKBACK_DAYS = 180
FEATURE_LAG_HOURS = 24
MILLISECONDS_PER_HOUR = 60 * 60 * 1000


def fetch_live_observation(
    observed_at: datetime | pd.Timestamp | None = None,
) -> dict[str, Any] | None:
    """Fetch all live sources and combine successful responses for this hour."""
    weather = fetch_openweather_current(
        config.CITY_LAT,
        config.CITY_LON,
        config.OPENWEATHER_API_KEY,
    )
    air = fetch_openweather_air(
        config.CITY_LAT,
        config.CITY_LON,
        config.OPENWEATHER_API_KEY,
    )
    aqicn = fetch_aqicn_city_median(config.AQICN_API_TOKEN)
    openmeteo = fetch_openmeteo_current_uv_and_precip(config.CITY_LAT, config.CITY_LON)
    return fuse_live_observations(
        weather,
        air,
        aqicn,
        openmeteo,
        observed_at=(
            observed_at if observed_at is not None else datetime.now(timezone.utc)
        ),
        city=config.CITY_NAME,
    )


def _read_raw_history(
    feature_group: Any,
    start_time_ms: int,
    end_time_ms: int,
) -> pd.DataFrame:
    history = read_weather_history(
        feature_group,
        start_time_ms=start_time_ms,
        end_time_ms=end_time_ms,
    )
    if history.empty:
        return pd.DataFrame(columns=RAW_FEATURE_COLUMNS)
    if "timestamp_utc" not in history.columns:
        raise ValueError("Stored weather history is missing timestamp_utc")

    history = history.copy()
    timestamps = pd.to_datetime(history["timestamp_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Stored weather history contains invalid timestamps")
    history["timestamp_utc"] = timestamps.dt.floor("h")
    start = pd.to_datetime(start_time_ms, unit="ms", utc=True)
    end = pd.to_datetime(end_time_ms, unit="ms", utc=True)
    history = history.loc[
        (history["timestamp_utc"] >= start) & (history["timestamp_utc"] < end)
    ]
    columns = [column for column in RAW_FEATURE_COLUMNS if column in history.columns]
    return history.loc[:, columns].reset_index(drop=True)


def run_hourly(
    feature_store: Any | None = None,
    observed_at: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    """Run one hourly collection and persist its engineered feature row."""
    store = feature_store if feature_store is not None else connect_feature_store()
    feature_group = get_weather_feature_group(store)
    record = fetch_live_observation(observed_at=observed_at)
    if record is None:
        logger.error("Hourly ingestion stopped because every data source failed")
        return None

    current_time = pd.Timestamp(record["timestamp_utc"])
    current_event_time = int(record["event_time"])
    start_time_ms = current_event_time - HISTORY_LOOKBACK_DAYS * 24 * MILLISECONDS_PER_HOUR
    history = _read_raw_history(
        feature_group,
        start_time_ms=start_time_ms,
        end_time_ms=current_event_time,
    )

    recent_start = current_time - pd.Timedelta(hours=FEATURE_LAG_HOURS)
    recent_history = history.loc[history["timestamp_utc"] >= recent_start]
    observations = pd.concat(
        [recent_history, pd.DataFrame([record])],
        ignore_index=True,
        sort=False,
    )
    aligned = align_and_impute(observations, historical_reference=history)
    engineered = add_forecast_targets(add_engineered_features(aligned))
    current_features = engineered.loc[
        engineered["timestamp_utc"] == current_time
    ].copy().reset_index(drop=True)
    if len(current_features) != 1:
        raise RuntimeError("Hourly feature preparation did not produce exactly one current row")

    insert_weather_features(current_features, feature_group)
    return current_features


if __name__ == "__main__":
    result = run_hourly()
    if result is None:
        raise SystemExit("Hourly ingestion did not produce a feature row")
    print(result.to_string(index=False))
