"""Historical weather backfill and Feature Group upserts."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..data.features import add_engineered_features, add_forecast_targets
from ..data.fetchers import fetch_openmeteo_historical
from ..data.fusion import RAW_FEATURE_COLUMNS, align_and_impute
from ..store.hopsworks_client import (
    connect_feature_store,
    get_weather_feature_group,
    insert_weather_features,
)

logger = logging.getLogger(__name__)
BACKFILL_DAYS = 180
DEFAULT_BATCH_SIZE = 500
_MISSING_NUMERIC_COLUMNS = (
    "ow_aqi_1_to_5",
    "aqicn_station_count",
    "uv_index",
    "rain_prob",
)
_MISSING_STRING_COLUMNS = ("weather_main", "aqicn_station_names")


def default_backfill_range(
    as_of: date | datetime | None = None,
) -> tuple[date, date]:
    """Return the previous 180 complete calendar days in UTC."""
    if as_of is None:
        today = datetime.now(timezone.utc).date()
    elif isinstance(as_of, datetime):
        today = as_of.date()
    else:
        today = as_of
    end_date = today - timedelta(days=1)
    return end_date - timedelta(days=BACKFILL_DAYS - 1), end_date


def _coerce_date(value: str | date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _requested_range(
    start_date: str | date | None,
    end_date: str | date | None,
    as_of: date | datetime | None,
) -> tuple[date, date]:
    default_start, default_end = default_backfill_range(as_of)
    if start_date is None and end_date is not None:
        end = _coerce_date(end_date)
        start = end - timedelta(days=BACKFILL_DAYS - 1)
    else:
        start = _coerce_date(start_date) if start_date is not None else default_start
        end = _coerce_date(end_date) if end_date is not None else default_end
    if start > end:
        raise ValueError("start_date must not be after end_date")
    return start, end


def prepare_backfill_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Align historical observations and add causal features and shifted labels."""
    if observations.empty:
        return observations.copy()
    if "timestamp_utc" not in observations.columns:
        raise ValueError("Historical observations are missing timestamp_utc")

    frame = observations.copy()
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Historical observations contain invalid timestamps")
    frame["timestamp_utc"] = timestamps.dt.floor("h")
    if frame["timestamp_utc"].duplicated().any():
        raise ValueError("Historical observations contain duplicate UTC hours")
    frame["city"] = config.CITY_NAME
    frame["imputed_flag"] = 0

    aligned = align_and_impute(frame, historical_reference=frame)
    for column in _MISSING_NUMERIC_COLUMNS:
        if column not in aligned.columns:
            aligned[column] = np.nan
    for column in _MISSING_STRING_COLUMNS:
        if column not in aligned.columns:
            aligned[column] = "" if column == "weather_main" else "[]"

    missing_targets = [
        column
        for column in ("uv_index", "rain_prob")
        if aligned[column].isna().all()
    ]
    for column in missing_targets:
        logger.warning(
            "Historical source has no %s data; related target labels will be unavailable",
            column,
        )

    ordered_raw_columns = [column for column in RAW_FEATURE_COLUMNS if column in aligned]
    additional_columns = [
        column for column in aligned.columns if column not in ordered_raw_columns
    ]
    aligned = aligned.loc[:, ordered_raw_columns + additional_columns]
    engineered = add_engineered_features(aligned)
    return add_forecast_targets(engineered)


def run_backfill(
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    feature_store: Any | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    as_of: date | datetime | None = None,
) -> pd.DataFrame | None:
    """Fetch, prepare, and batch-upsert the requested historical date range."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    start, end = _requested_range(start_date, end_date, as_of)

    store = feature_store if feature_store is not None else connect_feature_store()
    feature_group = get_weather_feature_group(store)
    observations = fetch_openmeteo_historical(
        config.CITY_LAT,
        config.CITY_LON,
        start,
        end,
    )
    if observations is None or observations.empty:
        logger.error("Historical backfill stopped because the source returned no data")
        return None

    features = prepare_backfill_features(observations)
    for offset in range(0, len(features), batch_size):
        batch = features.iloc[offset : offset + batch_size]
        insert_weather_features(batch, feature_group)

    logger.info(
        "Backfilled %d hourly rows from %s through %s",
        len(features),
        start.isoformat(),
        end.isoformat(),
    )
    return features


if __name__ == "__main__":
    result = run_backfill()
    if result is not None:
        print(result.tail().to_string(index=False))
