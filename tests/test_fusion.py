from datetime import datetime, timezone

import pandas as pd
import pytest

from src.data.fusion import align_and_impute, fuse_live_observations


def test_fuses_sources_and_floors_timestamp_to_utc_hour():
    record = fuse_live_observations(
        weather={"temp_c": 24.0, "wind_speed_kmh": 12.0},
        air={"pm2_5": 8.5, "no2": 2.0},
        aqicn={"aqi": 42.0, "aqicn_station_count": 2},
        openmeteo={"uv_index": 4.0, "rain_prob": 25.0},
        observed_at=datetime(2026, 1, 2, 10, 47, tzinfo=timezone.utc),
        city="Islamabad",
    )

    assert record is not None
    assert record["timestamp_utc"] == pd.Timestamp("2026-01-02T10:00:00Z")
    assert record["event_time"] == int(pd.Timestamp("2026-01-02T10:00:00Z").timestamp() * 1000)
    assert record["city"] == "Islamabad"
    assert record["temp_c"] == 24.0
    assert record["aqi"] == 42.0
    assert record["rain_prob"] == 25.0
    assert record["imputed_flag"] == 0


def test_returns_none_when_no_live_source_succeeded():
    assert fuse_live_observations(None, None, None, None) is None


def test_aligns_hourly_rows_interpolates_short_gaps_and_fills_long_gaps():
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=12, freq="h")
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "city": ["Islamabad"] * 12,
            "temp_c": [
                None,
                10.0,
                12.0,
                None,
                None,
                None,
                18.0,
                None,
                None,
                None,
                None,
                30.0,
            ],
        }
    )
    historical = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(["2025-12-01T00:00:00Z"]),
            "temp_c": [5.0],
        }
    )

    aligned = align_and_impute(frame, historical_reference=historical)

    assert aligned["temp_c"].tolist() == [
        5.0,
        10.0,
        12.0,
        13.5,
        15.0,
        16.5,
        18.0,
        18.0,
        18.0,
        18.0,
        18.0,
        30.0,
    ]
    assert aligned["imputed_flag"].tolist() == [1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0]
    assert aligned["event_time"].tolist() == [
        int(timestamp.timestamp() * 1000) for timestamp in timestamps
    ]


def test_align_rejects_duplicate_hourly_records():
    timestamp = pd.Timestamp("2026-01-01T00:00:00Z")
    frame = pd.DataFrame(
        {"timestamp_utc": [timestamp, timestamp], "temp_c": [1.0, 2.0]}
    )

    with pytest.raises(ValueError, match="at most one record"):
        align_and_impute(frame)
