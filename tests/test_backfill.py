from datetime import date
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.pipelines import backfill


class FakeFeatureGroup:
    def __init__(self):
        self.batches = []

    def insert(self, frame, **kwargs):
        self.batches.append((frame.copy(), kwargs))
        return "job", None


class FakeFeatureStore:
    def __init__(self, feature_group):
        self.feature_group = feature_group
        self.options = None

    def get_or_create_feature_group(self, **kwargs):
        self.options = kwargs
        return self.feature_group


def _historical_observations(rows=50):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=rows, freq="h")
    values = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "temp_c": values,
            "humidity": np.full(rows, 50.0),
            "pressure_hpa": np.full(rows, 1000.0),
            "wind_speed_kmh": np.full(rows, 8.0),
            "wind_deg": np.full(rows, 90.0),
            "precip_1h_mm": np.where(values >= 24, 1.0, 0.0),
            "pm2_5": np.full(rows, 10.0),
            "pm10": np.full(rows, 15.0),
            "no2": np.full(rows, 2.0),
            "o3": np.full(rows, 3.0),
            "so2": np.full(rows, 1.0),
            "co": np.full(rows, 100.0),
            "aqi": np.full(rows, 50.0),
        }
    )


def test_default_backfill_range_covers_previous_180_complete_days():
    start, end = backfill.default_backfill_range(date(2026, 1, 1))

    assert start == date(2025, 7, 5)
    assert end == date(2025, 12, 31)
    assert (end - start).days + 1 == 180


def test_prepare_backfill_features_shifts_labels_and_keeps_unavailable_targets():
    observations = _historical_observations()

    features = backfill.prepare_backfill_features(observations)

    assert len(features) == 50
    assert features.loc[0, "target_temp_c"] == 24.0
    assert features.loc[0, "target_precip_mm"] == 1.0
    assert features.loc[0, "target_rain_occurrence"] == 1
    assert pd.isna(features.loc[0, "target_rain_prob"])
    assert features["target_temp_c"].iloc[-24:].isna().all()
    assert features["target_uv_index"].isna().all()
    assert features["uv_index"].isna().all()
    assert features["rain_prob"].isna().all()
    assert features["imputed_flag"].eq(0).all()


def test_run_backfill_uses_defaults_and_inserts_all_rows_in_batches(monkeypatch):
    observations = _historical_observations()
    feature_group = FakeFeatureGroup()
    store = FakeFeatureStore(feature_group)
    fetch_calls = []

    def fetch(lat, lon, start, end):
        fetch_calls.append((lat, lon, start, end))
        return observations

    monkeypatch.setattr(backfill, "fetch_openmeteo_historical", fetch)

    result = backfill.run_backfill(
        feature_store=store,
        batch_size=20,
        as_of=date(2026, 1, 1),
    )

    assert result is not None
    assert fetch_calls == [
        (
            backfill.config.CITY_LAT,
            backfill.config.CITY_LON,
            date(2025, 7, 5),
            date(2025, 12, 31),
        )
    ]
    assert [len(frame) for frame, _ in feature_group.batches] == [20, 20, 10]
    assert all(
        options == {"operation": "upsert", "wait": True}
        for _, options in feature_group.batches
    )
    assert sum(len(frame) for frame, _ in feature_group.batches) == 50
    assert store.options["name"] == "weather_features"


def test_run_backfill_returns_none_when_historical_source_fails(monkeypatch):
    feature_group = FakeFeatureGroup()
    store = FakeFeatureStore(feature_group)
    monkeypatch.setattr(
        backfill,
        "fetch_openmeteo_historical",
        Mock(return_value=None),
    )

    result = backfill.run_backfill(
        start_date="2026-01-01",
        end_date="2026-01-02",
        feature_store=store,
    )

    assert result is None
    assert feature_group.batches == []


def test_run_backfill_rejects_invalid_range_before_connecting():
    with pytest.raises(ValueError, match="start_date must not be after end_date"):
        backfill.run_backfill(
            start_date="2026-01-02",
            end_date="2026-01-01",
        )
