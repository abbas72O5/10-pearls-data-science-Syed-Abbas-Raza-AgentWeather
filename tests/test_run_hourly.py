from datetime import datetime, timezone
from unittest.mock import Mock

import pandas as pd

from src.pipelines import run_hourly


class FakeFeatureGroup:
    def __init__(self, history):
        self.history = history
        self.read_args = None
        self.inserted = None
        self.insert_options = None

    def read(self, **kwargs):
        self.read_args = kwargs
        return self.history.copy()

    def insert(self, frame, **kwargs):
        self.inserted = frame.copy()
        self.insert_options = kwargs
        return None, None


class FakeFeatureStore:
    def __init__(self, feature_group):
        self.feature_group = feature_group
        self.group_options = None

    def get_or_create_feature_group(self, **kwargs):
        self.group_options = kwargs
        return self.feature_group


def _patch_live_fetchers(monkeypatch):
    monkeypatch.setattr(
        run_hourly,
        "fetch_openweather_current",
        Mock(return_value={
            "temp_c": 30.0,
            "humidity": 55.0,
            "pressure_hpa": 1001.0,
            "wind_speed_kmh": 12.0,
            "wind_deg": 180.0,
            "precip_1h_mm": 0.0,
            "weather_main": "Clear",
        }),
    )
    monkeypatch.setattr(
        run_hourly,
        "fetch_openweather_air",
        Mock(return_value={
            "pm2_5": 8.0,
            "pm10": 12.0,
            "no2": 1.0,
            "o3": 3.0,
            "so2": 2.0,
            "co": 100.0,
            "ow_aqi_1_to_5": 1,
        }),
    )
    monkeypatch.setattr(
        run_hourly,
        "fetch_aqicn_city_median",
        Mock(return_value={
            "aqi": 40.0,
            "aqicn_station_count": 2,
            "aqicn_station_names": ["Station A"],
        }),
    )
    monkeypatch.setattr(
        run_hourly,
        "fetch_openmeteo_current_uv_and_precip",
        Mock(return_value={"uv_index": 5.0, "rain_prob": 10.0}),
    )


def test_hourly_pipeline_reads_history_builds_features_and_upserts(monkeypatch):
    current_time = pd.Timestamp("2026-01-02T00:00:00Z")
    history_times = pd.date_range(
        current_time - pd.Timedelta(hours=24),
        periods=24,
        freq="h",
    )
    history = pd.DataFrame(
        {
            "city": ["Islamabad"] * 24,
            "timestamp_utc": history_times.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event_time": history_times.asi8 // 1_000_000,
            "imputed_flag": [0] * 24,
            "temp_c": list(range(24)),
        }
    )
    group = FakeFeatureGroup(history)
    store = FakeFeatureStore(group)
    _patch_live_fetchers(monkeypatch)

    result = run_hourly.run_hourly(
        feature_store=store,
        observed_at=datetime(2026, 1, 2, 0, 15, tzinfo=timezone.utc),
    )

    assert result is not None
    assert len(result) == 1
    assert result.loc[0, "timestamp_utc"] == current_time
    assert result.loc[0, "temp_c_lag_24h"] == 0.0
    assert result.loc[0, "temp_c_roc_3h"] == 3.0
    assert store.group_options["primary_key"] == ["city"]
    assert group.read_args["dataframe_type"] == "pandas"
    assert group.inserted is not None
    assert group.inserted.loc[0, "aqicn_station_names"] == '["Station A"]'
    assert pd.isna(group.inserted.loc[0, "target_temp_c"])
    assert group.insert_options == {"operation": "upsert", "wait": True}
