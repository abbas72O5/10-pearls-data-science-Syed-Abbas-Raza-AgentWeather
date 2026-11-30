import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from src.store import hopsworks_client


class FakeFeatureGroup:
    def __init__(self):
        self.insert_args = None
        self.read_args = None

    def insert(self, frame, **kwargs):
        self.insert_args = (frame, kwargs)
        return "job", None

    def read(self, **kwargs):
        self.read_args = kwargs
        return pd.DataFrame({"city": ["Islamabad"]})


class FakeFeatureStore:
    def __init__(self, feature_group):
        self.feature_group = feature_group
        self.options = None

    def get_or_create_feature_group(self, **kwargs):
        self.options = kwargs
        return self.feature_group


def test_get_weather_feature_group_uses_configured_hopsworks_schema():
    group = FakeFeatureGroup()
    store = FakeFeatureStore(group)

    result = hopsworks_client.get_weather_feature_group(store)

    assert result is group
    assert store.options["name"] == "weather_features"
    assert store.options["version"] == 1
    assert store.options["primary_key"] == ["city"]
    assert store.options["event_time"] == "event_time"


def test_insert_serializes_station_names_and_waits_for_upsert():
    group = FakeFeatureGroup()
    features = {
        "city": "Islamabad",
        "timestamp_utc": pd.Timestamp("2026-01-01T00:00:00Z"),
        "event_time": 1767225600000,
        "aqicn_station_names": ["Station A", "Station B"],
        "temp_c": 18.5,
    }

    result = hopsworks_client.insert_weather_features(features, group)

    assert result == ("job", None)
    frame, options = group.insert_args
    assert frame.loc[0, "timestamp_utc"] == "2026-01-01T00:00:00Z"
    assert frame.loc[0, "event_time"] == 1767225600000
    assert json.loads(frame.loc[0, "aqicn_station_names"]) == [
        "Station A",
        "Station B",
    ]
    assert options == {"operation": "upsert", "wait": True}


def test_weather_history_read_applies_time_bounds():
    group = FakeFeatureGroup()

    result = hopsworks_client.read_weather_history(group, 1000, 2000)

    assert result["city"].tolist() == ["Islamabad"]
    assert group.read_args == {
        "dataframe_type": "pandas",
        "start_time": 1000,
        "end_time": 2000,
    }


def test_connection_requires_both_hopsworks_settings(monkeypatch):
    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_API_KEY", None)
    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_PROJECT", "AgentWeather")

    with pytest.raises(ValueError, match="HOPSWORKS_API_KEY"):
        hopsworks_client.connect_feature_store()


def test_connection_uses_python_engine_and_hidden_key(monkeypatch):
    calls = {}
    fake_feature_store = object()
    fake_project = SimpleNamespace(get_feature_store=lambda: fake_feature_store)

    def login(**kwargs):
        calls.update(kwargs)
        return fake_project

    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_API_KEY", "not-printed")
    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_PROJECT", "AgentWeather")
    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(login=login))

    result = hopsworks_client.connect_feature_store()

    assert result is fake_feature_store
    assert calls == {
        "project": "AgentWeather",
        "api_key_value": "not-printed",
        "engine": "python",
    }
