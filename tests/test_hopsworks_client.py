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


def test_get_forecast_ledger_uses_configured_keys_and_version():
    group = FakeFeatureGroup()
    store = FakeFeatureStore(group)

    result = hopsworks_client.get_forecast_ledger_feature_group(store)

    assert result is group
    assert store.options["name"] == "forecast_ledger"
    assert store.options["version"] == 1
    assert store.options["primary_key"] == ["run_id", "metric", "forecast_hour"]
    assert "event_time" not in store.options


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
    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_HOST", None)
    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(login=login))

    result = hopsworks_client.connect_feature_store()

    assert result is fake_feature_store
    assert calls == {
        "project": "AgentWeather",
        "api_key_value": "not-printed",
        "engine": "python",
    }


def test_connection_passes_configured_hopsworks_host(monkeypatch):
    calls = {}
    fake_feature_store = object()
    fake_project = SimpleNamespace(get_feature_store=lambda: fake_feature_store)

    def login(**kwargs):
        calls.update(kwargs)
        return fake_project

    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_API_KEY", "hidden")
    monkeypatch.setattr(hopsworks_client.config, "HOPSWORKS_PROJECT", "AgentWeather")
    monkeypatch.setattr(
        hopsworks_client.config,
        "HOPSWORKS_HOST",
        "eu-west.cloud.hopsworks.ai",
    )
    monkeypatch.setitem(sys.modules, "hopsworks", SimpleNamespace(login=login))

    hopsworks_client.connect_feature_store()

    assert calls["host"] == "eu-west.cloud.hopsworks.ai"


def test_agent_call_log_group_and_insert_schema():
    group = FakeFeatureGroup()
    store = FakeFeatureStore(group)

    result = hopsworks_client.get_agent_call_logs_feature_group(store)
    hopsworks_client.insert_agent_call_log(
        {
            "call_id": "call-1",
            "agent_name": "AlertAgent",
            "prompt": "prompt",
            "response": "response",
            "latency_ms": 8.5,
            "status": "success",
            "error_type": None,
            "created_at": "2026-01-01T00:00:00Z",
        },
        result,
    )

    assert store.options["name"] == "agent_call_logs"
    assert store.options["version"] == 1
    assert store.options["primary_key"] == ["call_id"]
    frame, options = group.insert_args
    assert frame.loc[0, "created_at"] == "2026-01-01T00:00:00Z"
    assert options == {"operation": "upsert", "wait": True}


def test_drift_log_rejects_non_finite_scores():
    group = FakeFeatureGroup()
    with pytest.raises(ValueError, match="finite"):
        hopsworks_client.insert_drift_logs(
            {
                "drift_id": "drift-1",
                "event_time": "2026-01-01T00:00:00Z",
                "metric": "temp_c",
                "drift_type": "data_psi",
                "score": float("inf"),
                "threshold": 0.2,
                "action_taken": "none",
            },
            group,
        )


class FakeModelMetadata:
    def __init__(self, metrics=None, version=2):
        self.training_metrics = metrics or {}
        self.version = version
        self.saved_path = None

    def save(self, path):
        self.saved_path = path
        return self


class FakeModelRegistry:
    def __init__(self, champion=None):
        self.champion = champion
        self.get_best_args = None
        self.create_args = None
        self.created_model = FakeModelMetadata()
        self.python = self

    def get_best_model(self, **kwargs):
        self.get_best_args = kwargs
        return self.champion

    def create_model(self, **kwargs):
        self.create_args = kwargs
        return self.created_model


def test_register_model_if_improved_creates_and_saves_initial_champion():
    registry = FakeModelRegistry()

    result = hopsworks_client.register_model_if_improved(
        registry,
        "agentweather_target_temp_c",
        "C:/artifacts/model",
        {"rmse": 1.5, "mae": 1.0},
        "test model",
    )

    assert result is registry.created_model
    assert registry.get_best_args == {
        "name": "agentweather_target_temp_c",
        "metric": "rmse",
        "direction": "min",
    }
    assert registry.create_args["metrics"] == {"rmse": 1.5, "mae": 1.0}
    assert result.saved_path == "C:/artifacts/model"


def test_register_model_if_improved_leaves_better_champion_unchanged():
    registry = FakeModelRegistry(champion=FakeModelMetadata({"rmse": 1.0}))

    result = hopsworks_client.register_model_if_improved(
        registry,
        "agentweather_target_temp_c",
        "C:/artifacts/model",
        {"rmse": 1.5},
        "test model",
    )

    assert result is None
    assert registry.create_args is None
