import numpy as np
import pandas as pd

from src.agents import drift


class FakeMetadata:
    training_metrics = {"mae": 1.0}


class FakeModelRegistry:
    def get_best_model(self, **kwargs):
        return FakeMetadata()


class FakeRainModelRegistry:
    def get_best_model(self, **kwargs):
        return type("Metadata", (), {"training_metrics": {"mae": 0.2}})()


def test_population_stability_index_is_zero_for_identical_values():
    values = np.arange(100, dtype=float)

    assert drift.population_stability_index(values, values) == 0.0


def test_detect_data_drift_emits_population_and_ks_events():
    reference = pd.DataFrame({"temp_c": np.arange(100, dtype=float)})
    current = pd.DataFrame({"temp_c": np.arange(100, 200, dtype=float)})

    events = drift.detect_data_drift(reference, current)

    assert {event["drift_type"] for event in events} == {"data_psi", "data_ks"}
    assert all(event["metric"] == "temp_c" for event in events)


def test_detect_model_drift_compares_completed_forecasts_to_validation_mae():
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=48, freq="h")
    history = pd.DataFrame(
        {"timestamp_utc": timestamps, "temp_c": np.arange(48, dtype=float)}
    )
    recent = timestamps[-24:]
    ledger = pd.DataFrame(
        {
            "metric": ["temp_c"] * len(recent),
            "forecast": [100.0] * len(recent),
            "forecast_time": recent,
            "model_name": ["agentweather_target_temp_c"] * len(recent),
        }
    )

    events = drift.detect_model_drift(history, ledger, FakeModelRegistry())

    assert len(events) == 1
    assert events[0]["drift_type"] == "model_recent_mae_ratio"
    assert events[0]["score"] >= drift.config.MODEL_DRIFT_RATIO_THRESHOLD
    assert events[0]["target"] == "target_temp_c"


def test_rain_model_drift_compares_percentage_errors_to_scaled_validation_mae():
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=48, freq="h")
    history = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "rain_flag": [0] * len(timestamps),
        }
    )
    ledger = pd.DataFrame(
        {
            "metric": ["rain_prob"] * 24,
            "forecast": [10.0] * 24,
            "forecast_time": timestamps[-24:],
            "model_name": ["agentweather_target_rain_occurrence"] * 24,
        }
    )

    events = drift.detect_model_drift(
        history,
        ledger,
        FakeRainModelRegistry(),
    )

    assert events == []


def test_dispatch_training_workflow_uses_dispatch_endpoint(monkeypatch):
    requests = {}

    class Response:
        status_code = 204

    def fake_post(url, **kwargs):
        requests["url"] = url
        requests.update(kwargs)
        return Response()

    monkeypatch.setattr(drift.requests, "post", fake_post)

    dispatched, action = drift.dispatch_training_workflow(
        "test-token",
        "owner/repository",
        "drift-123",
    )

    assert dispatched is True
    assert action == "training_workflow_dispatched"
    assert requests["url"].endswith(
        "/actions/workflows/training_pipeline.yml/dispatches"
    )
    assert requests["json"]["inputs"]["drift_id"] == "drift-123"


def test_recent_successful_dispatch_suppresses_duplicate_training():
    occurred_at = pd.Timestamp("2026-03-01T12:00:00Z")
    logs = pd.DataFrame(
        {
            "event_time": [
                occurred_at
                - pd.Timedelta(hours=drift.config.DRIFT_DISPATCH_COOLDOWN_HOURS - 1)
            ],
            "action_taken": ["training_workflow_dispatched"],
        }
    )

    assert drift._has_recent_training_dispatch(logs, occurred_at.to_pydatetime())


def test_run_drift_check_persists_events_and_passes_a_logged_event_id(monkeypatch):
    history = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(
                "2026-01-01T00:00:00Z",
                periods=48,
                freq="h",
            ),
            "temp_c": np.concatenate(
                (np.arange(24, dtype=float), np.arange(100, 124, dtype=float))
            ),
        }
    )
    saved = {}
    drift_group = object()

    class FakeLogGroup:
        def insert(self, frame, **kwargs):
            saved["frame"] = frame.copy()
            return "job", None

    group = FakeLogGroup()
    monkeypatch.setattr(drift, "get_weather_feature_group", lambda store: object())
    monkeypatch.setattr(drift, "read_weather_history", lambda feature_group: history)
    monkeypatch.setattr(drift, "connect_model_registry", lambda: FakeModelRegistry())
    monkeypatch.setattr(
        drift,
        "get_forecast_ledger_feature_group",
        lambda store: object(),
    )
    monkeypatch.setattr(
        drift,
        "read_forecast_ledger",
        lambda feature_group: pd.DataFrame(),
    )
    monkeypatch.setattr(
        drift,
        "get_drift_logs_feature_group",
        lambda store: drift_group,
    )
    monkeypatch.setattr(
        drift,
        "read_drift_logs",
        lambda feature_group: pd.DataFrame(),
    )
    monkeypatch.setattr(
        drift,
        "insert_drift_logs",
        lambda rows, feature_group: group.insert(pd.DataFrame(rows)),
    )
    monkeypatch.setattr(
        drift,
        "dispatch_training_workflow",
        lambda token, repository, drift_id: (
            saved.update({"dispatch_id": drift_id}) or True,
            "training_workflow_dispatched",
        ),
    )

    result = drift.run_drift_check(feature_store=object(), model_registry=FakeModelRegistry())

    assert result["workflow_dispatched"] is True
    assert saved["dispatch_id"] == saved["frame"].iloc[0]["drift_id"]
    assert set(saved["frame"]["action_taken"]) == {"training_workflow_dispatched"}
    assert len(result["drift_events"]) >= 2
