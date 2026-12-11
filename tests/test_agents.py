import json
import sys
from types import SimpleNamespace

import pandas as pd

from src.agents import llm, nodes


class FakeFeatureGroup:
    def __init__(self):
        self.frame = None

    def insert(self, frame, **kwargs):
        self.frame = frame.copy()
        return "job", None


class FakeFeatureStore:
    def __init__(self):
        self.group = FakeFeatureGroup()
        self.options = None

    def get_or_create_feature_group(self, **kwargs):
        self.options = kwargs
        return self.group


def test_missing_groq_key_uses_and_logs_deterministic_fallback(monkeypatch):
    store = FakeFeatureStore()
    monkeypatch.setattr(llm.config, "GROQ_API_KEY", None)

    result, status = llm.generate_with_fallback(
        "WeatherReportAgent",
        "prompt",
        "deterministic report",
        feature_store=store,
    )

    assert result == "deterministic report"
    assert status == "fallback_missing_api_key"
    assert store.options["name"] == "agent_call_logs"
    assert store.options["primary_key"] == ["call_id"]
    row = store.group.frame.iloc[0]
    assert row["prompt"] == "prompt"
    assert row["response"] == "deterministic report"
    assert row["status"] == status
    assert pd.notna(row["created_at"])


def test_groq_response_is_parsed_and_successfully_logged(monkeypatch):
    store = FakeFeatureStore()
    monkeypatch.setattr(llm.config, "GROQ_API_KEY", "test-key")

    class FakeChatGroq:
        def __init__(self, **kwargs):
            assert kwargs["temperature"] == 0

        def invoke(self, prompt):
            assert prompt == "prompt"
            return SimpleNamespace(content='{"answer": "generated"}')

    monkeypatch.setitem(
        sys.modules,
        "langchain_groq",
        SimpleNamespace(ChatGroq=FakeChatGroq),
    )
    result, status = llm.generate_with_fallback(
        "WeatherReportAgent",
        "prompt",
        {"answer": "fallback"},
        feature_store=store,
        parser=json.loads,
    )

    assert result == {"answer": "generated"}
    assert status == "success"
    row = store.group.frame.iloc[0]
    assert row["response"] == '{"answer": "generated"}'
    assert row["error_type"] == ""


def test_invalid_groq_response_uses_fallback_and_logs_raw_response(monkeypatch):
    store = FakeFeatureStore()
    monkeypatch.setattr(llm.config, "GROQ_API_KEY", "test-key")

    class FakeChatGroq:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            return SimpleNamespace(content="invalid JSON")

    monkeypatch.setitem(
        sys.modules,
        "langchain_groq",
        SimpleNamespace(ChatGroq=FakeChatGroq),
    )
    result, status = llm.generate_with_fallback(
        "AlertAgent",
        "prompt",
        {"answer": "fallback"},
        feature_store=store,
        parser=json.loads,
    )

    assert result == {"answer": "fallback"}
    assert status == "fallback_error"
    row = store.group.frame.iloc[0]
    assert row["response"] == "invalid JSON"
    assert row["error_type"] == "JSONDecodeError"


def test_alert_agent_uses_hard_rules_and_audience_fallback(monkeypatch):
    store = FakeFeatureStore()
    monkeypatch.setattr(llm.config, "GROQ_API_KEY", None)

    result = nodes.alert_agent(
        {
            "feature_store": store,
            "forecasts": {
                "aqi": [120.0],
                "temp_c": [22.0],
                "precip_mm": [0.0],
                "rain_prob": [0.0],
                "humidity": [50.0],
                "uv_index": [2.0],
                "wind_speed_kmh": [10.0],
            },
        }
    )

    assert result["alert_triggered"] is True
    assert result["alerts"][0]["metric"] == "aqi"
    assert set(result["alert_messages"]) == {
        "General Public",
        "Sensitive Groups",
        "Outdoor Workers",
    }
    assert store.group.frame.iloc[0]["status"] == "fallback_missing_api_key"


def test_alert_parser_rejects_missing_audience():
    response = json.dumps({"General Public": "An alert."})

    try:
        nodes._parse_audience_messages(response)
    except ValueError as exc:
        assert "Sensitive Groups" in str(exc)
    else:
        raise AssertionError("Expected incomplete audience response to be rejected")


def test_deterministic_report_summarizes_forecast_and_alerts():
    report = nodes.deterministic_weather_report(
        "Islamabad",
        {
            "temp_c": [20.0, 25.0],
            "aqi": [80.0, 120.0],
            "precip_mm": [0.0, 1.5],
            "rain_prob": [20.0, 70.0],
            "uv_index": [3.0, 8.0],
            "wind_speed_kmh": [10.0, 20.0],
        },
        [{"metric": "aqi"}],
    )

    assert "Islamabad" in report
    assert "25.0 °C" in report
    assert "70%" in report
    assert "triggered an alert" in report
