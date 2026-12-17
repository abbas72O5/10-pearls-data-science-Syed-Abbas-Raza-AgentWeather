import pytest

from src.agents.rules import deterministic_alert_messages, evaluate_hazards


def test_evaluate_hazards_checks_all_six_metric_groups_at_thresholds():
    hazards = evaluate_hazards(
        {
            "aqi": [100.0, 101.0],
            "temp_c": [0.0, 40.0],
            "precip_mm": [10.0],
            "rain_prob": [70.0],
            "humidity": [90.0],
            "uv_index": [8.0],
            "wind_speed_kmh": [40.0],
        }
    )

    assert {(item["metric"], item["forecast_key"]) for item in hazards} == {
        ("aqi", "aqi"),
        ("temperature", "temp_c"),
        ("precipitation", "precip_mm"),
        ("precipitation", "rain_prob"),
        ("humidity", "humidity"),
        ("uv_index", "uv_index"),
        ("wind", "wind_speed_kmh"),
    }
    cold = next(item for item in hazards if item["condition"] == "at_or_below")
    assert cold["forecast_hours"] == [1]
    assert cold["value"] == 0.0


def test_evaluate_hazards_returns_no_event_below_configured_thresholds():
    assert evaluate_hazards(
        {
            "aqi": [100.0],
            "temp_c": [20.0],
            "precip_mm": [0.0],
            "rain_prob": [69.0],
            "humidity": [89.0],
            "uv_index": [7.9],
            "wind_speed_kmh": [39.9],
        }
    ) == []


def test_evaluate_hazards_rejects_non_finite_forecasts():
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_hazards({"aqi": [float("nan")]})


def test_deterministic_alert_messages_cover_all_required_audiences():
    messages = deterministic_alert_messages(
        [
            {
                "metric": "aqi",
                "forecast_key": "aqi",
                "condition": "at_or_above",
                "threshold": 101.0,
                "value": 150.0,
                "forecast_hours": [3],
            }
        ]
    )

    assert set(messages) == {
        "General Public",
        "Sensitive Groups",
        "Outdoor Workers",
    }
    assert all("AQI" in message for message in messages.values())
