"""Deterministic hazard rules for the forecast alert agent."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .. import config

_AUDIENCES = ("General Public", "Sensitive Groups", "Outdoor Workers")


def evaluate_hazards(forecasts: dict[str, list[float]]) -> list[dict[str, Any]]:
    """Return each configured hazard and the forecast hours that trigger it."""
    threshold_config = config.HAZARD_THRESHOLDS
    checks = [
        ("aqi", "aqi", "gte", threshold_config["aqi"]["gte"]),
        (
            "temperature",
            "temp_c",
            "lte",
            threshold_config["temperature"]["lte_c"],
        ),
        (
            "temperature",
            "temp_c",
            "gte",
            threshold_config["temperature"]["gte_c"],
        ),
        (
            "precipitation",
            "precip_mm",
            "gte",
            threshold_config["precipitation"]["precip_mm_gte"],
        ),
        (
            "precipitation",
            "rain_prob",
            "gte",
            threshold_config["precipitation"]["rain_prob_gte_pct"],
        ),
        (
            "humidity",
            "humidity",
            "gte",
            threshold_config["humidity"]["gte_pct"],
        ),
        (
            "uv_index",
            "uv_index",
            "gte",
            threshold_config["uv_index"]["gte"],
        ),
        (
            "wind",
            "wind_speed_kmh",
            "gte",
            threshold_config["wind"]["speed_kmh_gte"],
        ),
    ]
    triggered: dict[tuple[str, str, float], dict[str, Any]] = defaultdict(
        lambda: {"forecast_hours": [], "values": []}
    )
    for metric, forecast_key, operator, threshold in checks:
        values = forecasts.get(forecast_key, [])
        for hour, raw_value in enumerate(values, start=1):
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f"{forecast_key} forecast contains a non-finite value")
            hit = value >= threshold if operator == "gte" else value <= threshold
            if hit:
                key = (metric, forecast_key, float(threshold))
                event = triggered[key]
                event["forecast_hours"].append(hour)
                event["values"].append(value)

    hazards = []
    for (metric, forecast_key, threshold), event in triggered.items():
        values = event["values"]
        extreme_value = min(values) if forecast_key == "temp_c" and threshold == threshold_config["temperature"]["lte_c"] else max(values)
        hazards.append(
            {
                "metric": metric,
                "forecast_key": forecast_key,
                "condition": "at_or_below" if forecast_key == "temp_c" and threshold == threshold_config["temperature"]["lte_c"] else "at_or_above",
                "threshold": threshold,
                "value": extreme_value,
                "forecast_hours": event["forecast_hours"],
            }
        )
    return sorted(hazards, key=lambda item: (item["forecast_hours"][0], item["metric"]))


def deterministic_alert_messages(
    hazards: list[dict[str, Any]],
) -> dict[str, str]:
    """Create audience-specific alert text without an external language model."""
    if not hazards:
        return {audience: "No configured hazard threshold was crossed." for audience in _AUDIENCES}
    descriptions = []
    for hazard in hazards:
        hours = ", ".join(str(hour) for hour in hazard["forecast_hours"])
        label = "AQI" if hazard["metric"] == "aqi" else hazard["metric"]
        descriptions.append(
            f"{label} forecast reaches {hazard['value']:g} "
            f"(threshold {hazard['condition']} {hazard['threshold']:g}) "
            f"during forecast hour(s) {hours}"
        )
    summary = "; ".join(descriptions)
    return {
        "General Public": (
            f"Weather alert for Islamabad: {summary}. Follow official local "
            "guidance and take appropriate precautions."
        ),
        "Sensitive Groups": (
            f"Health advisory: {summary}. People sensitive to these conditions "
            "should reduce exposure and follow advice from their care providers "
            "and local authorities."
        ),
        "Outdoor Workers": (
            f"Workplace advisory: {summary}. Supervisors should review exposure, "
            "work-rest arrangements, and local safety guidance."
        ),
    }


def audience_names() -> tuple[str, ...]:
    """Return the public groups required in hazard alerts."""
    return _AUDIENCES
