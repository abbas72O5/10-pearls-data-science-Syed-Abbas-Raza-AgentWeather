"""LangGraph nodes for forecasting, alerts, reports, and drift monitoring."""

from __future__ import annotations

import json
import logging
import math
from typing import Any

from .. import config
from .drift import run_drift_check
from .llm import generate_with_fallback
from ..pipelines.run_forecast import run_forecast
from .rules import (
    audience_names,
    deterministic_alert_messages,
    evaluate_hazards,
)
from .state import AgentWeatherState

logger = logging.getLogger(__name__)


def forecast_agent(state: AgentWeatherState) -> dict[str, Any]:
    """Run model inference and return forecasts already recorded in the ledger."""
    return run_forecast(
        feature_store=state.get("feature_store"),
        model_registry=state.get("model_registry"),
        run_id=state.get("run_id"),
    )


def _parse_audience_messages(response: str) -> dict[str, str]:
    payload = json.loads(response)
    if not isinstance(payload, dict):
        raise ValueError("Alert response must be a JSON object")
    parsed = {}
    for audience in audience_names():
        message = payload.get(audience)
        if not isinstance(message, str) or not message.strip():
            raise ValueError(f"Alert response is missing {audience!r}")
        parsed[audience] = message.strip()
    return parsed


def alert_agent(state: AgentWeatherState) -> dict[str, Any]:
    """Evaluate hard hazard rules and write audience-specific alert messages."""
    forecasts = state.get("forecasts", {})
    hazards = evaluate_hazards(forecasts)
    messages = {}
    if hazards:
        fallback = deterministic_alert_messages(hazards)
        prompt = (
            "Write concise, factual weather hazard messages for the three "
            "audiences in the supplied JSON. Do not invent hazards or thresholds. "
            "Return only a JSON object with exactly these keys: "
            + ", ".join(audience_names())
            + ". Hazard data:\n"
            + json.dumps(hazards, ensure_ascii=False)
        )
        messages, status = generate_with_fallback(
            "AlertAgent",
            prompt,
            fallback,
            feature_store=state.get("feature_store"),
            parser=_parse_audience_messages,
        )
        if status != "success":
            logger.info("AlertAgent returned deterministic audience messages")

    alerts = [
        {**hazard, "messages": messages}
        for hazard in hazards
    ]
    return {
        "alerts": alerts,
        "alert_messages": messages,
        "alert_triggered": bool(hazards),
    }


def _valid_values(forecasts: dict[str, list[float]], key: str) -> list[float]:
    values = forecasts.get(key, [])
    result = [float(value) for value in values]
    if any(not math.isfinite(value) for value in result):
        raise ValueError(f"{key} forecast contains non-finite values")
    return result


def deterministic_weather_report(
    city: str,
    forecasts: dict[str, list[float]],
    alerts: list[dict[str, Any]],
) -> str:
    """Summarize forecast ranges and alert status as a deterministic report."""
    temp = _valid_values(forecasts, "temp_c")
    aqi = _valid_values(forecasts, "aqi")
    precipitation = _valid_values(forecasts, "precip_mm")
    rain = _valid_values(forecasts, "rain_prob")
    uv = _valid_values(forecasts, "uv_index")
    wind = _valid_values(forecasts, "wind_speed_kmh")
    if not any((temp, aqi, precipitation, rain, uv, wind)):
        raise ValueError("Weather report requires at least one forecast metric")

    lines = [f"Weather outlook for {city} over the next 24 hours."]
    if temp:
        lines.append(
            f"Temperatures range from {min(temp):.1f} to {max(temp):.1f} °C."
        )
    if aqi:
        lines.append(f"The forecast AQI peaks at {max(aqi):.0f}.")
    if precipitation:
        lines.append(
            f"Expected precipitation totals range from {min(precipitation):.1f} "
            f"to {max(precipitation):.1f} mm per forecast hour."
        )
    if rain:
        lines.append(f"The highest hourly rain probability is {max(rain):.0f}%.")
    if uv:
        lines.append(f"The UV index peaks at {max(uv):.1f}.")
    if wind:
        lines.append(f"Wind speed peaks at {max(wind):.1f} km/h.")
    if alerts:
        lines.append(
            f"{len(alerts)} configured hazard condition(s) triggered an alert."
        )
    else:
        lines.append("No configured hazard threshold was crossed.")
    lines.append("Check local official guidance for changing conditions.")
    return " ".join(lines)


def weather_report_agent(state: AgentWeatherState) -> dict[str, Any]:
    """Generate the news-style forecast report or use the deterministic report."""
    city = state.get("city", config.CITY_NAME)
    forecasts = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    fallback = deterministic_weather_report(city, forecasts, alerts)
    prompt = (
        "Write one concise, news-style weather report for the general public "
        "using only the supplied forecast and alert data. Be factual, avoid "
        "unsupported health claims, and mention important triggered alerts. "
        "Data:\n"
        + json.dumps(
            {"city": city, "forecasts": forecasts, "alerts": alerts},
            ensure_ascii=False,
        )
    )
    report, status = generate_with_fallback(
        "WeatherReportAgent",
        prompt,
        fallback,
        feature_store=state.get("feature_store"),
    )
    if status != "success":
        logger.info("WeatherReportAgent returned its deterministic report")
    return {"weather_report": report}


def drift_agent(state: AgentWeatherState) -> dict[str, Any]:
    """Run drift checks, persist events, and request training when thresholds trip."""
    result = run_drift_check(
        feature_store=state.get("feature_store"),
        model_registry=state.get("model_registry"),
    )
    return {
        "drift_events": result["drift_events"],
        "action_taken": result["action_taken"],
        "workflow_dispatched": result.get("workflow_dispatched", False),
    }
