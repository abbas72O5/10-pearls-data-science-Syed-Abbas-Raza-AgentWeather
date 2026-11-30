"""Shared state schema for the AgentWeather LangGraph workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentWeatherState(TypedDict, total=False):
    run_id: str
    city: str
    forecasts: dict[str, list[float]]
    ledger_rows: int
    alerts: list[dict[str, Any]]
    weather_report: str
    drift_events: list[dict[str, Any]]
