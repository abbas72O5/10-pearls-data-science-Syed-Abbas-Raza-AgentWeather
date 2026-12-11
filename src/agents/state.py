"""Shared state schema for the AgentWeather LangGraph workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentWeatherState(TypedDict, total=False):
    run_id: str
    city: str
    forecasts: dict[str, list[float]]
    ledger_rows: int
    alerts: list[dict[str, Any]]
    alert_messages: dict[str, str]
    alert_triggered: bool
    weather_report: str
    drift_events: list[dict[str, Any]]
    action_taken: str
    workflow_dispatched: bool
    is_daily_run: bool
    feature_store: Any
    model_registry: Any
