"""LangGraph nodes for AgentWeather forecasting and agent decisions."""

from __future__ import annotations

from typing import Any

from ..pipelines.run_forecast import run_forecast
from .state import AgentWeatherState


def forecast_agent(state: AgentWeatherState) -> dict[str, Any]:
    """Run model inference and return forecasts already recorded in the ledger."""
    return run_forecast(run_id=state.get("run_id"))
