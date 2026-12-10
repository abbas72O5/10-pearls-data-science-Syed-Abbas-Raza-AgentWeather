"""Four-agent LangGraph workflow for forecasts, alerts, reports, and drift."""

import os
from typing import Any

from langgraph.graph import END, START, StateGraph

from .nodes import alert_agent, drift_agent, forecast_agent, weather_report_agent
from .state import AgentWeatherState


def build_agent_graph():
    """Build the forecast-first graph with conditional daily/alert reporting."""
    workflow = StateGraph(AgentWeatherState)
    workflow.add_node("forecast", forecast_agent)
    workflow.add_node("alert", alert_agent)
    workflow.add_node("weather_report", weather_report_agent)
    workflow.add_node("drift", drift_agent)
    workflow.add_edge(START, "forecast")
    workflow.add_edge("forecast", "alert")
    workflow.add_conditional_edges(
        "alert",
        _route_after_alert,
        {"weather_report": "weather_report", "drift": "drift"},
    )
    workflow.add_edge("weather_report", "drift")
    workflow.add_edge("drift", END)
    return workflow.compile()


def _route_after_alert(state: AgentWeatherState) -> str:
    """Run reports after a new alert or on the scheduled daily invocation."""
    if state.get("alert_triggered") or state.get("is_daily_run"):
        return "weather_report"
    return "drift"


agent_graph = build_agent_graph()


if __name__ == "__main__":
    daily_run = os.getenv("AGENTWEATHER_DAILY_RUN", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    result: dict[str, Any] = agent_graph.invoke({"is_daily_run": daily_run})
    print(
        {
            "run_id": result.get("run_id"),
            "alerts": len(result.get("alerts", [])),
            "drift_events": len(result.get("drift_events", [])),
            "weather_report_generated": bool(result.get("weather_report")),
        }
    )
