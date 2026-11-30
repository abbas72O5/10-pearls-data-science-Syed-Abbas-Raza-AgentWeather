"""LangGraph workflow for the currently implemented forecast agent."""

from langgraph.graph import END, START, StateGraph

from .nodes import forecast_agent
from .state import AgentWeatherState


def build_agent_graph():
    """Build the forecast-first workflow; subsequent agent nodes extend it."""
    workflow = StateGraph(AgentWeatherState)
    workflow.add_node("forecast", forecast_agent)
    workflow.add_edge(START, "forecast")
    workflow.add_edge("forecast", END)
    return workflow.compile()


agent_graph = build_agent_graph()
