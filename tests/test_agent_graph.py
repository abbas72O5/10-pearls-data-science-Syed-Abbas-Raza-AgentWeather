from src.agents import graph, nodes


def test_forecast_agent_graph_runs_and_returns_ledger_result(monkeypatch):
    calls = []

    def fake_run_forecast(run_id=None, feature_store=None, model_registry=None):
        calls.append(run_id)
        return {
            "run_id": run_id or "generated",
            "city": "Islamabad",
            "forecasts": {"temp_c": [20.0]},
            "ledger_rows": 240,
        }

    monkeypatch.setattr(nodes, "run_forecast", fake_run_forecast)
    monkeypatch.setattr(
        graph,
        "alert_agent",
        lambda state: {"alerts": [], "alert_triggered": False},
    )
    monkeypatch.setattr(
        graph,
        "drift_agent",
        lambda state: {
            "drift_events": [],
            "action_taken": "no_drift",
            "workflow_dispatched": False,
        },
    )

    result = graph.build_agent_graph().invoke({"run_id": "scheduled-run"})

    assert calls == ["scheduled-run"]
    assert result["run_id"] == "scheduled-run"
    assert result["forecasts"] == {"temp_c": [20.0]}
    assert result["ledger_rows"] == 240
    assert result["action_taken"] == "no_drift"


def test_graph_runs_report_after_alert_before_drift(monkeypatch):
    order = []

    monkeypatch.setattr(
        graph,
        "forecast_agent",
        lambda state: {"forecasts": {"temp_c": [22.0]}, "city": "Islamabad"},
    )
    monkeypatch.setattr(
        graph,
        "alert_agent",
        lambda state: order.append("alert")
        or {"alerts": [{"metric": "aqi"}], "alert_triggered": True},
    )
    monkeypatch.setattr(
        graph,
        "weather_report_agent",
        lambda state: order.append("report") or {"weather_report": "Forecast report"},
    )
    monkeypatch.setattr(
        graph,
        "drift_agent",
        lambda state: order.append("drift")
        or {"drift_events": [], "action_taken": "no_drift"},
    )

    result = graph.build_agent_graph().invoke({})

    assert order == ["alert", "report", "drift"]
    assert result["weather_report"] == "Forecast report"
