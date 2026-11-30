from src.agents import graph, nodes


def test_forecast_agent_graph_runs_and_returns_ledger_result(monkeypatch):
    calls = []

    def fake_run_forecast(run_id=None):
        calls.append(run_id)
        return {
            "run_id": run_id or "generated",
            "city": "Islamabad",
            "forecasts": {"temp_c": [20.0]},
            "ledger_rows": 240,
        }

    monkeypatch.setattr(nodes, "run_forecast", fake_run_forecast)

    result = graph.build_agent_graph().invoke({"run_id": "scheduled-run"})

    assert calls == ["scheduled-run"]
    assert result["run_id"] == "scheduled-run"
    assert result["forecasts"] == {"temp_c": [20.0]}
    assert result["ledger_rows"] == 240
