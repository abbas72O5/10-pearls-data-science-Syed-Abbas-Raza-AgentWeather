import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.models.predict import build_forecast_rows
from src.pipelines import run_forecast


class FakeFeatureGroup:
    def __init__(self, history=None):
        self.history = history
        self.inserted = None
        self.options = None

    def read(self, **kwargs):
        return self.history.copy()

    def insert(self, frame, **kwargs):
        self.inserted = (frame.copy(), kwargs)
        return "job", None


class FakeFeatureStore:
    def __init__(self, history):
        self.weather_group = FakeFeatureGroup(history)
        self.ledger_group = FakeFeatureGroup()
        self.options = []

    def get_or_create_feature_group(self, **kwargs):
        self.options.append(kwargs)
        if kwargs["name"] == "weather_features":
            return self.weather_group
        return self.ledger_group


class EmptyRegistry:
    def __init__(self):
        self.requested = []

    def get_best_model(self, **kwargs):
        self.requested.append(kwargs)
        return None


class FakeModelMetadata:
    version = 3

    def __init__(self, directory):
        self.directory = directory

    def download(self):
        return self.directory


class OneChampionRegistry:
    def __init__(self, directory):
        self.directory = directory

    def get_best_model(self, **kwargs):
        if kwargs["name"] == "agentweather_target_aqi":
            return FakeModelMetadata(self.directory)
        return None


def _history(rows=48):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=rows, freq="h")
    return pd.DataFrame(
        {
            "city": ["Islamabad"] * rows,
            "timestamp_utc": timestamps,
            "event_time": timestamps.asi8 // 1_000_000,
            "temp_c": np.arange(rows, dtype=float),
            "aqi": np.full(rows, 42.0),
            "precip_1h_mm": np.zeros(rows),
            "rain_flag": np.zeros(rows, dtype=int),
            "humidity": np.full(rows, 50.0),
            "uv_index": np.full(rows, 4.0),
            "wind_speed_kmh": np.full(rows, 8.0),
            "wind_deg": np.full(rows, 90.0),
        }
    )


def test_forecast_pipeline_persists_24_hours_of_forecasts(monkeypatch):
    store = FakeFeatureStore(_history())
    registry = EmptyRegistry()

    result = run_forecast.run_forecast(
        feature_store=store,
        model_registry=registry,
        run_id="forecast-run",
    )

    inserted, options = store.ledger_group.inserted
    assert result["run_id"] == "forecast-run"
    assert result["ledger_rows"] == 240
    assert len(inserted) == 240
    assert options == {"operation": "upsert", "wait": True}
    assert set(inserted["forecast_hour"]) == set(range(1, 25))
    assert inserted.loc[
        (inserted["metric"] == "wind_direction_deg")
        & (inserted["forecast_hour"] == 1),
        "forecast",
    ].iloc[0] == 90.0
    assert inserted["model_family"].eq("naive_persistence").sum() == 216
    assert inserted["forecast_time"].iloc[0] == "2026-01-03T00:00:00Z"


def test_forecast_uses_downloaded_champion_bundle(tmp_path):
    estimator = DummyRegressor(strategy="constant", constant=77.0)
    estimator.fit(np.array([[0.0], [1.0]]), np.array([77.0, 77.0]))
    bundle = {
        "target": "target_aqi",
        "family": "random_forest_regressor",
        "model": estimator,
        "feature_columns": ["temp_c"],
        "feature_medians": {"temp_c": 0.0},
    }
    joblib.dump(bundle, tmp_path / "model.joblib")

    rows, forecasts = build_forecast_rows(
        _history(),
        OneChampionRegistry(str(tmp_path)),
        run_id="run",
    )

    assert forecasts["aqi"] == [77.0] * 24
    champion_rows = [row for row in rows if row["metric"] == "aqi"]
    assert {row["model_version"] for row in champion_rows} == {3}
    assert {row["model_family"] for row in champion_rows} == {
        "random_forest_regressor"
    }
