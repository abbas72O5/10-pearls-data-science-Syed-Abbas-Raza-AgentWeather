import joblib
import pandas as pd

from src.models.train import ModelCandidate, TargetTrainingResult
from src.pipelines import run_training


class FakeFeatureGroup:
    def read(self, **kwargs):
        return pd.DataFrame(
            {
                "timestamp_utc": pd.date_range(
                    "2026-01-01T00:00:00Z",
                    periods=48,
                    freq="h",
                )
            }
        )


class FakeFeatureStore:
    def get_or_create_feature_group(self, **kwargs):
        return FakeFeatureGroup()


class FakeModel:
    version = 1

    def save(self, directory):
        bundle = joblib.load(f"{directory}\\model.joblib")
        assert bundle["target"] == "target_temp_c"
        return self


class FakeModelRegistry:
    def __init__(self):
        self.python = self
        self.model = FakeModel()
        self.registered = None

    def get_best_model(self, **kwargs):
        return None

    def create_model(self, **kwargs):
        self.registered = kwargs
        return self.model


def test_training_pipeline_persists_metrics_and_registers_better_challenger(
    monkeypatch,
):
    candidate = ModelCandidate(
        family="random_forest_regressor",
        estimator={"fitted": True},
        metrics={"rmse": 0.5, "mae": 0.4, "r2": 0.8},
        predictions=pd.Series([1.0]).to_numpy(),
    )
    result = TargetTrainingResult(
        target="target_temp_c",
        status="complete",
        train_rows=100,
        validation_rows=20,
        feature_columns=["temp_c"],
        feature_medians={"temp_c": 20.0},
        baseline_metrics={"rmse": 1.0, "mae": 0.8, "r2": 0.2},
        candidates=[candidate],
        best_candidate=candidate,
    )
    monkeypatch.setattr(run_training, "train_models", lambda *args, **kwargs: {
        "target_temp_c": result
    })
    registry = FakeModelRegistry()

    summary = run_training.run_training(
        feature_store=FakeFeatureStore(),
        model_registry=registry,
    )

    assert summary["target_results"][0]["promotion_status"] == "registered"
    assert summary["registered_models"] == [
        {
            "target": "target_temp_c",
            "model_name": "agentweather_target_temp_c",
            "family": "random_forest_regressor",
            "rmse": 0.5,
            "version": 1,
        }
    ]
    assert registry.registered["metrics"] == {
        "rmse": 0.5,
        "mae": 0.4,
        "r2": 0.8,
    }


def test_training_pipeline_does_not_promote_model_worse_than_baseline(
    monkeypatch,
):
    candidate = ModelCandidate(
        family="random_forest_regressor",
        estimator={"fitted": True},
        metrics={"rmse": 1.5, "mae": 1.2, "r2": 0.0},
        predictions=pd.Series([1.0]).to_numpy(),
    )
    result = TargetTrainingResult(
        target="target_temp_c",
        status="complete",
        train_rows=100,
        validation_rows=20,
        feature_columns=["temp_c"],
        feature_medians={"temp_c": 20.0},
        baseline_metrics={"rmse": 1.0, "mae": 0.8, "r2": 0.2},
        candidates=[candidate],
        best_candidate=candidate,
    )
    monkeypatch.setattr(run_training, "train_models", lambda *args, **kwargs: {
        "target_temp_c": result
    })
    registry = FakeModelRegistry()

    summary = run_training.run_training(
        feature_store=FakeFeatureStore(),
        model_registry=registry,
    )

    assert summary["target_results"][0]["promotion_status"] == (
        "naive_baseline_remains_better"
    )
    assert registry.registered is None
