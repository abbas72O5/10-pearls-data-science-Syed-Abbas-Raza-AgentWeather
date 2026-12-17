import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import chronological_split, evaluate_predictions
from src.models.explain import explain_random_forest
from src.models.predict import _predict_bundle
from src.models.train import train_models
from sklearn.ensemble import RandomForestRegressor


def test_chronological_split_purges_forecast_horizon_before_validation():
    frame = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(
                "2026-01-01T00:00:00Z",
                periods=100,
                freq="h",
            )
        }
    )

    split = chronological_split(frame)

    assert len(split.train) == 56
    assert len(split.validation) == 20
    assert split.train["timestamp_utc"].max() < split.validation["timestamp_utc"].min()
    assert split.validation.iloc[0]["timestamp_utc"] == frame.iloc[80]["timestamp_utc"]


def test_chronological_split_rejects_non_hourly_rows():
    frame = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(
                [
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T01:00:00Z",
                    "2026-01-01T03:00:00Z",
                    "2026-01-01T04:00:00Z",
                ]
            )
        }
    )

    with pytest.raises(ValueError, match="continuous hourly timeline"):
        chronological_split(frame)


def test_evaluate_predictions_reports_all_required_scores():
    metrics = evaluate_predictions([1, 2, 3], [1, 2, 4])

    assert metrics["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["r2"] == pytest.approx(0.5)


def test_random_forest_shap_explains_feature_importance():
    values = np.arange(40, dtype=float)
    features = pd.DataFrame(
        {
            "signal": values,
            "noise": np.sin(values),
        }
    )
    model = RandomForestRegressor(n_estimators=8, random_state=42)
    model.fit(features, values * 2)

    explanation = explain_random_forest(model, features, max_rows=20)

    assert list(explanation.columns) == ["feature", "mean_abs_shap"]
    assert len(explanation) == 2
    assert explanation.iloc[0]["feature"] == "signal"
    assert explanation["mean_abs_shap"].ge(0).all()


def test_train_models_trains_prophet_random_forest_and_lstm(tmp_path):
    rows = 240
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=rows, freq="h")
    temperature = 18 + np.sin(np.arange(rows) * 2 * np.pi / 24)
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "temp_c": temperature,
            "humidity": 50 + np.cos(np.arange(rows) * 2 * np.pi / 24),
            "aqi": 40 + np.arange(rows) % 12,
            "target_temp_c": pd.Series(temperature).shift(-24),
            "rain_flag": np.zeros(rows, dtype=int),
        }
    )

    results = train_models(frame)

    result = results["target_temp_c"]
    assert result.status == "complete"
    assert result.validation_rows == 24
    assert set(candidate.family for candidate in result.candidates) == {
        "prophet",
        "random_forest_regressor",
        "pytorch_lstm",
    }
    assert "rain_flag" not in result.feature_columns
    assert result.baseline_metrics["rmse"] is not None
    assert result.best_candidate.metrics["mae"] is not None

    lstm = next(
        candidate
        for candidate in result.candidates
        if candidate.family == "pytorch_lstm"
    )
    bundle = {
        "target": "target_temp_c",
        "family": "pytorch_lstm",
        "model": lstm.estimator,
        "feature_columns": result.feature_columns,
        "feature_medians": result.feature_medians,
    }
    joblib_path = tmp_path / "model.joblib"
    joblib.dump(bundle, joblib_path)
    restored_bundle = joblib.load(joblib_path)
    target_times = pd.date_range(
        timestamps[-1] + pd.Timedelta(hours=1),
        periods=24,
        freq="h",
    )
    predictions = _predict_bundle(restored_bundle, frame, target_times)
    assert len(predictions) == 24
    assert np.isfinite(predictions).all()


def test_train_models_uses_random_forest_probabilities_for_rain_target():
    rows = 240
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=rows, freq="h")
    rain = (np.arange(rows) % 8 == 0).astype(int)
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "temp_c": 15 + np.arange(rows) % 10,
            "precip_1h_mm": rain.astype(float),
            "rain_flag": rain,
            "target_rain_occurrence": pd.Series(rain).shift(-24).astype("Int64"),
        }
    )

    result = train_models(frame)["target_rain_occurrence"]
    candidate = result.best_candidate

    assert result.status == "complete"
    assert candidate.family == "random_forest_classifier"
    assert ((candidate.predictions >= 0) & (candidate.predictions <= 1)).all()
    assert result.baseline_metrics["rmse"] is not None
