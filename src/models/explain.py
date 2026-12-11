"""SHAP explanations for registered Random Forest forecasting models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .. import config
from .predict import load_champion_bundle


def explain_random_forest(
    model: RandomForestRegressor | RandomForestClassifier,
    features: pd.DataFrame,
    max_rows: int = 100,
) -> pd.DataFrame:
    """Return mean absolute SHAP impact by feature for a Random Forest."""
    if not isinstance(model, (RandomForestRegressor, RandomForestClassifier)):
        raise TypeError("SHAP explanations are supported only for Random Forest models")
    if features.empty:
        raise ValueError("SHAP explanations require at least one feature row")
    if max_rows < 1:
        raise ValueError("max_rows must be greater than zero")
    sample = features.tail(max_rows).apply(pd.to_numeric, errors="coerce")
    if sample.isna().any().any():
        raise ValueError("SHAP input features must be numeric and contain no missing values")
    values = sample.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("SHAP input features must be finite")

    import shap

    explanation = shap.TreeExplainer(model).shap_values(sample)
    output_index = 0
    classes = getattr(model, "classes_", None)
    if classes is not None:
        positive = np.flatnonzero(np.asarray(classes) == 1)
        if len(positive):
            output_index = int(positive[0])

    if isinstance(explanation, list):
        explanation = explanation[min(output_index, len(explanation) - 1)]
    else:
        explanation = getattr(explanation, "values", explanation)
        explanation = np.asarray(explanation)
        if explanation.ndim == 3:
            explanation = explanation[:, :, min(output_index, explanation.shape[2] - 1)]

    impacts = np.asarray(explanation, dtype=float)
    if impacts.ndim != 2 or impacts.shape != values.shape:
        raise ValueError("SHAP returned values with an unexpected shape")
    importance = np.mean(np.abs(impacts), axis=0)
    return (
        pd.DataFrame(
            {
                "feature": sample.columns.astype(str),
                "mean_abs_shap": importance,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_registered_random_forest(
    model_registry: Any,
    target: str,
    history: pd.DataFrame,
    max_rows: int = 100,
) -> pd.DataFrame:
    """Explain a registered Random Forest champion using recent feature rows."""
    champion = load_champion_bundle(model_registry, target)
    if champion is None:
        raise LookupError(f"No registered model is available for {target!r}")
    bundle, model_name, _ = champion
    if bundle["family"] not in {
        "random_forest_regressor",
        "random_forest_classifier",
    }:
        raise ValueError(f"Champion {model_name!r} is not a Random Forest model")

    columns = list(bundle["feature_columns"])
    missing = set(columns).difference(history.columns)
    if missing:
        raise ValueError(
            "Stored weather features are missing model inputs: "
            + ", ".join(sorted(missing))
        )
    sample = history.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    medians = pd.Series(bundle["feature_medians"], dtype="float64").reindex(columns)
    if medians.isna().any():
        raise ValueError("Model bundle has no training median for every input feature")
    sample = sample.fillna(medians)
    return explain_random_forest(bundle["model"], sample, max_rows=max_rows)
