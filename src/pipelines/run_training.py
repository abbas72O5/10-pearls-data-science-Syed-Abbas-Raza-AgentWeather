"""Train, evaluate, and conditionally register AgentWeather champions."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .. import config
from ..models.train import TargetTrainingResult, train_models
from ..store.hopsworks_client import (
    connect_feature_store,
    connect_model_registry,
    get_weather_feature_group,
    read_weather_history,
    register_model_if_improved,
)

logger = logging.getLogger(__name__)


def _finite_metrics(metrics: dict[str, float | None]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if value is not None
    }


def _save_candidate(
    result: TargetTrainingResult,
    directory: Path,
) -> None:
    candidate = result.best_candidate
    if candidate is None:
        raise ValueError("Cannot save a training result without a best candidate")
    joblib.dump(
        {
            "target": result.target,
            "family": candidate.family,
            "model": candidate.estimator,
            "feature_columns": result.feature_columns,
            "feature_medians": result.feature_medians,
            "validation_metrics": candidate.metrics,
            "baseline_metrics": result.baseline_metrics,
        },
        directory / "model.joblib",
        compress=3,
    )


def run_training(
    feature_store: Any | None = None,
    model_registry: Any | None = None,
    train_fraction: float = 0.8,
) -> dict[str, Any]:
    """Train from stored features and promote only validation-RMSE winners."""
    store = feature_store if feature_store is not None else connect_feature_store()
    feature_group = get_weather_feature_group(store)
    history = read_weather_history(feature_group)
    if history.empty:
        raise ValueError("Weather Feature Group has no rows available for training")

    results = train_models(history, train_fraction=train_fraction)
    target_summaries: list[dict[str, Any]] = []
    registered_models: list[dict[str, Any]] = []
    registry = model_registry

    for target, result in results.items():
        summary = result.summary()
        candidate = result.best_candidate
        baseline = result.baseline_metrics
        if candidate is None or baseline is None:
            target_summaries.append(summary)
            continue

        candidate_rmse = candidate.metrics["rmse"]
        baseline_rmse = baseline["rmse"]
        if candidate_rmse is None or baseline_rmse is None:
            raise ValueError(f"Training metrics for {target} are missing RMSE")
        if candidate_rmse >= baseline_rmse:
            summary["promotion_status"] = "naive_baseline_remains_better"
            target_summaries.append(summary)
            continue

        if registry is None:
            registry = connect_model_registry()
        model_name = f"agentweather_{target}"
        metrics = _finite_metrics(candidate.metrics)
        with tempfile.TemporaryDirectory(prefix="agentweather-model-") as temp_dir:
            _save_candidate(result, Path(temp_dir))
            registered = register_model_if_improved(
                model_registry=registry,
                model_name=model_name,
                model_directory=temp_dir,
                metrics=metrics,
                description=(
                    f"{candidate.family} model for {target}; "
                    f"chronological validation RMSE={candidate_rmse:.6f}"
                ),
            )

        if registered is None:
            summary["promotion_status"] = "existing_champion_is_better"
        else:
            summary["promotion_status"] = "registered"
            summary["model_version"] = getattr(registered, "version", None)
            registered_models.append(
                {
                    "target": target,
                    "model_name": model_name,
                    "family": candidate.family,
                    "rmse": candidate_rmse,
                    "version": getattr(registered, "version", None),
                }
            )
        target_summaries.append(summary)
        logger.info(
            "Training result for %s: %s",
            target,
            summary["promotion_status"],
        )

    return {
        "city": config.CITY_NAME,
        "target_results": target_summaries,
        "registered_models": registered_models,
    }


if __name__ == "__main__":
    print(json.dumps(run_training(), indent=2, default=str))
