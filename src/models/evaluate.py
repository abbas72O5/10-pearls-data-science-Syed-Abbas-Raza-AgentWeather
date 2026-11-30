"""Time-aware splits and forecast evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    split_index: int


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
    purge_gap_hours: int = 24,
) -> ChronologicalSplit:
    """Split ordered hourly rows without letting training labels cross the cutoff."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if purge_gap_hours < 0:
        raise ValueError("purge_gap_hours must not be negative")

    if "timestamp_utc" not in frame.columns:
        raise ValueError("Training data is missing timestamp_utc")
    ordered = frame.copy()
    ordered["timestamp_utc"] = pd.to_datetime(
        ordered["timestamp_utc"],
        utc=True,
        errors="coerce",
    )
    if ordered["timestamp_utc"].isna().any():
        raise ValueError("Training data contains invalid timestamps")
    ordered = ordered.sort_values("timestamp_utc").reset_index(drop=True)
    if ordered["timestamp_utc"].duplicated().any():
        raise ValueError("Training data contains duplicate hourly timestamps")
    if len(ordered) > 1 and not ordered["timestamp_utc"].diff().iloc[1:].eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Training data must contain a continuous hourly timeline")
    split_index = int(len(ordered) * train_fraction)
    train_end = split_index - purge_gap_hours
    if train_end < 1 or split_index >= len(ordered):
        raise ValueError(
            "Not enough hourly rows for the requested chronological split "
            "and forecast-horizon gap"
        )
    return ChronologicalSplit(
        train=ordered.iloc[:train_end].copy(),
        validation=ordered.iloc[split_index:].copy(),
        split_index=split_index,
    )


def evaluate_predictions(
    actual: Any,
    predicted: Any,
) -> dict[str, float | None]:
    """Compute RMSE, MAE, and R-squared for finite paired observations."""
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted values must have matching shapes")
    valid = np.isfinite(actual_values) & np.isfinite(predicted_values)
    actual_values = actual_values[valid]
    predicted_values = predicted_values[valid]
    if not len(actual_values):
        raise ValueError("Cannot evaluate predictions without finite observations")

    r2 = (
        float(r2_score(actual_values, predicted_values))
        if len(actual_values) >= 2
        else None
    )
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "mae": float(mean_absolute_error(actual_values, predicted_values)),
        "r2": r2,
    }
