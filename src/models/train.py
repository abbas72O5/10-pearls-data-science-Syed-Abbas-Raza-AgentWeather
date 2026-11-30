"""Train, compare, and select time-series forecasting model candidates."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from .. import config
from .evaluate import chronological_split, evaluate_predictions

logger = logging.getLogger(__name__)

FORECAST_HORIZON_HOURS = 24
LSTM_SEQUENCE_LENGTH = 24
LSTM_EPOCHS = 12
LSTM_HIDDEN_SIZE = 24
RANDOM_STATE = 42

_PERSISTENCE_COLUMNS = {
    "target_aqi": "aqi",
    "target_temp_c": "temp_c",
    "target_precip_mm": "precip_1h_mm",
    "target_humidity": "humidity",
    "target_uv_index": "uv_index",
    "target_wind_speed": "wind_speed_kmh",
    "target_wind_dir_sin": "wind_dir_sin",
    "target_wind_dir_cos": "wind_dir_cos",
    config.RAIN_OCCURRENCE_LABEL: "rain_flag",
}
_NON_FEATURE_COLUMNS = {
    "city",
    "timestamp_utc",
    "event_time",
    "rain_flag",
    "aqicn_station_names",
    "weather_main",
}


@dataclass
class ModelCandidate:
    family: str
    estimator: Any
    metrics: dict[str, float | None]
    predictions: np.ndarray


@dataclass
class TargetTrainingResult:
    target: str
    status: str
    train_rows: int
    validation_rows: int
    feature_columns: list[str]
    feature_medians: dict[str, float]
    baseline_metrics: dict[str, float | None] | None = None
    candidates: list[ModelCandidate] | None = None
    best_candidate: ModelCandidate | None = None
    reason: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "status": self.status,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
            "baseline": self.baseline_metrics,
            "models": {
                candidate.family: candidate.metrics
                for candidate in self.candidates or []
            },
            "best_family": (
                self.best_candidate.family if self.best_candidate is not None else None
            ),
            "best_rmse": (
                self.best_candidate.metrics["rmse"]
                if self.best_candidate is not None
                else None
            ),
            "reason": self.reason,
        }


class LSTMForecaster:
    """Container for a fitted LSTM and its input/output scalers."""

    def __init__(
        self,
        network: Any,
        input_scaler: StandardScaler,
        target_scaler: StandardScaler,
        feature_columns: list[str],
        sequence_length: int,
    ) -> None:
        self.network = network
        self.input_scaler = input_scaler
        self.target_scaler = target_scaler
        self.feature_columns = feature_columns
        self.sequence_length = sequence_length


class WeatherLSTM(nn.Module):
    def __init__(self, feature_count: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feature_count,
            hidden_size=LSTM_HIDDEN_SIZE,
            batch_first=True,
        )
        self.output = nn.Linear(LSTM_HIDDEN_SIZE, 1)

    def forward(self, inputs: Any) -> Any:
        output, _ = self.lstm(inputs)
        return self.output(output[:, -1, :])


def _feature_matrix(
    frame: pd.DataFrame,
    train_frame: pd.DataFrame,
) -> tuple[list[str], dict[str, float], np.ndarray]:
    excluded = _NON_FEATURE_COLUMNS | set(config.TARGET_COLUMNS) | {
        config.RAIN_OCCURRENCE_LABEL
    }
    columns = [
        name
        for name in frame.columns
        if name not in excluded
        and not name.startswith("target_")
        and pd.api.types.is_numeric_dtype(frame[name])
    ]
    numeric = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    training = numeric.iloc[: len(train_frame)]
    medians = training.median(axis=0).dropna()
    columns = medians.index.tolist()
    if not columns:
        raise ValueError("No numeric model features have training observations")
    medians_by_name = {name: float(medians[name]) for name in columns}
    matrix = numeric.loc[:, columns].fillna(medians).to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values after imputation")
    return columns, medians_by_name, matrix


def _persistence_values(frame: pd.DataFrame, target: str) -> pd.Series:
    source = _PERSISTENCE_COLUMNS.get(target)
    if source in {"wind_dir_sin", "wind_dir_cos"} and source not in frame.columns:
        if "wind_deg" not in frame.columns:
            return pd.Series(np.nan, index=frame.index, dtype="float64")
        degrees = pd.to_numeric(frame["wind_deg"], errors="coerce")
        radians = np.deg2rad(degrees)
        return pd.Series(
            np.sin(radians) if source.endswith("sin") else np.cos(radians),
            index=frame.index,
        )
    if target == config.RAIN_OCCURRENCE_LABEL and source not in frame.columns:
        if "precip_1h_mm" not in frame.columns:
            return pd.Series(np.nan, index=frame.index, dtype="float64")
        precipitation = pd.to_numeric(frame["precip_1h_mm"], errors="coerce")
        return (precipitation > 0.1).astype(float).where(precipitation.notna())
    if source not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[source], errors="coerce")


def _fit_prophet(
    timestamps: pd.Series,
    target_values: pd.Series,
    validation_timestamps: pd.Series,
) -> tuple[Any, np.ndarray]:
    from prophet import Prophet

    training = pd.DataFrame(
        {
            "ds": pd.to_datetime(timestamps, utc=True).dt.tz_localize(None),
            "y": target_values,
        }
    )
    estimator = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
    )
    estimator.fit(training)
    future = pd.DataFrame(
        {
            "ds": pd.to_datetime(validation_timestamps, utc=True).dt.tz_localize(
                None
            )
        }
    )
    forecast = estimator.predict(future)
    return estimator, forecast["yhat"].to_numpy(dtype=float)


def _fit_lstm(
    matrix: np.ndarray,
    target_values: pd.Series,
    train_end: int,
    validation_start: int,
    feature_columns: list[str],
) -> tuple[LSTMForecaster, np.ndarray, np.ndarray]:
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(1)

    input_scaler = StandardScaler()
    scaled_features = np.zeros_like(matrix, dtype=np.float32)
    scaled_features[:train_end] = input_scaler.fit_transform(matrix[:train_end])
    if train_end < len(matrix):
        scaled_features[train_end:] = input_scaler.transform(matrix[train_end:])

    target_array = pd.to_numeric(target_values, errors="coerce").to_numpy(dtype=float)
    train_mask = np.isfinite(target_array[:train_end])
    target_scaler = StandardScaler()
    scaled_targets = np.full(len(target_array), np.nan, dtype=np.float32)
    scaled_targets[np.flatnonzero(train_mask)] = target_scaler.fit_transform(
        target_array[:train_end][train_mask].reshape(-1, 1)
    ).ravel()
    validation_mask = np.isfinite(target_array[validation_start:])
    if validation_mask.any():
        validation_indices_for_scale = (
            np.flatnonzero(validation_mask) + validation_start
        )
        scaled_targets[validation_indices_for_scale] = target_scaler.transform(
            target_array[validation_start:][validation_mask].reshape(-1, 1)
        ).ravel()

    sequence_length = LSTM_SEQUENCE_LENGTH
    train_indices = [
        index
        for index in range(sequence_length - 1, train_end)
        if np.isfinite(scaled_targets[index])
    ]
    validation_indices = [
        index
        for index in range(validation_start, len(target_array))
        if np.isfinite(scaled_targets[index])
    ]
    if not train_indices or not validation_indices:
        raise ValueError("Not enough labelled rows to build LSTM sequences")

    def sequences(indices: list[int]) -> np.ndarray:
        return np.stack(
            [
                scaled_features[index - sequence_length + 1 : index + 1]
                for index in indices
            ]
        ).astype(np.float32)

    train_x = torch.from_numpy(sequences(train_indices))
    train_y = torch.from_numpy(scaled_targets[train_indices].reshape(-1, 1))
    dataset = TensorDataset(train_x, train_y)
    loader = DataLoader(
        dataset,
        batch_size=min(64, len(dataset)),
        shuffle=True,
    )

    network = WeatherLSTM(len(feature_columns))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    network.train()
    for _ in range(LSTM_EPOCHS):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_function(network(batch_x), batch_y)
            loss.backward()
            optimizer.step()

    network.eval()
    with torch.no_grad():
        validation_x = torch.from_numpy(sequences(validation_indices))
        scaled_predictions = network(validation_x).numpy()
    predictions = target_scaler.inverse_transform(scaled_predictions).ravel()
    estimator = LSTMForecaster(
        network=network,
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        feature_columns=feature_columns,
        sequence_length=sequence_length,
    )
    return estimator, np.asarray(validation_indices), predictions


def _train_target(
    frame: pd.DataFrame,
    target: str,
    train_fraction: float,
) -> TargetTrainingResult:
    split = chronological_split(
        frame,
        train_fraction=train_fraction,
        purge_gap_hours=FORECAST_HORIZON_HOURS,
    )
    ordered = frame.sort_values("timestamp_utc").reset_index(drop=True)
    feature_columns, feature_medians, matrix = _feature_matrix(ordered, split.train)
    target_values = pd.to_numeric(ordered[target], errors="coerce")
    train_end = len(split.train)
    validation_start = split.split_index
    train_valid = target_values.iloc[:train_end].notna()
    validation_valid = target_values.iloc[validation_start:].notna()
    train_rows = int(train_valid.sum())
    validation_rows = int(validation_valid.sum())

    if train_rows < 2 or validation_rows < 1:
        return TargetTrainingResult(
            target=target,
            status="skipped",
            train_rows=train_rows,
            validation_rows=validation_rows,
            feature_columns=feature_columns,
            feature_medians=feature_medians,
            reason="Insufficient non-null labels in chronological train/validation ranges",
        )

    validation_indices = np.flatnonzero(
        validation_valid.to_numpy()
    ) + validation_start
    validation_frame = ordered.iloc[validation_indices]
    actual = target_values.iloc[validation_indices].to_numpy(dtype=float)
    candidates: list[ModelCandidate] = []
    is_rain = target == config.RAIN_OCCURRENCE_LABEL

    if is_rain:
        estimator = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        estimator.fit(
            matrix[:train_end][train_valid.to_numpy()],
            target_values.iloc[:train_end][train_valid].astype(int),
        )
        probability_columns = np.flatnonzero(estimator.classes_ == 1)
        if len(probability_columns):
            predictions = estimator.predict_proba(matrix[validation_indices])[
                :, probability_columns[0]
            ]
        else:
            predictions = np.zeros(len(validation_indices), dtype=float)
        candidates.append(
            ModelCandidate(
                family="random_forest_classifier",
                estimator=estimator,
                metrics=evaluate_predictions(actual, predictions),
                predictions=np.asarray(predictions, dtype=float),
            )
        )
    else:
        train_timestamp = pd.to_datetime(
            ordered.loc[: train_end - 1, "timestamp_utc"], utc=True
        )
        valid_timestamps = pd.to_datetime(
            ordered.loc[validation_indices, "timestamp_utc"], utc=True
        )
        prophet_mask = train_valid.to_numpy()
        prophet, prophet_predictions = _fit_prophet(
            train_timestamp.loc[prophet_mask].reset_index(drop=True),
            target_values.iloc[:train_end][train_valid].reset_index(drop=True),
            valid_timestamps.reset_index(drop=True),
        )
        candidates.append(
            ModelCandidate(
                family="prophet",
                estimator=prophet,
                metrics=evaluate_predictions(actual, prophet_predictions),
                predictions=prophet_predictions,
            )
        )

        forest = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        forest.fit(
            matrix[:train_end][train_valid.to_numpy()],
            target_values.iloc[:train_end][train_valid].to_numpy(dtype=float),
        )
        forest_predictions = forest.predict(matrix[validation_indices])
        candidates.append(
            ModelCandidate(
                family="random_forest_regressor",
                estimator=forest,
                metrics=evaluate_predictions(actual, forest_predictions),
                predictions=np.asarray(forest_predictions, dtype=float),
            )
        )

        lstm, lstm_indices, lstm_predictions = _fit_lstm(
            matrix=matrix,
            target_values=target_values,
            train_end=train_end,
            validation_start=validation_start,
            feature_columns=feature_columns,
        )
        lstm_position = {
            index: prediction
            for index, prediction in zip(lstm_indices, lstm_predictions)
        }
        aligned_lstm_predictions = np.asarray(
            [lstm_position[index] for index in validation_indices],
            dtype=float,
        )
        candidates.append(
            ModelCandidate(
                family="pytorch_lstm",
                estimator=lstm,
                metrics=evaluate_predictions(actual, aligned_lstm_predictions),
                predictions=aligned_lstm_predictions,
            )
        )

    baseline_series = _persistence_values(validation_frame, target)
    baseline_metrics = evaluate_predictions(actual, baseline_series.to_numpy())
    best_candidate = min(candidates, key=lambda candidate: candidate.metrics["rmse"])
    return TargetTrainingResult(
        target=target,
        status="complete",
        train_rows=train_rows,
        validation_rows=validation_rows,
        feature_columns=feature_columns,
        feature_medians=feature_medians,
        baseline_metrics=baseline_metrics,
        candidates=candidates,
        best_candidate=best_candidate,
    )


def train_models(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
) -> dict[str, TargetTrainingResult]:
    """Train the specified model families for every target with usable labels."""
    if frame.empty:
        raise ValueError("Cannot train models from an empty feature frame")
    if "timestamp_utc" not in frame.columns:
        raise ValueError("Training data is missing timestamp_utc")
    targets = [
        target
        for target in config.TRAINING_TARGET_COLUMNS
        if target in frame.columns and pd.to_numeric(
            frame[target], errors="coerce"
        ).notna().any()
    ]
    if not targets:
        raise ValueError("Training data has no labelled forecast targets")

    ordered = frame.copy()
    ordered["timestamp_utc"] = pd.to_datetime(
        ordered["timestamp_utc"],
        utc=True,
        errors="raise",
    )
    ordered = ordered.sort_values("timestamp_utc").reset_index(drop=True)
    return {
        target: _train_target(ordered, target, train_fraction)
        for target in targets
    }
