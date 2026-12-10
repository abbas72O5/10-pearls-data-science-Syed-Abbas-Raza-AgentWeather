"""Shared configuration for AgentWeather."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _env_secret(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


@dataclass(frozen=True)
class Settings:
    openweather_api_key: str | None = field(repr=False)
    aqicn_api_token: str | None = field(repr=False)
    hopsworks_api_key: str | None = field(repr=False)
    hopsworks_project: str | None = field(repr=False)
    hopsworks_host: str | None
    groq_api_key: str | None = field(repr=False)
    github_token: str | None = field(repr=False)
    github_repository: str | None
    city_name: str
    city_lat: float
    city_lon: float


settings = Settings(
    openweather_api_key=_env_secret("OPENWEATHER_API_KEY"),
    aqicn_api_token=_env_secret("AQICN_API_TOKEN"),
    hopsworks_api_key=_env_secret("HOPSWORKS_API_KEY"),
    hopsworks_project=_env_secret("HOPSWORKS_PROJECT"),
    hopsworks_host=_env_secret("HOPSWORKS_HOST"),
    groq_api_key=_env_secret("GROQ_API_KEY"),
    github_token=_env_secret("GITHUB_TOKEN"),
    github_repository=_env_secret("GITHUB_REPOSITORY"),
    city_name=os.getenv("CITY_NAME", "Islamabad").strip() or "Islamabad",
    city_lat=_env_float("CITY_LAT", 33.6844),
    city_lon=_env_float("CITY_LON", 73.0479),
)

OPENWEATHER_API_KEY = settings.openweather_api_key
AQICN_API_TOKEN = settings.aqicn_api_token
HOPSWORKS_API_KEY = settings.hopsworks_api_key
HOPSWORKS_PROJECT = settings.hopsworks_project
HOPSWORKS_HOST = settings.hopsworks_host
GROQ_API_KEY = settings.groq_api_key
GITHUB_TOKEN = settings.github_token
GITHUB_REPOSITORY = settings.github_repository
CITY_NAME = settings.city_name
CITY_LAT = settings.city_lat
CITY_LON = settings.city_lon

ISLAMABAD_AQICN_BBOX = (33.65, 72.92, 33.76, 73.15)
ISLAMABAD_RAWALPINDI_AQICN_BBOX = (33.55, 72.80, 33.80, 73.25)

WEATHER_FEATURE_GROUP = "weather_features"
FORECAST_LEDGER_FEATURE_GROUP = "forecast_ledger"
AGENT_CALL_LOGS_FEATURE_GROUP = "agent_call_logs"
DRIFT_LOGS_FEATURE_GROUP = "drift_logs"
FEATURE_GROUP_VERSIONS = {
    WEATHER_FEATURE_GROUP: 1,
    FORECAST_LEDGER_FEATURE_GROUP: 1,
    AGENT_CALL_LOGS_FEATURE_GROUP: 1,
    DRIFT_LOGS_FEATURE_GROUP: 1,
}
DATA_PSI_THRESHOLD = 0.2
DATA_KS_PVALUE_THRESHOLD = 0.05
MODEL_DRIFT_RATIO_THRESHOLD = 1.5
DRIFT_DISPATCH_COOLDOWN_HOURS = 24

HAZARD_THRESHOLDS = {
    "aqi": {"gte": 101},
    "temperature": {"lte_c": 0.0, "gte_c": 40.0},
    "precipitation": {"precip_mm_gte": 10.0, "rain_prob_gte_pct": 70.0},
    "humidity": {"gte_pct": 90.0},
    "uv_index": {"gte": 8.0},
    "wind": {"speed_kmh_gte": 40.0},
}

TARGET_COLUMNS_BY_METRIC = {
    "aqi": ("target_aqi",),
    "temperature": ("target_temp_c",),
    "precipitation": ("target_precip_mm", "target_rain_prob"),
    "humidity": ("target_humidity",),
    "uv_index": ("target_uv_index",),
    "wind": (
        "target_wind_speed",
        "target_wind_dir_sin",
        "target_wind_dir_cos",
    ),
}
TARGET_COLUMNS = tuple(
    column
    for metric_columns in TARGET_COLUMNS_BY_METRIC.values()
    for column in metric_columns
)
RAIN_OCCURRENCE_LABEL = "target_rain_occurrence"
TRAINING_TARGET_COLUMNS = tuple(
    column for column in TARGET_COLUMNS if column != "target_rain_prob"
) + (RAIN_OCCURRENCE_LABEL,)
