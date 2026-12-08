"""Streamlit dashboard for forecasts, agent activity, drift, EDA, and SHAP."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.models.explain import explain_registered_random_forest
from src.store.hopsworks_client import (
    connect_feature_store,
    connect_model_registry,
    get_agent_call_logs_feature_group,
    get_drift_logs_feature_group,
    get_forecast_ledger_feature_group,
    get_weather_feature_group,
    read_agent_call_logs,
    read_drift_logs,
    read_forecast_ledger,
    read_weather_history,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="AgentWeather", page_icon="🌦️", layout="wide")
st.title("AgentWeather")
st.caption(f"24-hour weather and air-quality outlook for {config.CITY_NAME}")


@st.cache_data(ttl=300, show_spinner="Loading AgentWeather data from Hopsworks...")
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch the current city history, forecast ledger, and agent logs."""
    feature_store = connect_feature_store()
    weather = read_weather_history(get_weather_feature_group(feature_store))
    ledger = read_forecast_ledger(
        get_forecast_ledger_feature_group(feature_store)
    )
    agent_logs = read_agent_call_logs(
        get_agent_call_logs_feature_group(feature_store)
    )
    drift_logs = read_drift_logs(get_drift_logs_feature_group(feature_store))
    if "city" in weather.columns:
        weather = weather.loc[weather["city"] == config.CITY_NAME].copy()
    return weather, ledger, agent_logs, drift_logs


try:
    weather, ledger, agent_logs, drift_logs = load_dashboard_data()
except Exception as exc:
    logger.error("Dashboard data load failed (%s)", type(exc).__name__)
    st.error(
        "Could not load AgentWeather data from Hopsworks. Verify the app's "
        "Hopsworks secrets and Feature Store access, then retry."
    )
    st.stop()


def _latest_run(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"run_id", "forecast_time"}.issubset(frame.columns):
        return frame.iloc[0:0].copy()
    ordered = frame.copy()
    ordered["forecast_time"] = pd.to_datetime(
        ordered["forecast_time"], utc=True, errors="coerce"
    )
    ordered = ordered.dropna(subset=["forecast_time"])
    if ordered.empty:
        return ordered
    latest_row = ordered.loc[ordered["forecast_time"].idxmax()]
    return ordered.loc[ordered["run_id"] == latest_row["run_id"]].sort_values(
        "forecast_time"
    )


def _newest_first(frame: pd.DataFrame, time_column: str) -> pd.DataFrame:
    if frame.empty or time_column not in frame.columns:
        return frame
    result = frame.copy()
    result[time_column] = pd.to_datetime(
        result[time_column], utc=True, errors="coerce"
    )
    return result.sort_values(time_column, ascending=False, na_position="last")


def _agent_rows(agent_name: str) -> pd.DataFrame:
    if "agent_name" not in agent_logs.columns:
        return agent_logs.iloc[0:0].copy()
    return agent_logs.loc[agent_logs["agent_name"] == agent_name].copy()


latest_forecasts = _latest_run(ledger)
if latest_forecasts.empty:
    st.info("No forecast runs are stored yet. Run the hourly workflow to populate forecasts.")
else:
    run_id = latest_forecasts["run_id"].iloc[0]
    latest_time = latest_forecasts["forecast_time"].max()
    st.caption(f"Forecast run: `{run_id}` · Last forecast hour: {latest_time}")
    chart_columns = st.columns(2)
    metrics = [
        ("aqi", "Air Quality Index"),
        ("temp_c", "Temperature (°C)"),
        ("precip_mm", "Precipitation (mm/hour)"),
        ("rain_prob", "Rain probability (%)"),
        ("humidity", "Humidity (%)"),
        ("uv_index", "UV Index"),
        ("wind_speed_kmh", "Wind speed (km/h)"),
        ("wind_direction_deg", "Wind direction (°)"),
    ]
    for index, (metric, label) in enumerate(metrics):
        values = latest_forecasts.loc[latest_forecasts["metric"] == metric].copy()
        if values.empty:
            continue
        values["forecast"] = pd.to_numeric(values["forecast"], errors="coerce")
        with chart_columns[index % 2]:
            st.plotly_chart(
                px.line(
                    values,
                    x="forecast_time",
                    y="forecast",
                    markers=True,
                    title=label,
                    labels={"forecast_time": "UTC", "forecast": label},
                ),
                use_container_width=True,
            )

forecast_tab, activity_tab, eda_tab = st.tabs(
    ["Forecast details", "Agent activity", "EDA and explanations"]
)

with forecast_tab:
    if latest_forecasts.empty:
        st.info("Forecast details will appear after the first successful forecast run.")
    else:
        st.dataframe(
            latest_forecasts[
                [
                    column
                    for column in (
                        "metric",
                        "forecast_hour",
                        "forecast_time",
                        "forecast",
                        "model_name",
                        "model_family",
                        "model_version",
                    )
                    if column in latest_forecasts.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

with activity_tab:
    st.subheader("Latest weather report")
    reports = _agent_rows("WeatherReportAgent")
    reports = _newest_first(reports, "created_at")
    if reports.empty:
        st.info("No daily or alert-triggered weather report has been logged yet.")
    else:
        st.write(reports.iloc[0].get("response", ""))
        st.caption(f"Status: {reports.iloc[0].get('status', 'unknown')}")

    st.subheader("Hazard alerts")
    alert_logs = _agent_rows("AlertAgent")
    alert_logs = _newest_first(alert_logs, "created_at")
    if alert_logs.empty:
        st.info("No forecast hazard has triggered an alert.")
    else:
        st.dataframe(
            alert_logs[
                [
                    column
                    for column in (
                        "created_at",
                        "status",
                        "response",
                        "error_type",
                    )
                    if column in alert_logs.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Drift events")
    drift_logs = _newest_first(drift_logs, "event_time")
    if drift_logs.empty:
        st.info("No drift events are logged.")
    else:
        st.dataframe(drift_logs, use_container_width=True, hide_index=True)

    st.subheader("Failed or fallback LLM calls")
    if agent_logs.empty or "status" not in agent_logs.columns:
        failed_calls = agent_logs.iloc[0:0]
    else:
        failed_calls = agent_logs.loc[agent_logs["status"] != "success"]
    failed_calls = _newest_first(failed_calls, "created_at")
    if failed_calls.empty:
        st.success("No failed or fallback LLM calls are logged.")
    else:
        st.dataframe(
            failed_calls[
                [
                    column
                    for column in (
                        "created_at",
                        "agent_name",
                        "status",
                        "latency_ms",
                        "error_type",
                        "prompt",
                        "response",
                    )
                    if column in failed_calls.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

with eda_tab:
    st.subheader("Stored observation coverage")
    if weather.empty:
        st.info("No weather feature history is available.")
    else:
        observation_columns = [
            column
            for column in (
                "aqi",
                "temp_c",
                "precip_1h_mm",
                "rain_flag",
                "humidity",
                "uv_index",
                "wind_speed_kmh",
                "pm2_5",
                "pm10",
                "no2",
                "o3",
                "so2",
                "co",
            )
            if column in weather.columns
        ]
        coverage = pd.DataFrame(
            {
                "non_null_rows": weather[observation_columns].notna().sum(),
                "missing_percent": (
                    weather[observation_columns].isna().mean().mul(100).round(2)
                ),
            }
        )
        st.dataframe(coverage, use_container_width=True)
        if observation_columns:
            st.dataframe(
                weather[observation_columns].describe().T,
                use_container_width=True,
            )

    st.subheader("Random Forest SHAP feature impacts")
    explainable_targets = [
        "target_aqi",
        "target_temp_c",
        "target_precip_mm",
        "target_rain_occurrence",
        "target_humidity",
        "target_uv_index",
        "target_wind_speed",
    ]
    selected_target = st.selectbox("Model target", explainable_targets)
    if st.button("Compute SHAP explanation"):
        try:
            model_registry = connect_model_registry()
            importance = explain_registered_random_forest(
                model_registry,
                selected_target,
                weather,
            )
        except (LookupError, TypeError, ValueError) as exc:
            st.info(str(exc))
        except Exception as exc:
            logger.error("SHAP explanation failed (%s)", type(exc).__name__)
            st.error("Could not compute SHAP for this champion. Check application logs.")
        else:
            st.plotly_chart(
                px.bar(
                    importance,
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    title=f"Mean absolute SHAP impact: {selected_target}",
                ),
                use_container_width=True,
            )
