# AgentWeather Project Report

## Project and scope

AgentWeather forecasts weather and air-quality conditions for Islamabad, Pakistan
(33.6844, 73.0479) for the next 24 hours. An hourly Python pipeline collects
observations and features, while model and agent outputs are stored in Hopsworks.
The LangGraph workflow produces forecasts, applies deterministic hazard rules,
generates public-facing text, and checks for data and model drift.

## Data sources and preparation

- **Live weather and pollutants:** OpenWeather Current Weather and Air Pollution
  APIs provide temperature, humidity, pressure, precipitation, wind, weather
  conditions, and raw pollutant concentrations.
- **Live AQI:** AQICN `/map/bounds/` is queried for the Islamabad bounding box
  first, then the wider Islamabad-Rawalpindi box if the primary area has no valid
  station. The median valid AQI is used and the station count/names are retained.
- **Live UV and rain probability:** Open-Meteo Forecast provides current-hour UV
  index and precipitation probability without an API key.
- **Historical weather and air quality:** Open-Meteo Historical Weather and Air
  Quality provide hourly history. Historical UV is requested from the Air Quality
  endpoint; historical rain occurrence is the observed binary label
  `precip_1h_mm > 0.1`. Historical AQI is derived from PM2.5 using the documented
  US EPA breakpoint conversion.
- **Time alignment:** timestamps are floored to UTC hours. Gaps of up to three
  hours are linearly interpolated; longer gaps use forward fill and same-hour
  historical medians. `imputed_flag` identifies imputed rows.
- **Targets:** observed values are shifted 24 hours forward. Rain occurrence is
  trained as a binary classifier and its probability is emitted as a percentage.
  Wind direction is represented as sine/cosine components and reconstructed
  with `atan2`.

## Feature Store and audit records

The Hopsworks Feature Store contains four version-1 Feature Groups:

| Feature Group | Primary key | Contents |
| --- | --- | --- |
| `weather_features` | `city` with event time `event_time` | Aligned observations, engineered features, and targets |
| `forecast_ledger` | `run_id`, `metric`, `forecast_hour` | Every metric forecast, forecast time, and model metadata |
| `agent_call_logs` | `call_id` | Prompt, response, latency, status, and failure type for LLM calls |
| `drift_logs` | `drift_id` | Drift time, metric, drift type, score, threshold, and action |

Feature Store API credentials, project, and optional host are loaded from
environment configuration. Secrets belong in local `.env` or GitHub Actions
secrets; `.env` must not be committed.

## Modeling and evaluation

Models use a chronological 80/20 split with a 24-hour purge gap to prevent
overlapping forecast targets from leaking across the boundary. The 24-hour
persistence forecast (`y_hat(t+24) = y(t)`) is the naive baseline.

The training pipeline evaluates Prophet, Random Forest regression/classification,
and PyTorch LSTM candidates as applicable to each target. RMSE, MAE, and R² are
reported on validation data. A candidate must beat the persistence baseline and
the current Hopsworks champion's validation RMSE before promotion. Random Forest
champions can be explained with mean absolute SHAP values.

No validation scores are stated here because the report does not execute a
credentialed training run. The dashboard reads current forecast, log, and feature
data from Hopsworks; training summaries and live evaluation values should be
captured after the scheduled training pipeline completes.

## Agent behavior

1. **ForecastAgent** runs model champions, or labeled naive persistence when no
   champion is registered, and records the 24-hour results in `forecast_ledger`.
2. **AlertAgent** applies fixed thresholds across AQI, temperature, precipitation
   and rain probability, humidity, UV, and wind. Groq may phrase triggered alerts
   for the general public, sensitive groups, and outdoor workers. If Groq is
   unavailable or returns invalid output, deterministic audience-specific
   templates are used.
3. **WeatherReportAgent** writes one news-style summary daily and after a new
   alert. A deterministic summary is used when Groq is unavailable or fails.
4. **DriftAgent** compares recent observations with the earlier training
   reference using PSI (threshold 0.20) and Kolmogorov-Smirnov tests (p-value
   threshold 0.05). For completed recent forecasts, recent MAE is compared with
   registered validation MAE; a ratio of 1.5 or greater requests an extra
   training run through GitHub Actions `workflow_dispatch`, with successful
   dispatches limited to one per 24 hours while drift persists.

LLM prompts, responses, latency, and fallback/failure status are written to
`agent_call_logs`. Drift events and dispatch outcomes are written to `drift_logs`.
The Streamlit dashboard exposes forecasts, alerts, reports, drift records,
failed/fallback LLM calls, observation coverage, and SHAP explanations.

## Automation and operation

- `.github/workflows/hourly_pipeline.yml` runs hourly: ingest features, create
  forecasts, then run alert/report routing and drift checks.
- `.github/workflows/training_pipeline.yml` runs daily and supports
  `workflow_dispatch` for drift-triggered retraining.
- Both workflows target Python 3.11 on Ubuntu and require the API credentials,
  Hopsworks settings, and optional Groq key to be configured as repository
  secrets. City overrides can be configured as repository variables.
- `notebooks/01_eda_and_backfill.ipynb` provides metric coverage, missingness,
  distribution, temporal, correlation, and target-readiness analysis. Its
  historical backfill cell is opt-in because it writes data and calls external
  APIs.

## Evaluation still required

Before final submission, run the scheduled pipelines against the configured
services and record observed sample counts, per-target baseline/model RMSE, MAE,
and R², champion promotions, alert outcomes, drift events, and LLM fallback
rates. These are runtime measurements and are intentionally not fabricated in
this report.
