# AgentWeather Technical Specification

## 1. Scope and Location

AgentWeather produces 24-hour forecasts for weather and air quality in Islamabad, Pakistan.

- City: Islamabad
- Latitude: 33.6844
- Longitude: 73.0479
- Ingestion cadence: hourly
- Historical backfill: 180 days
- Forecast horizon: 24 hours
- Time standard: UTC

## 2. Data Sources and Fusion

### Live hourly ingestion

- **OpenWeather Current Weather and Air Pollution APIs:** collect current weather metrics and raw pollutant concentrations: `pm2_5`, `pm10`, `no2`, `o3`, `so2`, and `co`.
- **AQICN `/map/bounds/` API:** query with `networks=all` for the Islamabad bounding box `(33.65, 72.92, 33.76, 73.15)`. If it yields no usable station readings, retry with the Islamabad-Rawalpindi fallback bounds `(33.55, 72.80, 33.80, 73.25)`. Exclude AQI readings equal to `"-"`. From valid readings compute the median `aqi` on a 0-500 US EPA AQI scale and the count `aqicn_station_count`.
- **Open-Meteo Forecast API:** retrieve hourly `uv_index` and precipitation probability as `rain_prob`; no API key is required.

Fuse source observations into one city record per UTC hour. Retain the pollutant concentrations and AQICN station count alongside the forecast features.

### Historical backfill

Use the Open-Meteo Historical Weather API for the previous 180 days at hourly resolution. Fetch historical air-quality variables, including `uv_index`, from the Open-Meteo Air Quality endpoint (`https://air-quality-api.open-meteo.com/v1/air-quality`) using the hourly variables `pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,uv_index`. Merge both sources by UTC timestamp. The live `uv_index` and `rain_prob` continue to come from the Open-Meteo Forecast API.

Do not request or expect historical `precipitation_probability` from the Historical Archive API. Derive the observed binary rain label from historical precipitation as `rain_flag = (precip_1h_mm > 0.1).astype(int)`. Shift this label forward 24 hours to train the binary rain classifier; its predicted positive-class probability, multiplied by 100, is `rain_prob` (0-100%). This ground-truth label must not be used as a model input feature.

Derive historical `aqi` from PM2.5 using the US EPA AQI linear interpolation formula:

`AQI = ((I_hi - I_lo) / (C_hi - C_lo)) * (C_p - C_lo) + I_lo`

Here, `C_p` is the PM2.5 concentration and `(C_lo, C_hi)` and `(I_lo, I_hi)` are the applicable concentration and AQI breakpoints from the US EPA PM2.5 table. Apply the EPA concentration truncation and rounding rules.

### Time alignment and imputation

- Floor observation timestamps to the UTC top of the hour and store the timestamp as `timestamp_utc`.
- Store `event_time` as Unix epoch milliseconds for that same hour.
- For gaps of up to and including 3 consecutive hours, linearly interpolate numeric features.
- For longer gaps, forward-fill; if no prior value is available, use the historical median for that UTC hour of day.
- Set `imputed_flag` to `1` when any value in the hourly record is imputed, otherwise `0`.

## 3. Forecast Targets

Create supervised targets by shifting observed values 24 hours forward (`t+24h`). The six target metric groups are:

| Metric group | Target/output | Definition |
|---|---|---|
| AQI | `target_aqi` | AQI on the 0-500 scale |
| Temperature | `target_temp_c` | Degrees Celsius |
| Precipitation | `target_precip_mm`, `target_rain_prob` | Amount in millimeters and predicted rain-occurrence probability from 0 to 100%; train the binary classifier on `target_rain_occurrence`, shifted from the observed `rain_flag = (precip_1h_mm > 0.1)` |
| Humidity | `target_humidity` | Percent |
| UV | `target_uv_index` | UV index, including values of 11 or higher |
| Wind | `target_wind_speed`, `target_wind_dir_sin`, `target_wind_dir_cos` | Speed in kilometers per hour and sine/cosine direction components; reconstruct degrees in `[0, 360)` as `(degrees(atan2(sin, cos)) + 360) % 360` |

The newest 24 hours, for which shifted labels are not yet available, are retained for inference and excluded from supervised training and validation.

## 4. Engineered Features

- Cyclical time features: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`; also include `day_of_week`.
- Current wind direction components: `wind_dir_sin`, `wind_dir_cos`.
- For key numeric weather, pollutant, and air-quality metrics, create lag features at 1, 3, 6, 12, and 24 hours.
- For the same key metrics, create rolling mean and standard deviation features over 6- and 24-hour windows.
- For the same key metrics, create 1- and 3-hour rates of change.

## 5. Hopsworks Feature Groups

Create and use the following four Feature Groups:

| Feature Group | Version | Primary key | Event time |
|---|---:|---|---|
| `weather_features` | v1 | `["city"]` | `event_time` |
| `forecast_ledger` | v1 | `["run_id", "metric", "forecast_hour"]` | — |
| `agent_call_logs` | v1 | `["call_id"]` | — |
| `drift_logs` | v1 | `["drift_id"]` | — |

The forecast ledger records forecasts by run, metric, and forecast hour, including the forecast timestamp, value, model name, model family, and model version. The forecast agent emits one value per hour for the next 24 hours; if a target has no registered champion, it records a naive-persistence forecast instead. Agent call logs record prompt, response, latency, and status; failed calls remain queryable as failures. Drift logs record each detected drift event and its response.

## 6. Modeling and Evaluation

- Use a chronological 80/20 train/validation split; do not randomly shuffle time-series observations. Purge the 24 hours immediately before validation from training so no training target crosses the split boundary.
- Compare all models with the naive 24-hour persistence baseline: `y_hat(t+24) = y(t)`.
- Evaluate three model families:
  1. Statistical: Prophet.
  2. Classical ML: `RandomForestRegressor`; use `RandomForestClassifier` for rain occurrence.
  3. Deep learning: PyTorch LSTM.
- Report RMSE, MAE, and R² for each applicable target and model. For rain classification, report these against the binary occurrence target as well as the derived probability output.
- Register a challenger in the Hopsworks Model Registry only when its validation RMSE improves on both the naive baseline and the current champion for that target.
- Use SHAP to explain Random Forest predictions.

## 7. LangGraph Agent Layer

Implement four nodes in one LangGraph workflow with shared state persisted through `forecast_ledger`:

1. **`ForecastAgent`** obtains the latest features and champion model, generates forecasts, and records them in the forecast ledger.
2. **`AlertAgent`** applies deterministic hazard rules to forecasts. It uses Groq to write audience-specific alerts for the General Public, Sensitive Groups, and Outdoor Workers; if the LLM call fails, it uses deterministic templates.
3. **`WeatherReportAgent`** produces a news-style report daily and whenever a new alert is issued. It uses a fallback if report generation fails.
4. **`DriftAgent`** checks data drift using PSI and/or the Kolmogorov-Smirnov (KS) test, and model drift by comparing recent MAE with validation MAE. When drift crosses its configured threshold, it logs the event and triggers the GitHub Actions training workflow using `workflow_dispatch`.

Log each agent/LLM call with its prompt, response, latency, and status in `agent_call_logs`. Record drift time, metric, drift type, score, threshold, and action taken in `drift_logs`.
