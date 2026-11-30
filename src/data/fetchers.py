"""Live and historical weather and air-quality data fetchers."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from datetime import date, datetime, timezone
from statistics import median
from typing import Any

import pandas as pd
import requests

from .. import config

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 10
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 0.5

OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_AIR_URL = "https://api.openweathermap.org/data/2.5/air_pollution"
AQICN_BOUNDS_URL = "https://api.waqi.info/map/bounds/"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_HISTORICAL_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_HISTORICAL_AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

HISTORICAL_WEATHER_COLUMNS = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure_hpa",
    "precipitation": "precip_1h_mm",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_direction_10m": "wind_deg",
}
HISTORICAL_AIR_COLUMNS = {
    "pm10": "pm10",
    "pm2_5": "pm2_5",
    "carbon_monoxide": "co",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "ozone": "o3",
    "uv_index": "uv_index",
}
_US_EPA_PM25_BREAKPOINTS = (
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
)


def _get_json(
    endpoint_name: str,
    url: str,
    params: Mapping[str, Any],
) -> dict[str, Any] | list[Any] | None:
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, (dict, list)):
                raise ValueError("JSON response must be an object or array")
            return payload
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None and 400 <= status_code < 500 and status_code != 429:
                logger.error("%s request rejected with HTTP %s", endpoint_name, status_code)
                return None
            logger.warning(
                "%s request failed (attempt %d/%d): HTTP error",
                endpoint_name,
                attempt + 1,
                MAX_RETRIES,
            )
        except requests.RequestException as exc:
            logger.warning(
                "%s request failed (attempt %d/%d): %s",
                endpoint_name,
                attempt + 1,
                MAX_RETRIES,
                type(exc).__name__,
            )
        except ValueError:
            logger.warning(
                "%s returned invalid JSON (attempt %d/%d)",
                endpoint_name,
                attempt + 1,
                MAX_RETRIES,
            )

        if attempt + 1 < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * (2**attempt))

    logger.error("%s request failed after %d attempts", endpoint_name, MAX_RETRIES)
    return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _has_api_key(api_key: str | None, key_name: str) -> bool:
    if api_key and api_key.strip():
        return True
    logger.error("%s is not configured", key_name)
    return False


def fetch_openweather_current(
    lat: float,
    lon: float,
    api_key: str | None,
) -> dict[str, Any] | None:
    """Fetch normalized current weather from OpenWeather."""
    if not _has_api_key(api_key, "OPENWEATHER_API_KEY"):
        return None

    payload = _get_json(
        "OpenWeather current weather",
        OPENWEATHER_CURRENT_URL,
        {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
    )
    if not isinstance(payload, dict):
        return None

    main = payload.get("main")
    wind = payload.get("wind")
    if not isinstance(main, dict) or not isinstance(wind, dict):
        logger.error("OpenWeather current weather response is missing main or wind data")
        return None

    wind_speed_mps = _as_float(wind.get("speed"))
    rain = payload.get("rain")
    if rain is None:
        precip_1h_mm = 0.0
    elif isinstance(rain, dict):
        precip_1h_mm = _as_float(rain.get("1h"))
    else:
        precip_1h_mm = None

    weather = payload.get("weather")
    weather_main = None
    if isinstance(weather, list) and weather and isinstance(weather[0], dict):
        value = weather[0].get("main")
        weather_main = value.strip() if isinstance(value, str) else None

    return {
        "temp_c": _as_float(main.get("temp")),
        "humidity": _as_float(main.get("humidity")),
        "pressure_hpa": _as_float(main.get("pressure")),
        "wind_speed_kmh": wind_speed_mps * 3.6 if wind_speed_mps is not None else None,
        "wind_deg": _as_float(wind.get("deg")),
        "precip_1h_mm": precip_1h_mm,
        "weather_main": weather_main,
    }


def fetch_openweather_air(
    lat: float,
    lon: float,
    api_key: str | None,
) -> dict[str, Any] | None:
    """Fetch normalized current pollutants and the OpenWeather AQI."""
    if not _has_api_key(api_key, "OPENWEATHER_API_KEY"):
        return None

    payload = _get_json(
        "OpenWeather air pollution",
        OPENWEATHER_AIR_URL,
        {"lat": lat, "lon": lon, "appid": api_key},
    )
    if not isinstance(payload, dict):
        return None

    entries = payload.get("list")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        logger.error("OpenWeather air pollution response contains no current reading")
        return None

    reading = entries[0]
    components = reading.get("components")
    main = reading.get("main")
    if not isinstance(components, dict) or not isinstance(main, dict):
        logger.error("OpenWeather air pollution response is missing components or AQI")
        return None

    return {
        "pm2_5": _as_float(components.get("pm2_5")),
        "pm10": _as_float(components.get("pm10")),
        "no2": _as_float(components.get("no2")),
        "o3": _as_float(components.get("o3")),
        "so2": _as_float(components.get("so2")),
        "co": _as_float(components.get("co")),
        "ow_aqi_1_to_5": _as_float(main.get("aqi")),
    }


def _parse_aqicn_aqi(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip()
        if value == "-":
            return None
        if value.endswith("+"):
            value = value[:-1]
    number = _as_float(value)
    if number is None or number < 0 or number > 500:
        return None
    return number


def _fetch_aqicn_stations(
    token: str,
    bounds: tuple[float, float, float, float],
) -> tuple[list[float], list[str]] | None:
    lat_min, lon_min, lat_max, lon_max = bounds
    payload = _get_json(
        "AQICN map bounds",
        AQICN_BOUNDS_URL,
        {
            "latlng": f"{lat_min},{lon_min},{lat_max},{lon_max}",
            "networks": "all",
            "token": token,
        },
    )
    if not isinstance(payload, dict):
        return None
    if payload.get("status") != "ok":
        logger.error("AQICN returned an unsuccessful map-bounds response")
        return None

    entries = payload.get("data")
    if not isinstance(entries, list):
        logger.error("AQICN map-bounds response is missing station data")
        return None

    values: list[float] = []
    station_names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        aqi = _parse_aqicn_aqi(entry.get("aqi"))
        if aqi is None:
            continue
        values.append(aqi)
        station = entry.get("station")
        if isinstance(station, dict):
            name = station.get("name")
            if isinstance(name, str) and name.strip():
                station_names.append(name.strip())
    return values, station_names


def fetch_aqicn_city_median(token: str | None) -> dict[str, Any] | None:
    """Return the median valid AQI across stations in the configured bounds."""
    if not _has_api_key(token, "AQICN_API_TOKEN"):
        return None

    stations = _fetch_aqicn_stations(token, config.ISLAMABAD_AQICN_BBOX)
    if stations is None:
        return None
    values, station_names = stations

    if not values:
        stations = _fetch_aqicn_stations(token, config.ISLAMABAD_RAWALPINDI_AQICN_BBOX)
        if stations is None:
            return None
        values, station_names = stations

    return {
        "aqi": median(values) if values else None,
        "aqicn_station_count": len(values),
        "aqicn_station_names": station_names,
    }


def _parse_utc_hour(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def fetch_openmeteo_current_uv_and_precip(
    lat: float,
    lon: float,
) -> dict[str, float | None] | None:
    """Fetch the current UTC hour's UV index and precipitation probability."""
    payload = _get_json(
        "Open-Meteo forecast",
        OPENMETEO_FORECAST_URL,
        {
            "latitude": lat,
            "longitude": lon,
            "hourly": "uv_index,precipitation_probability",
            "timezone": "UTC",
            "forecast_days": 2,
        },
    )
    if not isinstance(payload, dict):
        return None
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        logger.error("Open-Meteo response is missing hourly data")
        return None

    times = hourly.get("time")
    uv_values = hourly.get("uv_index")
    rain_values = hourly.get("precipitation_probability")
    if not all(isinstance(values, list) for values in (times, uv_values, rain_values)):
        logger.error("Open-Meteo response is missing requested hourly variables")
        return None
    if not (len(times) == len(uv_values) == len(rain_values)):
        logger.error("Open-Meteo hourly arrays have inconsistent lengths")
        return None

    current_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    for index, value in enumerate(times):
        if _parse_utc_hour(value) == current_hour:
            return {
                "uv_index": _as_float(uv_values[index]),
                "rain_prob": _as_float(rain_values[index]),
            }

    logger.warning("Open-Meteo response has no row for the current UTC hour")
    return None


def pm25_to_us_aqi(pm25: Any) -> int | None:
    """Convert PM2.5 concentration in µg/m³ to the US EPA AQI scale."""
    concentration = _as_float(pm25)
    if concentration is None or concentration < 0:
        return None

    concentration = math.floor(concentration * 10) / 10
    if concentration > _US_EPA_PM25_BREAKPOINTS[-1][1]:
        return 500

    for c_low, c_high, i_low, i_high in _US_EPA_PM25_BREAKPOINTS:
        if c_low <= concentration <= c_high:
            index = ((i_high - i_low) / (c_high - c_low)) * (
                concentration - c_low
            ) + i_low
            return min(500, math.floor(index + 0.5))
    return None


def _coerce_date(value: str | date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _historical_frame(
    endpoint_name: str,
    payload: dict[str, Any] | list[Any] | None,
    variable_columns: Mapping[str, str],
) -> pd.DataFrame | None:
    if not isinstance(payload, dict):
        return None
    if payload.get("error"):
        logger.error("%s returned an API error", endpoint_name)
        return None
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        logger.error("%s response is missing hourly data", endpoint_name)
        return None

    times = hourly.get("time")
    if not isinstance(times, list) or not times:
        logger.error("%s response contains no hourly timestamps", endpoint_name)
        return None
    parsed_times = pd.to_datetime(times, utc=True, errors="coerce")
    if parsed_times.isna().any():
        logger.error("%s response contains invalid hourly timestamps", endpoint_name)
        return None
    if parsed_times.has_duplicates:
        logger.error("%s response contains duplicate hourly timestamps", endpoint_name)
        return None

    frame = pd.DataFrame({"timestamp_utc": parsed_times})
    for api_column, output_column in variable_columns.items():
        values = hourly.get(api_column)
        if not isinstance(values, list) or len(values) != len(times):
            logger.error("%s response is missing hourly variable %s", endpoint_name, api_column)
            return None
        frame[output_column] = pd.Series(
            [_as_float(value) for value in values],
            dtype="float64",
        )
    return frame


def fetch_openmeteo_historical(
    lat: float,
    lon: float,
    start_date: str | date,
    end_date: str | date,
) -> pd.DataFrame | None:
    """Fetch and align hourly Open-Meteo historical weather and air-quality data."""
    try:
        start = _coerce_date(start_date)
        end = _coerce_date(end_date)
    except (TypeError, ValueError):
        logger.error("Historical date range must use valid YYYY-MM-DD dates")
        return None
    if start > end:
        logger.error("Historical start_date must not be after end_date")
        return None

    common_params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
    }
    weather_payload = _get_json(
        "Open-Meteo historical weather",
        OPENMETEO_HISTORICAL_WEATHER_URL,
        {
            **common_params,
            "hourly": ",".join(HISTORICAL_WEATHER_COLUMNS),
        },
    )
    weather_frame = _historical_frame(
        "Open-Meteo historical weather",
        weather_payload,
        HISTORICAL_WEATHER_COLUMNS,
    )
    if weather_frame is None:
        return None

    air_payload = _get_json(
        "Open-Meteo historical air quality",
        OPENMETEO_HISTORICAL_AIR_URL,
        {
            **common_params,
            "hourly": ",".join(HISTORICAL_AIR_COLUMNS),
        },
    )
    air_frame = _historical_frame(
        "Open-Meteo historical air quality",
        air_payload,
        HISTORICAL_AIR_COLUMNS,
    )
    if air_frame is None:
        return None

    frame = weather_frame.merge(
        air_frame,
        on="timestamp_utc",
        how="outer",
        validate="one_to_one",
    ).sort_values("timestamp_utc", ignore_index=True)
    frame["aqi"] = frame["pm2_5"].map(pm25_to_us_aqi).astype("Int64")
    precipitation = pd.to_numeric(frame["precip_1h_mm"], errors="coerce")
    frame["rain_flag"] = (precipitation > 0.1).astype("Int64").mask(
        precipitation.isna()
    )
    return frame


if __name__ == "__main__":
    from pprint import pprint

    results = {
        "OpenWeather current": fetch_openweather_current(
            config.CITY_LAT,
            config.CITY_LON,
            config.OPENWEATHER_API_KEY,
        ),
        "OpenWeather air quality": fetch_openweather_air(
            config.CITY_LAT,
            config.CITY_LON,
            config.OPENWEATHER_API_KEY,
        ),
        "AQICN station median": fetch_aqicn_city_median(config.AQICN_API_TOKEN),
        "Open-Meteo current UV and precipitation": fetch_openmeteo_current_uv_and_precip(
            config.CITY_LAT,
            config.CITY_LON,
        ),
    }
    for name, result in results.items():
        print(f"\n{name}:")
        pprint(result, sort_dicts=False)
