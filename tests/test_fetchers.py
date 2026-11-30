import pandas as pd

from src.data import fetchers


def test_historical_fetch_requests_uv_and_derives_rain_flag(monkeypatch):
    timestamps = [
        "2026-01-01T00:00",
        "2026-01-01T01:00",
        "2026-01-01T02:00",
    ]
    weather_payload = {
        "hourly": {
            "time": timestamps,
            "temperature_2m": [10, 11, 12],
            "relative_humidity_2m": [50, 51, 52],
            "surface_pressure": [1000, 1001, 1002],
            "precipitation": [0.1, 0.11, None],
            "wind_speed_10m": [5, 6, 7],
            "wind_direction_10m": [90, 100, 110],
        }
    }
    air_payload = {
        "hourly": {
            "time": timestamps,
            "pm10": [15, 16, 17],
            "pm2_5": [8, 9, 10],
            "carbon_monoxide": [100, 101, 102],
            "nitrogen_dioxide": [2, 3, 4],
            "sulphur_dioxide": [1, 2, 3],
            "ozone": [4, 5, 6],
            "uv_index": [1, 2, 3],
        }
    }
    requests = []

    def fake_get_json(name, url, params):
        requests.append((name, url, params))
        if name == "Open-Meteo historical weather":
            return weather_payload
        return air_payload

    monkeypatch.setattr(fetchers, "_get_json", fake_get_json)

    frame = fetchers.fetch_openmeteo_historical(
        33.6844,
        73.0479,
        "2026-01-01",
        "2026-01-01",
    )

    assert frame is not None
    assert frame["uv_index"].tolist() == [1.0, 2.0, 3.0]
    assert frame["rain_flag"].iloc[:2].tolist() == [0, 1]
    assert pd.isna(frame["rain_flag"].iloc[2])
    assert requests[1][1] == fetchers.OPENMETEO_HISTORICAL_AIR_URL
    assert requests[1][2]["hourly"] == (
        "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,"
        "sulphur_dioxide,ozone,uv_index"
    )
