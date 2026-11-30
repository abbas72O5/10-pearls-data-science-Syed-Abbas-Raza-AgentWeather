import pandas as pd
import pytest

from src.data.features import add_engineered_features, add_forecast_targets


def _observations(rows=30):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=rows, freq="h")
    return pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "aqi": range(rows),
            "temp_c": range(rows),
            "precip_1h_mm": [0.0] * rows,
            "rain_prob": [float(value) for value in range(rows)],
            "humidity": [50.0] * rows,
            "uv_index": [2.0] * rows,
            "wind_speed_kmh": [8.0] * rows,
            "wind_deg": [90.0] * rows,
        }
    )


def test_engineers_cyclical_wind_lag_rolling_and_change_features():
    features = add_engineered_features(_observations())

    assert features.loc[12, "hour_sin"] == pytest.approx(0.0, abs=1e-12)
    assert features.loc[12, "hour_cos"] == pytest.approx(-1.0, abs=1e-12)
    assert features.loc[0, "day_of_week"] == 3
    assert features.loc[0, "wind_dir_sin"] == pytest.approx(1.0)
    assert features.loc[0, "wind_dir_cos"] == pytest.approx(0.0, abs=1e-12)
    assert features.loc[25, "temp_c_lag_24h"] == 1
    assert features.loc[29, "temp_c_rolling_mean_6h"] == pytest.approx(26.5)
    assert features.loc[29, "temp_c_roc_3h"] == pytest.approx(1.0)


def test_targets_are_shifted_by_exact_horizon_and_rain_labels_are_binary():
    observations = _observations()
    observations["precip_1h_mm"] = [0.0] * 24 + [2.0] * 6
    observations["wind_deg"] = [0.0] * 24 + [90.0] * 6

    targets = add_forecast_targets(observations)

    assert targets.loc[0, "target_temp_c"] == 24
    assert pd.isna(targets.loc[0, "target_rain_prob"])
    assert targets.loc[0, "target_precip_mm"] == 2.0
    assert targets.loc[0, "target_rain_occurrence"] == 1
    assert targets.loc[0, "target_wind_dir_sin"] == pytest.approx(1.0)
    assert targets.loc[0, "target_wind_dir_cos"] == pytest.approx(0.0, abs=1e-12)
    assert targets.loc[6:, "target_temp_c"].isna().all()


def test_rain_classifier_target_uses_observed_rain_flag():
    observations = _observations(26)
    observations["precip_1h_mm"] = [5.0] * 26
    observations["rain_flag"] = [0] * 24 + [0, 1]

    targets = add_forecast_targets(observations)

    assert targets.loc[0, "target_rain_occurrence"] == 0
    assert targets.loc[1, "target_rain_occurrence"] == 1


def test_feature_engineering_rejects_non_hourly_gaps():
    observations = _observations(3).drop(index=1).reset_index(drop=True)

    with pytest.raises(ValueError, match="continuous hourly timeline"):
        add_engineered_features(observations)
