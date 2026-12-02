import pandas as pd
import pytest

from aqforecast.features import (
    WEATHER_INPUTS,
    build_dataset,
    calendar_features,
    lag_features,
    weather_features,
)


def days(values):
    return pd.Series(
        values, index=pd.date_range("2025-01-01", periods=len(values), freq="D")
    )


def test_lag1_is_previous_day_value():
    features = lag_features(days([10.0, 20.0, 30.0]))

    assert pd.isna(features["pm_lag1"].iloc[0])
    assert features["pm_lag1"].tolist()[1:] == [10.0, 20.0]


def test_mean7_averages_the_seven_previous_days():
    features = lag_features(days([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))

    assert features["pm_mean7"].iloc[7] == 4.0
    assert pd.isna(features["pm_mean7"].iloc[6])


def test_calendar_features():
    dates = pd.to_datetime(
        ["2025-01-15", "2025-03-31", "2025-07-15", "2025-10-31", "2025-11-01"]
    )

    features = calendar_features(dates)

    assert features["month"].tolist() == [1, 3, 7, 10, 11]
    assert features["heating_season"].tolist() == [1, 1, 0, 0, 1]


def test_weather_features_encode_wind_and_skip_cams():
    weather = pd.DataFrame(
        {name: [1.0, 2.0] for name in WEATHER_INPUTS},
        index=pd.date_range("2025-01-01", periods=2, freq="D"),
    )
    weather["wind_direction_10m"] = [0.0, 90.0]
    weather["pm2_5"] = [5.0, 6.0]

    features = weather_features(weather)

    assert features["temperature_2m"].tolist() == [1.0, 2.0]
    assert features["wind_sin"].tolist() == pytest.approx([0.0, 1.0])
    assert features["wind_cos"].tolist() == pytest.approx([1.0, 0.0])
    assert "wind_direction_10m" not in features
    assert "pm2_5" not in features


def test_dataset_has_target_and_drops_incomplete_rows():
    index = pd.date_range("2025-01-01", periods=10, freq="D")
    pm = pd.Series(range(10), index=index, dtype=float)
    weather = pd.DataFrame({name: 1.0 for name in WEATHER_INPUTS}, index=index)
    weather["wind_direction_10m"] = 0.0

    dataset = build_dataset(weather, pm)

    assert dataset.index[0] == pd.Timestamp("2025-01-08")
    assert dataset["target"].iloc[0] == 7.0
    assert dataset["pm_lag1"].iloc[0] == 6.0
    assert not dataset.isna().any().any()


def test_lags_follow_calendar_days_when_a_day_is_missing():
    pm = pd.Series(
        [10.0, 20.0, 40.0],
        index=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04"]),
    )

    features = lag_features(pm)

    assert features.index.equals(pm.index)
    assert features["pm_lag1"].iloc[1] == 10.0
    assert pd.isna(features["pm_lag1"].iloc[2])


def test_mean7_is_missing_when_the_window_has_a_gap():
    pm = days([1.0] * 12).drop(pd.Timestamp("2025-01-03"))

    features = lag_features(pm)

    assert pd.isna(features.loc["2025-01-10", "pm_mean7"])
    assert features.loc["2025-01-11", "pm_mean7"] == 1.0


def test_features_do_not_use_the_target_day_or_later():
    index = pd.date_range("2025-01-01", periods=20, freq="D")
    pm = pd.Series(range(20), index=index, dtype=float)
    weather = pd.DataFrame({name: 1.0 for name in WEATHER_INPUTS}, index=index)
    weather["wind_direction_10m"] = 0.0
    day = pd.Timestamp("2025-01-12")
    changed = pm.copy()
    changed[day:] = 999.0

    original = build_dataset(weather, pm)
    modified = build_dataset(weather, changed)

    inputs = original.columns.drop("target")
    pd.testing.assert_frame_equal(
        original.loc[:day, inputs], modified.loc[:day, inputs]
    )
    assert modified.loc[day, "target"] == 999.0
