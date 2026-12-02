import pandas as pd
import pytest

from aqforecast.features import WEATHER_INPUTS, build_dataset
from aqforecast.forecast import forecast_inputs

WEATHER = {**{name: 1.0 for name in WEATHER_INPUTS}, "wind_direction_10m": 90.0}


def test_forecast_inputs_from_last_seven_days():
    inputs = forecast_inputs(pd.Timestamp("2025-01-08"), [1, 2, 3, 4, 5, 6, 7], WEATHER)

    row = inputs.iloc[0]
    assert row["pm_lag1"] == 7
    assert row["pm_mean7"] == 4
    assert row["heating_season"] == 1
    assert row["wind_sin"] == pytest.approx(1.0)


def test_forecast_inputs_have_the_same_columns_as_training():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    weather = pd.DataFrame([WEATHER] * 10, index=dates)
    training_columns = (
        build_dataset(weather, pd.Series(1.0, index=dates))
        .drop(columns="target")
        .columns
    )

    inputs = forecast_inputs(pd.Timestamp("2025-01-08"), [1, 2, 3, 4, 5, 6, 7], WEATHER)

    assert list(inputs.columns) == list(training_columns)


def test_forecast_inputs_need_exactly_seven_days():
    with pytest.raises(ValueError, match="7"):
        forecast_inputs(pd.Timestamp("2025-01-08"), [1, 2, 3], WEATHER)


def test_forecast_inputs_match_the_training_row_for_the_same_day():
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    pm = pd.Series([12.0, 15.0, 9.0, 20.0, 31.0, 18.0, 14.0, 25.0], index=dates)
    weather = pd.DataFrame(
        {
            name: [10.0 * k + i for i in range(8)]
            for k, name in enumerate(WEATHER_INPUTS)
        },
        index=dates,
    )
    weather["wind_direction_10m"] = [45.0 * i for i in range(8)]
    day = dates[-1]
    training_row = build_dataset(weather, pm).drop(columns="target").loc[[day]]

    inputs = forecast_inputs(day, pm.iloc[:-1].tolist(), weather.loc[day].to_dict())

    pd.testing.assert_frame_equal(inputs, training_row)
