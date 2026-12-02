"""Model inputs built from daily weather and PM history."""

import numpy as np
import pandas as pd

HEATING_MONTHS = (11, 12, 1, 2, 3)
WEATHER_INPUTS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "pressure_msl",
    "cloud_cover",
)


def lag_features(pm: pd.Series) -> pd.DataFrame:
    """Past PM values known by the end of the previous day.

    Lags follow calendar days, so a day missing from the index counts as
    missing instead of being skipped over.
    """
    previous = pm.asfreq("D").shift(1)
    features = pd.DataFrame(
        {
            "pm_lag1": previous,
            "pm_mean7": previous.rolling(7).mean(),
        }
    )
    return features.reindex(pm.index)


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Season information the model cannot read from a date on its own."""
    return pd.DataFrame(
        {
            "month": dates.month,
            "heating_season": dates.month.isin(HEATING_MONTHS).astype(int),
        },
        index=dates,
    )


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Weather on the forecast day, with wind direction as a point on a circle."""
    features = weather[list(WEATHER_INPUTS)].copy()
    radians = np.deg2rad(weather["wind_direction_10m"])
    features["wind_sin"] = np.sin(radians)
    features["wind_cos"] = np.cos(radians)
    return features


def build_dataset(weather: pd.DataFrame, pm: pd.Series) -> pd.DataFrame:
    """One row per day: model inputs plus the `target` column; incomplete rows dropped."""
    dataset = pd.concat(
        [
            lag_features(pm),
            calendar_features(pm.index),
            weather_features(weather),
            pm.rename("target"),
        ],
        axis=1,
    )
    return dataset.dropna()
