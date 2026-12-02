"""Model inputs and predictions for a single forecast day (used by the API)."""

from collections.abc import Iterable
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from aqforecast.features import calendar_features, lag_features, weather_features

HISTORY_DAYS = 7


class Regressor(Protocol):
    """A fitted model that knows its input columns, like a scikit-learn regressor."""

    feature_names_in_: Iterable[str]

    def predict(self, inputs: pd.DataFrame) -> ArrayLike: ...


def forecast_inputs(
    date: pd.Timestamp, pm_last_7_days: list[float], weather: dict[str, float]
) -> pd.DataFrame:
    """One row of model inputs for `date`, built like the training data."""
    if len(pm_last_7_days) != HISTORY_DAYS:
        raise ValueError(
            f"Expected PM2.5 for exactly {HISTORY_DAYS} previous days, "
            f"got {len(pm_last_7_days)}"
        )

    days = pd.date_range(end=date, periods=HISTORY_DAYS + 1, freq="D")
    pm = pd.Series([*pm_last_7_days, np.nan], index=days, dtype=float)

    return pd.concat(
        [
            lag_features(pm).loc[[date]],
            calendar_features(pd.DatetimeIndex([date])),
            weather_features(pd.DataFrame([weather], index=[date])),
        ],
        axis=1,
    )


def predict(model: Regressor, inputs: pd.DataFrame) -> float:
    """PM2.5 forecast for the single row in `inputs`."""
    return float(model.predict(inputs[list(model.feature_names_in_)])[0])
