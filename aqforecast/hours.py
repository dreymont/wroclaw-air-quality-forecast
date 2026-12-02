"""Time helpers shared by the data sources."""

import pandas as pd


def label_by_hour_start(hourly: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Move timestamps back by one hour, for all columns.

    GIOŚ labels each hour by its end, so the hour ending at 00:00 belongs to
    the previous day. Every source is shifted the same way so that all
    variables share GIOŚ's day boundaries.
    """
    shifted = hourly.copy()
    shifted.index = shifted.index - pd.Timedelta(hours=1)
    return shifted
