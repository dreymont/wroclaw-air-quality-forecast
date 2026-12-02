"""Read GIOŚ hourly measurements and turn them into daily means."""

from pathlib import Path

import pandas as pd

from aqforecast.hours import label_by_hour_start

STATION_ROW = 1
HEADER_ROWS = 6


def hourly_to_daily(hourly: pd.Series, min_hours: int = 18) -> pd.Series:
    """Daily means of hourly values labelled by the end of their hour.

    Days with fewer than `min_hours` valid values are set to missing.
    """
    shifted = label_by_hour_start(hourly)
    days = shifted.resample("D")
    return days.mean().where(days.count() >= min_hours)


def parse_station(raw: pd.DataFrame, station: str) -> pd.Series:
    """Hourly values of one station from a raw GIOŚ sheet read with header=None."""
    codes = raw.iloc[STATION_ROW]
    matches = codes[codes == station]
    if matches.empty:
        raise ValueError(f"Station {station} not found in the file")
    column = matches.index[0]
    data = raw.iloc[HEADER_ROWS:]
    times = pd.to_datetime(data[0]).dt.round("h")
    values = pd.to_numeric(data[column]).astype(float)
    return pd.Series(values.to_numpy(), index=pd.DatetimeIndex(times), name=station)


def read_station(path: str | Path, station: str) -> pd.Series:
    """Hourly values of one station from a GIOŚ Excel file."""
    return parse_station(pd.read_excel(path, header=None), station)
