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


def hourly_to_daily_sql(hourly: pd.Series, min_hours: int = 18) -> pd.Series:
    """The same daily means as hourly_to_daily, computed in SQL with DuckDB (a cross-check).

    Only timezone-naive timestamps are supported.
    """
    import duckdb

    if hourly.index.tz is not None:
        raise ValueError("hourly_to_daily_sql needs timezone-naive timestamps")
    frame = pd.DataFrame({"time": hourly.index, "value": hourly.to_numpy()})
    with duckdb.connect() as connection:
        connection.register("hourly", frame)
        result = connection.execute(
            """
            SELECT CAST(time - INTERVAL 1 HOUR AS DATE) AS day,
                   CASE WHEN count(value) >= ? THEN avg(value) END AS value
            FROM hourly
            GROUP BY day
            ORDER BY day
            """,
            [min_hours],
        ).df()
    daily = pd.Series(
        result["value"].to_numpy(),
        index=pd.DatetimeIndex(result["day"]).as_unit(hourly.index.unit),
        name=hourly.name,
    )
    # GROUP BY skips days without rows; resample in hourly_to_daily keeps them as NaN.
    all_days = pd.date_range(
        daily.index[0], daily.index[-1], freq="D", name=hourly.index.name
    )
    return daily.reindex(all_days)
