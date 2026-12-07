import numpy as np
import pandas as pd
import pytest

from aqforecast.gios import hourly_to_daily, hourly_to_daily_sql, parse_station


def test_hour_ending_at_midnight_belongs_to_previous_day():
    index = pd.date_range("2025-01-01 01:00", "2025-01-02 00:00", freq="h")
    hourly = pd.Series(10.0, index=index)

    daily = hourly_to_daily(hourly)

    assert daily.index.tolist() == [pd.Timestamp("2025-01-01")]
    assert daily.tolist() == [10.0]


def test_day_with_fewer_than_18_hours_is_missing():
    index = pd.date_range("2025-01-01 01:00", "2025-01-02 00:00", freq="h")
    hourly = pd.Series(10.0, index=index)
    hourly.iloc[:7] = float("nan")

    daily = hourly_to_daily(hourly)

    assert daily.isna().tolist() == [True]


def test_day_with_exactly_18_hours_is_kept():
    index = pd.date_range("2025-01-01 01:00", "2025-01-02 00:00", freq="h")
    hourly = pd.Series(10.0, index=index)
    hourly.iloc[:6] = float("nan")

    daily = hourly_to_daily(hourly)

    assert daily.tolist() == [10.0]


def make_raw():
    return pd.DataFrame(
        [
            ["Nr", 1, 2],
            ["Kod stacji", "DsOther", "DsWrocWybCon"],
            ["Wskaźnik", "PM10", "PM10"],
            ["Czas uśredniania", "1g", "1g"],
            ["Jednostka", "ug/m3", "ug/m3"],
            ["Kod stanowiska", "a", "b"],
            [pd.Timestamp("2025-01-01 01:00:00.4"), 5.0, 12.0],
            [pd.Timestamp("2025-01-01 01:59:59.8"), 6.0, None],
        ]
    )


def test_parse_takes_only_the_requested_station():
    series = parse_station(make_raw(), "DsWrocWybCon")

    assert series.iloc[0] == 12.0
    assert pd.isna(series.iloc[1])
    assert series.dtype == float


def test_parse_rounds_timestamps_to_full_hours():
    series = parse_station(make_raw(), "DsWrocWybCon")

    assert series.index.tolist() == [
        pd.Timestamp("2025-01-01 01:00"),
        pd.Timestamp("2025-01-01 02:00"),
    ]


def test_parse_unknown_station_raises_clear_error():
    with pytest.raises(ValueError, match="DsNowhere"):
        parse_station(make_raw(), "DsNowhere")


def test_sql_daily_means_match_pandas():
    index = pd.date_range("2025-01-01 01:00", "2025-01-04 00:00", freq="h")
    hourly = pd.Series(np.arange(len(index), dtype=float), index=index, name="DsWroc")
    hourly.iloc[30:37] = np.nan
    hourly.iloc[50] = np.nan

    result = hourly_to_daily_sql(hourly)

    assert pd.isna(result.iloc[1])
    pd.testing.assert_series_equal(result, hourly_to_daily(hourly))


def test_sql_keeps_day_without_rows_as_missing():
    index = pd.date_range("2025-01-01 01:00", "2025-01-04 00:00", freq="h")
    hourly = pd.Series(np.arange(len(index), dtype=float), index=index, name="DsWroc")
    hourly = hourly.drop(index[24:48])

    result = hourly_to_daily_sql(hourly)

    assert result.index.tolist() == list(pd.date_range("2025-01-01", periods=3))
    assert pd.isna(result.iloc[1])
    pd.testing.assert_series_equal(result, hourly_to_daily(hourly))


def test_sql_timezone_aware_index_raises_clear_error():
    index = pd.date_range("2025-01-01 01:00", periods=24, freq="h", tz="Europe/Warsaw")
    hourly = pd.Series(10.0, index=index)

    with pytest.raises(ValueError, match="timezone"):
        hourly_to_daily_sql(hourly)
