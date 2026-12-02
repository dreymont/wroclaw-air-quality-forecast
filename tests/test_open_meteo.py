from datetime import date

import pandas as pd
import pytest

from aqforecast.open_meteo import (
    AIR_QUALITY_URL,
    WEATHER_URL,
    WROCLAW,
    fetch_air_quality,
    fetch_weather,
    to_daily,
)


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeGet:
    def __init__(self, hourly):
        self.calls = []
        self._hourly = hourly

    def __call__(self, url, params, timeout):
        self.calls.append((url, params))
        return FakeResponse({"hourly": self._hourly})


HOURLY = {
    "time": ["2024-01-01T00:00", "2024-01-01T12:00", "2024-01-02T00:00"],
    "pm2_5": [10.0, 20.0, 40.0],
}


def test_returns_frame_indexed_by_cet_time():
    frame = fetch_air_quality(
        WROCLAW, date(2024, 1, 1), date(2024, 1, 2), http_get=FakeGet(HOURLY)
    )

    assert list(frame.columns) == ["pm2_5"]
    assert frame.index[0].isoformat() == "2024-01-01T01:00:00"


def test_sends_location_dates_and_variables():
    fake = FakeGet(HOURLY)

    fetch_weather(WROCLAW, date(2024, 1, 1), date(2024, 1, 2), http_get=fake)

    ((url, params),) = fake.calls
    assert url == WEATHER_URL
    assert params["latitude"] == WROCLAW.latitude
    assert params["start_date"] == "2024-01-01"
    assert params["end_date"] == "2024-01-02"
    assert "temperature_2m" in params["hourly"]
    assert params["timezone"] == "GMT"


def test_air_quality_uses_its_own_endpoint():
    fake = FakeGet(HOURLY)

    fetch_air_quality(WROCLAW, date(2024, 1, 1), date(2024, 1, 2), http_get=fake)

    assert fake.calls[0][0] == AIR_QUALITY_URL


def test_rejects_start_after_end_without_calling_api():
    fake = FakeGet(HOURLY)

    with pytest.raises(ValueError):
        fetch_weather(WROCLAW, date(2024, 1, 2), date(2024, 1, 1), http_get=fake)
    assert fake.calls == []


def test_daily_means():
    frame = fetch_air_quality(
        WROCLAW, date(2024, 1, 1), date(2024, 1, 2), http_get=FakeGet(HOURLY)
    )

    daily = to_daily(frame)

    assert daily["pm2_5"].tolist() == [15.0, 40.0]


def test_daily_hour_ending_at_midnight_belongs_to_previous_day():
    index = pd.date_range("2024-01-01 01:00", "2024-01-02 00:00", freq="h")
    hourly = pd.DataFrame({"temperature_2m": 1.0}, index=index)

    daily = to_daily(hourly)

    assert daily.index.tolist() == [pd.Timestamp("2024-01-01")]


def test_daily_precipitation_is_summed_other_variables_averaged():
    index = pd.date_range("2024-01-01 01:00", periods=3, freq="h")
    hourly = pd.DataFrame(
        {"precipitation": [1.0, 2.0, 3.0], "temperature_2m": [1.0, 2.0, 3.0]},
        index=index,
    )

    daily = to_daily(hourly)

    assert daily["precipitation"].tolist() == [6.0]
    assert daily["temperature_2m"].tolist() == [2.0]


def test_daily_wind_direction_averages_across_north():
    index = pd.date_range("2024-01-01 01:00", periods=2, freq="h")
    hourly = pd.DataFrame({"wind_direction_10m": [350.0, 30.0]}, index=index)

    daily = to_daily(hourly)

    assert daily["wind_direction_10m"].iloc[0] == pytest.approx(10.0)
