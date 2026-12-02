"""Download hourly weather and air-quality history for one location from Open-Meteo."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests

from aqforecast.hours import label_by_hour_start

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "cloud_cover",
)
AIR_QUALITY_VARIABLES = ("pm10", "pm2_5", "nitrogen_dioxide")
CET_OFFSET = pd.Timedelta(hours=1)  # GIOŚ uses CET all year (UTC+1, no summer time)
SUMMED_VARIABLES = ("precipitation",)
DIRECTION_VARIABLES = ("wind_direction_10m",)


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float


WROCLAW = Location("Wroclaw", 51.11, 17.03)

HttpGet = Callable[..., Any]


def _fetch_hourly(
    url: str,
    location: Location,
    start: date,
    end: date,
    variables: tuple[str, ...],
    http_get: HttpGet = requests.get,
) -> pd.DataFrame:
    if start > end:
        raise ValueError("start must not be after end")

    response = http_get(
        url,
        params={
            "latitude": location.latitude,
            "longitude": location.longitude,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(variables),
            "timezone": "GMT",
        },
        timeout=60,
    )
    response.raise_for_status()
    hourly = response.json()["hourly"]

    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"]) + CET_OFFSET
    return frame.set_index("time")


def fetch_weather(
    location: Location, start: date, end: date, http_get: HttpGet = requests.get
) -> pd.DataFrame:
    """Hourly historical weather (ERA5-based archive)."""
    return _fetch_hourly(WEATHER_URL, location, start, end, WEATHER_VARIABLES, http_get)


def fetch_air_quality(
    location: Location, start: date, end: date, http_get: HttpGet = requests.get
) -> pd.DataFrame:
    """Hourly modelled air quality (CAMS Europe)."""
    return _fetch_hourly(
        AIR_QUALITY_URL, location, start, end, AIR_QUALITY_VARIABLES, http_get
    )


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily values, with each hour labelled by its end (as in GIOŚ data).

    Variables in SUMMED_VARIABLES are summed, those in DIRECTION_VARIABLES get a
    circular mean, and all others are averaged.
    """
    shifted = label_by_hour_start(hourly)
    days = shifted.resample("D")
    daily = days.mean()
    for column in SUMMED_VARIABLES:
        if column in daily:
            daily[column] = days[column].sum()
    for column in DIRECTION_VARIABLES:
        if column in daily:
            radians = np.deg2rad(shifted[column])
            sin_mean = np.sin(radians).resample("D").mean()
            cos_mean = np.cos(radians).resample("D").mean()
            daily[column] = np.rad2deg(np.arctan2(sin_mean, cos_mean)) % 360
    return daily
