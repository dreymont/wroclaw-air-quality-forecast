"""HTTP API for next-day PM2.5 forecasts."""

import datetime
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from aqforecast.forecast import HISTORY_DAYS, Regressor, forecast_inputs, predict

DailyPm = Annotated[float, Field(ge=0, le=1000)]

EXAMPLE_REQUEST = {
    "date": "2025-01-16",
    "pm_last_7_days": [11.5, 8.1, 8.5, 7.4, 11.6, 21.4, 10.9],
    "temperature_2m": 1.4,
    "relative_humidity_2m": 83.0,
    "precipitation": 0.4,
    "wind_speed_10m": 12.7,
    "pressure_msl": 1016.8,
    "cloud_cover": 84.0,
    "wind_direction_10m": 235.0,
}


class ForecastRequest(BaseModel):
    """Inputs for one forecast day. Days follow CET (UTC+1) all year, as in GIOŚ."""

    model_config = ConfigDict(
        allow_inf_nan=False, json_schema_extra={"examples": [EXAMPLE_REQUEST]}
    )

    date: datetime.date = Field(description="Forecast day.")
    pm_last_7_days: list[DailyPm] = Field(
        min_length=HISTORY_DAYS,
        max_length=HISTORY_DAYS,
        description=(
            "Daily mean PM2.5 [µg/m³] measured at GIOŚ station DsWrocWybCon on the "
            "7 days before `date`, oldest first: the last item is the day before "
            "`date`."
        ),
    )
    temperature_2m: float = Field(
        description="Air temperature at 2 m [°C], daily mean."
    )
    relative_humidity_2m: float = Field(
        ge=0, le=100, description="Relative humidity at 2 m [%], daily mean."
    )
    precipitation: float = Field(ge=0, description="Precipitation [mm], daily sum.")
    wind_speed_10m: float = Field(
        ge=0, description="Wind speed at 10 m [km/h], daily mean."
    )
    pressure_msl: float = Field(
        ge=900, le=1100, description="Air pressure at sea level [hPa], daily mean."
    )
    cloud_cover: float = Field(
        ge=0, le=100, description="Total cloud cover [%], daily mean."
    )
    wind_direction_10m: float = Field(
        ge=0,
        le=360,
        description=(
            "Direction the wind blows from at 10 m [°, 0 = north, 90 = east], "
            "daily circular mean."
        ),
    )


class ForecastResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"date": "2025-01-16", "pm2_5": 15.3}]}
    )

    date: datetime.date = Field(description="Forecast day.")
    pm2_5: float = Field(
        description="Forecast daily mean PM2.5 [µg/m³] at GIOŚ station DsWrocWybCon."
    )


def create_app(model: Regressor) -> FastAPI:
    """Build the API around a trained model (or a fake one in tests)."""
    app = FastAPI(title="Wrocław PM2.5 forecast")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        """422 without echoing the input, which may be NaN and so not valid JSON."""
        details = [
            {key: value for key, value in detail.items() if key != "input"}
            for detail in error.errors()
        ]
        return JSONResponse(
            status_code=422, content={"detail": jsonable_encoder(details)}
        )

    @app.post("/forecast")
    def forecast(request: ForecastRequest) -> ForecastResponse:
        weather = request.model_dump(exclude={"date", "pm_last_7_days"})
        inputs = forecast_inputs(
            pd.Timestamp(request.date), request.pm_last_7_days, weather
        )
        return ForecastResponse(
            date=request.date, pm2_5=round(predict(model, inputs), 1)
        )

    return app
