import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aqforecast.api import EXAMPLE_REQUEST, create_app
from aqforecast.features import WEATHER_INPUTS, build_dataset
from aqforecast.final_model import train_model

REQUEST = {
    "date": "2025-01-08",
    "pm_last_7_days": [1, 2, 3, 4, 5, 6, 7],
    "temperature_2m": -2.0,
    "relative_humidity_2m": 85.0,
    "precipitation": 0.0,
    "wind_speed_10m": 6.0,
    "pressure_msl": 1025.0,
    "cloud_cover": 90.0,
    "wind_direction_10m": 90.0,
}


class FakeModel:
    feature_names_in_ = ("pm_lag1", "pm_mean7")

    def __init__(self):
        self.received = None

    def predict(self, inputs):
        self.received = inputs
        return [27.44]


def test_forecast_returns_rounded_prediction_for_the_date():
    model = FakeModel()
    client = TestClient(create_app(model))

    response = client.post("/forecast", json=REQUEST)

    assert response.status_code == 200
    assert response.json() == {"date": "2025-01-08", "pm2_5": 27.4}
    assert model.received["pm_lag1"].iloc[0] == 7


def test_forecast_rejects_wrong_number_of_days():
    client = TestClient(create_app(FakeModel()))

    response = client.post("/forecast", json={**REQUEST, "pm_last_7_days": [1, 2, 3]})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pm_last_7_days", [1, 2, 3, 4, 5, 6, -1]),
        ("pm_last_7_days", [1, 2, 3, 4, 5, 6, 1001]),
        ("relative_humidity_2m", 101.0),
        ("cloud_cover", -1.0),
        ("precipitation", -0.1),
        ("wind_speed_10m", -1.0),
        ("pressure_msl", 850.0),
        ("wind_direction_10m", 361.0),
    ],
)
def test_forecast_rejects_unrealistic_values(field, value):
    client = TestClient(create_app(FakeModel()))

    response = client.post("/forecast", json={**REQUEST, field: value})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature_2m", float("nan")),
        ("temperature_2m", float("inf")),
        ("pm_last_7_days", [1, 2, 3, 4, 5, 6, float("nan")]),
    ],
)
def test_forecast_rejects_nan_and_infinity(field, value):
    client = TestClient(create_app(FakeModel()))
    body = json.dumps({**REQUEST, field: value})

    response = client.post(
        "/forecast", content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_example_request_is_valid_and_shown_in_docs():
    client = TestClient(create_app(FakeModel()))

    schema = client.get("/openapi.json").json()["components"]["schemas"]
    response = client.post("/forecast", json=EXAMPLE_REQUEST)

    assert schema["ForecastRequest"]["examples"] == [EXAMPLE_REQUEST]
    assert schema["ForecastResponse"]["examples"] == [
        {"date": "2025-01-16", "pm2_5": 15.3}
    ]
    assert response.status_code == 200


def test_forecast_with_a_real_forest_matches_the_training_row():
    dates = pd.date_range("2024-11-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    pm = pd.Series(rng.uniform(5, 60, len(dates)), index=dates)
    weather = pd.DataFrame(
        {name: rng.uniform(0, 100, len(dates)) for name in WEATHER_INPUTS},
        index=dates,
    )
    weather["pressure_msl"] = rng.uniform(990, 1040, len(dates))
    weather["wind_direction_10m"] = rng.uniform(0, 360, len(dates))
    dataset = build_dataset(weather, pm)
    model = train_model(dataset)
    day = dates[-1]
    request = {
        "date": day.date().isoformat(),
        "pm_last_7_days": pm.iloc[-8:-1].tolist(),
        **weather.loc[day].to_dict(),
    }

    response = TestClient(create_app(model)).post("/forecast", json=request)

    expected = model.predict(dataset.drop(columns="target").loc[[day]])[0]
    assert response.status_code == 200
    assert response.json()["pm2_5"] == round(expected, 1)
