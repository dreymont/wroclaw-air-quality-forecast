import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from aqforecast.modelling import (
    cross_validate,
    error_metrics,
    split_by_year,
    walk_forward_predictions,
    year_folds,
)


def make_line_dataset():
    dates = pd.date_range("2019-01-01", "2021-12-31", freq="D")
    x = np.arange(len(dates), dtype=float)
    dataset = pd.DataFrame({"x": x, "target": 2 * x + 1}, index=dates)
    dataset["pm_lag1"] = dataset["target"] - 1
    return dataset


def test_split_keeps_test_year_out_of_training():
    dates = pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-01", "2025-12-31"])
    dataset = pd.DataFrame({"target": [1.0, 2.0, 3.0, 4.0]}, index=dates)

    train, test = split_by_year(dataset, test_year=2025)

    assert train.index.year.max() == 2024
    assert test.index.year.unique().tolist() == [2025]
    assert len(train) + len(test) == len(dataset)


def test_split_rejects_a_missing_test_year():
    dates = pd.to_datetime(["2023-06-01", "2024-06-01"])
    dataset = pd.DataFrame({"target": [1.0, 2.0]}, index=dates)

    with pytest.raises(ValueError, match="2025"):
        split_by_year(dataset, test_year=2025)


def test_error_metrics():
    actual = pd.Series([10.0, 20.0, 30.0])
    predicted = pd.Series([12.0, 18.0, 36.0])

    result = error_metrics(actual, predicted)

    assert result["mae"] == pytest.approx(10 / 3)
    assert result["rmse"] == pytest.approx((44 / 3) ** 0.5)
    assert result["bias"] == pytest.approx(2.0)


def test_year_folds_always_check_on_a_later_year():
    dates = pd.date_range("2019-01-01", "2021-12-31", freq="D")
    dataset = pd.DataFrame({"target": 1.0}, index=dates)

    folds = year_folds(dataset)

    assert len(folds) == 2
    fit, valid = folds[0]
    assert fit.index.year.unique().tolist() == [2019]
    assert valid.index.year.unique().tolist() == [2020]
    fit, valid = folds[1]
    assert fit.index.year.unique().tolist() == [2019, 2020]
    assert valid.index.year.unique().tolist() == [2021]


def test_cross_validate_scores_baseline_and_models_per_year():
    dataset = make_line_dataset()
    results = cross_validate({"linear": LinearRegression()}, dataset, features=["x"])

    assert results["model"].tolist() == ["baseline", "linear", "baseline", "linear"]
    assert results["year"].tolist() == [2020, 2020, 2021, 2021]
    baseline = results[results["model"] == "baseline"]
    assert baseline["mae"].tolist() == pytest.approx([1.0, 1.0])
    assert baseline["bias"].tolist() == pytest.approx([-1.0, -1.0])
    linear = results[results["model"] == "linear"]
    assert linear["mae"].tolist() == pytest.approx([0.0, 0.0], abs=1e-6)


def test_walk_forward_predictions_one_row_per_validated_day():
    predictions = walk_forward_predictions(
        {"linear": LinearRegression()}, make_line_dataset(), features=["x"]
    )

    assert predictions.index.min() == pd.Timestamp("2020-01-01")
    assert predictions.index.max() == pd.Timestamp("2021-12-31")
    assert list(predictions.columns) == ["target", "baseline", "linear"]
    assert (predictions["baseline"] == predictions["target"] - 1).all()
    assert predictions["linear"].to_numpy() == pytest.approx(
        predictions["target"].to_numpy()
    )
