"""Train/test split, baseline and error metrics for the PM2.5 models."""

import pandas as pd
from sklearn.base import RegressorMixin, clone

BASELINE_COLUMN = "pm_lag1"


def split_by_year(
    dataset: pd.DataFrame, test_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows before `test_year`; test rows within it."""
    years = dataset.index.year
    if test_year not in years:
        raise ValueError(f"No rows for test year {test_year}")
    return dataset[years < test_year], dataset[years == test_year]


def error_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """MAE, RMSE and bias, with error defined as predicted minus actual."""
    errors = predicted - actual
    return {
        "mae": float(errors.abs().mean()),
        "rmse": float((errors**2).mean() ** 0.5),
        "bias": float(errors.mean()),
    }


def year_folds(train: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Walk-forward folds: learn on all earlier years, check on the next one."""
    years = train.index.year
    return [
        (train[years < valid_year], train[years == valid_year])
        for valid_year in sorted(years.unique())[1:]
    ]


def walk_forward_predictions(
    models: dict[str, RegressorMixin], train: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """One row per validated day: the target, the baseline and each model's prediction."""
    parts = []
    for fit, valid in year_folds(train):
        part = pd.DataFrame(
            {"target": valid["target"], "baseline": valid[BASELINE_COLUMN]}
        )
        for name, model in models.items():
            fitted = clone(model).fit(fit[features], fit["target"])
            part[name] = fitted.predict(valid[features])
        parts.append(part)
    return pd.concat(parts)


def cross_validate(
    models: dict[str, RegressorMixin], train: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Per-year MAE, RMSE and bias for the baseline and each model, using year folds."""
    predictions = walk_forward_predictions(models, train, features)
    rows = []
    for year, part in predictions.groupby(predictions.index.year):
        for name in ["baseline", *models]:
            rows.append(
                {
                    "model": name,
                    "year": int(year),
                    **error_metrics(part["target"], part[name]),
                }
            )
    return pd.DataFrame(rows)
