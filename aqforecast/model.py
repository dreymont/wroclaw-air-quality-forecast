"""The chosen model: a tuned random forest (see notebooks/03_models.ipynb)."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

TARGET = "target"

FOREST_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 5,
    "max_features": 0.4989651034968873,
    "random_state": 42,
    "n_jobs": -1,
}


def train_model(dataset: pd.DataFrame) -> RandomForestRegressor:
    """Train the forest on every column except the target."""
    inputs = dataset.drop(columns=TARGET)
    return RandomForestRegressor(**FOREST_PARAMS).fit(inputs, dataset[TARGET])
