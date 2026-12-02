import pandas as pd

from aqforecast.final_model import train_model


def test_train_model_uses_all_inputs_except_target():
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    dataset = pd.DataFrame(
        {"a": range(30), "b": range(30), "target": range(30)}, index=dates, dtype=float
    )

    model = train_model(dataset)

    assert list(model.feature_names_in_) == ["a", "b"]
