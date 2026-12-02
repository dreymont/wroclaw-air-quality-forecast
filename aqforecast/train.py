"""Train the final model on all data and save it: python -m aqforecast.train"""

from pathlib import Path

import joblib
import pandas as pd

from aqforecast.features import build_dataset
from aqforecast.final_model import train_model
from aqforecast.paths import DATA_DIR, MODEL_PATH


def main() -> Path:
    weather = pd.read_csv(
        DATA_DIR / "daily.csv", parse_dates=["time"], index_col="time"
    )
    target = pd.read_csv(
        DATA_DIR / "target_daily.csv", parse_dates=["time"], index_col="time"
    )
    model = train_model(build_dataset(weather, target["pm2_5"]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return MODEL_PATH


if __name__ == "__main__":
    print(f"Saved {main()}")
