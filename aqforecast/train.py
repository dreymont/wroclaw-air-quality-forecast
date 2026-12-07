"""Train the final model on all data and save it: python -m aqforecast.train"""

from pathlib import Path

import joblib
import pandas as pd

from aqforecast.features import build_dataset
from aqforecast.final_model import train_model
from aqforecast.paths import DAILY_PATH, MODEL_PATH, TARGET_PATH


def main() -> Path:
    weather = pd.read_parquet(DAILY_PATH)
    target = pd.read_parquet(TARGET_PATH)
    model = train_model(build_dataset(weather, target["pm2_5"]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return MODEL_PATH


if __name__ == "__main__":
    print(f"Saved {main()}")
