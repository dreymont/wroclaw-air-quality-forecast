"""Run the API with the trained model: uvicorn aqforecast.serve:app"""

from pathlib import Path

import joblib

from aqforecast.api import create_app
from aqforecast.forecast import Regressor
from aqforecast.train import MODEL_PATH


def load_model(path: Path = MODEL_PATH) -> Regressor:
    """The saved model, or a clear error if it has not been trained yet."""
    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. Run `python -m aqforecast.train` first."
        )
    return joblib.load(path)


app = create_app(load_model())
