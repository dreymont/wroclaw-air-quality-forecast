"""Project folders and files shared by the scripts and the API."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DAILY_PATH = DATA_DIR / "daily.parquet"
TARGET_PATH = DATA_DIR / "target_daily.parquet"
MODEL_PATH = PROJECT_DIR / "models" / "forest.joblib"
