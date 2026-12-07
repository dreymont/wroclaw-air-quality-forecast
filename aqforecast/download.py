"""Download Wrocław weather and air-quality history and save daily data to data/daily.parquet.

Usage: python -m aqforecast.download 2019-01-01 2025-12-31
"""

import argparse
from datetime import date
from pathlib import Path

from aqforecast.open_meteo import WROCLAW, fetch_air_quality, fetch_weather, to_daily
from aqforecast.paths import DAILY_PATH

OUTPUT = DAILY_PATH


def main(start: date, end: date) -> Path:
    weather = to_daily(fetch_weather(WROCLAW, start, end))
    air = to_daily(fetch_air_quality(WROCLAW, start, end))
    daily = weather.join(air, how="inner")
    OUTPUT.parent.mkdir(exist_ok=True)
    daily.to_parquet(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("start", type=date.fromisoformat, help="first day, YYYY-MM-DD")
    parser.add_argument("end", type=date.fromisoformat, help="last day, YYYY-MM-DD")
    args = parser.parse_args()
    print(f"Saved {main(args.start, args.end)}")
