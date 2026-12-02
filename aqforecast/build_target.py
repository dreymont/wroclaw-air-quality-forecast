"""Build daily PM2.5 and PM10 at the GIOŚ station: python -m aqforecast.build_target"""

from pathlib import Path

import pandas as pd

from aqforecast.gios import hourly_to_daily, read_station

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STATION = "DsWrocWybCon"
YEARS = range(2019, 2026)
POLLUTANTS = {"pm2_5": "PM25", "pm10": "PM10"}


def main(data_dir: Path = DATA_DIR) -> Path:
    daily = {}
    for column, file_code in POLLUTANTS.items():
        hourly = pd.concat(
            read_station(data_dir / f"{year}/{year}_{file_code}_1g.xlsx", STATION)
            for year in YEARS
        )
        daily[column] = hourly_to_daily(hourly)

    path = data_dir / "target_daily.csv"
    pd.DataFrame(daily).to_csv(path, index_label="time")
    return path


if __name__ == "__main__":
    print(f"Saved {main()}")
