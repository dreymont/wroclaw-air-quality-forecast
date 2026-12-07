# Wrocław Air Quality Forecast

[![tests](https://github.com/dreymont/wroclaw-air-quality-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/dreymont/wroclaw-air-quality-forecast/actions/workflows/tests.yml)

This project forecasts tomorrow's daily mean PM2.5 at one measuring station in Wrocław. It uses the last 7 days of PM2.5, the calendar and the weather. The target is real measurements from GIOŚ (the Polish Chief Inspectorate of Environmental Protection). Weather comes from Open-Meteo. I compare a "same as yesterday" baseline with linear regression, a random forest and LightGBM, validate them year by year, and test whether the differences are real. The chosen model (a random forest) is served by a small FastAPI app in Docker.

**Headline result.** In validation on 2020–2024 the random forest is clearly better than "same as yesterday": MAE (mean absolute error) 4.08 vs 5.37 µg/m³, and the difference is significant. On the 2025 test year it is only slightly better: MAE 3.44 vs 3.61 µg/m³. That difference is not significant (Diebold–Mariano p = 0.45). In 2025 the forest also overpredicted winter PM2.5.

## Data

| Source | What | Used as |
| --- | --- | --- |
| [GIOŚ measurement archive](https://powietrze.gios.gov.pl/pjp/archives) | hourly PM2.5 and PM10 at station DsWrocWybCon, 2019–2025 | target |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | hourly temperature, humidity, precipitation, wind speed and direction, pressure, cloud cover | inputs |
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | hourly modelled PM2.5, PM10, NO2 (CAMS) | comparison only |

**Station.** DsWrocWybCon (Wrocław, wyb. Conrada-Korzeniowskiego, international code PL0194A) is an urban background station, running since 2005 (according to the GIOŚ station metadata). In the GIOŚ files for 2019–2025 it is the only Wrocław station with both hourly PM2.5 and hourly PM10. A second station, DsWrocAlWisn, has hourly PM2.5 only.

**Daily values.** GIOŚ labels each hour by its end, in CET (UTC+1) all year. I shift every hour back by one hour and average by day. A day counts only if at least 18 of its 24 hours are present, as in EU Directive 2008/50/EC. Weather uses the same day boundaries. Precipitation is a daily sum, wind direction is a circular mean, and all other values are daily means. Missing hours are at most 2.1% per year for PM2.5. 22 of 2557 days have no PM2.5 value.

**Why CAMS is not used as an input.** CAMS follows the station closely (Spearman 0.91, MAE 3.4 µg/m³). But it is a reanalysis, computed after the fact, so it would not be available when making a real forecast. Using it would leak information.

**Attribution.** Data: GIOŚ (Główny Inspektorat Ochrony Środowiska), [Open-Meteo](https://open-meteo.com/).
- Open-Meteo: non-commercial use, source attribution required (CAMS ENSEMBLE, Open-Meteo).
- GIOŚ: I have not checked the reuse terms. Please read them before reusing the data.

## How to reproduce

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                                      # makes aqforecast importable from notebooks/

python -m aqforecast.download 2019-01-01 2025-12-31   # weather + CAMS -> data/daily.parquet
```

GIOŚ data must be downloaded by hand:

1. Open the GIOŚ measurement archive (see the link in the Data table) and download the yearly archives for 2019 to 2025.
2. From each year, take the hourly PM2.5 and PM10 files and place them like this:

```
data/2019/2019_PM25_1g.xlsx
data/2019/2019_PM10_1g.xlsx
...
data/2025/2025_PM25_1g.xlsx
data/2025/2025_PM10_1g.xlsx
```

3. Notebook `00_data_sources` also reads the station list `data/Metadane oraz kody stacji i stanowisk pomiarowych.xlsx` from the same archive. The scripts do not need it.

Then:

```bash
python -m aqforecast.build_target   # GIOŚ files -> data/target_daily.parquet
python -m aqforecast.train          # trains on 2019–2025 -> models/forest.joblib
pytest
```

Note that the notebooks then use the Parquet files in `data/`. The files in `data/` are not committed.

**Open-Meteo data can change.** Historical data can be revised, so a later download may give slightly different numbers. The results below use weather data downloaded on 27 November 2026.

## Method

- **Features (12).**
  - PM2.5 history: yesterday's value (`pm_lag1`) and the mean of the last 7 days (`pm_mean7`). Both are computed by calendar day, so a missing day stays missing.
  - Calendar: month and a heating-season flag (November–March).
  - Weather on the forecast day: temperature, humidity, precipitation, wind speed, pressure, cloud cover, and wind direction as sine and cosine.
  - A test checks that no input for day D uses PM2.5 from day D or later.
- **Data split.** 2019–2024 (2123 days) for learning and model choice. 2025 (321 days) is the test year, used once at the end.
- **Validation.** Walk-forward by year: learn on all earlier years, check on the next one. That gives 5 folds, 2020–2024.
- **Models.** Baseline ("same as yesterday"), linear regression, random forest and LightGBM.
- **Tuning.** Optuna: 50 trials for LightGBM and 30 for the random forest, minimising the mean MAE over the 5 folds.
- **Statistics.**
  - Diebold–Mariano test on absolute errors, with a Newey–West variance (7 lags), because errors on neighbouring days are related. Wilcoxon is shown for comparison.
  - 95% intervals for MAE from a block bootstrap with 7-day blocks.
- **Explainability.** SHAP values for the random forest on 2025.

The random forest was chosen over LightGBM because their accuracy is statistically the same, and the forest changed less with tuning.

## Results

**Validation 2020–2024** (tuned models, mean over 5 folds, µg/m³):

| Model | MAE | RMSE | Bias |
| --- | --- | --- | --- |
| Baseline (same as yesterday) | 5.37 | 9.24 | −0.01 |
| Linear regression | 5.07 | 7.31 | +1.31 |
| Random forest | 4.08 | 6.51 | +0.96 |
| LightGBM | 4.04 | 6.46 | +1.03 |

- Random forest and LightGBM beat the baseline in every fold (Diebold–Mariano statistic 8.7 and 7.7, p < 0.0001).
- The forest and LightGBM are not significantly different (p = 0.60; Wilcoxon p = 0.16).
- The tuned scores are slightly optimistic, because they are the best of many trials on the same folds.

**Test year 2025** (forest trained on 2019–2024, µg/m³):

| Model | MAE (95% interval) | RMSE | Bias |
| --- | --- | --- | --- |
| Baseline | 3.61 (2.80–4.33) | 5.65 | −0.01 |
| Random forest | 3.44 (2.69–4.22) | 5.35 | +2.20 |

Diebold–Mariano: statistic 0.75, p = 0.45. The forest is not significantly better than the baseline in 2025.

**Winter bias in 2025.**
- From November to March the forest overpredicted by 3.5 to 5.4 µg/m³ in every month. From April to October the monthly bias was between −0.5 and +1.3.
- The 2025 yearly mean PM2.5 (15.9) is similar to earlier years (13.7–18.5). So the problem is not a cleaner year overall: winter weather led to less PM2.5 in 2025 than the model expected.

**SHAP (2025).**
- Mean absolute contributions: yesterday's PM2.5 3.7, wind speed 1.9, temperature 1.8, wind direction (sine) 1.6 µg/m³.
- The directions make physical sense. High PM2.5 yesterday, calm wind and cold weather push the forecast up.
- The SHAP beeswarm chart shows that easterly winds push the forecast up and westerly winds push it down. Why is not known; one possible reason is continental air from the east, but that is only a hypothesis.
- In winter 2025 the forest predicted 26.5 µg/m³ on average against a real 22.0 µg/m³, and a training average of 16.4. About half of the extra +10.1 comes from recent PM2.5 (+4.5) and about half from season and weather (+4.7). This supports, but does not prove, that the learned "cold, calm winter → smog" pattern was too strong for 2025.

## Limitations

- **Weather on the forecast day is actual weather, not a forecast.** A real forecast would use a weather forecast with its own errors, so real performance would be somewhat worse.
- **2025 behaved differently.** Winter PM2.5 was lower than the weather suggested. This is consistent with, but not proof of, Wrocław's ban on unclassified and lowest-class stoves, in force since 1 July 2024.
- **One station, PM2.5 only.** The results may not hold for other parts of Wrocław or for PM10.
- **2025 was chosen as the test year after looking at its statistics** in the exploratory notebook, a mild form of peeking. No model was trained, tuned or chosen using 2025.
- **The committed model is trained on all data, 2019–2025.** It is not the model tested on 2025; that one was trained on 2019–2024.
- **The committed model is tied to the pinned library versions.** `models/forest.joblib` may not load with other scikit-learn versions. Retrain it with `python -m aqforecast.train` after upgrading.

## Run the API with Docker

The image uses the committed `models/forest.joblib`.

```bash
docker build -t wroclaw-aq .
docker run -p 8000:8000 wroclaw-aq
```

Open http://localhost:8000/docs for the interactive documentation, with units for every field and an example.

Example request. `pm_last_7_days` is the daily mean PM2.5 at DsWrocWybCon, oldest first: the last item is the day before `date`. Weather values are daily values for `date`. Wind speed is in km/h.

```bash
curl -X POST http://localhost:8000/forecast \
  -H "content-type: application/json" \
  -d '{"date": "2025-01-16",
       "pm_last_7_days": [11.5, 8.1, 8.5, 7.4, 11.6, 21.4, 10.9],
       "temperature_2m": 1.4, "relative_humidity_2m": 83.0, "precipitation": 0.4,
       "wind_speed_10m": 12.7, "pressure_msl": 1016.8, "cloud_cover": 84.0,
       "wind_direction_10m": 235.0}'
```

Response:

```json
{"date": "2025-01-16", "pm2_5": 15.3}
```

Unrealistic values (for example negative PM2.5, humidity above 100, NaN) return HTTP 422.

## Project layout

```
aqforecast/          Python package
  open_meteo.py      download weather and CAMS from Open-Meteo
  download.py        script: save data/daily.parquet
  gios.py            read GIOŚ hourly files, daily means (pandas, with a DuckDB SQL cross-check)
  build_target.py    script: save data/target_daily.parquet
  hours.py           shared day boundaries
  features.py        lag, calendar and weather features
  modelling.py       year split, walk-forward folds, metrics
  significance.py    Diebold–Mariano test, block bootstrap
  final_model.py     settings of the chosen random forest
  train.py           script: train and save models/forest.joblib
  forecast.py        model inputs for one forecast day
  api.py             FastAPI app
  serve.py           loads the model and starts the app
  paths.py           project folders and data files
tests/               pytest tests
notebooks/           00 data sources, 01 exploratory analysis, 02 features, 03 models
models/              trained model (committed)
data/                downloaded data (not committed)
Dockerfile           API image (uses requirements-api.txt)
.github/workflows/   tests and ruff on every push
```

## Next steps

- Use real weather forecasts as inputs, for example from the Open-Meteo Previous Runs API, to measure true forecast performance.
- Retrain regularly as new data arrives, and watch for drift like in winter 2025.
- Add PM10 as a second target.


## Data formats and a SQL cross-check

**Parquet.** The project stores its data files as Parquet instead of CSV. Parquet keeps column types (dates stay dates), is compressed, and can read single columns. I measured both formats:

| File | CSV / Excel | Parquet |
| --- | --- | --- |
| Model dataset (2,444 rows × 13 columns) | 462 KB, read in 2.5 ms | 204 KB, read in 3.2 ms |
| Hourly GIOŚ PM2.5, all stations, 2025 | 4,708 KB (Excel), read in about 3.5 s | 1,422 KB, read in 7.7 ms |

For the small dataset Parquet is smaller but not faster, because fixed overhead dominates. For the hourly GIOŚ file it is 70% smaller and about 450 times faster to read than Excel. The measurements are in `notebooks/02_features.ipynb`.

**DuckDB.** The hourly-to-daily aggregation of GIOŚ data is written twice: in pandas (`hourly_to_daily`, used by the pipeline) and in SQL with DuckDB (`hourly_to_daily_sql`). Tests check that both return identical daily series (same days, values, name and frequency), including the hour ending at midnight, days with fewer than 18 valid hours, and a day with no hourly rows at all, which both return as missing. The SQL version supports only timezone-naive timestamps and raises an error otherwise. Two independent implementations that must agree make a bug in either one visible.
