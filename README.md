# FireHCHO

**Estimating air quality where India has no monitors, and finding where formaldehyde is high.**

FireHCHO uses satellite data and machine learning to map surface AQI over all of India. It also finds formaldehyde (HCHO) hotspots and measures how closely they are linked to fires. Built for the ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 3.

![India screen: Delhi in November 2025, estimated AQI 360 and HCHO 311 µmol/m²](docs/city.png)

### Live link: [avishi1416.github.io/Fire-HCHO](https://avishi1416.github.io/Fire-HCHO/)

[Full report](REPORT.md) · [Decisions and progress](PROGRESS.md) · [Run it](#run-it) · [Limits](#limits)

## Why it matters

- **Most of India is far from a monitor.** 61% of the country is more than 50 km from any of the 467 CPCB stations used here.
- **HCHO is easy to miss.** It is harmful and helps form ozone, but India's AQI does not include it.

FireHCHO can help pollution control boards see where to look closer or place a monitor. It also gives researchers seven years of HCHO hotspots, and gives people far from a station an estimate for their area.

## What it does

| | |
|---|---|
| **AQI maps** | Estimates PM2.5, PM10, NO₂, SO₂, CO and O₃ on a 25 km grid, then applies the CPCB AQI formula |
| **HCHO hotspots** | Finds hotspots with DBSCAN for 2019–2025 and compares them with fires, temperature and wind |
| **India screen** | A 3D map: click any place for its AQI, HCHO, pollutants and distance to the nearest station |
| **Live view** | AQI for the last 24 hours (CAMS model, not ours) and the latest ten days of HCHO |
| **Daily updates** | Fetches new HCHO every day and maps each new month once its satellite data is out |

| Live view | HCHO and fires in the burning season |
|---|---|
| ![Live AQI over India from the CAMS model](docs/live.png) | ![HCHO over India, October to November 2021](docs/burning-season.png) |

## Results

Every score comes from 2° regions that the model never saw in training.

| Model | AQI R | AQI mean absolute error |
|---|---|---|
| Baseline, monthly mean | 0.35 | 48.1 |
| **XGBoost** (makes the maps) | 0.59 | 40.0 |
| Random Forest | 0.59 | 40.1 |
| GRU + attention | 0.61 | 39.9 |

- **Honest testing changes the score.** With days split at random, XGBoost's AQI R² is 0.60. On unseen regions it is 0.24. We report the second.
- **The largest October–November hotspot** covers Punjab, Haryana, Delhi and western Uttar Pradesh.
- **HCHO is higher where there are more fires,** after controlling for temperature. The link is weak to moderate: 0.37 in March–May and 0.29 in October–November.
- **Fewer fires did not mean less HCHO.** In Punjab from 2021 to 2025 (October–November), VIIRS fires fell 97% and HCHO rose 1%.
- **One idea did not hold.** Late-afternoon fires seen by the GK2A satellite explained HCHO less well than same-day VIIRS fires.

## How it works

```mermaid
flowchart LR
  A[Sentinel-5P<br>MODIS · VIIRS<br>ERA5] --> B[Google Earth Engine<br>one 0.25° grid]
  C[CPCB stations 2025] --> D
  B --> D[Models tested on<br>unseen regions]
  D --> E[Six pollutants<br>→ CPCB AQI]
  B --> F[HCHO hotspots<br>fires and wind]
  E --> G[India screen<br>and app]
  F --> G
```

| Path | Contents |
|---|---|
| `src/extract.py` | Earth Engine downloads |
| `src/features.py`, `src/train.py`, `src/split_check.py` | Inputs, models and scores |
| `src/map_aqi.py`, `src/hotspots.py` | AQI maps, HCHO hotspots, and the fire and wind analysis |
| `src/update.py`, `web/` | Updates and the India screen |
| `app.py` | Streamlit app |
| `notebooks/gru_colab.ipynb` | GRU training on Colab |
| `outputs/`, `tests/` | Result tables and maps, and tests |

`cpcb_aqi.py` (AQI formula), `fire_hcho.py` (late-fire test) and `validate.py` (region splits) are starter files that `src/` uses. `gee_extract.py` and `run_day1.py` are starter files that are no longer needed.

## Run it

The data and trained models are not in this repository, so a new copy must build them first. The commands are for Windows.

**1. Set up**

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

- Sign in to Google Earth Engine and set `PROJECT` in `src/extract.py` to your own project.
- Save the CPCB file from the [AERO-INDIA repository](https://github.com/garlapatiharshita-jpg/AERO-INDIA) as `data/raw/cpcb/cpcb_2025.csv`.
- Put the [GK2A fire files](https://doi.org/10.5281/zenodo.20084790) in `data/raw/gk2a`.

**2. Build**

    .venv\Scripts\python src\extract.py A        # then B, C and missing
    .venv\Scripts\python src\hotspots.py
    .venv\Scripts\python src\features.py
    .venv\Scripts\python src\train.py
    .venv\Scripts\python src\map_aqi.py
    .venv\Scripts\python src\update.py
    .venv\Scripts\python -m pytest -q tests

The GRU is optional and trains on Colab: upload `data/processed/gru_input.npz` (written by `train.py`) to the notebook, put the resulting `gru_predictions.csv` in `outputs/`, and run `train.py` again.

**3. Open**

    .venv\Scripts\python -m streamlit run app.py

The India screen is also a single file, `outputs/firehcho_india.html`, which opens with a double-click. The monthly maps work offline. Live AQI needs internet and sends Open-Meteo only map coordinates.

**4. Keep it up to date**

    .venv\Scripts\python src\update.py             # latest HCHO and every new month
    .venv\Scripts\python src\update.py schedule    # lets Windows do that every day at 11:00, and update the live link
    .venv\Scripts\python src\update.py publish     # updates the live link now

A month is usually ready about two months later, because the VIIRS fire data is slowest. After 120 days it is mapped without the late source, and the screen says so. Each month costs about 4 Earth Engine compute-hours. The live link is GitHub Pages serving the `gh-pages` branch, which holds only the newest India screen. To stop the updates, delete "FireHCHO update" in Windows Task Scheduler.

## Limits

- **Not for health warnings.** The maps read about 24 AQI points low on average and miss most days above 200.
- **SO₂ could not be predicted reliably.** It counts towards the AQI but is not shown alone.
- **2026 maps are unchecked.** They use the model trained on 2025 and have not been compared with 2026 CPCB readings.
- **Live AQI is a separate model** (CAMS, about 45 km), not ours and not a station reading.
- **Correlation is not cause.** The results do not prove that fires caused a hotspot.

More detail is in [REPORT.md](REPORT.md#limits).

## Data and credits

- **Ground data:** CPCB, through the AERO-INDIA repository, which has no licence. Ask its owner before reusing that data.
- **Satellite and weather data:** Copernicus Sentinel-5P, ERA5 and CAMS; NASA MODIS and VIIRS.
- **Late-afternoon fires:** Jethva, [GK2A fire data](https://doi.org/10.5281/zenodo.20084790) (CC BY 4.0).
- **Live AQI:** [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0). Its free service is for non-commercial use only.
- **Maps:** FAO GAUL, Natural Earth and GeoNames.

Papers are cited in [REPORT.md](REPORT.md#credits).
