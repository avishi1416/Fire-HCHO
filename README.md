# FireHCHO

Surface AQI and formaldehyde (HCHO) hotspots over India from satellite data, for ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 3. Results and limits are in [REPORT.md](REPORT.md).

## Open the app

It reads saved files in `outputs/`:

    .venv\Scripts\python -m streamlit run app.py

The first page is the India screen: AQI from green to red on a blue background, live or by month and year. Click a city or any spot, or search, for its AQI, HCHO, pollutants and fires. The same screen is one file, `outputs/firehcho_india.html`, which opens with a double-click. The monthly maps work offline. The live AQI needs internet: it comes from the CAMS model through [Open-Meteo](https://open-meteo.com), whose free service is for non-commercial use only, and the page sends it only map coordinates. The live HCHO map is the mean of the latest ten days of Sentinel-5P data.

The maps in the app need `outputs/*.feather`, which stay out of git. On a new computer, run the steps below first.

## Updates

    .venv\Scripts\python src\update.py             # fetches the latest HCHO and maps every new month, for any year after 2025
    .venv\Scripts\python src\update.py schedule    # lets Windows do that every day at 11:00

A month is mapped once all its satellite and weather data is out, usually about two months later because the VIIRS fire data is slowest. If a product stops, the month is mapped without it after 120 days and the screen says so. A month costs about 4 of the 150 free Earth Engine hours. If the hours run out, the next run carries on. Scheduled runs write to `outputs/update.log`. To stop them, delete "FireHCHO update" in Windows Task Scheduler.

Later years use the model trained on 2025. To check them, compare them with CPCB readings for those years.

## Rebuild everything

    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python src\extract.py A        # then B, C and missing; needs an Earth Engine sign-in
    .venv\Scripts\python src\hotspots.py         # Objective 2
    .venv\Scripts\python src\features.py         # Objective 1
    .venv\Scripts\python src\train.py
    .venv\Scripts\python src\map_aqi.py
    .venv\Scripts\python src\update.py
    .venv\Scripts\python -m pytest -q tests

Before `features.py`, save the CPCB file from the [AERO-INDIA repository](https://github.com/garlapatiharshita-jpg/AERO-INDIA) as `data/raw/cpcb/cpcb_2025.csv`. The GK2A files go in `data/raw/gk2a`.

The GRU trains on Colab with `notebooks/gru_colab.ipynb`: upload `data/processed/gru_input.npz` (written by `train.py`), put the resulting `gru_predictions.csv` in `outputs/`, and run `train.py` again.

`cpcb_aqi.py` (AQI formula), `fire_hcho.py` (late-fire test) and `validate.py` (region splits) are starter files that the code in `src/` uses. `gee_extract.py` and `run_day1.py` are starter files that are no longer needed.
