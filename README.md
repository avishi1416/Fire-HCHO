# FireHCHO

Surface AQI and formaldehyde (HCHO) hotspots over India from satellite data, for ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement 3. Results and limits are in [REPORT.md](REPORT.md).

## Open the app

It reads saved files in `outputs/` and needs no internet:

    .venv\Scripts\python -m streamlit run app.py

The maps in the app need `outputs/*.feather`, which stay out of git. On a new computer, run the steps below first.

## Rebuild everything

    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python src\extract.py A        # then B, C and missing; needs an Earth Engine sign-in
    .venv\Scripts\python src\hotspots.py         # Objective 2
    .venv\Scripts\python src\features.py         # Objective 1
    .venv\Scripts\python src\train.py
    .venv\Scripts\python src\map_aqi.py
    .venv\Scripts\python -m pytest -q tests

Before `features.py`, save the CPCB file from the [AERO-INDIA repository](https://github.com/garlapatiharshita-jpg/AERO-INDIA) as `data/raw/cpcb/cpcb_2025.csv`. The GK2A files go in `data/raw/gk2a`.

The GRU trains on Colab with `notebooks/gru_colab.ipynb`: upload `data/processed/gru_input.npz` (written by `train.py`), put the resulting `gru_predictions.csv` in `outputs/`, and run `train.py` again.

`cpcb_aqi.py` (AQI formula), `fire_hcho.py` (late-fire test) and `validate.py` (region splits) are starter files that the code in `src/` uses. `gee_extract.py` and `run_day1.py` are starter files that are no longer needed.
