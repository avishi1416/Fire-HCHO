# AQI and HCHO starter

Setup (Windows on Arm, Python 3.12 or newer):

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Run in this order:

1. `python cpcb_aqi.py` checks the AQI formula.
2. `python fire_hcho.py` checks the fire and HCHO test on made-up data with a known answer.
3. `git clone --depth 1 https://github.com/SujayBhoi/Vayudrishti`, then `python run_day1.py Vayudrishti` shows how accuracy falls in unseen regions, on real data.
4. `python gee_extract.py ...` pulls your own satellite data. See the notes at the top of the file. It has not been run yet, because it needs your Earth Engine account.

Fire data for step 2 with real values: GK2A late-afternoon detections at https://zenodo.org/records/20084790
