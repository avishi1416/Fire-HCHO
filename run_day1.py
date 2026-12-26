"""Day 1: reproduce the validation gap on real CPCB + satellite data.

First:  git clone --depth 1 https://github.com/SujayBhoi/Vayudrishti
Then:   python run_day1.py Vayudrishti
The repo has no licence file, so use its data for learning only and ask the
authors before you publish anything built on it.
"""
import sys
from pathlib import Path

import pandas as pd

from validate import compare

path = Path(sys.argv[1]) / "model_comparison_v3/data/model_dataset_clean101_daily.csv.gz"
df = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["aqi"])
df = df[df.date.dt.dayofyear % 3 == 0].reset_index(drop=True)  # every third day: faster
drop = {"station_id", "date", "aqi", "lat", "lon", "city", "split", "station_aqi_target_enc"}
features = [c for c in df.columns if c not in drop]
print(f"{len(df):,} station-days, {df.station_id.nunique()} stations, {len(features)} features")
print(compare(df, features, "aqi").to_string(index=False))
