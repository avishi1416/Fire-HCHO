"""India's National AQI (CPCB, 2014) from daily pollutant concentrations.

Units: ug/m3 for everything except CO, which is mg/m3.
PM2.5, PM10, NO2, SO2, NH3: 24-hour mean. O3, CO: highest 8-hour mean of the day.
"""
import numpy as np
import pandas as pd

INDEX = [0, 50, 100, 200, 300, 400, 500]
# Concentration at each index edge. The last edge (400 -> 500) is open-ended in
# the CPCB table, so it is extended by the width of the band before it.
BREAKS = {
    "pm25": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "no2": [0, 40, 80, 180, 280, 400, 520],
    "o3": [0, 50, 100, 168, 208, 748, 1288],
    "co": [0, 1, 2, 10, 17, 34, 51],
    "so2": [0, 40, 80, 380, 800, 1600, 2400],
    "nh3": [0, 200, 400, 800, 1200, 1800, 2400],
}


def sub_index(pollutant, conc):
    conc = np.asarray(conc, dtype=float)
    out = np.interp(conc, BREAKS[pollutant], INDEX)  # caps at 500
    return np.where(np.isnan(conc) | (conc < 0), np.nan, out)


def aqi(df):
    """AQI = worst sub-index. Needs 3+ pollutants, one of them PM2.5 or PM10."""
    subs = pd.DataFrame({p: sub_index(p, df[p]) for p in BREAKS if p in df}, index=df.index)
    pm = subs.reindex(columns=["pm25", "pm10"]).notna().any(axis=1)
    ok = (subs.notna().sum(axis=1) >= 3) & pm
    return subs.max(axis=1).where(ok).round()


if __name__ == "__main__":
    t = pd.DataFrame({"pm25": [30, 75, 250, 40], "pm10": [50, 90, 300, np.nan], "no2": [10, 20, 30, np.nan]})
    got = aqi(t).tolist()
    assert got[:3] == [50, 150, 400] and np.isnan(got[3]), got
    print("AQI checks passed:", got)
