"""India AQI maps for 2025: 12 monthly means and one severe November day.

  python src/map_aqi.py    trains XGBoost on all stations, predicts every cell and day
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import POLLUTANTS, PROC, TREE  # noqa: E402
from train import OUT, aqi, xgb  # noqa: E402

BANDS = [0, 50, 100, 200, 300, 400, 500]
NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very poor", "Severe"]
COLOURS = ["#00b050", "#92d050", "#ffff00", "#ff9900", "#ff0000", "#c00000"]  # CPCB's own


def draw(d, stations, title, path):
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    g = d.pivot(index="lat", columns="lon", values="aqi")
    cmap = matplotlib.colors.ListedColormap(COLOURS)
    im = ax.pcolormesh(g.columns, g.index, g, cmap=cmap, norm=matplotlib.colors.BoundaryNorm(BANDS, 6))
    ax.scatter(stations.lon, stations.lat, s=3, c="#191919", linewidths=0)
    bar = fig.colorbar(im, ax=ax, shrink=0.7, ticks=[(a + b) / 2 for a, b in zip(BANDS, BANDS[1:])])
    bar.ax.set_yticklabels([f"{n} ({a + 1 if a else 0}–{b})" for n, a, b in zip(NAMES, BANDS, BANDS[1:])])
    ax.set_title(title + "\nDots are CPCB stations; accuracy is lower far from them", loc="left", fontsize=10)
    ax.set_aspect(1.08)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    s = pd.read_feather(PROC / "stations.feather")
    g = pd.read_feather(PROC / "grid_features.feather")
    grid = pd.read_feather(PROC / "grid.feather")
    g = g.merge(grid[grid.india][["lat", "lon"]], on=["lat", "lon"])
    X = g[TREE].to_numpy("float32")
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    out = g[["date", "lat", "lon"]].copy()
    for p in POLLUTANTS:
        t = s[s[p].notna()]
        m = xgb().fit(t[TREE].to_numpy("float32"), np.log1p(t[p].to_numpy()))
        m.save_model(OUT / "models" / f"xgb_{p}.json")
        out[p] = np.expm1(m.predict(X)).clip(0)
        print(p, flush=True)
    out["aqi"] = aqi(out[POLLUTANTS])
    out.to_feather(PROC / "aqi_daily.feather")

    nov = s[s.date.dt.month == 11].dropna(subset=["aqi"]).groupby("date").aqi.agg(severe=lambda a: (a > 400).mean(), median="median")
    day = nov.severe.idxmax()  # largest share of stations in the Severe band
    month = out.assign(month=out.date.dt.month).groupby(["month", "lat", "lon"], as_index=False)[["aqi", *POLLUTANTS]].mean()
    month.drop(columns="so2").to_feather(OUT / "aqi_monthly.feather")  # SO2 is not reliable enough to map
    one = out[out.date == day]
    one.drop(columns="so2").to_feather(OUT / "aqi_severe_day.feather")
    st = s.groupby("station_id")[["lat", "lon"]].first()
    st.reset_index().to_csv(OUT / "stations_used.csv", index=False)
    for m, d in month.groupby("month"):
        draw(d, st, f"Mean predicted AQI, {pd.Timestamp(2025, m, 1):%B %Y}", OUT / f"aqi_2025-{m:02d}.png")
    draw(one, st, f"Predicted AQI, {day:%d %B %Y} ({nov.severe[day]:.0%} of stations measured Severe)", OUT / "aqi_severe_day.png")
    month.groupby("month").aqi.describe().round(1).to_csv(OUT / "aqi_monthly_summary.csv")
    obs = s[s.date == day].dropna(subset=["aqi"])
    pd.DataFrame([{"date": day.date(), "stations": len(obs), "observed_median_aqi": obs.aqi.median(), "share_severe": nov.severe[day],
                   "predicted_median_aqi_india_cells": one.aqi.median(), "predicted_max_aqi": one.aqi.max()}]).round(3).to_csv(OUT / "severe_day.csv", index=False)


if __name__ == "__main__":
    main()
