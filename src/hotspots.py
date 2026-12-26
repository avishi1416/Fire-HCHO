"""Objective 2: seasonal HCHO maps, DBSCAN hotspots, source regions, fires, wind, late-fire check.

  python src/hotspots.py    needs sets A, B and C on disk; writes tables and maps to outputs/
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from features import cube, upwind_score  # noqa: E402
from fire_hcho import fire_link, hcho_anomaly  # noqa: E402

PROC, OUT = ROOT / "data/processed", ROOT / "outputs"
SEASONS = {"March-May": (3, 4, 5), "October-November": (10, 11)}
REGIONS = {
    "Indo-Gangetic Plain": ["Punjab", "Haryana", "Delhi", "Chandigarh", "Uttar Pradesh", "Bihar", "West Bengal"],
    "Central India": ["Madhya Pradesh", "Chhattisgarh"],
    "Northeast": ["Assam", "Arunachal Pradesh", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura", "Sikkim"],
    "Eastern plateau": ["Jharkhand", "Orissa"],
    "West": ["Rajasthan", "Gujarat", "Maharashtra", "Goa", "Dadra and Nagar Haveli", "Daman and Diu"],
    "South": ["Andhra Pradesh", "Karnataka", "Kerala", "Tamil Nadu", "Puducherry", "Lakshadweep", "Andaman and Nicobar"],
    "Himalaya": ["Jammu and Kashmir", "Himachal Pradesh", "Uttarakhand", "Aksai Chin"],
}
REGION = {s: r for r, ss in REGIONS.items() for s in ss}
# Fixed before any comparison with fires, as the plan requires.
TOP_SHARE, EPS, MIN_CELLS = 0.05, 0.4, 4


def load(which):
    d = pd.concat([pd.read_feather(p) for p in sorted((PROC / f"set{which}").glob("*.feather"))], ignore_index=True)
    grid = pd.read_feather(PROC / "grid.feather")
    grid["region"] = grid.state.map(REGION)
    return d.merge(grid[["lat", "lon", "india", "state", "region"]], on=["lat", "lon"])


def season_of(dates):
    return dates.dt.month.map({m: s for s, ms in SEASONS.items() for m in ms})


def hotspots(b):
    """Mean map per season, cells in the top 5%, and their DBSCAN cluster (-1 is no hotspot)."""
    cells = b.groupby(["season", "lat", "lon", "state", "region"], as_index=False)[["hcho", "viirs", "modis", "temp_c"]].mean()
    cells["high"], cells["cluster"] = False, -1
    for s, d in cells.groupby("season"):
        d = d.dropna(subset=["hcho"])
        high = d[d.hcho >= d.hcho.quantile(1 - TOP_SHARE)]
        cells.loc[high.index, "high"] = True
        cells.loc[high.index, "cluster"] = DBSCAN(eps=EPS, min_samples=MIN_CELLS).fit_predict(high[["lat", "lon"]])
    return cells


def source_regions(cells):
    rows = []
    for (s, k), d in cells[cells.cluster >= 0].groupby(["season", "cluster"]):
        rest = cells[(cells.season == s) & ~cells.high]
        rows.append({"season": s, "cluster": k, "main_region": d.region.mode()[0], "states": ", ".join(d.state.value_counts().index),
                     "cells": len(d), "lat": d.lat.mean(), "lon": d.lon.mean(), "hcho_umol_m2": d.hcho.mean() * 1e6,
                     "viirs_fires_per_cell_day": d.viirs.mean(), "modis_fires_per_cell_day": d.modis.mean(),
                     "times_viirs_of_other_cells": d.viirs.mean() / rest.viirs.mean(), "temp_c": d.temp_c.mean()})
    return pd.DataFrame(rows).sort_values(["season", "cells"], ascending=[True, False]).round(3)


def region_summary(cells):
    """Mean HCHO and fires of every region, with or without a hotspot."""
    g = cells.assign(hot=cells.cluster >= 0).groupby(["season", "region"], as_index=False)
    t = g.agg(cells=("hcho", "size"), hotspot_cells=("hot", "sum"), high_cells=("high", "sum"), hcho_umol_m2=("hcho", "mean"),
              viirs=("viirs", "mean"), modis=("modis", "mean"), temp_c=("temp_c", "mean"))
    return t.assign(hcho_umol_m2=t.hcho_umol_m2 * 1e6).round(3)


def ranks(d, cols):
    return d[cols].rank().to_numpy()


def partial(m):
    """Pearson of columns 0 and 1 of a rank matrix, controlling for the rest."""
    c = np.linalg.pinv(np.corrcoef(m.T))
    return -c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])


def spearman(d, fire, block, n_boot=300, seed=0):
    """Spearman of HCHO with fires, raw and controlling for temperature; intervals resample whole blocks of time."""
    d = d.dropna(subset=["hcho", fire, "temp_c"])
    if len(d) < 50 or d[fire].nunique() < 3 or d[block].nunique() < 5:
        return {"n": len(d), "r": np.nan, "r_temp_controlled": np.nan, "low": np.nan, "high": np.nan}
    m = ranks(d, ["hcho", fire, "temp_c"])
    groups = list(pd.Series(range(len(d))).groupby(d[block].to_numpy()).indices.values())
    rng = np.random.default_rng(seed)
    boot = [partial(m[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]) for _ in range(n_boot)]
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return {"n": len(d), "r": np.corrcoef(m[:, 0], m[:, 1])[0, 1], "r_temp_controlled": partial(m), "low": lo, "high": hi}


def by_region(d, tests, block):
    rows = []
    for s, ds in d.groupby("season"):
        for r in ["All India", *REGIONS]:
            dr = ds if r == "All India" else ds[ds.region == r]
            rows += [{"season": s, "region": r, "fires": f, **spearman(dr, f, block)} for f in tests]
    return pd.DataFrame(rows).round(3)


def transport():
    """Daily 2025: is HCHO higher where the upwind fire score is higher?"""
    a = load("A").sort_values(["date", "lat", "lon"], ascending=[True, False, True], ignore_index=True)
    fires, _, lats, lons = cube(a, "viirs")
    u, v = cube(a, "u10")[0], cube(a, "v10")[0]
    a["upwind_fire"] = upwind_score(fires, u, v, lats, lons).ravel()
    a["reverse_wind"] = upwind_score(fires, u, v, lats, lons, reverse=True).ravel()
    a["season"] = season_of(a.date)
    prev = np.full_like(fires, np.nan)
    prev[1:] = fires[:-1]
    a["no_local"] = (a.viirs == 0) & (prev.ravel() == 0)
    a = a[a.india & a.season.notna()]
    a["day"] = a.date.dt.strftime("%m-%d")
    every = by_region(a, ["upwind_fire", "reverse_wind"], "day").assign(cells="all")
    # Cells without fires of their own on either day: any link must come from elsewhere.
    clear = by_region(a[a.no_local], ["upwind_fire", "reverse_wind"], "day").assign(cells="no local fires")
    levels = []
    for s, d in a.dropna(subset=["hcho", "upwind_fire"]).groupby("season"):
        some = d.upwind_fire > 0.01
        q = pd.qcut(d.upwind_fire[some], 3, labels=["low third", "middle third", "high third"]).astype(str)
        g = d.assign(level=q.reindex(d.index).fillna("about none")).groupby("level")
        levels.append(pd.DataFrame({"season": s, "hcho_umol_m2": g.hcho.mean() * 1e6, "temp_c": g.temp_c.mean(), "cell_days": g.size()}).reset_index())
    return pd.concat([every, clear], ignore_index=True), pd.concat(levels, ignore_index=True).round(2)


def gk2a():
    """GK2A detections per cell and day, confidence 2 and 3 as its README recommends. Hours are IST."""
    parts = []
    for f in sorted((ROOT / "data/raw/gk2a").glob("*.txt")):
        parts.append(pd.read_csv(f, skiprows=11, sep=r"\s+", header=None, usecols=[0, 1, 2, 3, 5, 6, 10],
                                 names=["year", "month", "day", "hour", "mi", "lon", "lat", "x", "y", "z", "conf"]))
    g = pd.concat(parts, ignore_index=True)
    g["date"] = pd.to_datetime(g[["year", "month", "day"]])
    recorded = g.date.unique()
    g = g[g.conf >= 2]
    g["lat"], g["lon"] = (g.lat / 0.25).round() * 0.25, (g.lon / 0.25).round() * 0.25
    late = g.hour >= 14
    out = pd.DataFrame({"gk2a": g.groupby(["date", "lat", "lon"]).size(), "gk2a_after14": g[late].groupby(["date", "lat", "lon"]).size()})
    return out.fillna(0).reset_index(), recorded


def late_fire():
    c = load("C")
    c = c[c.state.isin(["Punjab", "Haryana"])]
    g, recorded = gk2a()
    c = c.merge(g, on=["date", "lat", "lon"], how="left")
    ok = c.date.isin(recorded)  # a day without a single record may be an outage, so it stays missing
    for k in ("gk2a", "gk2a_after14"):
        c[k] = c[k].fillna(0).where(ok)
    c["cell"] = c.lat.astype(str) + "_" + c.lon.astype(str)
    fires = ("viirs", "modis", "gk2a", "gk2a_after14")
    cols = ("viirs", "modis", "viirs_prev", "modis_prev", "gk2a_prev", "gk2a_after14_prev", "gk2a_after14")
    an = hcho_anomaly(c, fires)
    whole = fire_link(an, cols=cols, against="viirs").assign(years="2019-2025")
    placebo = fire_link(an, cols=cols, against="gk2a_after14").assign(years="2019-2025")
    years = [fire_link(d, cols=cols, against="viirs", n_boot=200).assign(years=str(y)) for y, d in an.groupby(an.date.dt.year)]
    keep = ["years", "fire source", "minus gk2a_after14", "diff_low", "diff_high"]
    return pd.concat([whole, *years], ignore_index=True), placebo[keep], an


def series(b):
    s = b.groupby(["date", "region"], as_index=False).agg(hcho=("hcho", "mean"), viirs=("viirs", "mean"), modis=("modis", "mean"), cells=("lat", "size"))
    s["hcho_umol_m2"] = s.pop("hcho") * 1e6
    return s


def draw(cells, table):
    for s, d in cells.groupby("season"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
        g = d.pivot(index="lat", columns="lon", values="hcho") * 1e6
        im = axes[0].pcolormesh(g.columns, g.index, g, cmap=blues(), vmin=np.nanquantile(g, 0.02), vmax=np.nanquantile(g, 0.98))
        fig.colorbar(im, ax=axes[0], shrink=0.7, label="HCHO column (µmol/m²)")
        axes[0].set_title("Mean HCHO, 2019–2025; outlined cells are hotspots", loc="left", fontsize=10)
        hot = d.assign(hot=(d.cluster >= 0).astype(float)).pivot(index="lat", columns="lon", values="hot").reindex_like(g).fillna(0)
        f = d.pivot(index="lat", columns="lon", values="viirs")
        im = axes[1].pcolormesh(f.columns, f.index, f, cmap=blues(ORANGES), vmin=0, vmax=np.nanquantile(f, 0.98))
        fig.colorbar(im, ax=axes[1], shrink=0.7, label="VIIRS fire pixels per cell per day")
        axes[1].set_title("Mean VIIRS fires, same outlines", loc="left", fontsize=10)
        for ax in axes:
            ax.contour(hot.columns, hot.index, hot, levels=[0.5], colors="#191919", linewidths=1)
            for r in table[table.season == s].head(5).itertuples():
                ax.annotate(str(r.cluster + 1), (r.lon, r.lat), xytext=(0, 0 if r.cells > 20 else 14), textcoords="offset points", fontsize=9, ha="center", va="center",
                            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#191919", "lw": 0.5})
            ax.set_aspect(1.08)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{s}: HCHO hotspots and fires", x=0.01, ha="left", fontsize=13)
        fig.savefig(OUT / f"hcho_{s.lower()}.png", dpi=130)
        plt.close(fig)


BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ORANGES = ["#fdf0e8", "#f9b591", "#f47230", "#a8430f", "#5c2204"]


def blues(steps=BLUES):
    c = matplotlib.colors.LinearSegmentedColormap.from_list("seq", steps)
    c.set_bad("#efefef")
    return c


def main():
    OUT.mkdir(exist_ok=True)
    b = load("B")
    b = b[b.india]
    b["season"] = season_of(b.date)
    b["ym"] = b.date.dt.strftime("%Y-%m")
    cells = hotspots(b)
    cells.to_feather(OUT / "hcho_cells.feather")
    table = source_regions(cells)
    table.to_csv(OUT / "hotspots.csv", index=False)
    region_summary(cells).to_csv(OUT / "region_summary.csv", index=False)
    by_region(b, ["viirs", "modis"], "ym").to_csv(OUT / "fire_correlation.csv", index=False)
    series(b).to_csv(OUT / "region_series.csv", index=False)
    draw(cells, table)
    link, placebo, _ = late_fire()
    link.to_csv(OUT / "late_fire_check.csv", index=False)
    placebo.to_csv(OUT / "late_fire_placebo.csv", index=False)
    corr, levels = transport()
    corr.to_csv(OUT / "transport.csv", index=False)
    levels.to_csv(OUT / "transport_levels.csv", index=False)
    print(table.to_string(), corr.to_string(), levels.to_string(), link.head(7).to_string(), placebo.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
