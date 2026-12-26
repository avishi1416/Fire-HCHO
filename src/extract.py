"""Earth Engine download of sets A, B and C on one 0.25 degree grid.

  python src/extract.py cost      one month of set A, with measured compute (EECU)
  python src/extract.py A|B|C     download a set; months already on disk are skipped
  python src/extract.py missing   list days with no valid data, per variable

Each value is the mean of the valid native pixels in the cell. Quality filters:
  Sentinel-5P  the ESA qa_value limits, which Earth Engine applies when it ingests L3
  MCD19A2      AOD_QA bits 8-11 = 0 (best quality)
  MYD14A1, VNP14A1  FireMask 8 and 9 (nominal and high confidence) count as fire
Fires are pixel counts per cell. *_seen is the share of the cell observed (not cloud or
unknown); where it is 0 the count is missing, not zero.
"""
import re
import sys
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed"
PROJECT = "distil-513814"
STEP = 0.25
# Cell centres sit on multiples of 0.25, the native ERA5 grid. The box is wider than
# India so that fires in Pakistan and Myanmar count in the upwind score.
LONS = np.arange(66, 100.001, STEP)
LATS = np.arange(37.5, 6.499, -STEP)
PUNJAB_HARYANA = (np.arange(73.5, 78.001, STEP), np.arange(32.75, 27.499, -STEP))
S5P = "COPERNICUS/S5P/OFFL/L3_"
GAS = {
    "no2": (S5P + "NO2", "tropospheric_NO2_column_number_density"),
    "so2": (S5P + "SO2", "SO2_column_number_density"),
    "co": (S5P + "CO", "CO_column_number_density"),
    "o3": (S5P + "O3", "O3_column_number_density"),
    "hcho": (S5P + "HCHO", "tropospheric_HCHO_column_number_density"),
}
FIRES = {"modis": "MODIS/061/MYD14A1", "viirs": "NASA/VIIRS/002/VNP14A1"}
ERA = {"t2m": "temperature_2m", "d2m": "dewpoint_temperature_2m",
       "u10": "u_component_of_wind_10m", "v10": "v_component_of_wind_10m"}
NODATA = -9999.0
PROFILES = None  # a list while measuring cost
SETS = {
    "A": (["no2", "so2", "co", "o3", "hcho", "aod", "modis", "viirs", "era", "blh"], [(2025, m) for m in range(1, 13)]),
    "B": (["hcho", "modis", "viirs", "era"], [(y, m) for y in range(2019, 2026) for m in (3, 4, 5, 10, 11)]),
    "C": (["hcho", "modis", "viirs", "era"], [(y, m) for y in range(2019, 2026) for m in (10, 11)]),
    # Months after 2025, fetched by update.py. Same as set A without MODIS fires, which the AQI model does not use.
    "U": (["no2", "so2", "co", "o3", "hcho", "aod", "viirs", "era", "blh"], []),
}


def grid(lons, lats):
    return {"dimensions": {"width": len(lons), "height": len(lats)},
            "affineTransform": {"scaleX": STEP, "shearX": 0, "translateX": float(lons[0]) - STEP / 2,
                                "shearY": 0, "scaleY": -STEP, "translateY": float(lats[0]) + STEP / 2},
            "crsCode": "EPSG:4326"}


def aod(i):
    best = i.select("AOD_QA").rightShift(8).bitwiseAnd(15).eq(0)
    return i.select("Optical_Depth_055").multiply(0.001).updateMask(best)


def fire(i):
    m = i.select("FireMask")
    return m.gte(8).rename("n").addBands(m.eq(3).Or(m.eq(5)).Or(m.gte(7)).rename("seen"))


def source(name):
    """Collection, output columns, function per image, and native pixels per cell to allow."""
    if name in GAS:
        c, band = GAS[name]
        return c, [name], lambda i: i.select(band)
    if name == "aod":
        return "MODIS/061/MCD19A2_GRANULES", ["aod"], aod
    if name in FIRES:
        return FIRES[name], [name, name + "_seen"], fire
    if name == "era":
        return "ECMWF/ERA5_LAND/DAILY_AGGR", list(ERA), lambda i: i.select(list(ERA.values()))
    return "ECMWF/ERA5/HOURLY", ["blh"], lambda i: i.select("boundary_layer_height")


def cell_image(name, start, end, lons, lats, sums=False):
    """One image on the grid for a period: mean over time, then over native pixels.

    sums=True gives the sum and the count of valid native values instead, so that pieces of a
    month can be added up to the exact mean."""
    cid, cols, fn = source(name)
    box = ee.Geometry.Rectangle([lons[0] - STEP, lats[-1] - STEP, lons[-1] + STEP, lats[0] + STEP], None, False)
    col = ee.ImageCollection(cid)
    proj = fn(ee.Image(col.first())).select(0).projection()
    empty = ee.Image.constant([0] * len(cols)).rename(cols).toFloat().updateMask(0)
    ims = col.filterDate(start, end).filterBounds(box).map(lambda i: fn(i).rename(cols).toFloat()).merge(ee.ImageCollection([empty]))
    if sums:
        out = [c + part for part in ("_sum", "_n") for c in cols]
        img = ims.sum().unmask(0).addBands(ims.count().unmask(0)).rename(out).toFloat().setDefaultProjection(proj)
        cols = out
    else:
        img = ims.mean().setDefaultProjection(proj)
    if name not in ("era", "blh"):  # ERA5 is already at or near the grid size
        img = img.unmask(0) if name in FIRES and not sums else img
        img = img.reduceResolution(ee.Reducer.mean(), maxPixels=2048)
    elif name == "era":
        img = img.reduceResolution(ee.Reducer.mean(), maxPixels=64)
    t = grid(lons, lats)["affineTransform"]
    return img.reproject("EPSG:4326", [STEP, 0, t["translateX"], 0, -STEP, t["translateY"]]).unmask(NODATA), cols


def fetch(name, periods, lons, lats, sums=False):
    """Array (period, column, lat, lon) for one source."""
    imgs, cols = [], None
    for k, (s, e) in enumerate(periods):
        im, cols = cell_image(name, s, e, lons, lats, sums)
        imgs.append(im.rename([f"p{k}_{c}" for c in cols]))
    req = {"expression": ee.Image.cat(imgs), "fileFormat": "NUMPY_NDARRAY", "grid": grid(lons, lats)}
    for attempt in range(6):
        try:
            with nullcontext() if PROFILES is None else ee.data.profiling(PROFILES.append):  # per thread
                a = ee.data.computePixels(req)
            break
        except Exception as err:
            print(f"retry {name} {periods[0][0][:10]}: {str(err)[:120]}", flush=True)
            if attempt == 5:
                raise
            if len(periods) > 1 and re.search("memory|timed out|too large", str(err), re.I):
                h = len(periods) // 2
                return np.concatenate([fetch(name, periods[:h], lons, lats, sums)[0], fetch(name, periods[h:], lons, lats, sums)[0]]), cols
            time.sleep(5 * 2 ** attempt)
    a = np.stack([np.stack([a[f"p{k}_{c}"] for c in cols]) for k in range(len(periods))]).astype("float32")
    return np.where(a == NODATA, np.nan, a), cols


def table(names, periods, labels, lons, lats, chunk):
    jobs = [(n, i) for n in names for i in range(0, len(periods), chunk)]
    with ThreadPoolExecutor(20) as pool:
        parts = list(pool.map(lambda j: fetch(j[0], periods[j[1]:j[1] + chunk], lons, lats), jobs))
    idx = pd.MultiIndex.from_product([labels, lats, lons], names=["date", "lat", "lon"])
    df = idx.to_frame(index=False)
    for n in names:
        got = [p for (m, _), p in zip(jobs, parts) if m == n]
        a = np.concatenate([p[0] for p in got])
        for k, c in enumerate(got[0][1]):
            df[c] = a[:, k].ravel()
    return tidy(df)


def monthly(names, first, lons, lats):
    """Mean of every valid native value in a month, fetched in 5-day pieces to stay under the time limit."""
    edges = [first + pd.Timedelta(days=k) for k in range(0, first.days_in_month - 3, 5)] + [first + pd.offsets.MonthBegin(1)]
    jobs = [(n, a.isoformat(), b.isoformat()) for n in names for a, b in zip(edges, edges[1:])]
    with ThreadPoolExecutor(20) as pool:
        parts = list(pool.map(lambda j: fetch(j[0], [j[1:]], lons, lats, sums=True), jobs))
    df = pd.MultiIndex.from_product([[first], lats, lons], names=["date", "lat", "lon"]).to_frame(index=False)
    for n in names:
        total = np.sum([p[0][0] for p, j in zip(parts, jobs) if j[0] == n], axis=0)
        cols = source(n)[1]
        for k, c in enumerate(cols):
            count = total[k + len(cols)].ravel()
            df[c] = np.where(count > 0, total[k].ravel() / np.where(count > 0, count, 1), np.nan).astype("float32")
    return tidy(df)


def tidy(df):
    pixel_km2 = 0.9266254 ** 2
    cell_km2 = (STEP * 111.195) ** 2 * np.cos(np.radians(df.lat))
    for f in FIRES:
        if f in df:  # mean fire share of the cell -> number of 1 km fire pixels per day
            df[f] = (df[f] * cell_km2 / pixel_km2).where(df[f + "_seen"] > 0).astype("float32")
    es = lambda t: np.exp(17.625 * (t - 273.15) / (t - 273.15 + 243.04))
    df["rh"] = (100 * es(df.d2m) / es(df.t2m)).clip(0, 100).astype("float32")
    df["temp_c"] = df.t2m - 273.15
    df["wind"] = np.hypot(df.u10, df.v10)
    df["wind_dir"] = (np.degrees(np.arctan2(df.u10, df.v10)) % 360).astype("float32")  # blows towards
    return df.drop(columns=["t2m", "d2m"])


def month(which, y, m):
    path = OUT / f"set{which}" / f"{y}-{m:02d}.feather"
    if path.exists():
        return False
    first = pd.Timestamp(y, m, 1)
    names = SETS[which][0]
    lons, lats = PUNJAB_HARYANA if which == "C" else (LONS, LATS)
    if which == "B":
        df = monthly(names, first, lons, lats)
    else:
        days = list(pd.date_range(first, periods=first.days_in_month))
        df = table(names, [(d.isoformat(), (d + pd.Timedelta(days=1)).isoformat()) for d in days], days, lons, lats, 2 if which in "AU" else 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_feather(tmp)
    tmp.replace(path)  # a stopped run never leaves a half-written month
    return True


def india_grid():
    """Share of each cell inside India, and its main state (FAO GAUL 2015 outlines)."""
    path = OUT / "grid.feather"
    if path.exists():
        return
    fc = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.inList("ADM0_NAME", ["India", "Jammu and Kashmir", "Arunachal Pradesh", "Aksai Chin"]))
    names = fc.map(lambda f: f.set("state", ee.Algorithms.If(  # disputed units carry no state name
        ee.String(f.get("ADM0_NAME")).equals("India"), f.get("ADM1_NAME"), f.get("ADM0_NAME"))))
    states = sorted(names.aggregate_array("state").distinct().getInfo())
    codes = ee.Dictionary.fromLists(states, list(range(1, len(states) + 1)))
    img = names.map(lambda f: f.set("code", codes.get(f.get("state")))).reduceToImage(["code"], ee.Reducer.first())
    base = img.unmask(0).setDefaultProjection("EPSG:4326", [0.01, 0, 0, 0, -0.01, 0])
    out = base.gt(0).rename("share").toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=2048).addBands(
        base.updateMask(base.gt(0)).rename("code").toFloat().reduceResolution(ee.Reducer.mode(), maxPixels=2048).unmask(0))
    a = ee.data.computePixels({"expression": out, "fileFormat": "NUMPY_NDARRAY", "grid": grid(LONS, LATS)})
    df = pd.MultiIndex.from_product([LATS, LONS], names=["lat", "lon"]).to_frame(index=False)
    df["share"] = a["share"].ravel()
    df["state"] = np.array([""] + states)[a["code"].ravel().astype(int)]
    df["india"] = df.share >= 0.5
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_feather(path)


def cost():
    global PROFILES
    PROFILES, t = [], time.time()
    if not month("A", 2025, 11):
        sys.exit("November 2025 is already on disk")
    wall = time.time() - t
    total = 0.0
    for i in PROFILES:
        text = ee.ApiFunction.call_("Profile.getProfiles", ids=[i]).getInfo()
        total += sum(float(x) for x in re.findall(r"^\s*([\d.]+)\s", text, re.M))
    line = f"Set A, November 2025: {total / 3600:.2f} EECU-hours, {len(PROFILES)} requests, {wall:.0f} s"
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/extract_cost.txt").write_text(line + "\n")
    print(line)


def missing():
    g = pd.read_feather(OUT / "grid.feather")
    rows = []
    for which in "ABC":
        for p in sorted((OUT / f"set{which}").glob("*.feather")):
            d = pd.read_feather(p).merge(g[["lat", "lon", "india"]], on=["lat", "lon"])
            d = d[d.india].drop(columns=["india", "lat", "lon"])
            share = d.set_index("date").notna().groupby(level=0).mean()
            for (date, col), v in share.stack().items():
                rows.append((which, date, col, v))
    r = pd.DataFrame(rows, columns=["set", "date", "variable", "share_of_india_cells"])
    (ROOT / "outputs").mkdir(exist_ok=True)
    r.groupby(["set", "variable"]).share_of_india_cells.describe().round(3).to_csv(ROOT / "outputs/coverage.csv")
    gone = r[r.share_of_india_cells == 0]
    gone.to_csv(ROOT / "outputs/missing_days.csv", index=False)
    print(gone.groupby(["set", "variable"]).size().to_string() if len(gone) else "no wholly missing days")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "missing":
        missing()
    else:
        ee.Initialize(project=PROJECT)
        india_grid()
        if cmd == "cost":
            cost()
        else:
            for y, m in SETS[cmd][1]:
                t = time.time()
                if month(cmd, y, m):
                    print(f"{cmd} {y}-{m:02d} {time.time() - t:.0f} s", flush=True)
