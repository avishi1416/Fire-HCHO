"""CPCB cleaning, station-to-cell join, ventilation and upwind fire score.

  python src/features.py    writes grid_features.feather and stations.feather
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cpcb_aqi import aqi  # noqa: E402
from validate import km, splits  # noqa: E402

PROC = ROOT / "data/processed"
POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
# Satellite columns get a sat_ prefix so that they cannot be confused with ground readings.
DAILY = ["sat_no2", "sat_so2", "sat_co", "sat_o3", "sat_hcho", "aod", "temp_c", "rh", "wind",
         "wind_sin", "wind_cos", "ventilation", "upwind_fire"]
TIME = ["month", "doy"]
TREE = DAILY + [f"{c}_{n}d" for n in (3, 7) for c in DAILY] + TIME
CPCB = {"Date": "date", "Station_ID": "station_id", "State": "state", "City": "city", "Station_Name": "station",
        "Latitude": "lat", "Longitude": "lon", "PM2.5 (µg/m³)": "pm25", "PM10 (µg/m³)": "pm10", "NO2 (µg/m³)": "no2",
        "SO2 (µg/m³)": "so2", "CO (mg/m³)": "co", "Ozone (µg/m³)": "o3"}


def upwind_score(fires, u, v, lats, lons, reverse=False):
    """Score for each day and cell from the previous day's fires (day, lat, lon arrays).

    Sum over fires within 300 km of exp(-km / 100) * max(0, cos theta), using the wind at the
    place on the day itself. Fires sit at their cell centre. For fires in the place's own cell
    theta is undefined, so they take the average over all directions (1/pi) at 10 km, their
    typical distance. Missing where under half of the upwind weight was observed the day before.
    reverse=True flips the wind, as a check that direction matters.
    """
    step = abs(lats[1] - lats[0])
    u, v = (-u, -v) if reverse else (u, v)
    speed = np.hypot(u, v)
    ux, uy = (np.where(speed > 0, w / np.where(speed > 0, speed, 1), np.nan).astype("float32") for w in (u, v))
    prev = np.full_like(fires, np.nan, dtype="float32")
    prev[1:] = fires[:-1]
    seen = np.isfinite(prev).astype("float32")
    prev = np.nan_to_num(prev)
    ny, nx = fires.shape[1:]
    total, watched, weight = (np.zeros(fires.shape, "float32") for _ in range(3))
    ri = int(300 / 111.195 / step)
    rj = int(300 / (111.195 * np.cos(np.radians(max(lats)))) / step)
    for di in range(-ri, ri + 1):
        for dj in range(-rj, rj + 1):
            # the fire is di rows and dj columns away from the place
            i0, i1, j0, j1 = max(0, -di), min(ny, ny - di), max(0, -dj), min(nx, nx - dj)
            here = (slice(None), slice(i0, i1), slice(j0, j1))
            there = (slice(None), slice(i0 + di, i1 + di), slice(j0 + dj, j1 + dj))
            if di == dj == 0:
                w = np.where(np.isfinite(ux), np.float32(np.exp(-0.1) / np.pi), np.nan)
            else:
                lat, flat = lats[i0:i1], lats[i0 + di:i1 + di]
                d = km(lat, 0.0, flat, dj * step)
                ey = (lat - flat) * 111.195
                ex = -dj * step * 111.195 * np.cos(np.radians((lat + flat) / 2))
                n = np.hypot(ex, ey)
                near = np.where(d <= 300, np.exp(-d / 100), 0)
                if not near.any():
                    continue
                kx, ky = ((near * e / n).astype("float32")[None, :, None] for e in (ex, ey))
                w = np.maximum(0, ux[here] * kx + uy[here] * ky)
            total[here] += w * prev[there]
            watched[here] += w * seen[there]
            weight[here] += w
    return np.where(watched >= 0.5 * weight, total, np.nan).astype("float32")


def cube(df, col):
    """Column of a full date x lat x lon table as an array, latitudes north to south."""
    lats, lons, days = np.sort(df.lat.unique())[::-1], np.sort(df.lon.unique()), np.sort(df.date.unique())
    d = df.sort_values(["date", "lat", "lon"], ascending=[True, False, True])
    assert len(d) == len(days) * len(lats) * len(lons), "the grid table has gaps"
    return d[col].to_numpy("float32").reshape(len(days), len(lats), len(lons)), days, lats, lons


def clean(raw):
    """Apply the plan's cleaning rule. Returns the kept rows and the list of dropped stations."""
    days = raw.groupby("station_id").pm25.count()
    st = raw.groupby("station_id")[["station", "city", "state", "lat", "lon"]].first()
    short = days[days < 150].index
    dropped = [(s, f"only {days[s]} days of PM2.5") for s in short]
    st2 = st.drop(short)
    pm = raw.pivot(index="date", columns="station_id", values="pm25")[st2.index]
    dist = km(st2.lat.values[:, None], st2.lon.values[:, None], st2.lat.values[None], st2.lon.values[None])
    for i, s in enumerate(st2.index):
        near = st2.index[(dist[i] <= 50) & (np.arange(len(st2)) != i)]
        if len(near) >= 2:
            r = pm[s].corr(pm[near].median(axis=1))
            if r < 0.3:
                dropped.append((s, f"correlation {r:.2f} with the median of {len(near)} neighbours"))
    out = pd.DataFrame(dropped, columns=["station_id", "reason"]).merge(st.reset_index(), on="station_id")
    return raw[~raw.station_id.isin(out.station_id)], out


def grid_features(g=None):
    if g is None:
        g = pd.concat([pd.read_feather(p) for p in sorted((PROC / "setA").glob("*.feather"))], ignore_index=True)
    g = g.sort_values(["date", "lat", "lon"], ascending=[True, False, True], ignore_index=True)
    fires, _, lats, lons = cube(g, "viirs")
    u, v = cube(g, "u10")[0], cube(g, "v10")[0]
    g["upwind_fire"] = upwind_score(fires, u, v, lats, lons).ravel()
    g["reverse_fire"] = upwind_score(fires, u, v, lats, lons, reverse=True).ravel()
    g["ventilation"] = g.wind * g.blh
    g = g.rename(columns={c: "sat_" + c for c in ("no2", "so2", "co", "o3", "hcho")})
    a = np.radians(g.wind_dir)  # as sine and cosine, so that 359 and 1 degree are close and can be averaged
    g["wind_sin"], g["wind_cos"] = np.sin(a), np.cos(a)
    g["month"], g["doy"] = g.date.dt.month, g.date.dt.dayofyear
    return g


def add_means(g):
    """3-day and 7-day averages up to and including the day, for rows sorted by cell and date."""
    g = g.sort_values(["lat", "lon", "date"], ignore_index=True)
    roll = g.groupby(["lat", "lon"], sort=False)[DAILY]
    for n in (3, 7):
        r = roll.rolling(n, min_periods=1).mean().reset_index(drop=True).astype("float32")
        g[[f"{c}_{n}d" for c in DAILY]] = r[DAILY].to_numpy()
    return g


def main():
    raw = pd.read_csv(ROOT / "data/raw/cpcb/cpcb_2025.csv", parse_dates=["Date"], usecols=list(CPCB)).rename(columns=CPCB)
    kept, dropped = clean(raw)
    (ROOT / "outputs").mkdir(exist_ok=True)
    dropped.to_csv(ROOT / "outputs/dropped_stations.csv", index=False)
    kept = kept.assign(glat=(kept.lat / 0.25).round() * 0.25, glon=(kept.lon / 0.25).round() * 0.25)
    india = pd.read_feather(PROC / "grid.feather")
    use = india[india.india][["lat", "lon"]]
    cells = kept[["glat", "glon"]].drop_duplicates().set_axis(["lat", "lon"], axis=1)
    use = pd.concat([use, cells]).drop_duplicates()
    g = add_means(grid_features().merge(use, on=["lat", "lon"]))
    g.to_feather(PROC / "grid_features.feather")

    s = kept.merge(g[["date", "lat", "lon", *TREE]].rename(columns={"lat": "glat", "lon": "glon"}),
                   on=["date", "glat", "glon"], how="inner").sort_values(["station_id", "date"], ignore_index=True)
    s["aqi"] = aqi(s[POLLUTANTS])
    # For the GRU: daily inputs of the station cells, and where each station-day's cell row sits.
    # Every cell has all 365 days, so the six rows before a day are always the six days before it.
    days = g[["lat", "lon", "date", *DAILY, *TIME]].merge(cells, on=["lat", "lon"]).sort_values(["lat", "lon", "date"], ignore_index=True)
    assert (days.groupby(["lat", "lon"]).size() == days.date.nunique()).all() and days.date.nunique() == 365
    days.to_feather(PROC / "gru_days.feather")
    at = days[["lat", "lon", "date"]].reset_index(names="first_row").rename(columns={"lat": "glat", "lon": "glon"})
    s = s.merge(at, on=["glat", "glon", "date"], how="left")
    s["first_row"] -= 6
    s["fold"] = -1
    for k, (_, test) in enumerate(splits(s, "block")):
        s.loc[test, "fold"] = k
    s["region"] = (s.lat // 2).astype(int).astype(str) + "_" + (s.lon // 2).astype(int).astype(str)
    assert (s.groupby("region").fold.nunique() == 1).all()
    s.to_feather(PROC / "stations.feather")
    line = (f"{raw.station_id.nunique()} stations, {len(dropped)} dropped, {s.station_id.nunique()} kept in "
          f"{s.region.nunique()} regions and {s.groupby(['glat', 'glon']).ngroups} cells; {len(s):,} rows, "
          f"{s.aqi.notna().sum():,} with AQI")
    (ROOT / "outputs/station_table.txt").write_text(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
