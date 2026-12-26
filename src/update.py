"""Daily update: fetch the latest HCHO, map any new month of AQI and HCHO, rebuild the India screen.

  python src/update.py          everything that is new; safe to run at any time, does nothing if nothing is new
  python src/update.py schedule    let Windows update and publish every day at 11:00, or at the next start after that
  python src/update.py publish  put the India screen on the live link (the gh-pages branch of origin)
  python src/update.py build    only rebuild outputs/firehcho_india.html from what is already on disk

A month is ready once every source holds an image from after its end. If a source is still behind
WAIT days after the month ended, the month is mapped without the missing days and the screen says so.
The models are the ones trained on 2025, so later years are estimates until they are checked
against CPCB readings for those years.
The live AQI on the screen does not come from here: the page itself asks Open-Meteo for it.
"""
import base64
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract  # noqa: E402
from features import POLLUTANTS, PROC, TREE, add_means, grid_features  # noqa: E402
from train import OUT, ROOT, aqi  # noqa: E402

START = pd.Timestamp(2025, 1, 1)
WAIT = 120
LIVE_DAYS = 10  # one satellite pass a day, often blocked by cloud, so the live HCHO map needs several
LIVE = OUT / "hcho_live.feather"
TASK = "FireHCHO update"
MONTHLY = OUT / "monthly"
PAGE = OUT / "firehcho_india.html"
SOURCES = {"no2": "NO₂", "so2": "SO₂", "co": "CO", "o3": "ozone", "hcho": "HCHO", "aod": "aerosol", "viirs": "VIIRS fires",
           "era": "weather", "blh": "boundary layer height"}
SCALE = {"aqi": 500, "aqi_worst": 500, "hcho": 340, "pm25": 380, "pm10": 510, "no2": 200, "co": 10, "o3": 200}  # value at byte 255


def raw(first):
    return PROC / ("setA" if first.year == 2025 else "setU") / f"{first:%Y-%m}.feather"


def late(first, today, newest):
    """Sources that do not reach past the end of the month, or None if the month should wait for them."""
    end = first + pd.offsets.MonthBegin(1)
    behind = [n for n, t in newest.items() if t < end]
    return None if behind and (today - end).days < WAIT else behind


def newest_images():
    import ee
    out = {}
    for n in extract.SETS["U"][0]:
        recent = ee.ImageCollection(extract.source(n)[0]).filterDate((pd.Timestamp.now() - pd.Timedelta(days=400)).isoformat(), "2100-01-01")
        ms = recent.aggregate_max("system:time_start").getInfo()
        out[n] = pd.Timestamp(ms, unit="ms") if ms else pd.Timestamp(0)
    return out


def map_month(first):
    """Monthly AQI, pollutants, HCHO and fires for each cell of India."""
    this = pd.read_feather(raw(first))
    before = raw(first - pd.offsets.MonthBegin(1))
    if before.exists():  # 7-day averages and the previous day's fires reach into the month before
        prev = pd.read_feather(before)
        this = pd.concat([prev[prev.date >= first - pd.Timedelta(days=8)], this], ignore_index=True)
    elif first > START:
        raise FileNotFoundError(f"{before} is needed first")
    grid = pd.read_feather(PROC / "grid.feather")
    g = add_means(grid_features(this).merge(grid[grid.india][["lat", "lon"]], on=["lat", "lon"]))
    g = g[g.date >= first].reset_index(drop=True)
    X = g[TREE].to_numpy("float32")
    d = g[["lat", "lon", "viirs"]].assign(hcho=g.sat_hcho * 1e6)  # µmol/m2
    for p in POLLUTANTS:
        m = XGBRegressor()
        m.load_model(OUT / "models" / f"xgb_{p}.json")
        d[p] = np.expm1(m.predict(X)).clip(0)
    d["aqi"] = aqi(d[POLLUTANTS])
    d["aqi_worst"] = d.aqi
    how = {c: "mean" for c in ["aqi", *POLLUTANTS, "hcho", "viirs"]} | {"aqi_worst": "max"}
    return d.groupby(["lat", "lon"], as_index=False).agg(how)


def write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_feather(tmp)
    tmp.replace(path)


def live_days(newest):
    """The last LIVE_DAYS whole days. The day of the newest image may still be incomplete."""
    return pd.date_range(end=newest.normalize() - pd.Timedelta(days=1), periods=LIVE_DAYS)


def update_live(newest):
    """Daily HCHO for the live view, from the same product as the monthly maps. Only new days are downloaded."""
    days = live_days(newest)
    old = pd.read_feather(LIVE) if LIVE.exists() else pd.DataFrame({"date": pd.to_datetime([])})
    new = [d for d in days if not (old.date == d).any()]
    if not new:
        return
    with ThreadPoolExecutor(5) as pool:
        got = list(pool.map(lambda d: extract.fetch("hcho", [(d.isoformat(), (d + pd.Timedelta(days=1)).isoformat())], extract.LONS, extract.LATS)[0], new))
    idx = pd.MultiIndex.from_product([new, extract.LATS, extract.LONS], names=["date", "lat", "lon"])
    d = idx.to_frame(index=False).assign(hcho=np.concatenate(got).ravel() * 1e6)  # µmol/m2
    write(pd.concat([p for p in (old[old.date.isin(days)], d) if len(p)], ignore_index=True), LIVE)
    print(f"live HCHO: {days[0]:%d %b} to {days[-1]:%d %b %Y}, {len(new)} new days", flush=True)


def pack(v, top, log=False):
    """One byte per cell: 0 is no data, 1 to 255 is 0 to top."""
    v = np.asarray(v, "float64")
    x = np.log1p(v) / np.log1p(top) if log else v / top
    return base64.b64encode(np.where(np.isnan(v), 0, 1 + np.rint(np.nan_to_num(x).clip(0, 1) * 254)).astype("uint8").tobytes()).decode()


def burning_season():
    """October and November of 2019 to 2025 from set B, as one mean per year."""
    path = OUT / "burning_season.feather"
    if not path.exists():
        d = pd.concat([pd.read_feather(PROC / "setB" / f"{y}-{m}.feather", columns=["lat", "lon", "hcho", "viirs"]).assign(year=y)
                       for y in range(2019, 2026) for m in (10, 11)])
        write(d.groupby(["year", "lat", "lon"], as_index=False).mean().assign(hcho=lambda t: t.hcho * 1e6), path)
    return pd.read_feather(path)


def build():
    grid = pd.read_feather(PROC / "grid.feather")
    cells = grid[grid.india][["lat", "lon"]].sort_values(["lat", "lon"], ignore_index=True)
    notes = json.loads((OUT / "monthly_notes.json").read_text("utf-8")) if (OUT / "monthly_notes.json").exists() else {}
    months = [(p.stem, pd.read_feather(p)) for p in sorted(MONTHLY.glob("*.feather"))]
    seasons = [(str(y), d) for y, d in burning_season().groupby("year")]
    fmax = max(float(d.viirs.max()) for _, d in months + seasons)
    frames = []
    for name, d in months + seasons:
        d = cells.merge(d, on=["lat", "lon"], how="left")
        frames.append({"id": name, "note": notes.get(name, ""), "viirs": pack(d.viirs, fmax, log=True),
                       **{c: pack(d[c], top) for c, top in SCALE.items() if c in d}})
    if LIVE.exists():
        d = pd.read_feather(LIVE)
        a, b = d.date.min(), d.date.max()
        d = cells.merge(d.groupby(["lat", "lon"], as_index=False).hcho.mean(), on=["lat", "lon"], how="left")
        frames.append({"id": "live", "span": f"{a.day}{'' if a.month == b.month else f' {a:%b}'}–{b.day} {b:%b %Y}", "note": "", "hcho": pack(d.hcho, SCALE["hcho"])})
    lats, lons = np.arange(cells.lat.min(), cells.lat.max() + 0.1, 0.25), np.arange(cells.lon.min(), cells.lon.max() + 0.1, 0.25)
    index = (((cells.lat - lats[0]) * len(lons) + cells.lon - lons[0]) * 4).round().astype(int).tolist()
    data = {"la0": lats[0], "lo0": lons[0], "ny": len(lats), "nx": len(lons), "cells": index, "scale": SCALE, "fmax": fmax, "frames": frames,
            "stations": pd.read_csv(OUT / "stations_used.csv")[["lat", "lon"]].round(2).to_numpy().tolist()}
    web = ROOT / "web"
    page = (web / "india.html").read_text("utf-8").replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    page = page.replace("__PLACES__", (web / "places.json").read_text("utf-8"))
    tmp = PAGE.with_suffix(".tmp")
    tmp.write_text(page, "utf-8")
    tmp.replace(PAGE)
    print(f"{PAGE.name}: {len(months)} months, {months[0][0]} to {months[-1][0]}, {PAGE.stat().st_size / 1e6:.1f} MB", flush=True)


def git(*args, text=""):
    """Never waits for a sign-in, because the daily task has no window to show one."""
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    r = subprocess.run(["git", *args], cwd=ROOT, input=text.encode(), capture_output=True, env=env, timeout=300,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()[-300:]}")
    return r.stdout.decode().strip()


def publish():
    """GitHub Pages serves the gh-pages branch. It holds one commit, replaced each time, so the repository does not grow."""
    try:
        page, empty = git("hash-object", "-w", "--no-filters", str(PAGE)), git("hash-object", "-w", "--stdin")
        tree = git("mktree", text=f"100644 blob {empty}\t.nojekyll\n100644 blob {page}\tindex.html\n")
        git("fetch", "origin", "+refs/heads/gh-pages*:refs/remotes/origin/gh-pages*")  # the pattern also allows for no such branch yet
        if tree in git("for-each-ref", "--format=%(tree)", "refs/remotes/origin/gh-pages"):
            print("live link: already up to date", flush=True)
            return 0
        commit = git("commit-tree", tree, "-m", "Publish the India screen")
        git("push", "--force", "origin", f"{commit}:refs/heads/gh-pages")
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as err:  # the old page stays up; the next run tries again
        print("live link not updated:", err, flush=True)
        return 1
    print("live link updated", flush=True)
    return 0


def schedule():
    """A task for this user only; it needs no administrator rights. Its output goes to outputs/update.log."""
    exe, me = ROOT / ".venv/Scripts/pythonw.exe", Path(__file__).resolve()
    ps = (f"$a = New-ScheduledTaskAction -Execute '{exe}' -Argument '\"{me}\" --log --publish' -WorkingDirectory '{ROOT}';"
          "$t = New-ScheduledTaskTrigger -Daily -At 11:00;"
          "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries;"
          f"Register-ScheduledTask -TaskName '{TASK}' -Action $a -Trigger $t -Settings $s -Force -ErrorAction Stop | Out-Null")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    print(f"Windows task '{TASK}' is set for every day at 11:00")


def main():
    import ee
    today = pd.Timestamp.now().normalize()
    firsts = list(pd.date_range(START, today - pd.offsets.MonthBegin(1), freq="MS"))
    failed, newest = False, None
    try:
        ee.Initialize(project=extract.PROJECT)
        newest = newest_images()
        update_live(newest["hcho"])
    except Exception as err:  # keep the last live map; its dates are on the screen
        print("Earth Engine stopped:", str(err)[:300], flush=True)
        failed = True
    for first in firsts:  # in order, because each month needs the one before
        name, t = f"{first:%Y-%m}", time.time()
        if (MONTHLY / f"{name}.feather").exists():
            continue
        try:
            if not raw(first).exists():
                if newest is None:  # Earth Engine could not be reached: try again next run
                    break
                behind = late(first, today, newest)
                if behind is None:
                    print(name, "waits for", ", ".join(f"{SOURCES[n]} (now at {x:%d %b %Y})" for n, x in newest.items() if x < first + pd.offsets.MonthBegin(1)), flush=True)
                    break
                extract.month("U", first.year, first.month)
                if behind:
                    path = OUT / "monthly_notes.json"
                    notes = json.loads(path.read_text("utf-8")) if path.exists() else {}
                    notes[name] = "Mapped without complete " + ", ".join(SOURCES[n] for n in behind) + " data."
                    path.write_text(json.dumps(notes, ensure_ascii=False, indent=1), "utf-8")
            write(map_month(first), MONTHLY / f"{name}.feather")
            print(name, f"mapped in {time.time() - t:.0f} s", flush=True)
        except Exception as err:  # for example the Earth Engine quota has run out: keep what is done, resume next run
            print(name, "stopped:", str(err)[:300], flush=True)
            failed = True
            break
    build()
    return int(failed)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--log" in args:  # started by the Windows task, which has no window
        args.remove("--log")
        sys.stdout = sys.stderr = open(OUT / "update.log", "a", encoding="utf-8")
        print(f"--- {pd.Timestamp.now():%d %b %Y %H:%M}", flush=True)
    then = "--publish" in args
    if then:
        args.remove("--publish")
    code = {"build": build, "schedule": schedule, "publish": publish}.get(" ".join(args), main)()
    sys.exit((publish() if then else 0) or code)
