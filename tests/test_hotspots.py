import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import hotspots as h  # noqa: E402


def test_dbscan_finds_the_planted_block():
    rng = np.random.default_rng(0)
    d = pd.MultiIndex.from_product([np.arange(20, 25, 0.25), np.arange(75, 80, 0.25)], names=["lat", "lon"]).to_frame(index=False)
    d["hcho"] = rng.normal(100, 5, len(d))
    block = d.lat.between(22, 22.75) & d.lon.between(77, 77.75)  # 16 of 400 cells
    d.loc[block, "hcho"] = 300
    d = d.assign(season="March-May", state="Madhya Pradesh", region="Central India", viirs=0.0, modis=0.0, temp_c=30.0)
    c = h.hotspots(d)
    assert (c.groupby(["lat", "lon"]).cluster.max().to_numpy().reshape(20, 20)[8:12, 8:12] == 0).all()
    assert c.high.sum() == 20 and (c.cluster == 0).sum() < 20


def test_partial_removes_temperature():
    rng = np.random.default_rng(1)
    t = rng.normal(size=5000)
    d = pd.DataFrame({"temp_c": t, "hcho": t + rng.normal(size=5000), "viirs": t + rng.normal(size=5000), "ym": rng.integers(0, 20, 5000)})
    r = h.spearman(d, "viirs", "ym", n_boot=50)
    assert r["r"] > 0.4 and abs(r["r_temp_controlled"]) < 0.07
    assert r["low"] < r["r_temp_controlled"] < r["high"]
