import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import DAILY, add_means, clean, upwind_score  # noqa: E402

LATS, LONS = np.arange(32, 26.99, -0.25), np.arange(74, 79.01, 0.25)


def fields(u, v, n=2):
    f = np.zeros((n, len(LATS), len(LONS)), "float32")
    f[0, 10, 10] = 5
    return f, np.full_like(f, u), np.full_like(f, v)


def test_score_is_downwind_of_yesterdays_fire():
    s = upwind_score(*fields(3, 0), LATS, LONS)  # wind blows towards the east
    assert np.isnan(s[0]).all()  # no day before the first
    d = 111.195 * np.cos(np.radians(LATS[10]))  # one degree of longitude, 4 cells
    assert np.isclose(s[1, 10, 14], 5 * np.exp(-d / 100), rtol=0.01)
    assert s[1, 10, 6] == 0
    assert np.isclose(s[1, 6, 10], 0, atol=1e-5)  # crosswind
    assert s[1, 10, 10] > 0
    r = upwind_score(*fields(3, 0), LATS, LONS, reverse=True)
    assert r[1, 10, 6] > 0 and r[1, 10, 14] == 0


def test_score_north_and_missing():
    f, u, v = fields(0, 2)
    s = upwind_score(f, u, v, LATS, LONS)
    assert np.isclose(s[1, 6, 10], 5 * np.exp(-1.11195), rtol=0.01) and s[1, 14, 10] == 0  # row 6 is further north
    f[0] = np.nan
    assert np.isnan(upwind_score(f, u, v, LATS, LONS)[1]).all()  # unobserved is not zero


def test_clean_rule():
    days = pd.date_range("2025-01-01", periods=200)
    base = np.random.default_rng(0).normal(50, 10, 200)
    rows = [pd.DataFrame({"date": days, "station_id": k, "pm25": y, "station": "", "city": "", "state": "", "lat": 28 + k / 100, "lon": 77.0})
            for k, y in enumerate([base, base + 1, base + 2, -base, np.where(np.arange(200) < 149, base, np.nan)])]
    kept, dropped = clean(pd.concat(rows, ignore_index=True))
    assert sorted(dropped.station_id) == [3, 4] and sorted(kept.station_id.unique()) == [0, 1, 2]


def test_means_stay_inside_a_cell():
    g = pd.DataFrame({"lat": [1.0] * 4 + [2.0] * 4, "lon": 1.0, "date": list(pd.date_range("2025-01-01", periods=4)) * 2})
    for c in DAILY:
        g[c] = np.arange(8.0)
    m = add_means(g)
    assert m.temp_c_3d.tolist() == [0, 0.5, 1, 2, 4, 4.5, 5, 6]
