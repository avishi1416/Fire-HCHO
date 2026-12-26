import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import extract as x  # noqa: E402


def test_month_is_weighted_by_valid_values_and_covers_every_day(monkeypatch):
    seen = []

    def fake(name, periods, lons, lats, sums=False):
        seen.append(periods[0])
        k = len(seen)
        n = np.zeros((1, len(lats), len(lons)), "float32")
        if k <= 2:
            n[0, 0, 0] = k  # 1 value of 10, then 2 values of 40; the other cell has none
        return np.stack([n * (10 if k == 1 else 40), n], 1), None
    monkeypatch.setattr(x, "fetch", fake)
    monkeypatch.setattr(x, "tidy", lambda d: d)
    d = x.monthly(["hcho"], pd.Timestamp(2024, 3, 1), [70.0, 70.25], [20.0])
    assert d.hcho[0] == 30 and np.isnan(d.hcho[1])
    seen.sort()
    assert seen[0][0][:10] == "2024-03-01" and seen[-1][1][:10] == "2024-04-01"
    assert all(a[1] == b[0] for a, b in zip(seen, seen[1:]))
