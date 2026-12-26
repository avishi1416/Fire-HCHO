import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import train as t  # noqa: E402


def table():
    d = pd.DataFrame({"station_id": np.repeat(range(10), 20), "date": list(pd.date_range("2025-02-01", periods=20)) * 10})
    d["fold"] = d.station_id % 5
    for p in t.POLLUTANTS:
        d[p] = 30.0
    return d


def test_correction_never_uses_the_test_fold(tmp_path, monkeypatch):
    s = table()
    s.loc[s.fold == 0, t.POLLUTANTS] = 9000.0  # would change the factor for fold 0 if it leaked in
    used = []

    def fake(model, train, test, p):
        used.append((set(train.fold), set(test.fold)))
        return np.full(len(test), 20.0)
    monkeypatch.setattr(t, "predict", fake)
    monkeypatch.setattr(t, "PROC", tmp_path)
    monkeypatch.setattr(t, "OUT", tmp_path)
    (tmp_path / "oof").mkdir()
    pred = s[t.KEYS].assign(**{p: 20.0 for p in t.POLLUTANTS})
    out = t.corrected(s, pred).merge(s[[*t.KEYS, "fold"]], on=t.KEYS)
    assert len(out) == len(s) and np.allclose(out[out.fold == 0][t.POLLUTANTS], 30)
    assert all(len(a) == 3 and not a & b for a, b in used)
