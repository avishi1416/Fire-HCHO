"""How much a random split flatters the AQI model, against the region split used everywhere else.

  python src/split_check.py    writes outputs/split_check.csv (R2 is 1 - squared error / variance)
"""
import numpy as np
import pandas as pd

from train import KEYS, OUT, POLLUTANTS, PROC, aqi, predict
from validate import splits


def r2(y, hat):
    ok = y.notna() & hat.notna()
    return 1 - ((y - hat)[ok] ** 2).sum() / ((y - y[ok].mean())[ok] ** 2).sum()


def rows(s, pred, name):
    d = s.merge(pred, on=KEYS, suffixes=("", "_hat"))
    d["aqi_hat"] = aqi(d[[p + "_hat" for p in POLLUTANTS]].set_axis(POLLUTANTS, axis=1))
    return [{"split": name, "target": p, "R2": r2(d[p], d[p + "_hat"]), "R": d[p].corr(d[p + "_hat"]),
             "MAE": (d[p] - d[p + "_hat"]).abs().mean()} for p in ["aqi", *POLLUTANTS]]


if __name__ == "__main__":
    s = pd.read_feather(PROC / "stations.feather")
    s = s[s.doy >= 7].reset_index(drop=True)
    region = pd.concat([pd.read_feather(PROC / "oof" / f"XGBoost_{k}.feather") for k in range(5)])
    parts = []
    for train, test in splits(s, "random"):
        parts.append(s.loc[test, KEYS].assign(**{p: predict("XGBoost", s.loc[train], s.loc[test], p) for p in POLLUTANTS}))
    r = pd.DataFrame(rows(s, pd.concat(parts), "random days") + rows(s, region, "unseen regions")).round(3)
    r.to_csv(OUT / "split_check.csv", index=False)
    print(r.to_string())
