"""Honest accuracy: test the model where it has no nearby monitors.

random  - other days from the same stations (flattering)
station - whole stations held out (still flattering: Delhi stations have close neighbours)
block   - whole lat/lon blocks held out
buffer  - stations held out AND every training station within buffer_km removed
Report block and buffer. Use random only to show how misleading it is.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def splits(df, scheme, buffer_km=100, block_deg=2, k=5, seed=0):
    x = np.zeros(len(df))
    if scheme == "random":
        yield from KFold(k, shuffle=True, random_state=seed).split(x)
        return
    if scheme == "block":
        groups = (df.lat // block_deg).astype(int).astype(str) + "_" + (df.lon // block_deg).astype(int).astype(str)
        yield from GroupKFold(k, shuffle=True, random_state=seed).split(x, groups=groups)
        return
    st = df.groupby("station_id")[["lat", "lon"]].first()
    code = st.index.get_indexer(df.station_id)
    dist = km(st.lat.values[:, None], st.lon.values[:, None], st.lat.values[None], st.lon.values[None])
    for train, test in GroupKFold(k, shuffle=True, random_state=seed).split(x, groups=code):
        if scheme == "buffer":
            far = dist[:, np.unique(code[test])].min(axis=1) > buffer_km
            train = train[far[code[train]]]
        yield train, test


def compare(df, features, target, schemes=("random", "station", "block", "buffer"), **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor  # here, because Windows may block it
    X, y = df[features].to_numpy(np.float32), df[target].to_numpy()
    rows = []
    for s in schemes:
        p = np.full(len(y), np.nan)
        for train, test in splits(df, s, **kw):
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, min_samples_leaf=50, random_state=0)
            p[test] = m.fit(X[train], y[train]).predict(X[test])
        rows.append({"scheme": s, "R2": r2_score(y, p), "MAE": mean_absolute_error(y, p)})
    return pd.DataFrame(rows).round(3)
