"""Baseline, Random Forest, XGBoost and GRU scores on 2 degree regions the models never saw.

  python src/train.py    writes outputs/scores.csv. Finished folds are kept, so a stopped run resumes.

Windows blocks PyTorch here, so notebooks/gru_colab.ipynb trains the GRU on Colab from
data/processed/gru_input.npz. Put its gru_predictions.csv in outputs/ and run this again.
Windows also blocks sklearn.ensemble, so the forest is bagged here from sklearn's own trees.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from cpcb_aqi import aqi  # noqa: E402
from features import DAILY, POLLUTANTS, PROC, TIME, TREE  # noqa: E402

OUT = ROOT / "outputs"
MODELS = ["Baseline, monthly mean", "XGBoost", "Random Forest"]
KEYS = ["station_id", "date"]


def xgb():
    return XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.7,
                        min_child_weight=20, tree_method="hist", random_state=0)


def grow(X, y, k):
    n = np.bincount(np.random.default_rng(k).integers(0, len(y), len(y)), minlength=len(y))  # bootstrap as weights
    return DecisionTreeRegressor(min_samples_leaf=10, max_features=0.4, random_state=k).fit(X[n > 0], y[n > 0], n[n > 0])


class Forest:
    """Random Forest: 150 bootstrapped trees, 10+ samples per leaf, 40% of features per split."""
    def fit(self, X, y, n_trees=150):
        self.fill = np.nanmedian(X, axis=0)  # from the training data only
        X = np.where(np.isnan(X), self.fill, X)
        self.trees = Parallel(n_jobs=-1, prefer="threads")(delayed(grow)(X, y, k) for k in range(n_trees))
        return self

    def predict(self, X):
        X = np.where(np.isnan(X), self.fill, X)
        return np.mean(Parallel(n_jobs=-1, prefer="threads")(delayed(t.predict)(X) for t in self.trees), axis=0)


def predict(model, train, test, p):
    train = train[train[p].notna()]
    if model.startswith("Baseline"):
        return test.month.map(train.groupby("month")[p].mean()).to_numpy()
    X, Z = train[TREE].to_numpy("float32"), test[TREE].to_numpy("float32")
    m = xgb() if model == "XGBoost" else Forest()
    return np.expm1(m.fit(X, np.log1p(train[p].to_numpy())).predict(Z)).clip(0)


def factors(obs, pred):
    """Mean measured / mean predicted for each pollutant. Training on log values makes this more than 1."""
    d = obs.merge(pred, on=KEYS, suffixes=("", "_hat"))
    ok = {p: d[p].notna() for p in POLLUTANTS}
    return {p: d.loc[ok[p], p].mean() / d.loc[ok[p], p + "_hat"].mean() for p in POLLUTANTS}


def corrected(s, pred):
    """XGBoost test predictions, scaled by factors learned without the test fold.

    For test fold k, each other fold j is predicted by a model trained on neither j nor k, so the
    factors come only from regions inside the training data. Finished pieces are kept."""
    parts, rows = [], []
    for k in range(5):
        inner = []
        for j in set(range(5)) - {k}:
            path = PROC / "oof" / f"inner_{min(j, k)}{max(j, k)}_{j}.feather"
            if not path.exists():
                train, test = s[~s.fold.isin([j, k])], s[s.fold == j]
                test[KEYS].reset_index(drop=True).assign(**{p: predict("XGBoost", train, test, p) for p in POLLUTANTS}).to_feather(path)
                print("correction: test fold", k, "inner fold", j, flush=True)
            inner.append(pd.read_feather(path))
        f = factors(s[s.fold != k], pd.concat(inner, ignore_index=True))
        rows.append({"used_for": f"test fold {k}", **f})
        part = pred.merge(s.loc[s.fold == k, KEYS], on=KEYS)
        parts.append(part.assign(**{p: part[p] * f[p] for p in POLLUTANTS}))
    pd.DataFrame(rows).round(4).to_csv(OUT / "bias_factors.csv", index=False)
    return pd.concat(parts, ignore_index=True)


def high_days(obs, pred, model):
    """How many measured high-AQI days were found, and the mean error on them."""
    d = obs.merge(pred, on=KEYS, suffixes=("", "_hat")).dropna(subset=["aqi"])
    hat = aqi(d[[p + "_hat" for p in POLLUTANTS]].set_axis(POLLUTANTS, axis=1))
    return [{"model": model, "aqi_above": a, "measured": int((d.aqi > a).sum()), "found": int(((d.aqi > a) & (hat > a)).sum()),
             "predicted": int((hat > a).sum()), "mean_error": round((hat - d.aqi)[d.aqi > a].mean(), 1)} for a in (200, 300, 400)]


def score(obs, pred, model):
    """RMSE, R and MAE for each pollutant and for the AQI computed from the six predictions."""
    d = obs.merge(pred, on=KEYS, suffixes=("", "_hat"))
    d["aqi_hat"] = aqi(d[[p + "_hat" for p in POLLUTANTS]].set_axis(POLLUTANTS, axis=1))
    rows = []
    for p in ["aqi", *POLLUTANTS]:
        e = d[[p, p + "_hat"]].dropna()
        err = e[p + "_hat"] - e[p]
        rows.append({"model": model, "target": p, "R": e[p].corr(e[p + "_hat"]), "MAE": err.abs().mean(),
                     "RMSE": np.sqrt((err ** 2).mean()), "bias": err.mean(), "n": len(e)})
    return pd.DataFrame(rows)


def main():
    s = pd.read_feather(PROC / "stations.feather")
    s = s[s.doy >= 7].reset_index(drop=True)  # the GRU needs seven days, and every model gets the same rows
    cols = DAILY + TIME
    np.savez_compressed(PROC / "gru_input.npz", x=pd.read_feather(PROC / "gru_days.feather")[cols].to_numpy("float32"),
                        first_row=s.first_row.to_numpy(), y=s[POLLUTANTS].to_numpy("float32"), fold=s.fold.to_numpy(),
                        region=s.region.to_numpy("U9"), station_id=s.station_id.to_numpy(), date=s.date.dt.strftime("%Y-%m-%d").to_numpy("U10"),
                        inputs=np.array(cols), pollutants=np.array(POLLUTANTS))
    results = []
    for model in MODELS:
        parts = []
        for k in range(5):
            path = PROC / "oof" / f"{model.split(',')[0].replace(' ', '_')}_{k}.feather"
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                train, test = s[s.fold != k], s[s.fold == k]
                assert not set(train.region) & set(test.region)
                test[KEYS].reset_index(drop=True).assign(**{p: predict(model, train, test, p) for p in POLLUTANTS}).to_feather(path)
                print(model, "fold", k, flush=True)
            parts.append(pd.read_feather(path))
        results.append(score(s, pd.concat(parts, ignore_index=True), model))
        if model == "XGBoost":
            # Tested and not used for the maps: it missed the limit set beforehand (see REPORT.md).
            raw, name = pd.concat(parts, ignore_index=True), "XGBoost, bias corrected (not used)"
            fixed = corrected(s, raw)
            results.append(score(s, fixed, name))
            pd.DataFrame(high_days(s, raw, model) + high_days(s, fixed, name)).to_csv(OUT / "high_aqi_days.csv", index=False)
    gru = OUT / "gru_predictions.csv"
    if gru.exists():
        results.append(score(s, pd.read_csv(gru, parse_dates=["date"]), "GRU + attention"))
    else:
        print("GRU + attention: not scored, outputs/gru_predictions.csv is missing (run notebooks/gru_colab.ipynb)")
    r = pd.concat(results, ignore_index=True).round(3)
    r.to_csv(OUT / "scores.csv", index=False)
    print(r.to_string())


if __name__ == "__main__":
    main()
