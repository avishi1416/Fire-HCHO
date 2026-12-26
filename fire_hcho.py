"""The core test: does HCHO follow yesterday's late-afternoon fires that MODIS/VIIRS miss?

Input table, one row per grid cell (or district) and day:
  cell, date, hcho, temp_c, fires_polar (MODIS/VIIRS), fires_geo (GK2A or SEVIRI)

1. Remove the part of HCHO explained by temperature and by the cell's own level,
   using only days with no fires of either kind on that day or the day before.
2. Correlate what is left with each fire source, same day and previous day.
3. Give a confidence interval by resampling whole days, because cells on the
   same day are not independent.
"""
import numpy as np
import pandas as pd


def hcho_anomaly(df, fires=("fires_polar", "fires_geo")):
    df = df.sort_values(["cell", "date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    for c in fires:
        prev = df[["cell", "date", c]].assign(date=df.date + pd.Timedelta(days=1)).rename(columns={c: c + "_prev"})
        df = df.merge(prev, on=["cell", "date"], how="left")
    fire_cols = [*fires, *(c + "_prev" for c in fires)]
    clean = df[(df[fire_cols] == 0).all(axis=1)].dropna(subset=["hcho", "temp_c"])
    mean = clean.groupby("cell")[["hcho", "temp_c"]].mean()
    h0, t0 = clean.cell.map(mean.hcho), clean.cell.map(mean.temp_c)
    slope = ((clean.temp_c - t0) * (clean.hcho - h0)).sum() / ((clean.temp_c - t0) ** 2).sum()
    df["hcho_anom"] = df.hcho - df.cell.map(mean.hcho) - slope * (df.temp_c - df.cell.map(mean.temp_c))
    return df


def fire_link(df, n_boot=500, seed=0, cols=("fires_polar", "fires_geo", "fires_polar_prev", "fires_geo_prev"), against=None):
    """Rank correlation of each fire column with the HCHO anomaly, with a 95% interval.

    against: also compare every column with this one, on the same rows and the same resampled days.
    """
    rows, boots = [], {}
    if against:
        df = df.dropna(subset=["hcho_anom", *cols])
    for c in cols:
        rng = np.random.default_rng(seed)
        d = df[["date", "hcho_anom", c]].dropna()
        d = d.assign(x=d.hcho_anom.rank(), y=d[c].rank())
        groups = [g[["x", "y"]].to_numpy() for _, g in d.groupby("date")]
        boot = np.array([np.corrcoef(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).T)[0, 1]
                         for _ in range(n_boot)])
        boots[c] = boot
        rows.append({"fire source": c, "rank r": d.x.corr(d.y), "low": np.quantile(boot, 0.025), "high": np.quantile(boot, 0.975),
                     "cell_days": len(d), "days": len(groups)})
    out = pd.DataFrame(rows)
    if against:
        diff = [boots[c] - boots[against] for c in cols]
        out["minus " + against] = out["rank r"] - out.set_index("fire source")["rank r"][against]
        out["diff_low"], out["diff_high"] = np.quantile(diff, 0.025, axis=1), np.quantile(diff, 0.975, axis=1)
    return out.round(3)


if __name__ == "__main__":  # made-up data with a known answer, to check the code only
    rng = np.random.default_rng(1)
    d = pd.MultiIndex.from_product([range(40), pd.date_range("2024-09-15", "2024-11-30")], names=["cell", "date"]).to_frame(index=False)
    season = d.date >= "2024-10-15"
    d["temp_c"] = 32 - 0.15 * (d.date - d.date.min()).dt.days + rng.normal(0, 1.5, len(d))
    d["fires_geo"] = np.where(season, rng.poisson(3, len(d)), 0)
    d["fires_polar"] = rng.binomial(d.fires_geo, 0.1)
    prev = d.groupby("cell").fires_geo.shift(1).fillna(0)
    d["hcho"] = 150 + 4 * d.temp_c + 12 * prev + rng.normal(0, 25, len(d))
    out = fire_link(hcho_anomaly(d))
    print(out.to_string(index=False))
    best = out.set_index("fire source")["rank r"].idxmax()
    assert best == "fires_geo_prev", best
    print("Recovered the planted answer: yesterday's geostationary fires.")
