"""Detector memory and calibration on present objects (removal census, Task 3 analysis; spec 2026-12-24 §4 Q3).

usage: python3 -I tools/existence/detector_memory.py CROSSING_DIR CENSUS_DIR tourEN [tourEO ...]
  CROSSING_DIR  holds score_stability/<tour>/<tour>_nodes.csv (the stability scorer's node -> GT map)
  CENSUS_DIR    holds <tour>/tracker_<class>.csv (tracker_replay --existence-csv, built at or after 5f664588)

Population: looks where the engine applied the look term (looked, pd > 0, cell >= 0) of nodes mapped to a real GT object
(gt not empty, not '?'). Uses the truth only to pick present objects (the spec's Q3 definition), never errors against it.
Prints (1) the hit/hit correlation by capture-time lag, all pairs and same view cell, with P(miss | miss);
(2) calibration: the engine's predictive P_D of the look (pd_cell) against the hit rate.
"""
import glob
import sys

import numpy as np
import pandas as pd


def load(cross, cen, tours):
    out = []
    for t in tours:
        nd = pd.read_csv(f"{cross}/score_stability/{t}/{t}_nodes.csv", dtype={"id": str, "gt": str}, keep_default_na=False)
        real = set(nd[(nd["gt"] != "") & (~nd["gt"].str.startswith("?"))]["id"])
        for f in sorted(glob.glob(f"{cen}/{t}/tracker_*.csv")):
            ex = pd.read_csv(f, dtype={"id": str})
            ex = ex[(ex["looked"] == 1) & (ex["pd"] > 0) & (ex["cell"] >= 0) & (ex["id"].isin(real))]
            out.append(ex.assign(tour=t, cls=f.rsplit("tracker_", 1)[1][:-4]))
    return pd.concat([o for o in out if len(o)], ignore_index=True)


def lag_pairs(a, max_lag=400):
    res = []
    for _, g in a.sort_values("stamp_ms").groupby(["tour", "id"]):
        s = g["stamp_ms"].to_numpy() / 1000.0
        h = g["hit"].to_numpy().astype(float)
        c = g["cell"].to_numpy()
        for lag in range(1, min(len(s), max_lag)):
            res.append(pd.DataFrame(dict(dt=s[lag:] - s[:-lag], a=h[:-lag], b=h[lag:], same=c[lag:] == c[:-lag])))
    return pd.concat(res, ignore_index=True)


def corr(g):
    a, b = g["a"].to_numpy(), g["b"].to_numpy()
    q = float(np.mean(np.r_[a, b]))
    r = float(((a - q) * (b - q)).mean() / (q * (1 - q))) if 0 < q < 1 else float("nan")
    miss = (1 - a).sum()
    return pd.Series(dict(n=len(g), p_hit=round(q, 3), r=round(r, 3), p_miss_after_miss=round(((1 - a) * (1 - b)).sum() / max(miss, 1), 3)))


def main(argv):
    cross, cen, tours = argv[0], argv[1], argv[2:]
    a = load(cross, cen, tours)
    p = lag_pairs(a)
    p["lag_s"] = pd.cut(p["dt"], [0, 0.15, 0.3, 0.6, 1.2, 2.5, 5, 10, 20])
    print(f"looks (present objects, look term applied): {len(a)}, hit rate {a['hit'].mean():.3f}, median applied rho {a['rho'].median():.3f}")
    print("\nhit/hit correlation by lag, all pairs")
    print(p.groupby("lag_s", observed=True).apply(corr, include_groups=False).to_string())
    print("\nsame view cell")
    print(p[p["same"]].groupby("lag_s", observed=True).apply(corr, include_groups=False).to_string())
    a = a.assign(pbin=pd.cut(a["pd_cell"], [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]))
    print("\ncalibration: predictive P_D of the look (pd_cell) vs hit rate")
    print(a.groupby("pbin", observed=True).agg(n=("hit", "size"), predicted=("pd_cell", "mean"), hit_rate=("hit", "mean")).round(3).to_string())
    print("\nby class")
    print(a.groupby("cls").agg(n=("hit", "size"), predicted=("pd_cell", "mean"), hit_rate=("hit", "mean")).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
