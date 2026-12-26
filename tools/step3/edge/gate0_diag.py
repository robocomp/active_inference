#!/usr/bin/env python3
"""gate0_diag.py — AFTER the gate failed, changes no verdict: is the failure the likelihood or the sampler? The failing case solid/whole, the gate's own scans
(same seeds), with 4x the moves; and the profile of the log likelihood over w at the truth (all else true)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate0 as g, numpy as np
from multiprocessing import Pool
def one(seed):
    rng = np.random.default_rng([seed, 0, False]); d = g.Data(*g.scan(g.SOLID, 'whole', rng)); x = g.smc(d, np.random.default_rng(1000 + seed), moves=24)
    ws = np.array([1.6, 1.7, 1.75, 1.78, 1.79, 1.80, 1.81, 1.82, 1.85, 1.9, 2.0, 2.2, 2.5]); t = np.zeros((len(ws), 9)); t[:, 2] = ws; t[:, 3] = g.D; t[:, 5] = g.H
    l = g.loglik(t, d); c = np.corrcoef(x[:, 2], x[:, 0])[0, 1]
    return x[:, 2].mean(), x[:, 2].std(), x[:, 3].mean(), x[:, 3].std(), l - l[5], np.quantile(x[:, 2], [.05, .25, .5, .75, .95])
if __name__ == '__main__':
    with Pool(20) as p: R = p.map(one, range(20), chunksize=1)
    A = np.array([r[:4] for r in R]); iw = np.abs(A[:, 0] - g.W) <= 2 * A[:, 1]; i2 = np.abs(A[:, 2] - g.D) <= 2 * A[:, 3]
    print('4x moves, solid/whole: both in 2 sd', (iw & i2).sum(), '/20; w in', iw.sum(), 'd in', i2.sum(), '; w mean', A[:, 0].mean().round(3), 'sd', A[:, 1].mean().round(3), '; d', A[:, 2].mean().round(3), A[:, 3].mean().round(3))
    print('per seed w mean/sd:', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in A[:, :2]))
    print('w quantiles 5 25 50 75 95 (mean over seeds):', np.mean([r[5] for r in R], 0).round(2))
    print('log L(w) - log L(1.80), all else true, w = 1.6 1.7 1.75 1.78 1.79 1.80 1.81 1.82 1.85 1.9 2.0 2.2 2.5:'); print(np.median([r[4] for r in R], 0).round(1))
