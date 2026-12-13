#!/usr/bin/env python3
"""fit_view_rate.py — the per-view latent detection rate of REAL doors (view_ledger.h view_bern_terms).

Reads door_views_log.csv files (cycle,door,camera,view_id,q,...,hit,...), keeps the ZED rows of the named real doors with q > 0,
aggregates each (file, door, view_id) into (n frames, mean q, soft hits k = sum of the association weight), and fits by maximum
marginal likelihood the Beta-binomial  theta ~ Beta(kappa * c * qbar, kappa * (1 - c * qbar))  (the binomial coefficient is the
same under every value and drops out). Prints kappa, c, and the per-file fits (the spread is the honest uncertainty).

Usage: fit_view_rate.py --doors door_1,door_2,... views_log.csv [views_log.csv ...]
Never pass a phantom or a candidate place: the constants describe DOORS.
"""
import argparse, collections, csv, math
from math import lgamma


def lbeta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def views_of(files, doors):
    V = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for f in files:
        for r in csv.DictReader(open(f, newline='')):
            if r['camera'] != 'zed' or r['door'] not in doors:
                continue
            q = float(r['q'])
            if not q > 0.0:
                continue
            v = V[(f, r['door'], r['view_id'])]
            v[0] += 1
            v[1] += q
            v[2] += min(float(r['hit']), 1.0)
    return [(n, sq / n, k) for n, sq, k in V.values() if n >= 3]


def loglik(views, kappa, c):
    s = 0.0
    for n, mu, k in views:
        m = min(max(c * mu, 1e-4), 1 - 1e-4)
        a, b = kappa * m, kappa * (1 - m)
        s += lbeta(k + a, n - k + b) - lbeta(a, b)
    return s


def fit(views):
    return max((loglik(views, 10 ** e, c / 100), 10 ** e, c / 100)
               for e in [x / 20 for x in range(-20, 61)] for c in range(10, 151, 2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--doors', required=True)
    ap.add_argument('logs', nargs='+')
    a = ap.parse_args()
    doors = set(a.doors.split(','))
    allv = views_of(a.logs, doors)
    ll, kappa, c = fit(allv)
    print(f'pooled: {len(allv)} views, {sum(v[0] for v in allv)} frames: kappa = {kappa:.3g}, c = {c:.2f} (ll {ll:.1f})')
    for f in a.logs:
        v = views_of([f], doors)
        if v:
            ll, kappa, c = fit(v)
            print(f'  {f}: {len(v)} views: kappa = {kappa:.3g}, c = {c:.2f}')
