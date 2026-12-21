#!/usr/bin/env python3
"""gate0_rerun.py --check | --run | --score — Gate 0 again with ONLY the sampler replaced; rules in PREREG_RERUN.md (read it first).
--check: compiled likelihood == gate0.loglik, and the sampler on a target with a known answer. Opens no gate scan.
--run:   the 160 gate scans, two starts each; prints ONLY whether the two starts agree, never a distance to the truth.
--score: the pass table; refuses unless --run converged."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gate0 as g, numpy as np, ctypes, math, subprocess, time
from multiprocessing import Pool
OUT = os.environ.get('OUT', '/tmp/gate0_rerun'); os.makedirs(OUT, exist_ok=True); SO = OUT + '/gate0_ll.so'
N, BLOCK, K0, KMAX, TOL_M, TOL_S = 1000, 250, 2000, 16000, .2, .1
class LL:
    def __init__(s, d):
        s.lib = ctypes.CDLL(SO); s.lib.loglik.restype = None; D = ctypes.c_double
        po = np.nan_to_num(d.po, nan=1e9); ph = np.where(po > 1e8, 0., po); f = np.concatenate([a for a, _ in d.fr])
        s.k = [np.ascontiguousarray(a, t) for a, t in ((d.el, float), (d.T0, float), (np.r_[d.start, len(d.wt)], np.int32), (d.ring[d.start], np.int32), (d.pj, float), (po, float),
               (np.sin(ph), float), (np.cos(ph), float), (d.ro, float), (d.wt, float), (np.cumsum([0] + [len(a) for a, _ in d.fr]), np.int32), (np.sin(f), float), (np.cos(f), float),
               (np.concatenate([r for _, r in d.fr]), float))]
        p = [a.ctypes.data_as(ctypes.c_void_p) for a in s.k]
        s.pre = (D(d.o[0]), D(d.o[1]), ctypes.c_int(len(d.el)), p[0], p[1], D(g.ZO), D(g.SR), ctypes.c_int(len(d.start))); s.post = p[2:]
    def __call__(s, x):
        x = np.ascontiguousarray(x, float); out = np.empty(len(x)); v = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        s.lib.loglik(ctypes.c_int(len(x)), v(x), *s.pre, *s.post, v(out)); return out

LEN = np.array([.35, .35, .08, .08, .35, .08, math.radians(3), math.radians(3), math.radians(3), .07, g.SE, g.SE, g.SF, .35, .35, .08])  # size of each move, times 10^U(-3, .5)
def local(x, rng):
    """one move per particle along a physical direction (one side of the box, a shift, a turn about a point, a shared error, a side with its shared error)"""
    n = len(x); y = x.copy(); k = rng.integers(0, 16, n); e = LEN[k] * 10 ** rng.uniform(-3, .5, n) * rng.normal(size=n); c, s = np.cos(x[:, 4]), np.sin(x[:, 4])
    def go(m, bx, by): y[m, 0] += bx[m] * c[m] - by[m] * s[m]; y[m, 1] += bx[m] * s[m] + by[m] * c[m]
    z = np.zeros(n); q = lambda *a: np.isin(k, a)
    go(q(0, 13), e / 2, z); go(q(1, 14), -e / 2, z); y[q(0, 1, 13, 14), 2] += e[q(0, 1, 13, 14)]        # right / left side
    go(q(2, 15), z, -e / 2); go(q(3), z, e / 2); y[q(2, 3, 15), 3] += e[q(2, 3, 15)]                    # front / back side
    go(q(4), e, z); go(q(5), z, e); y[q(6, 7, 8), 4] += e[q(6, 7, 8)]
    for kk, sg in ((7, -1), (8, 1)):                                                                  # turn about a front corner, which stays put
        m = q(kk); a, b = sg * x[m, 2] / 2, -x[m, 3] / 2; c2, s2 = np.cos(y[m, 4]), np.sin(y[m, 4])
        y[m, 0] += a * (c[m] - c2) - b * (s[m] - s2); y[m, 1] += a * (s[m] - s2) + b * (c[m] - c2)
    for kk, i in ((9, 5), (10, 6), (11, 7), (12, 8)): y[q(kk), i] += e[q(kk)]
    y[q(13), 7] -= e[q(13)]; y[q(14), 6] -= e[q(14)]; y[q(15), 8] += e[q(15)]
    return y
BIN, SPAN = .005, 6.
def ends(x, k, c0):
    """where side k (0 right, 1 left, 2 front, 3 back) ends as the DATA see it: outward body coordinate about c0, with the look's shared error added"""
    c, s = np.cos(x[:, 4]), np.sin(x[:, 4]); dx, dy = x[:, 0] - c0[0], x[:, 1] - c0[1]; u, v = c * dx + s * dy, -s * dx + c * dy
    return np.choose(k, [u + x[:, 2] / 2 + x[:, 7], -u + x[:, 2] / 2 + x[:, 6], -v + x[:, 3] / 2 - x[:, 8], v + x[:, 3] / 2])
def side_from(x, other, c0, rng):
    """moves one side to an end drawn from the histogram of the other half's ends (4/5) or uniformly (1/5) -> proposal, log q(old)/q(new)"""
    n = len(x); k = rng.integers(0, 4, n); nb = int(2 * SPAN / BIN); y = x.copy(); lr = np.zeros(n); c, s = np.cos(x[:, 4]), np.sin(x[:, 4]); old = ends(x, k, c0)
    for q in range(4):
        m = np.flatnonzero(k == q); h = np.bincount(((ends(other, np.full(len(other), q), c0) + SPAN) / BIN).astype(int).clip(0, nb - 1), minlength=nb)
        pr = .8 * h / h.sum() + .2 / nb; b = np.searchsorted(np.cumsum(pr), rng.random(len(m))).clip(0, nb - 1); new = -SPAN + (b + rng.random(len(m))) * BIN; e = new - old[m]
        lr[m] = np.log(pr[((old[m] + SPAN) / BIN).astype(int).clip(0, nb - 1)] / pr[b]); sg = 1 if q in (0, 3) else -1
        if q < 2: y[m, 0] += sg * e / 2 * c[m]; y[m, 1] += sg * e / 2 * s[m]; y[m, 2] += e
        else: y[m, 0] -= sg * e / 2 * s[m]; y[m, 1] += sg * e / 2 * c[m]; y[m, 3] += e
    return y, lr
def sweep(x, ll, lp, b, f, pr, c0, rng):
    """each half of the population moved in turn: a local move, a difference of two members of the OTHER half (both symmetric), or a side placed
    where the other half has it (acceptance corrected)"""
    n = len(x); perm = rng.permutation(n)
    for a, o in ((perm[:n // 2], perm[n // 2:]), (perm[n // 2:], perm[:n // 2])):
        y = local(x[a], rng); lr = np.zeros(len(a)); mv = rng.random(len(a)); m = mv < .3; i = rng.integers(0, len(o), len(a)); j = (i + rng.integers(1, len(o), len(a))) % len(o)
        gam = np.where(rng.random(len(a)) < .2, 1., .56 * 10 ** rng.uniform(-1.5, .2, len(a)))[:, None]; y[m] = (x[a] + gam * (x[o[i]] - x[o[j]]) + 1e-5 * rng.normal(size=y.shape))[m]
        h = mv > .7; y[h], lr[h] = side_from(x[a[h]], x[o], c0, rng)
        lq = pr(y); ok = np.isfinite(lq); l2 = np.full(len(a), -np.inf); l2[ok] = f(y[ok])
        acc = ok & (np.log(rng.random(len(a))) < b * (np.where(ok, l2, 0) - ll[a]) + lr + np.where(ok, lq, -np.inf) - lp[a]); w = a[acc]; x[w], ll[w], lp[w] = y[acc], l2[acc], lq[acc]
def anneal(c0, f, pr, rng, moves=20):
    x = g.PM + g.PS * rng.normal(size=(6 * N, 9)); x[:, :2] = c0 + rng.uniform(-2, 2, (6 * N, 2)); x = x[np.isfinite(pr(x))][:N].copy(); ll, lp, b = f(x), pr(x), 0.
    while b < 1:
        def ess(db): w = np.exp(db * ll - (db * ll).max()); return w.sum() ** 2 / (w ** 2).sum()
        lo, hi = 0., 1 - b
        if ess(hi) < .7 * N:
            for _ in range(40): m = .5 * (lo + hi); lo, hi = (m, hi) if ess(m) > .7 * N else (lo, m)
        w = np.exp(hi * ll - (hi * ll).max()); b = 1. if hi >= 1 - b else b + hi; w /= w.sum()
        i = np.searchsorted(np.cumsum(w), (np.arange(N) + rng.random()) / N).clip(0, N - 1); x, ll, lp = x[i].copy(), ll[i].copy(), lp[i].copy()
        for _ in range(moves): sweep(x, ll, lp, b, f, pr, c0, rng)
    return x
def chain(x, f, pr, c0, rng, steps):
    """-> final population and, per block of sweeps, the first and second moments of the state"""
    x = x.copy(); ll, lp = f(x), pr(x); B = []
    for _ in range(steps // BLOCK):
        a = np.zeros((2, 9))
        for _ in range(BLOCK): sweep(x, ll, lp, 1., f, pr, c0, rng); a += np.stack([x.mean(0), (x ** 2).mean(0)])
        B.append(a / BLOCK)
    return x, B
def moments(B): m = np.mean(B[len(B) // 2:], 0); return m[0], np.sqrt(m[1] - m[0] ** 2)
def agree(BA, BB):
    (ma, sa), (mb, sb) = moments(BA), moments(BB); sp = np.sqrt((sa ** 2 + sb ** 2) / 2); return (np.abs(ma - mb) / sp)[2:4], np.abs(sa / sb - 1)[2:4]
def truth_start(rng): x = np.tile(np.array([0, 0, g.W, g.D, 0, g.H, 0, 0, 0.]), (N, 1)); return x + 1e-4 * rng.normal(size=x.shape)
DEV = bool(os.environ.get("DEV"))                                                   # development scans: other seeds, never scored
JOBS = [(sh, c, s) for sh in ("solid", "L") for c in g.CASES for s in (range(100, 103) if DEV else range(20))]
def job(a):
    (sh, case, seed), start, steps, st = a; key = [seed, list(g.CASES).index(case), sh == 'L']
    d = g.Data(*g.scan(g.LSHAPE if sh == 'L' else g.SOLID, case, np.random.default_rng(key))); f = LL(d); pr = lambda x: g.logprior(x, d.c0)
    rng = np.random.default_rng(key + [77, start, steps]); x = st if st is not None else (anneal(d.c0, f, pr, rng) if start == 0 else truth_start(rng))
    return chain(x, f, pr, d.c0, rng, steps)

def build(): subprocess.run(['g++', '-std=c++23', '-O3', '-march=native', '-shared', '-fPIC', '-o', SO, HERE + '/gate0_ll.cpp'], check=True)
def toy(a):
    """known answer: each side of the box has a wall it cannot pass inward, a 1 cm spike worth 9 nats there, and a flat plateau outward (the shape found by gate0_diag.py)"""
    start, seed = a; rng = np.random.default_rng([seed, start]); c0 = np.zeros(2); pr = lambda x: g.logprior(x, c0)
    side = lambda v: np.where(v < .9, -2000. * (.9 - v) - 20, np.where(v < .91, 9., 0.))
    def f(x):
        u = x[:, 0] * np.cos(x[:, 4]) + x[:, 1] * np.sin(x[:, 4]); return side(x[:, 2] / 2 + u) + side(x[:, 2] / 2 - u)
    x = anneal(c0, f, pr, rng) if start == 0 else truth_start(rng); m, s = moments(chain(x, f, pr, c0, rng, KMAX)[1]); return start, m[2], s[2]
def check():
    bad = 0
    for sh in (g.SOLID, g.LSHAPE):
        for case in g.CASES:
            rng = np.random.default_rng([987, len(sh)]); d = g.Data(*g.scan(sh, case, rng)); x = g.PM + g.PS * rng.normal(size=(3000, 9)); x[:, :2] = d.c0 + rng.uniform(-2, 2, (3000, 2))
            x[1000:] = truth_start(rng)[0] + rng.normal(size=(2000, 9)) * np.repeat([.003, .05], 1000)[:, None]; x = x[np.isfinite(g.logprior(x, d.c0))]
            a, b = g.loglik(x, d), LL(d)(x); e = np.abs(a - b).max(); bad += e > 1e-6; print(f'likelihood {len(sh)}-part {case}: {len(x)} particles, worst difference {e:.1e} nats')
    w = np.arange(.1, 4, .001) + .0005; u = np.arange(0, 1.4, .001) + .0005; side = lambda v: np.where(v < .9, -np.inf, np.where(v < .91, 9., 0.)); W, U = np.meshgrid(w, u)
    with np.errstate(invalid='ignore'): p = np.exp(side(W / 2 + U) + side(W / 2 - U) - .5 * ((W - 1.95) / .35) ** 2)
    p /= p.sum(); m = (p * W).sum(); s = math.sqrt((p * W * W).sum() - m * m); print(f'known answer: w {m:.4f} sd {s:.4f}')
    with Pool(20) as q: R = q.map(toy, [(a, b) for a in (0, 1) for b in range(10)], chunksize=1)
    for st in (0, 1):                                                          # unbiased (3 standard errors over 10 chains), and one chain's scatter below the run's tolerance
        A = np.array([r[1:] for r in R if r[0] == st]); se = A.std(0, ddof=1) / math.sqrt(len(A)); z = (A.mean(0) - [m, s]) / se; sc = A[:, 0].std(ddof=1) / s, A[:, 1].std(ddof=1) / s
        ok = np.abs(z).max() < 3 and sc[0] < TOL_M and sc[1] < TOL_S; bad += not ok
        print(f'  start {"truth" if st else "prior"}: w {A[:,0].mean():.4f} sd {A[:,1].mean():.4f}, off by {z.round(1)} standard errors, one chain scatters {sc[0]:.2f} / {sc[1]:.2f} sd {"ok" if ok else "BAD"}')
    print('CHECK', 'BAD' if bad else 'ok'); return bad
def run():
    st = {(j, a): (None, []) for j in JOBS for a in (0, 1)}; tot = 0; t0 = time.time()
    with Pool(int(os.environ.get('JOBS', 28))) as p:
        while True:
            steps = K0 if tot == 0 else tot; ks = list(st)
            for k, (x, B) in zip(ks, p.imap(job, [(j, a, steps, st[j, a][0]) for j, a in ks], chunksize=1)): st[k] = (x, st[k][1] + B)
            tot += steps; A = np.array([np.r_[agree(st[j, 0][1], st[j, 1][1])] for j in JOBS]); bad = (A[:, :2] > TOL_M) | (A[:, 2:] > TOL_S)
            print(f'{tot} sweeps, {time.time() - t0:.0f} s: quantities where the two starts disagree {bad.any(1).sum()} of {len(JOBS)} scans; worst mean gap w {A[:,0].max():.2f} d {A[:,1].max():.2f} sd, worst sd gap w {A[:,2].max():.2f} d {A[:,3].max():.2f}', flush=True)
            for sh in ('solid', 'L'): print('   ', sh, ' '.join(f'{c}:{sum(bad[t].any() for t, J in enumerate(JOBS) if J[:2] == (sh, c))}' for c in g.CASES), flush=True)
            np.savez(OUT + '/posteriors.npz', m=[[moments(st[j, a][1])[0] for a in (0, 1)] for j in JOBS], s=[[moments(st[j, a][1])[1] for a in (0, 1)] for j in JOBS], bad=bad.any(1), sweeps=tot)
            if not bad.any() or tot >= KMAX: break
    print('CONVERGED' if not bad.any() else 'NOT CONVERGED at the cap')
def score():
    if DEV: sys.exit('development scans are not scored')
    z = np.load(OUT + '/posteriors.npz'); M, S, bad = z['m'], z['s'], z['bad']
    if bad.any() and int(z['sweeps']) < KMAX: sys.exit('not converged, not at the cap: no score')
    pm = M.mean(1); ps = np.sqrt((S ** 2 + M ** 2).mean(1) - pm ** 2); T = np.array([g.W, g.D]); allok = True
    inn = lambda m, s: np.abs(m[:, 2:4] - T) <= 2 * s[:, 2:4]
    print(f'sweeps {int(z["sweeps"])}, scans not converged {bad.sum()}\nshape,case,both_in_2sd,(start prior),(start truth),unconverged,w_in,d_in,w_mean,w_sd,d_mean,d_sd,centre_err,H_mean')
    for i in range(8):
        r = slice(20 * i, 20 * i + 20); q = inn(pm[r], ps[r]); both = q.all(1) & ~bad[r]; n = both.sum(); na, nb = (inn(M[r, a], S[r, a]).all(1).sum() for a in (0, 1)); allok &= n >= 19
        print(f'{JOBS[20*i][0]},{JOBS[20*i][1]},{n}/20{"" if n >= 19 else " FAIL"},{na},{nb},{bad[r].sum()},{q[:,0].sum()},{q[:,1].sum()},{pm[r,2].mean():.3f},{ps[r,2].mean():.3f},{pm[r,3].mean():.3f},{ps[r,3].mean():.3f},{np.hypot(pm[r,0],pm[r,1]).mean():.3f},{pm[r,5].mean():.3f}')
    print('GATE 0 RERUN:', 'PASS' if allok else 'FAIL')
if __name__ == '__main__':
    build(); a = sys.argv[1] if len(sys.argv) > 1 else ''
    sys.exit(check() > 0 if a == '--check' else run() if a == '--run' else score() if a == '--score' else __doc__)
