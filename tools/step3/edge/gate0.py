#!/usr/bin/env python3
"""gate0.py [--check] — the synthetic gate of the edge-transition candidate, exactly as pre-registered in PREREG.md (read it first).
Frame: the sofa's centre is the origin, yaw 0, its front faces -y. All ranges are horizontal (r cos el)."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import math, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import ndtr, voigt_profile

HERE = os.path.dirname(os.path.abspath(__file__))
def sensor(path=os.path.join(HERE, '../../../countable_concept/tools/replay/helios_sensor_model_webots.txt')):
    kv = dict(l.split('=', 1) for l in open(path) if '=' in l and not l.startswith('#'))
    kv = {k.strip(): v.strip() for k, v in kv.items()}
    return math.radians(float(kv['azimuth_step_deg'])), float(kv['range_sigma_floor_m']), np.radians([float(x) for x in kv['ring_elev_room_deg'].split(',')])
STEP, SR, RINGS = sensor()
ZO, RMAX = 1.11, 6.0
W, D, H = 1.80, .92, .81
SE = math.hypot(.5 * .304 / math.sqrt(12), .01); SF = math.hypot(.5 * .325 / math.sqrt(12), .01)
S2 = SR * math.sqrt(2)
SOLID = [(-W/2, W/2, -D/2, D/2, H)]
LSHAPE = [(-W/2, W/2, -D/2, -D/2 + .645*D, .571*H), (-W/2, W/2, D/2 - .355*D, D/2, H)]
CASES = {'whole': ((0., -D/2 - 2.0), 1.0, None), 'wall': ((0., -D/2 - 2.0), .05, None),
         'oblique': ((-2.4*math.sin(math.pi/4), -2.4*math.cos(math.pi/4)), .5, None), 'cut': ((0., -D/2 - 2.0), 1.0, .35)}

def scan(shape, case, rng):
    """-> origin, rings: list of (el, phi[], r[], label[]) sorted by bearing (0 = toward +y, positive toward +x)."""
    (ox, oy), gap, cut = CASES[case]
    out = []
    phi = np.arange(-math.pi/2 + .02, math.pi/2 - .02, STEP) + rng.uniform(0, STEP)
    if cut is not None: phi = phi[phi <= math.atan2(cut - ox, -D/2 - oy)]
    s, c = np.sin(phi), np.cos(phi)
    for el in RINGS:
        if el >= 0: continue
        T = math.tan(el)
        r = np.full(len(phi), -ZO / T)                                             # the floor
        r = np.minimum(r, np.where(c > 0, (D/2 + gap - oy) / c, np.inf))           # the wall behind
        for sg in (-1, 1): r = np.minimum(r, np.where(s * sg > 1e-9, (4.0 - sg * ox) / np.maximum(s * sg, 1e-9), np.inf))
        lab = np.zeros(len(phi), bool)
        for x0, x1, y0, y1, h in shape:
            with np.errstate(divide='ignore', invalid='ignore'):
                ax, bx, ay, by = (x0 - ox) / s, (x1 - ox) / s, (y0 - oy) / c, (y1 - oy) / c
            lo = np.maximum(np.minimum(ax, bx), np.minimum(ay, by)); hi = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
            lo = np.maximum(lo, (h - ZO) / T); hit = (lo < np.minimum(hi, -ZO / T)) & (lo > 0) & (lo < r)
            r = np.where(hit, lo, r); lab |= hit
        ok = r / math.cos(el) < RMAX
        rn = (r / math.cos(el) + rng.normal(0, SR, len(r))) * math.cos(el)
        out.append((el, phi[ok], rn[ok], lab[ok]))
    return np.array([ox, oy]), out

class Data:
    """The scan reduced to the pre-registered terms: per ring and side the weighted candidate ends, and the ring's range residual set."""
    def __init__(s, o, rings):
        s.o = o; s.el = []; ring, side, pj, po, ro, wt = [], [], [], [], [], []; s.fr = []
        P = []
        for el, phi, r, lab in rings:
            L = np.flatnonzero(lab)
            if len(L) == 0: continue
            k = len(s.el); s.el.append(el); mid = L[len(L) // 2]
            P.append(np.stack([o[0] + r[L] * np.sin(phi[L]), o[1] + r[L] * np.cos(phi[L])], 1))
            s.fr.append((phi[L], r[L]))
            ce = math.cos(el)
            for sg in (-1, 1):
                surv, j = 1.0, mid
                while True:
                    n = j + sg
                    if not (0 <= n < len(phi)) or abs(phi[n] - phi[j]) > 1.5 * STEP:                 # no next ray
                        ring.append(k); side.append(sg); pj.append(phi[j]); po.append(np.nan); ro.append(0.); wt.append(surv); break
                    ps = voigt_profile((r[n] - r[j]) / ce, S2, r[j] / ce * STEP); q = ps / (ps + 1 / RMAX)
                    ring.append(k); side.append(sg); pj.append(phi[j]); po.append(phi[n]); ro.append(r[n]); wt.append(surv * (1 - q))
                    surv *= q; j = n
                    if surv < 1e-6: break
        s.ring, s.side, s.pj, s.po, s.ro, s.wt = map(np.array, (ring, side, pj, po, ro, wt)); s.el = np.array(s.el)
        s.start = np.flatnonzero(np.r_[True, (np.diff(s.ring) != 0) | (np.diff(s.side) != 0)])
        s.c0 = np.concatenate(P).mean(0)
        s.TH, s.T0 = None, -ZO / np.tan(s.el)

def body(x, o):
    """particles in the sensor's frame: rotated origin, half sizes"""
    c, s = np.cos(x[:, 4]), np.sin(x[:, 4]); dx, dy = o[0] - x[:, 0], o[1] - x[:, 1]
    return c * dx + s * dy, -s * dx + c * dy, x[:, 2] / 2, x[:, 3] / 2, x[:, 4]
def slab(x, o, phi):
    """entry / exit horizontal ranges of rays at room bearing phi (n,) through each particle's footprint -> (N, n)"""
    ox, oy, hw, hd, yaw = (a[:, None] for a in body(x, o))
    a = phi[None] + yaw                                     # bearing from +y toward +x; rotating the box by +yaw (ccw) adds to it
    ux, uy = np.sin(a), np.cos(a); ux = np.where(np.abs(ux) < 1e-9, 1e-9, ux); uy = np.where(np.abs(uy) < 1e-9, 1e-9, uy)
    ax, bx, ay, by = (-hw - ox) / ux, (hw - ox) / ux, (-hd - oy) / uy, (hd - oy) / uy
    return np.maximum(np.minimum(ax, bx), np.minimum(ay, by)), np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
def ring_ends(x, d):
    """least / greatest bearing at which each ring meets the 3-D box: extremes of footprint ∩ {s_H <= range <= s_0} -> lo, hi, range there (N, K)"""
    ox, oy, hw, hd, yaw = body(x, d.o)
    sH = (x[:, 5][:, None] - ZO) / np.tan(d.el)[None]; s0 = np.broadcast_to(d.T0[None], sH.shape)
    X, Y, V = [], [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = sx * hw - ox, sy * hd - oy; q = np.hypot(px, py)[:, None]
            X.append(np.broadcast_to(px[:, None], sH.shape)); Y.append(np.broadcast_to(py[:, None], sH.shape)); V.append((q >= sH) & (q <= s0))
    for R in (sH, s0):
        for sg in (-1, 1):
            for r2 in (-1, 1):
                px = (sg * hw - ox)[:, None]; t = R * R - px * px; py = r2 * np.sqrt(np.maximum(t, 0))
                X.append(np.broadcast_to(px, sH.shape)); Y.append(py); V.append((t >= 0) & (np.abs(py + oy[:, None]) <= hd[:, None]))
                py = (sg * hd - oy)[:, None]; t = R * R - py * py; px = r2 * np.sqrt(np.maximum(t, 0))
                X.append(px); Y.append(np.broadcast_to(py, sH.shape)); V.append((t >= 0) & (np.abs(px + ox[:, None]) <= hw[:, None]))
    X, Y, V = np.stack(X), np.stack(Y), np.stack(V)
    ref = np.arctan2(-ox, -oy)[None, :, None]                                       # bearing of the box centre, body frame
    b = (np.arctan2(X, Y) - ref + math.pi) % (2 * math.pi) - math.pi; rr = np.hypot(X, Y)
    lo = np.where(V, b, np.inf); hi = np.where(V, b, -np.inf); il, ih = lo.argmin(0)[None], hi.argmax(0)[None]
    back = (ref - yaw[None, :, None])[0]
    return (np.take_along_axis(lo, il, 0)[0] + back, np.take_along_axis(hi, ih, 0)[0] + back,
            np.take_along_axis(rr, il, 0)[0], np.take_along_axis(rr, ih, 0)[0])

def loglik(x, d):
    lo, hi, rl, rh = ring_ends(x, d)
    lo = lo - x[:, 6][:, None] / rl; hi = hi + x[:, 7][:, None] / rh                # e_L, e_R: metres outward at the box's end
    A, B = lo[:, d.ring], hi[:, d.ring]
    hit = (d.pj >= A) & (d.pj <= B); po = np.nan_to_num(d.po, nan=1e9); nxt = (po >= A) & (po <= B)
    en, ex = slab(x, d.o, np.where(po > 1e8, 0., po)); ex = np.minimum(ex, d.T0[d.ring][None])
    # inside the ring's end bearings AND over the box at that bearing (a ring grazing the top's far corners meets the box twice). A ray that only
    # the shift e_s brings in has no segment, hence no exit to compare with: no contradiction is charged to it.
    nxt &= ex > np.maximum(en, ((x[:, 5][:, None] - ZO) / np.tan(d.el)[None])[:, d.ring])
    t = ndtr((d.ro[None] - ex) / (S2 * np.cos(d.el[d.ring]))[None])
    L = np.add.reduceat(d.wt[None] * hit * (1 - t * nxt), d.start, axis=1)
    ll = np.log(np.maximum(L, 1e-300)).sum(1)
    for k, (phi, r) in enumerate(d.fr):                                             # range along the view
        a, b = slab(x, d.o, phi); sH = ((x[:, 5] - ZO) / math.tan(d.el[k]))[:, None]
        a, b = np.maximum(a, sH), np.minimum(b, d.T0[k]); g = b > a; n = np.maximum(g.sum(1), 1)
        res = np.where(g, (r[None] - a), 0).sum(1) / n - x[:, 8]; ch = np.maximum(np.where(g, b - a, 0).sum(1) / n, 1e-3)
        s = SR * math.cos(d.el[k]) / np.sqrt(n)
        f = .5 * np.exp(-.5 * (res / s) ** 2) / (s * math.sqrt(2 * math.pi)) + .5 * (ndtr(res / s) - ndtr((res - ch) / s)) / ch
        ll += np.where(g.any(1), np.log(np.maximum(f, 1e-300)), -690.)
    return ll
PM = np.array([0, 0, 1.95, .92, 0, .85, 0, 0, 0]); PS = np.array([0, 0, .35, .08, math.radians(3), .07, SE, SE, SF])
def logprior(x, c0):
    z = (x[:, 2:] - PM[2:]) / PS[2:]
    ok = (np.abs(x[:, :2] - c0) <= 2).all(1) & (x[:, 2] > .1) & (x[:, 3] > .1) & (x[:, 5] > .1) & (x[:, 5] < ZO - .02)
    return np.where(ok, -.5 * (z ** 2).sum(1), -np.inf)

def smc(d, rng, N=2000, moves=6, data=True):
    x = PM + PS * rng.normal(size=(4 * N, 9)); x[:, :2] = d.c0 + rng.uniform(-2, 2, (4 * N, 2))
    x = x[np.isfinite(logprior(x, d.c0))][:N]; N = len(x)
    f = (lambda y: loglik(y, d)) if data else (lambda y: np.zeros(len(y)))
    ll, lp, b = f(x), logprior(x, d.c0), 0.0
    while b < 1:
        lo, hi = 0., 1 - b
        def ess(db): w = np.exp(db * ll - (db * ll).max()); return w.sum() ** 2 / (w ** 2).sum()
        if ess(hi) < N / 2:
            for _ in range(40):
                m = .5 * (lo + hi); lo, hi = (m, hi) if ess(m) > N / 2 else (lo, m)
        db = hi; b = min(1, b + db); w = np.exp(db * ll - (db * ll).max()); w /= w.sum()
        i = np.searchsorted(np.cumsum(w), (np.arange(N) + rng.random()) / N).clip(0, N - 1); x, ll, lp = x[i], ll[i], lp[i]
        C = np.linalg.cholesky(np.cov(x.T) + 1e-12 * np.eye(9))
        for m in range(moves * (3 if b >= 1 else 1)):
            y = x + rng.normal(size=x.shape) @ C.T * (2.38 / 3) * rng.choice([1., .4, .15]); lq = logprior(y, d.c0); g = np.isfinite(lq)
            l2 = np.full(N, -np.inf); l2[g] = f(y[g])
            a = np.log(rng.random(N)) < b * (np.where(g, l2, 0) - ll) + lq - lp; a &= g
            x[a], ll[a], lp[a] = y[a], l2[a], lq[a]
    return x
def job(a):
    sh, case, seed = a; rng = np.random.default_rng([seed, list(CASES).index(case), sh == 'L'])
    d = Data(*scan(LSHAPE if sh == 'L' else SOLID, case, rng)); x = smc(d, rng); m, s = x.mean(0), x.std(0)
    return sh, case, seed, m, s

def check():
    rng = np.random.default_rng(0); bad = 0
    for case in CASES:                                     # ray by ray: the rendered label of the SOLID box == the likelihood's own hit test at the truth
        o, rings = scan(SOLID, case, rng); d = Data(o, rings); tr = np.array([[0, 0, W, D, 0, H, 0, 0, 0.]]); miss = n = 0; ent = 0.
        lo, hi, *_ = ring_ends(tr, d); k = 0
        for el, phi, r, lab in rings:
            a, b = slab(tr, o, phi); a = np.maximum(a[0], (H - ZO) / math.tan(el)); b = np.minimum(b[0], -ZO / math.tan(el))
            miss += (lab != (b > a)).sum(); n += len(phi)
            if lab.any():
                miss += ((phi[lab] < lo[0, k] - 1e-9) | (phi[lab] > hi[0, k] + 1e-9)).sum(); k += 1
                if lab.sum() > 20: ent = max(ent, abs((r - a)[lab].mean()) / (SR * math.cos(el) / math.sqrt(lab.sum())))
        ok = miss == 0 and ent < 3.5; bad += not ok
        print(f'{case}: rings on the sofa {len(d.el)}, rays {n}, label mismatches {miss}, worst mean range residual {ent:.1f} sd, terms {len(d.wt)} {"ok" if ok else "BAD"}')
    x = smc(d, rng, data=False); z = np.abs(x.mean(0)[2:] - PM[2:]) / PS[2:]; r = x.std(0)[2:] / PS[2:]
    print('no data: prior recovered, mean off by', z.round(2), 'sd ratio', r.round(2)); bad += z.max() > .12 or np.abs(r - 1).max() > .1
    return bad
if __name__ == '__main__':
    if '--check' in sys.argv: sys.exit(1 if check() else 0)
    jobs = [(sh, c, s) for sh in ('solid', 'L') for c in CASES for s in range(20)]
    with Pool(int(os.environ.get('JOBS', 24))) as p: R = p.map(job, jobs, chunksize=1)
    allok = True
    print('shape,case,both_in_2sd,w_in,d_in,w_mean,w_sd,d_mean,d_sd,centre_err,H_mean')
    for sh in ('solid', 'L'):
        for c in CASES:
            r = [(m, s) for a, b, _, m, s in R if (a, b) == (sh, c)]; m, s = np.array([a for a, _ in r]), np.array([b for _, b in r])
            iw, id_ = np.abs(m[:, 2] - W) <= 2 * s[:, 2], np.abs(m[:, 3] - D) <= 2 * s[:, 3]; n = (iw & id_).sum(); allok &= n >= 19
            print(f'{sh},{c},{n}/20{"" if n >= 19 else " FAIL"},{iw.sum()},{id_.sum()},{m[:,2].mean():.3f},{s[:,2].mean():.3f},{m[:,3].mean():.3f},{s[:,3].mean():.3f},{np.hypot(m[:,0],m[:,1]).mean():.3f},{m[:,5].mean():.3f}')
    print('GATE 0:', 'PASS' if allok else 'FAIL')
