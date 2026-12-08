#!/usr/bin/env python3
"""camera_timing.py ROOT RUN [RUN ...] [--pose gt|est] [--boot N] — measure the ZED mask timing error (BB2 rounds 1-2).

What is measured. The countable engine registers a mask against the robot pose at the mask's CAPTURE STAMP t_k. If the pixels
were really exposed at t_k + delta_k, every point of the mask is displaced by the camera's own motion over delta_k — one error
shared by the whole mask (a fresh common-mode). This script measures delta_k's MEAN (a bias, to be compensated) and its SPREAD tau
(the zero-mean jitter the engine's common-mode must cover).

Data: the retina's etc/mask_motion_log.csv (one row per mask: ts_ms = capture stamp, label, Z, xn) and the crossing harness's
gt_error.csv (Webots ground-truth pose gt_x, gt_y, gt_theta, and the localisation estimate est_*), which share one clock.

Method (docs/superpowers/results/2026-12-07-camera-timing.md):
  1. Pure rotation: keep mask rows whose interpolated ground-truth planar speed is < 0.02 m/s. The robot centre is then fixed, so a
     static object's bearing FROM THE ROBOT CENTRE, phi = theta(t) - atan2(x_r, y_r), with (x_r, y_r) = (xn*Z, Z + mount_y) the
     mask centroid in the body frame (x-right, y-forward; the zed sits 7.5 cm BEHIND the centre on the forward axis, mount_y =
     -0.075 m, ROBOT_GEOMETRY.md; round 1 applied it laterally, review N4), is constant in time.
     A lag delta gives phi_k = a - omega_k*delta_k (+ segmentation noise).
  2. Tracks: one label that occurs once per frame, untruncated (trunc == 0), consecutive frames, the robot at one station.
  3. Mean lag: first differences d1 = phi_k - phi_{k-1} against omega_k - omega_{k-1} (the track constant a and any slowly
     varying view effect cancel); robust IRLS (Huber, scale = MAD) slope = -mean lag.
  4. Jitter: second differences d2 = phi_{k+1} - 2 phi_k + phi_{k-1} on triples at nearly constant omega remove the mean lag and
     the smooth view drift; for iid delta_k, var(d2)/6 = sigma_n^2 + tau^2 * omega^2. A robust (MAD) variance per |omega| bin,
     then a weighted least-squares line in omega^2: slope = tau^2, intercept = the still-frame segmentation noise.
  5. Hierarchical bootstrap BY RUN (review N4): resample the runs, then the tracks inside each drawn run — the run is the unit
     the lag varies over, so a track-level bootstrap of the pool understates the interval. Each run is also fitted alone, and the
     between-run variance of the run means var(lag_run) is reported with tau_eff^2 = tau^2 + var(lag_run): a lag we do not know
     for the next run is a variance, not a bias to subtract.
Only pure numbers from files; floats parsed with float() (Python is locale-independent). Never point it at worlds/heldout/ data.
"""
import bisect
import csv
import math
import random
import statistics as st
import sys
from collections import Counter

MOUNT_Y = -0.075      # zed on body: 7.5 cm BEHIND the centre on the forward (y) axis (ROBOT_GEOMETRY.md / robot_concept/shadow.json)
V_STILL = 0.02        # m/s: "pure rotation" selection (the review's selection rule; data selection, not a model constant)
OMEGA_DT_MS = 50.0    # central difference half-width for omega from the ~16 Hz pose series


def load_pose(path, which):
    t, x, y, th = [], [], [], []
    for r in csv.DictReader(open(path)):
        t.append(float(r['ts_ms']))
        x.append(float(r[f'{which}_x']))
        y.append(float(r[f'{which}_y']))
        th.append(float(r[f'{which}_theta']))
    for i in range(1, len(th)):
        while th[i] - th[i - 1] > math.pi:
            th[i] -= 2 * math.pi
        while th[i] - th[i - 1] < -math.pi:
            th[i] += 2 * math.pi
    return t, x, y, th


def interp(t, a, q):
    i = bisect.bisect_left(t, q)
    if i <= 0 or i >= len(t):
        return None
    f = (q - t[i - 1]) / (t[i] - t[i - 1])
    return a[i - 1] + f * (a[i] - a[i - 1])


def tracks_of_run(run_dir, which):
    t, x, y, th = load_pose(f'{run_dir}/gt_error.csv', which)
    gx, gy, _, _ = None, None, None, None
    if which != 'gt':   # station selection always on ground truth (the estimate's own noise must not pick frames)
        tg, xg, yg, _ = load_pose(f'{run_dir}/gt_error.csv', 'gt')
    else:
        tg, xg, yg = t, x, y
    rows = list(csv.DictReader(open(f'{run_dir}/mask_motion_log.csv')))
    count = Counter((r['frame'], r['label']) for r in rows)
    pts = []
    for r in rows:
        if count[(r['frame'], r['label'])] != 1 or float(r['trunc']) > 0.0:
            continue
        q = float(r['ts_ms'])
        Z = float(r['Z'])
        xn = float(r['xn'])
        if not Z > 0.0:
            continue
        p0 = [interp(t, a, q) for a in (x, y, th)]
        pa = interp(t, th, q - OMEGA_DT_MS)
        pb = interp(t, th, q + OMEGA_DT_MS)
        ga = [interp(tg, a, q - OMEGA_DT_MS) for a in (xg, yg)]
        gb = [interp(tg, a, q + OMEGA_DT_MS) for a in (xg, yg)]
        g0 = [interp(tg, a, q) for a in (xg, yg)]
        if None in p0 or None in (pa, pb) or None in ga or None in gb or None in g0:
            continue
        v = math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / (2e-3 * OMEGA_DT_MS)
        if not v < V_STILL:
            continue
        w = (pb - pa) / (2e-3 * OMEGA_DT_MS)
        phi = p0[2] - math.atan2(xn * Z, Z + MOUNT_Y)
        pts.append(dict(label=r['label'], frame=int(r['frame']), t=q, gx=g0[0], gy=g0[1], w=w, phi=phi, xn=xn, Z=Z))
    tracks = {}
    for p in sorted(pts, key=lambda p: (p['label'], p['frame'])):
        L = tracks.setdefault(p['label'], [])
        if L and p['frame'] - L[-1][-1]['frame'] == 1 and math.hypot(p['gx'] - L[-1][0]['gx'], p['gy'] - L[-1][0]['gy']) < 0.03:
            q = L[-1][-1]
            while p['phi'] - q['phi'] > math.pi:
                p['phi'] -= 2 * math.pi
            while p['phi'] - q['phi'] < -math.pi:
                p['phi'] += 2 * math.pi
            L[-1].append(p)
        else:
            L.append([p])
    return [s for L in tracks.values() for s in L if len(s) >= 3]


def mean_lag(tracks):
    xs, ys = [], []
    for s in tracks:
        for a, b in zip(s, s[1:]):
            xs.append(b['w'] - a['w'])
            ys.append(b['phi'] - a['phi'])
    if len(xs) < 10:
        return float('nan'), 0
    k = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    for _ in range(20):   # Huber IRLS, scale = MAD of the residual (association jumps are outliers, not data)
        r = [y - k * x for x, y in zip(xs, ys)]
        m = st.median(r)
        sc = 1.4826 * st.median([abs(e - m) for e in r]) or 1e-9
        wts = [1.0 if abs(e) <= 1.345 * sc else 1.345 * sc / abs(e) for e in r]
        k = sum(w * x * y for w, x, y in zip(wts, xs, ys)) / sum(w * x * x for w, x in zip(wts, xs))
    return -k, sum(1 for x in xs if abs(x) > 0.05)   # the count is the pairs with |d omega| > 0.05 (the ones that carry the slope)


def jitter(tracks, bins=(0.05, 0.2, 0.4, 0.6, 0.8, 1.2)):
    # The bins start at |omega| = 0.05 rad/s ON PURPOSE: in Webots a still camera renders the SAME image, so YOLO returns the same
    # mask and d2 is exactly 0 on ~80% of still triples (printed as a diagnostic). The still-frame noise is therefore not the
    # segmentation noise of a changing image; the intercept of the moving bins is.
    d2 = []
    for s in tracks:
        for a, b, c in zip(s, s[1:], s[2:]):
            w = (a['w'] + b['w'] + c['w']) / 3.0
            if max(abs(a['w'] - w), abs(c['w'] - w)) > 0.1:   # triples at nearly constant omega only
                continue
            d2.append((abs(w), c['phi'] - 2 * b['phi'] + a['phi']))
    pts = []
    for lo, hi in zip(bins, bins[1:]):
        e = [d for w, d in d2 if lo <= w < hi]
        ws = [w for w, d in d2 if lo <= w < hi]
        if len(e) < 30:
            continue
        m = st.median(e)
        var = (1.4826 * st.median([abs(x - m) for x in e])) ** 2 / 6.0
        pts.append((st.mean(w * w for w in ws), var, len(e)))
    if len(pts) < 2:
        return float('nan'), float('nan'), pts
    # WLS of var on omega^2, weights = n / var^2 (variance of a variance estimate ~ 2 var^2 / n)
    W = [n / (v * v) for _, v, n in pts]
    sw = sum(W)
    mx = sum(w * x for w, (x, _, _) in zip(W, pts)) / sw
    my = sum(w * y for w, (_, y, _) in zip(W, pts)) / sw
    b = sum(w * (x - mx) * (y - my) for w, (x, y, _) in zip(W, pts)) / sum(w * (x - mx) ** 2 for w, (x, _, _) in zip(W, pts))
    return b, my - b * mx, pts


def still_identical_fraction(tracks):
    z = n = 0
    for s in tracks:
        for a, b, c in zip(s, s[1:], s[2:]):
            if max(abs(a['w']), abs(b['w']), abs(c['w'])) < 0.05:
                n += 1
                z += (c['phi'] - 2 * b['phi'] + a['phi']) == 0.0
    return z / n if n else float('nan'), n


def ci(a):
    a = sorted(x for x in a if x == x)
    return (a[int(0.025 * len(a))], a[int(0.975 * len(a)) - 1]) if a else (float('nan'),) * 2


def run_spread(per_run):
    """The run means' sample variance and tau_eff^2 = mean-run tau^2 + that variance, from per-run (lag, tau2) pairs."""
    lags = [l for l, _ in per_run if l == l]
    var_lag = st.variance(lags) if len(lags) >= 2 else float('nan')
    return var_lag


def summarize(runs, boot, rng):
    """runs: a list of per-run track lists. Point estimates on the pool; intervals from the run-level bootstrap."""
    pooled = [t for r in runs for t in r]
    lag, n_lag = mean_lag(pooled)
    tau2, sn2, pts = jitter(pooled)
    per_run = [(mean_lag(r)[0], jitter(r)[0]) for r in runs]
    var_lag = run_spread(per_run)
    lags, taus, teffs = [], [], []
    for _ in range(boot):
        drawn = [rng.choice(runs) for _ in runs]                          # the runs
        drawn = [[rng.choice(r) for _ in r] for r in drawn]               # the tracks inside each drawn run
        smp = [t for r in drawn for t in r]
        lags.append(mean_lag(smp)[0])
        t2 = max(0.0, jitter(smp)[0])
        taus.append(math.sqrt(t2))
        if len(runs) >= 2:
            v = run_spread([(mean_lag(r)[0], 0.0) for r in drawn])
            teffs.append(math.sqrt(t2 + v) if v == v else float('nan'))
    return dict(lag=lag, lag_ci=ci(lags), n_lag=n_lag, tau=math.sqrt(max(0.0, tau2)), tau2=tau2, tau_ci=ci(taus),
                var_lag_run=var_lag, tau_eff=math.sqrt(max(0.0, tau2) + var_lag) if var_lag == var_lag else float('nan'),
                tau_eff_ci=ci(teffs), per_run=per_run,
                sigma_n=math.sqrt(max(0.0, sn2)), bins=pts, n_tracks=len(pooled))


def main():
    args = sys.argv[1:]
    which = 'gt'
    boot = 400
    if '--pose' in args:
        i = args.index('--pose'); which = args[i + 1]; del args[i:i + 2]
    if '--boot' in args:
        i = args.index('--boot'); boot = int(args[i + 1]); del args[i:i + 2]
    root, runs = args[0], args[1:]
    if any('heldout' in r for r in [root] + runs):
        sys.exit('refusing heldout data')
    rng = random.Random(0)
    per = []
    for run in runs:
        tr = tracks_of_run(f'{root}/{run}', which)
        per.append(tr)
        s = summarize([tr], boot // 4, rng)   # one run: the bootstrap is over its tracks
        print(f'{run:16s} tracks {s["n_tracks"]:4d}  mean lag {1e3*s["lag"]:+7.1f} ms [{1e3*s["lag_ci"][0]:+6.1f},'
              f'{1e3*s["lag_ci"][1]:+6.1f}]  tau {1e3*s["tau"]:6.1f} ms [{1e3*s["tau_ci"][0]:5.1f},{1e3*s["tau_ci"][1]:5.1f}]'
              f'  sigma_n {1e3*s["sigma_n"]:.1f} mrad')
    s = summarize(per, boot, rng)
    pooled = [t for r in per for t in r]
    print(f'{"POOLED (" + which + ")":16s} tracks {s["n_tracks"]:4d}  mean lag {1e3*s["lag"]:+7.1f} ms [{1e3*s["lag_ci"][0]:+6.1f},'
          f'{1e3*s["lag_ci"][1]:+6.1f}]  tau {1e3*s["tau"]:6.1f} ms [{1e3*s["tau_ci"][0]:5.1f},{1e3*s["tau_ci"][1]:5.1f}]'
          f'  sigma_n {1e3*s["sigma_n"]:.1f} mrad  (lag pairs with |d omega|>0.05: {s["n_lag"]})  [CIs: run-level bootstrap]')
    print(f'  run means: {" / ".join(f"{1e3*l:+.1f}" for l, _ in s["per_run"])} ms   between-run sd {1e3*math.sqrt(s["var_lag_run"]):.1f} ms'
          f'   tau_eff = sqrt(tau^2 + var(lag_run)) = {1e3*s["tau_eff"]:.1f} ms [{1e3*s["tau_eff_ci"][0]:.1f},{1e3*s["tau_eff_ci"][1]:.1f}]')
    f, n = still_identical_fraction(pooled)
    print(f'  still triples (|omega| < 0.05): {n}, identical (d2 == 0): {100*f:.0f}%  -> excluded from the jitter fit')
    print('  |omega| bins: mean omega^2, var(d2)/6 [rad^2], n')
    for x, v, n in s['bins']:
        print(f'    {x:7.4f}  {v:.3e}  {n}')


if __name__ == '__main__':
    main()
