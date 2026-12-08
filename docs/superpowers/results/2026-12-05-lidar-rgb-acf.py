#!/usr/bin/env python3
"""ET1: the LiDAR carve's and the RGB contour's OWN within-cell autocorrelation of their per-look present/absent verdicts. IN-SAMPLE.

    python3 -I docs/superpowers/results/2026-12-05-lidar-rgb-acf.py [--out FILE.md] [--csv-dir common/concept_manifest]

Same pipeline family as 2026-12-05-mask-acf.py (ACF by capture time, within visibility cells, centred by cell mean, FD1's block_len),
plus the moving-block bootstrap intervals of 2026-12-05-mask-correlation.py. Base-world truth from FD1's loader (--fd1). Never reads
worlds/heldout/. Data: the batch-1 tours g1x_tour_S01..S12 (per-class *_ai2_log.csv, gt_error.csv). The replay dumps and the scan tapes
are NOT read: they do not carry the existence channels' per-look verdicts (see the report).

Per-look events (one series per ENGINE NODE, because the engine weighs looks on each instance's own history):
  contour  a look = a ZED frame (pkt_ts differs from the node's previous row) on which the contour channel measured something
           (ct_dL != 0; 0 is HOLD = not measured). Event = 1 when ct_dL > 0 (edge excess + depth verdict say present), 0 when ct_dL < 0
           (say absent). ct_dL = llr_occ * tanh(verdict): its sign is the channel's own verdict, no cut. Time = pkt_ts (capture).
  lidar    a look = a fresh sweep: the row's (ex_locc, ex_lfree, ex_ln) differ from the node's previous row and ex_ln > 0 (ex_ln = 0 is
           HOLD). Event = 1 when the carve's surface-return evidence outweighs its through-beam evidence (ex_locc > ex_lfree), else 0.
           ex_lfree is the raw e_free BEFORE the engine's observed-guard zeroes it; e_interior is not logged (see the report).
           Time = the log row's t_ms (the cycle that integrated the sweep; the sweep's own stamp is not logged).
  colour   not an existence channel in this code (nothing in countable_existence.cpp reads colour): not measured.
Truth: a node is attributed to the base-world instance of its class whose centre-to-camera distance best reproduces the node's logged
`range` over its fresh camera rows (camera = gt robot - 0.075 m along the heading, gt_error.csv at pkt_ts); accepted when RMS < 1.0 m and
< 0.7 x the runner-up (the logged range is the SLAM pose's, so a 0.2-0.4 m floor is expected). The ai2 log's cx,cy are in the room's own
frame, not the world's, so they cannot be matched directly. Phantoms and ambiguous nodes are excluded (the question is about objects that exist).
Eligibility: same room as the robot, 0.3 < range <= 8 m (centre of the truth footprint); contour also needs any part of the footprint in
the horizontal FOV (the mask pipeline's fov_fraction > 0). Cells: contour = (in-FOV fraction bin x range bin) as the mask pipeline;
lidar = (range bin x beams-on-object bin ex_ln in [1,15) [15,60) [60,inf), N0 = LidarCoverageN0 = 60).
Pairs: two looks of ONE node in the same cell, in one continuous run (consecutive looks closer than 3 x the channel's median look spacing),
binned by the time between them (TBINS as the mask table).
"""
import argparse, csv, glob, importlib.util, math, os
from collections import defaultdict
import numpy as np

FD1_DEFAULT = ('/home/pbustos/robocomp/components/active_inference.worktrees/model-birth/docs/superpowers/results/'
               '2026-12-03-false-detection.py')
CROSS = '/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing'
FOV_BINS = [0.0, 0.25, 0.5, 0.75, 0.999, 1.001]
TBINS = [0.05, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0]
LN_BINS = [1, 15, 60, 1e9]
CAM_BACK = 0.075
NBOOT = 400
SEED = 20261205


def load_fd1(path):
    spec = importlib.util.spec_from_file_location('fd1', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fov_fraction(FD, g, cam, fwd):   # verbatim from 2026-12-05-mask-acf.py
    rgt = np.array([fwd[1], -fwd[0]])
    angs = []
    for x, y in list(g.exterior.coords):
        v = np.array([x - cam[0], y - cam[1]])
        dep, lat = float(v @ fwd), float(v @ rgt)
        if dep <= 0:
            return 0.0 if all(float((np.array(p) - np.array(cam)) @ fwd) <= 0 for p in g.exterior.coords) else None
        angs.append(math.atan2(lat, dep))
    lo, hi = min(angs), max(angs)
    if hi - lo < 1e-9:
        return 1.0 if abs(lo) < FD.HFOV / 2 else 0.0
    return max(0.0, min(hi, FD.HFOV / 2) - max(lo, -FD.HFOV / 2)) / (hi - lo)


def phi_centred(cell, a, b):
    """within-cell phi: each cell's mean (of both ends together) removed. cell: int array; a, b: 0/1 arrays."""
    if len(a) < 3:
        return float('nan')
    nc = int(cell.max()) + 1
    cnt = np.bincount(cell, minlength=nc) * 2.0
    sm = np.bincount(cell, weights=a + b, minlength=nc)
    mean = np.divide(sm, cnt, out=np.zeros(nc), where=cnt > 0)
    ca, cb = a - mean[cell], b - mean[cell]
    den = math.sqrt(float(ca @ ca) * float(cb @ cb))
    return float(ca @ cb) / den if den > 0 else float('nan')


def block_len(x):    # FD1's rule, verbatim
    x = np.asarray(x, float)
    n = len(x)
    if n < 8 or x.std() == 0:
        return 1
    xc = x - x.mean()
    band = 2 / math.sqrt(n)
    for lag in range(1, n // 4):
        if abs(float(xc[:-lag] @ xc[lag:]) / float(xc @ xc)) < band:
            return lag
    return n // 4


def boot_phi(cell, a, b, L, rng):
    n = len(a)
    if n < 30:
        return float('nan'), float('nan')
    L = max(1, min(L, n))
    nb = math.ceil(n / L)
    out = np.empty(NBOOT)
    for i in range(NBOOT):
        s = rng.integers(0, n - L + 1, nb)
        idx = (s[:, None] + np.arange(L)[None]).ravel()[:n]
        out[i] = phi_centred(cell[idx], a[idx], b[idx])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def boot_rate(x, L, rng):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return float('nan'), float('nan')
    L = max(1, min(L, n))
    nb = math.ceil(n / L)
    out = np.empty(NBOOT)
    for i in range(NBOOT):
        s = rng.integers(0, n - L + 1, nb)
        out[i] = x[(s[:, None] + np.arange(L)[None]).ravel()[:n]].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def f(x, d=3):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


class Pose:
    def __init__(self, path):
        rows = list(csv.DictReader(open(path)))
        self.t = np.array([float(r['ts_ms']) for r in rows])
        self.x = np.array([float(r['gt_x_world']) for r in rows])
        self.y = np.array([float(r['gt_y_world']) for r in rows])
        h = np.array([float(r['gt_theta']) for r in rows])    # world heading (checked against the velocity direction)
        self.c, self.s = np.cos(h), np.sin(h)

    def at(self, t):
        h = math.atan2(float(np.interp(t, self.t, self.s)), float(np.interp(t, self.t, self.c)))
        return float(np.interp(t, self.t, self.x)), float(np.interp(t, self.t, self.y)), h


def read_log(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fd1', default=FD1_DEFAULT)
    ap.add_argument('--out')
    ap.add_argument('--csv-dir')
    args = ap.parse_args()
    FD = load_fd1(args.fd1)
    inst, _, room_polys = FD.truth()
    rb = FD.RANGE_BINS
    rng = np.random.default_rng(SEED)

    def rbin(r):
        return min(int(np.searchsorted(rb, r, side='right')) - 1, len(rb) - 2)

    # looks[channel][class] -> list of series; a series = dict(node, tour, t[], e[], cell[])
    looks = {'contour': defaultdict(list), 'lidar': defaultdict(list)}
    assoc_rows = []
    notime = set()
    for tour in sorted(glob.glob(f'{CROSS}/g1x_tour_S*/')):
        tname = os.path.basename(tour.rstrip('/'))
        if not os.path.exists(tour + 'gt_error.csv'):
            continue
        P = Pose(tour + 'gt_error.csv')
        for lp in sorted(glob.glob(tour + '*_ai2_log.csv')):
            cls = os.path.basename(lp).replace('_ai2_log.csv', '')
            if cls not in inst:
                continue
            bynode = defaultdict(list)
            for r in read_log(lp):
                bynode[r['node']].append(r)
            for node, rows in bynode.items():
                # fresh camera rows -> association
                fr, last = [], None
                for r in rows:
                    ts = r['pkt_ts']
                    if ts != last and float(r['range']) > 0:
                        fr.append(r)
                    last = ts
                if len(fr) < 8:
                    assoc_rows.append((tname, cls, node, len(rows), None, float('nan'), 'too few fresh frames'))
                    continue
                cams = []
                for r in fr:
                    x, y, h = P.at(float(r['pkt_ts']))
                    cams.append((x - CAM_BACK * math.cos(h), y - CAM_BACK * math.sin(h)))
                cams = np.array(cams)
                rg = np.array([float(r['range']) for r in fr])
                sc = []
                for nm, g in inst[cls]:
                    c = np.array(g.centroid.coords[0])
                    sc.append((float(np.sqrt(np.mean((np.hypot(*(cams - c).T) - rg) ** 2))), nm, g))
                sc.sort(key=lambda q: q[0])
                best = sc[0]
                ok = best[0] < 1.0 and (len(sc) == 1 or best[0] < 0.7 * sc[1][0])
                assoc_rows.append((tname, cls, node, len(rows), best[1] if ok else None, best[0],
                                   'ok' if ok else ('rms>=1.0' if best[0] >= 1.0 else 'ambiguous')))
                if not ok:
                    continue
                g = best[2]
                ctr = np.array(g.centroid.coords[0])

                # ---- contour looks
                ts_, ev_, ce_ = [], [], []
                last = None
                for r in rows:
                    ts = r['pkt_ts']
                    fresh = ts != last
                    last = ts
                    if not fresh:
                        continue
                    dl = float(r['ct_dL'])
                    if dl == 0.0:   # HOLD: nothing measured (contour_evidence returns n_reached 0)
                        continue
                    t = float(ts)
                    x, y, h = P.at(t)
                    cam = np.array([x - CAM_BACK * math.cos(h), y - CAM_BACK * math.sin(h)])
                    fwd = np.array([math.cos(h), math.sin(h)])
                    rngm = float(np.hypot(*(ctr - cam)))
                    if FD.room_of(room_polys, x, y) != FD.room_of(room_polys, *ctr) or not (FD.RANGE_MIN < rngm <= FD.RANGE_MAX):
                        continue
                    fv = fov_fraction(FD, g, cam, fwd)
                    if fv is None or fv <= 0.0:
                        continue
                    fi = min(max(int(np.searchsorted(FOV_BINS, fv, side='left')) - 1, 0), len(FOV_BINS) - 2)
                    ts_.append(t); ev_.append(1 if dl > 0 else 0); ce_.append((fi, rbin(rngm)))
                if ts_:
                    looks['contour'][cls].append(dict(node=f'{tname}/{node}', t=np.array(ts_), e=np.array(ev_), cell=ce_))

                # ---- lidar looks (needs the row time t_ms; the older table logs do not carry it)
                if 't_ms' not in rows[0]:
                    notime.add((tname, cls, node))
                    continue
                ts_, ev_, ce_ = [], [], []
                prev = None
                for r in rows:
                    key = (r['ex_locc'], r['ex_lfree'], r['ex_ln'])
                    fresh = key != prev
                    prev = key
                    n = int(float(r['ex_ln']))
                    if not fresh or n <= 0:
                        continue
                    t = float(r['t_ms'])
                    x, y, h = P.at(t)
                    rngm = float(np.hypot(*(ctr - np.array([x, y]))))
                    if FD.room_of(room_polys, x, y) != FD.room_of(room_polys, *ctr) or not (FD.RANGE_MIN < rngm <= FD.RANGE_MAX):
                        continue
                    ni = min(int(np.searchsorted(LN_BINS, n, side='right')) - 1, len(LN_BINS) - 2)
                    ts_.append(t); ev_.append(1 if float(r['ex_locc']) > float(r['ex_lfree']) else 0); ce_.append((ni, rbin(rngm)))
                if ts_:
                    o = np.argsort(ts_, kind='stable')
                    looks['lidar'][cls].append(dict(node=f'{tname}/{node}', t=np.array(ts_)[o], e=np.array(ev_)[o],
                                                    cell=[ce_[i] for i in o]))

    out = []
    P_ = out.append
    csvs = {}
    for ch, title in (('lidar', 'LiDAR carve (surface return vs through-beam)'), ('contour', 'RGB contour (edge + depth verdict)')):
        allt = [np.diff(s['t']) for ss in looks[ch].values() for s in ss if len(s['t']) > 1]
        dts = np.concatenate(allt) / 1000.0 if allt else np.array([0.1])
        dt_med = float(np.median(dts))
        brk = 3.0 * dt_med
        P_(f'\n# {title}\n')
        P_(f'median look spacing {dt_med * 1000:.0f} ms; a run breaks where two consecutive looks are more than {brk * 1000:.0f} ms apart '
           f'(3 x median).\n')
        P_('## Looks and stationary hit rate (event = 1: the channel says present), per class\n')
        P_('| class | nodes | looks | hit rate | 95% block-bootstrap | run block L |\n|---|---|---|---|---|---|')
        acf = {}
        cellrate = {}
        for cls in FD.CLASSES:
            ss = looks[ch].get(cls, [])
            cell_ids, a_by_bin, b_by_bin, c_by_bin = {}, defaultdict(list), defaultdict(list), defaultdict(list)
            pair_key = defaultdict(list)    # bin -> (node index, t0) for ordering
            allev, cellev = [], defaultdict(list)
            for ni, s in enumerate(ss):
                t, e, ce = s['t'] / 1000.0, s['e'], s['cell']
                allev += list(e)
                for c_, e_ in zip(ce, e):
                    cellev[c_].append(e_)
                n = len(t)
                for i in range(n):
                    j = i + 1
                    while j < n and t[j] - t[j - 1] <= brk and t[j] - t[i] < TBINS[-1]:
                        if ce[j] == ce[i]:
                            tb = int(np.searchsorted(TBINS, t[j] - t[i], side='right')) - 1
                            if 0 <= tb < len(TBINS) - 1:
                                cid = cell_ids.setdefault(ce[i], len(cell_ids))
                                a_by_bin[tb].append(e[i]); b_by_bin[tb].append(e[j]); c_by_bin[tb].append(cid)
                        j += 1
            nl = len(allev)
            L = 1
            if nl:
                L = block_len(allev)
                lo, hi = boot_rate(allev, L, rng)
                P_(f'| {cls} | {len(ss)} | {nl} | {f(float(np.mean(allev)))} | [{f(lo)}, {f(hi)}] | {L} |')
            else:
                P_(f'| {cls} | 0 | 0 | n/a | n/a | n/a |')
            acf[cls] = {}
            for tb in range(len(TBINS) - 1):
                a = np.array(a_by_bin[tb], float); b = np.array(b_by_bin[tb], float); c = np.array(c_by_bin[tb], int)
                if len(a) < 3:
                    acf[cls][tb] = (float('nan'), len(a), 1, (float('nan'), float('nan')))
                    continue
                v = phi_centred(c, a, b)
                # FX1 (re-review 4, minor b): never below the class's run block length (FD1's rule on the class's whole look series):
                # a bin's pairs are drawn from that series, so a shorter bin estimate is the rule's low power on a thin bin; the
                # class's alone where the bin's hit the rule's n/4 cap (as 2026-12-05-mask-acf.py)
                Lb0 = block_len(b)
                Lb = L if (len(b) >= 8 and Lb0 >= len(b) // 4) else max(Lb0, L)
                ci = boot_phi(c, a, b, Lb, rng)
                acf[cls][tb] = (v, len(a), Lb, ci)
            cellrate[cls] = {k: (len(v), float(np.mean(v))) for k, v in cellev.items()}
        P_('\n## Within-cell ACF by capture time between two looks: phi [95% block bootstrap] (pairs, L)\n')
        P_('| class | ' + ' | '.join(f'{TBINS[b]:.2f}-{TBINS[b + 1]:.2f} s' for b in range(len(TBINS) - 1)) + ' |\n|---|'
           + '---|' * (len(TBINS) - 1))
        for cls in FD.CLASSES:
            cells = []
            for b in range(len(TBINS) - 1):
                v, n, Lb, ci = acf[cls][b]
                cells.append(f'{f(v)} [{f(ci[0], 2)}, {f(ci[1], 2)}] ({n}, {Lb})' if n >= 3 else 'n/a (0)')
            P_(f'| {cls} | ' + ' | '.join(cells) + ' |')
        P_('\n## Stationary hit rate per visibility cell (n looks, rate); cells with n >= 30\n')
        if ch == 'contour':
            P_('cell = (in-FOV fraction bin, range bin): fov bins ' + ', '.join(f'{FOV_BINS[i]:g}-{FOV_BINS[i+1]:g}' for i in range(len(FOV_BINS) - 1))
               + '; range bins ' + ', '.join(f'{rb[i]:g}-{rb[i+1]:g} m' for i in range(len(rb) - 1)) + '\n')
        else:
            P_('cell = (ex_ln bin, range bin): ex_ln bins [1,15) [15,60) [60,inf); range bins '
               + ', '.join(f'{rb[i]:g}-{rb[i+1]:g} m' for i in range(len(rb) - 1)) + '\n')
        P_('| class | ' + ' | '.join(['cell (a,r): n, rate']) + ' |\n|---|---|')
        for cls in FD.CLASSES:
            items = [f'({k[0]},{k[1]}): {n}, {r:.2f}' for k, (n, r) in sorted(cellrate[cls].items()) if n >= 30]
            P_(f'| {cls} | ' + '; '.join(items) + ' |')
        csvs[ch] = (acf, dt_med)

    P_('\n# Logs without t_ms (LiDAR looks cannot be time-tagged): ' + ', '.join(f'{a}/{b}/{c}' for a, b, c in sorted(notime)) + '\n')
    P_('\n# Node-to-truth attribution\n')
    P_('| tour | class | node | rows | truth instance | RMS (m) | verdict |\n|---|---|---|---|---|---|---|')
    for r in assoc_rows:
        P_(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4] or "-"} | {f(r[5], 2)} | {r[6]} |')

    if args.csv_dir:
        for ch, name, what in (('lidar', 'lidar_acf_by_time.csv', 'LiDAR carve (surface-return vs through-beam majority)'),
                               ('contour', 'rgb_acf_by_time.csv', 'RGB contour (edge excess + depth verdict sign, ct_dL)')):
            acf, dt_med = csvs[ch]
            with open(os.path.join(args.csv_dir, name), 'w') as fo:
                fo.write(f'# ET1: the {what} channel\'s WITHIN-CELL autocorrelation of its present/absent verdicts, by the CAPTURE time between\n'
                         '# the two looks (same visibility cell, each event centred by its cell mean). MEASURED, IN-SAMPLE (base world, the\n'
                         '# g1x_tour_S01..S12 runs, route-dependent). Same schema as mask_acf_by_time.csv: kind acf, fov_bin = the bin\'s lower\n'
                         '# edge (ms), range_bin = its upper edge (ms), E = pairs, value = phi (empty: unmeasurable), L = the moving-block length\n'
                         '# of the bin\'s pairs in time order (FD1\'s block_len; effective pairs = E / L), never below the class\'s run block\n'
                         '# length (the class\'s alone where the bin\'s hit the rule\'s n/4 cap; FX1).\n'
                         '# Written by docs/superpowers/results/2026-12-05-lidar-rgb-acf.py --csv-dir. The time axis of the lidar rows is the ai2\n'
                         '# log row time (the sweep stamp is not logged); the contour rows use the ZED capture stamp.\n'
                         f'# look_spacing_median_ms {dt_med * 1000:.1f}\n')
                fo.write('class,kind,fov_bin,range_bin,D,E,value,L\n')
                for cls in FD.CLASSES:
                    for b in range(len(TBINS) - 1):
                        v, n, Lb, _ = acf[cls][b]
                        fo.write(f'{cls},acf,{TBINS[b] * 1000:.0f},{TBINS[b + 1] * 1000:.0f},,{n},'
                                 f'{"" if math.isnan(v) else f"{v:.4f}"},{Lb}\n')
    txt = '\n'.join(out)
    print(txt)
    if args.out:
        with open(args.out, 'w') as fo:
            fo.write(txt + '\n')


if __name__ == '__main__':
    main()
