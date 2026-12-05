#!/usr/bin/env python3
"""PMB1 round 3, step (1) of the unblocking order: the ZED mask detector's frame-to-frame correlation and P_D by visibility.

    python3 -I docs/superpowers/results/2026-12-05-mask-correlation.py [--out FILE.md]

Reuses FD1's loader, truth and matching verbatim (docs/superpowers/results/2026-12-03-false-detection.py: the same two dump runs,
the same base-world truth, the same 1 sigma_c tolerance, the same moving-block bootstrap). Never reads worlds/heldout/.

Per class, per (instance, frame) pair where the instance is in the camera's room, 0.3 m < range <= 8 m and ANY part of its footprint
is inside the horizontal FOV: event = 1 if a mask of the class matches that instance in that frame (FD1's rule), else 0.

  rho      the lag-k correlation (phi coefficient) of the event series of one instance over CONSECUTIVE dump frames in which it
           was eligible, pooled over instances; k = 1, 2, 5, 10. Interval: moving-block bootstrap over the time-ordered pairs
           (block = first autocorrelation lag inside +-2/sqrt(n), FD1's rule). Also P(miss), P(miss | previous miss).
  P_D      detected / eligible by (in-FOV fraction of the footprint's horizontal angular extent) x (range bin). A table of counts,
           no curve fitted. Occlusion by furniture and the vertical FOV are not modelled (as in FD1), so these are lower bounds
           where something stands between camera and object, or the object is cut by the image top.
"""
import argparse, importlib.util, math, os, sys
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('fd1', os.path.join(HERE, '2026-12-03-false-detection.py'))
FD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FD)

FOV_BINS = [0.0, 0.25, 0.5, 0.75, 0.999, 1.001]          # last bin = fully in view
FOV_NAMES = ['(0, .25]', '(.25, .5]', '(.5, .75]', '(.75, 1)', '1 (whole)']
LAGS = [1, 2, 5, 10]


def fov_fraction(g, cam, fwd):
    """fraction of the footprint's horizontal angular extent inside +-HFOV/2 (0 if the footprint is behind the camera)."""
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


def phi(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--csv', help='write the P_D counts table (class, fov_bin, range_bin, D, E) and the conditional rho for the agent')
    args = ap.parse_args()
    inst, all_fps, room_polys = FD.truth()
    frames = []
    for tag, d in FD.DATASETS:
        frames += FD.load_dataset(tag, d, inst, all_fps, room_polys)
    for x in frames:
        for m in x['masks']:
            m['hit'] = FD.match(m, inst, 'sigma')
    rng = np.random.default_rng(FD.SEED)
    out = []
    P = out.append

    dts = [b['t'] - a['t'] for a, b in zip(frames, frames[1:]) if a['ds'] == b['ds']]
    P(f'Frames: {len(frames)} (two dump runs). Median spacing between consecutive dump frames {np.median(dts):.0f} ms '
      f'(p10 {np.percentile(dts, 10):.0f}, p90 {np.percentile(dts, 90):.0f}); "lag k" below is k dump frames, not k camera frames.\n')

    # per class: per instance, the time-ordered list of (frame index, event, fov, range)
    series = {c: defaultdict(list) for c in FD.CLASSES}
    for i, x in enumerate(frames):
        cam, fwd = np.array(x['cam']), x['fwd']
        for c in FD.CLASSES:
            names = {m['hit'] for m in x['masks'] if m['cls'] == c and m['hit']}
            for nm, g in inst[c]:
                ctr = np.array(g.centroid.coords[0])
                rngm = float(np.hypot(*(ctr - cam)))
                if FD.room_of(room_polys, *ctr) != x['room'] or not (FD.RANGE_MIN < rngm <= FD.RANGE_MAX):
                    continue
                fv = fov_fraction(g, cam, fwd)
                if fv is None:   # camera inside / straddling the footprint: not a view of the object
                    continue
                if fv <= 0.0:
                    continue
                series[c][nm].append((i, 1 if nm in names else 0, fv, rngm, x['ds']))

    P('## Frame-to-frame correlation of detection / miss events\n')
    P('Pairs = (instance, dump frame) with any part of the footprint in the horizontal FOV, same room, 0.3-8 m. A lag-k pair '
      'needs the SAME instance eligible in two dump frames k apart within one run. rho = phi coefficient; 95 % moving-block '
      'bootstrap over the time-ordered lag pairs.\n')
    P('| class | pairs | P(det) | P(miss) | P(miss \\| prev miss) | rho lag 1 [boot] | rho lag 2 | rho lag 5 | rho lag 10 | block L |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    summary = {}
    for c in FD.CLASSES:
        allev = [e for s in series[c].values() for (_, e, _, _, _) in s]
        lagpairs = {k: [] for k in LAGS}   # (time index, prev, cur)
        for nm, s in series[c].items():
            idx = {fi: (e, ds) for fi, e, _, _, ds in s}
            for fi, e, _, _, ds in s:
                for k in LAGS:
                    if fi - k in idx and idx[fi - k][1] == ds:
                        lagpairs[k].append((fi, idx[fi - k][0], e))
        for k in LAGS:
            lagpairs[k].sort()
        n = len(allev)
        if n == 0:
            P(f'| {c} | 0 | | | | | | | | |'); continue
        pdet = sum(allev) / n
        lp = lagpairs[1]
        prevmiss = [cur for _, prev, cur in lp if prev == 0]
        pmm = (sum(1 - v for v in prevmiss) / len(prevmiss)) if prevmiss else float('nan')
        r = {k: phi([p for _, p, _ in lagpairs[k]], [q for _, _, q in lagpairs[k]]) for k in LAGS}
        # block bootstrap of rho lag 1 over the time-ordered pairs
        a = np.array([p for _, p, _ in lp], float); b = np.array([q for _, _, q in lp], float)
        L = FD.block_len(b) if len(b) else 1
        boots = []
        if len(a) >= 8:
            nb = math.ceil(len(a) / L)
            for _ in range(FD.NBOOT):
                s = rng.integers(0, len(a) - L + 1, nb)
                ii = (s[:, None] + np.arange(L)[None]).ravel()[:len(a)]
                v = phi(a[ii], b[ii])
                if not math.isnan(v):
                    boots.append(v)
        lo, hi = (np.percentile(boots, 2.5), np.percentile(boots, 97.5)) if boots else (float('nan'), float('nan'))
        summary[c] = r[1]
        P(f'| {c} | {n} | {pdet:.3f} | {1 - pdet:.3f} | {FD.f(pmm)} | {FD.f(r[1])} [{FD.f(lo)}, {FD.f(hi)}] | {FD.f(r[2])} | '
          f'{FD.f(r[5])} | {FD.f(r[10])} | {L} |')

    # ── rho WITHIN a visibility cell: both frames of a lag-1 pair in the same (in-FOV fraction bin, range bin) cell, so the slow
    # change of P_D with the view is not counted as correlation (review PMB1 Q4). Pooled over cells as one phi on the pairs.
    rb = FD.RANGE_BINS
    def cell_of(fv, rngm):
        fi = min(max(int(np.searchsorted(FOV_BINS, fv, side='left')) - 1, 0), len(FOV_NAMES) - 1)
        ri = min(int(np.searchsorted(rb, rngm, side='right')) - 1, len(rb) - 2)
        return fi, ri
    P('\n## Frame correlation WITHIN a visibility cell (lag 1)\n')
    P('Both frames of each lag-1 pair in the same (in-FOV fraction bin x range bin) cell, so a change of P_D with the view is not '
      'read as correlation. phi pooled over the within-cell pairs, centred per cell (each cell\'s own mean removed), 95 % '
      'moving-block bootstrap. This is the rho the agent carries (Model.MaskFrameCorrelation).\n')
    P('| class | within-cell lag-1 pairs | rho within cells [boot] | P(miss \\| prev miss) within cells | block L |')
    P('|---|---|---|---|---|')
    rho_cond = {}
    for c in FD.CLASSES:
        pairs = []   # (time, cell, prev, cur)
        for nm, s in series[c].items():
            idx = {fi_: (e, ds, cell_of(fv, rg)) for fi_, e, fv, rg, ds in s}
            for fi_, e, fv, rg, ds in s:
                if fi_ - 1 in idx and idx[fi_ - 1][1] == ds and idx[fi_ - 1][2] == cell_of(fv, rg):
                    pairs.append((fi_, cell_of(fv, rg), idx[fi_ - 1][0], e))
        pairs.sort()
        if len(pairs) < 3:
            P(f'| {c} | {len(pairs)} | n/a | n/a | |'); rho_cond[c] = float('nan'); continue
        cells = defaultdict(list)
        for _, ce, a_, b_ in pairs:
            cells[ce].append((a_, b_))
        mean = {ce: np.mean([v for ab in lst for v in ab]) for ce, lst in cells.items()}
        def phi_c(sel):
            a_ = np.array([p_[2] - mean[p_[1]] for p_ in sel], float); b_ = np.array([p_[3] - mean[p_[1]] for p_ in sel], float)
            den = math.sqrt(float(a_ @ a_) * float(b_ @ b_))
            return float(a_ @ b_) / den if den > 0 else float('nan')
        rc_ = phi_c(pairs)
        pm = [p_[3] for p_ in pairs if p_[2] == 0]
        pmm = (sum(1 - v for v in pm) / len(pm)) if pm else float('nan')
        L = FD.block_len([p_[3] for p_ in pairs])
        boots = []
        nb = math.ceil(len(pairs) / L)
        for _ in range(FD.NBOOT):
            st = rng.integers(0, len(pairs) - L + 1, nb)
            ii = (st[:, None] + np.arange(L)[None]).ravel()[:len(pairs)]
            v_ = phi_c([pairs[i] for i in ii])
            if not math.isnan(v_):
                boots.append(v_)
        lo, hi = (np.percentile(boots, 2.5), np.percentile(boots, 97.5)) if boots else (float('nan'), float('nan'))
        rho_cond[c] = rc_
        P(f'| {c} | {len(pairs)} | {FD.f(rc_)} [{FD.f(lo)}, {FD.f(hi)}] | {FD.f(pmm)} | {L} |')

    P('\n## P_D by visibility: detected / eligible pairs, by in-FOV fraction (rows) and range (columns)\n')
    P('In-FOV fraction = the share of the footprint\'s horizontal angular extent inside the 110 deg FOV. Cells: D/E = rate. '
      'Empty = no pairs. No curve is fitted.\n')
    rb = FD.RANGE_BINS
    rnames = [f'{rb[i]:.0f}-{rb[i + 1]:.0f} m' if rb[i + 1] < 90 else f'>{rb[i]:.0f} m' for i in range(len(rb) - 1)]
    for c in FD.CLASSES:
        P(f'\n### {c}\n')
        P('| in-FOV fraction | ' + ' | '.join(rnames) + ' | all |\n|---|' + '---|' * (len(rnames) + 1))
        cnt = np.zeros((len(FOV_NAMES), len(rnames), 2), int)
        for s in series[c].values():
            for _, e, fv, rngm, _ in s:
                fi = int(np.searchsorted(FOV_BINS, fv, side='left')) - 1
                fi = min(max(fi, 0), len(FOV_NAMES) - 1)
                ri = min(int(np.searchsorted(rb, rngm, side='right')) - 1, len(rnames) - 1)
                cnt[fi, ri, 0] += e; cnt[fi, ri, 1] += 1
        for fi, fn in enumerate(FOV_NAMES):
            cells = [(f'{cnt[fi, ri, 0]}/{cnt[fi, ri, 1]} = {cnt[fi, ri, 0] / cnt[fi, ri, 1]:.2f}' if cnt[fi, ri, 1] else '')
                     for ri in range(len(rnames))]
            D, E = cnt[fi, :, 0].sum(), cnt[fi, :, 1].sum()
            P(f'| {fn} | ' + ' | '.join(cells) + f' | {D}/{E}' + (f' = {D / E:.2f}' if E else '') + ' |')

    # ── PMB1 fix round 2: elapsed time, re-entry, class confusion ──────────────────────────────────────────────────────
    dt_dump = float(np.median(dts))
    P(f'\n## Elapsed time: the measured rho is per {dt_dump:.0f} ms (the median dump spacing)\n')
    P('The agent applies it as rho^(dt / dt_dump) with dt from consecutive mask stamps (review N1). Re-entry pairs test the '
      'per-look restart the synthetic world assumes: the same instance eligible at frame i and again at frame j > i + 1 of the same '
      'run, NOT eligible in between (it left the view and came back). phi of (state at i, state at j), against rho^(dt/dt_dump) '
      'with the class rho measured above (unconditional lag-1, the same frames).\n')
    P('| class | re-entry pairs, gap < 1 s | phi [n] | rho^(dt/dt_dump) mean | gap 1-5 s | phi [n] | rho^(dt/dt_dump) | gap > 5 s | phi [n] |')
    P('|---|---|---|---|---|---|---|---|---|')
    tstamp = [x['t'] for x in frames]
    rho_lag1 = {}
    for c in FD.CLASSES:
        lp = []
        for nm, s_ in series[c].items():
            idx = {fi_: e for fi_, e, _, _, _ in s_}
            lp += [(idx[fi_ - 1], e) for fi_, e, _, _, _ in s_ if fi_ - 1 in idx]
        rho_lag1[c] = phi([a for a, _ in lp], [b for _, b in lp]) if lp else float('nan')
    for c in FD.CLASSES:
        bins = {0: [], 1: [], 2: []}
        for nm, s_ in series[c].items():
            ss = sorted(s_)
            for (fi_, e1, _, _, ds1), (fj, e2, _, _, ds2) in zip(ss, ss[1:]):
                if ds1 != ds2 or fj == fi_ + 1:
                    continue
                gap = (tstamp[fj] - tstamp[fi_]) / 1000.0
                bins[0 if gap < 1 else 1 if gap < 5 else 2].append((e1, e2, gap))
        cells = []
        for k in range(3):
            b = bins[k]
            ph = phi([a for a, _, _ in b], [q for _, q, _ in b]) if len(b) >= 3 else float('nan')
            pred = (np.mean([rho_lag1[c] ** (g / (dt_dump / 1000.0)) for _, _, g in b])
                    if b and not math.isnan(rho_lag1[c]) else float('nan'))
            cells += [f'{len(b)}', f'{FD.f(ph)}', f'{FD.f(pred)}']
        P(f'| {c} | ' + ' | '.join([cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], cells[6], cells[7]]) + ' |')

    # class confusion: a FALSE mask of class c lying on an instance of another class c2 (within c's 1 sigma_c of its footprint),
    # per eligible (frame, c2 instance) pair — P(mask c | object c2 in view) — and the lag-1 persistence of that event.
    P('\n## Class confusion: P(a false mask of class c | an object of class c2 in view), and its frame persistence\n')
    P('Per eligible (frame, c2 instance) pair (same eligibility as above). A false c mask counts for that c2 instance when its centre '
      'is within c\'s 1 sigma_c of the c2 footprint. rho_conf = lag-1 phi of the event over consecutive eligible frames. Only pairs '
      'with at least one event are listed. IN-SAMPLE.\n')
    P('| mask class c | object class c2 | events / pairs | P(c mask \\| c2 in view) | rho_conf (lag 1) |')
    P('|---|---|---|---|---|')
    conf = {}
    for c in FD.CLASSES:
        for c2 in FD.CLASSES:
            if c2 == c:
                continue
            D = E = 0
            lp = []
            for nm, s_ in series[c2].items():
                g = dict(inst[c2])[nm]
                prev = {}
                for fi_, _, fv, rg, ds in s_:
                    ev = 0
                    for m in frames[fi_]['masks']:
                        if m['cls'] == c and m['hit'] is None and g.distance(FD.Point(m['wx'], m['wy'])) <= FD.tol_of(c, m['depth'], 'sigma'):
                            ev = 1; break
                    D += ev; E += 1
                    if fi_ - 1 in prev:
                        lp.append((prev[fi_ - 1], ev))
                    prev[fi_] = ev
            if D > 0:
                rc_ = phi([a for a, _ in lp], [b for _, b in lp]) if lp else float('nan')
                conf[(c, c2)] = (D, E, rc_)
                P(f'| {c} | {c2} | {D} / {E} | {(D + 0.5) / (E + 1):.3f} | {FD.f(rc_)} |')

    # the RESIDUAL clutter: false masks of c that lie on no other-class object — the part a class-confusion term does not explain
    P('\n## Residual clutter: false masks on no object of another class (per frame)\n')
    P('| class | false masks | of which on another class\'s object | residual | residual per frame |\n|---|---|---|---|---|')
    residual = {}
    others = {c: [(c2, g) for c2 in FD.CLASSES if c2 != c for _, g in inst[c2]] for c in FD.CLASSES}
    for c in FD.CLASSES:
        nf = nc = 0
        for x in frames:
            for m in x['masks']:
                if m['cls'] != c or m['hit'] is not None:
                    continue
                nf += 1
                if any(g.distance(FD.Point(m['wx'], m['wy'])) <= FD.tol_of(c, m['depth'], 'sigma') for _, g in others[c]):
                    nc += 1
        residual[c] = (nf - nc, len(frames))
        P(f'| {c} | {nf} | {nc} | {nf - nc} | {(nf - nc) / len(frames):.4f} |')

    if args.csv:
        with open(args.csv, 'w') as fh:
            fh.write('# PMB1: the ZED mask detector P_D by visibility, counts D/E per (class, in-FOV fraction bin, range bin), and the\n'
                     '# lag-1 frame correlation within visibility cells. MEASURED, IN-SAMPLE (base world, two FD1 dump runs, route-dependent).\n'
                     f'# rho_dt_ms {dt_dump:.1f} : the rho values are per this elapsed time (median dump spacing); apply rho^(dt/rho_dt_ms).\n'
                     '# Written by docs/superpowers/results/2026-12-05-mask-correlation.py --csv. fov_edges ' +
                     ' '.join(str(x) for x in FOV_BINS) + ' ; range_edges_m ' + ' '.join(str(x) for x in rb) + '\n')
            fh.write('class,kind,fov_bin,range_bin,D,E,value\n')
            for c in FD.CLASSES:
                cnt = np.zeros((len(FOV_NAMES), len(rb) - 1, 2), int)
                for s_ in series[c].values():
                    for _, e, fv, rg, _ in s_:
                        fi_, ri_ = cell_of(fv, rg)
                        cnt[fi_, ri_, 0] += e; cnt[fi_, ri_, 1] += 1
                for fi_ in range(len(FOV_NAMES)):
                    for ri_ in range(len(rb) - 1):
                        fh.write(f'{c},pd,{fi_},{ri_},{cnt[fi_, ri_, 0]},{cnt[fi_, ri_, 1]},\n')
                v_ = rho_cond.get(c, float('nan'))
                fh.write(f'{c},rho,,,,,{"" if math.isnan(v_) else f"{v_:.4f}"}\n')
                fh.write(f'{c},clutter,,,{residual[c][0]},{residual[c][1]},\n')   # residual false masks / frames
                for (cm, c2), (D, E, rc_) in sorted(conf.items()):
                    if cm == c:   # c masks on c2 objects: D/E, and the persistence (empty = unmeasurable)
                        fh.write(f'{c},conf,{c2},,{D},{E},{"" if math.isnan(rc_) else f"{rc_:.4f}"}\n')
    text = '\n'.join(out) + '\n'
    if args.out:
        with open(args.out, 'w') as fh:
            fh.write(text)
    sys.stdout.write(text)


if __name__ == '__main__':
    main()
