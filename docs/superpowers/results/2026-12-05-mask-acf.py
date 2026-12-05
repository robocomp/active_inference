#!/usr/bin/env python3
"""ET1 fix round 2 (N2): the mask detector's WITHIN-CELL autocorrelation beyond lag 1, and on re-entry. IN-SAMPLE.

    python3 -I docs/superpowers/results/2026-12-05-mask-acf.py [--fd1 PATH] [--out FILE.md]

Same pipeline as docs/superpowers/results/2026-12-05-mask-correlation.py (feat/model-birth, PMB1 round 3): FD1's loader, base-world
truth and 1 sigma_c matching (2026-12-03-false-detection.py, loaded verbatim from --fd1, default the model-birth worktree's copy),
the same eligibility (same room, 0.3-8 m, any part of the footprint in the horizontal FOV) and the same visibility cells (in-FOV
fraction bin x range bin). Never reads worlds/heldout/.

  continuous-view lag k: the same instance eligible in EVERY dump frame from i to i+k of one run, frames i and i+k in the same cell.
                         phi of the two events, each centred by its cell's mean (as the lag-1 within-cell rho the agent carries).
                         k = 1..20, and the same pairs binned by the CAPTURE time between them (the dump spacing varies).
  re-entry:              eligible at i and at j > i+1, NOT eligible in between (left the view, came back), same cell at both ends,
                         binned by the gap (< 1 s, 1-5 s, > 5 s).
  AR(1)                  the exponential model the agent uses: rho1^(dt / dt_m), rho1 the within-cell lag-1 rho, dt_m the median
                         dump spacing.
"""
import argparse, importlib.util, math, os, sys
import numpy as np
from collections import defaultdict

FD1_DEFAULT = ('/home/pbustos/robocomp/components/active_inference.worktrees/model-birth/docs/superpowers/results/'
               '2026-12-03-false-detection.py')
FOV_BINS = [0.0, 0.25, 0.5, 0.75, 0.999, 1.001]
TBINS = [0.05, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0]


def load_fd1(path):
    spec = importlib.util.spec_from_file_location('fd1', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fov_fraction(FD, g, cam, fwd):   # verbatim from 2026-12-05-mask-correlation.py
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


def centred_phi(pairs):
    """pairs: [(cell, a, b)]; phi with each cell's own mean removed (the within-cell rho of the source doc)."""
    if len(pairs) < 3:
        return float('nan'), len(pairs)
    cells = defaultdict(list)
    for ce, a, b in pairs:
        cells[ce] += [a, b]
    mean = {ce: float(np.mean(v)) for ce, v in cells.items()}
    a = np.array([p[1] - mean[p[0]] for p in pairs], float)
    b = np.array([p[2] - mean[p[0]] for p in pairs], float)
    den = math.sqrt(float(a @ a) * float(b @ b))
    return (float(a @ b) / den if den > 0 else float('nan')), len(pairs)


def f(x, d=3):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fd1', default=FD1_DEFAULT)
    ap.add_argument('--out')
    ap.add_argument('--csv', help='write the within-cell ACF by capture time (common/concept_manifest/mask_acf_by_time.csv)')
    args = ap.parse_args()
    FD = load_fd1(args.fd1)
    inst, all_fps, room_polys = FD.truth()
    frames = []
    for tag, d in FD.DATASETS:
        frames += FD.load_dataset(tag, d, inst, all_fps, room_polys)
    for x in frames:
        for m in x['masks']:
            m['hit'] = FD.match(m, inst, 'sigma')
    dts = [b['t'] - a['t'] for a, b in zip(frames, frames[1:]) if a['ds'] == b['ds']]
    dt_m = float(np.median(dts)) / 1000.0
    rb = FD.RANGE_BINS

    def cell_of(fv, rngm):
        fi = min(max(int(np.searchsorted(FOV_BINS, fv, side='left')) - 1, 0), len(FOV_BINS) - 2)
        ri = min(int(np.searchsorted(rb, rngm, side='right')) - 1, len(rb) - 2)
        return fi, ri

    series = {c: defaultdict(dict) for c in FD.CLASSES}   # class -> instance -> frame index -> (event, cell, ds, t)
    for i, x in enumerate(frames):
        cam, fwd = np.array(x['cam']), x['fwd']
        for c in FD.CLASSES:
            names = {m['hit'] for m in x['masks'] if m['cls'] == c and m['hit']}
            for nm, g in inst[c]:
                ctr = np.array(g.centroid.coords[0])
                rngm = float(np.hypot(*(ctr - cam)))
                if FD.room_of(room_polys, *ctr) != x['room'] or not (FD.RANGE_MIN < rngm <= FD.RANGE_MAX):
                    continue
                fv = fov_fraction(FD, g, cam, fwd)
                if fv is None or fv <= 0.0:
                    continue
                series[c][nm][i] = (1 if nm in names else 0, cell_of(fv, rngm), x['ds'], x['t'])

    out = []
    P = out.append
    P(f'IN-SAMPLE (base world, the two FD1 dump runs; route-dependent). Frames {len(frames)}, median dump spacing dt_m = '
      f'{dt_m * 1000:.0f} ms. Never reads worlds/heldout/.\n')
    lagtab, timetab, reent, rho1, blk, blk_cls = {}, {}, {}, {}, {}, {}
    for c in FD.CLASSES:
        bylag = {k: [] for k in range(1, 21)}
        bytime = defaultdict(list)
        bytime_t = defaultdict(list)   # the same pairs with (run, capture time, instance, later event), for the block length
        lag1_t = []                    # the within-cell lag-1 pairs (frame, cell, event, next event): the class-level block length
        rbins = defaultdict(list)
        for nm, s in series[c].items():
            idx = sorted(s)
            for a_i, i in enumerate(idx):
                e0, ce0, ds0, t0 = s[i]
                # continuous view: i, i+1, ..., i+k all eligible
                for k in range(1, 21):
                    j = i + k
                    if j not in s or any((i + q) not in s for q in range(1, k)):
                        break
                    e1, ce1, ds1, t1 = s[j]
                    if ds1 != ds0:
                        break
                    if ce1 == ce0:
                        bylag[k].append((ce0, e0, e1))
                        if k == 1:
                            lag1_t.append((i, ce0, e0, e1))
                        dt = (t1 - t0) / 1000.0
                        tb = int(np.searchsorted(TBINS, dt, side='right')) - 1
                        if 0 <= tb < len(TBINS) - 1:
                            bytime[tb].append((ce0, e0, e1))
                            bytime_t[tb].append((ds0, t0, nm, e1))
                # re-entry: the next eligible frame after a gap in eligibility
                if a_i + 1 < len(idx):
                    j = idx[a_i + 1]
                    if j > i + 1:
                        e1, ce1, ds1, t1 = s[j]
                        if ds1 == ds0 and ce1 == ce0:
                            gap = (t1 - t0) / 1000.0
                            rbins[0 if gap < 1 else 1 if gap < 5 else 2].append((ce0, e0, e1))
        lagtab[c] = {k: centred_phi(v) for k, v in bylag.items()}
        timetab[c] = {b: centred_phi(v) for b, v in bytime.items()}
        # ET1 fix round 4 (re-review 3, I-b): the bin's pairs are serially dependent (overlapping windows of one time-ordered series),
        # so its sampling precision is pairs / L, not pairs. L = FD1's moving-block rule (block_len: the first autocorrelation lag
        # inside +-2/sqrt(n)) over the bin's pairs in capture order -- the rule the PMB bootstrap (2026-12-05-mask-correlation.py) uses.
        blk_bin = {b: FD.block_len([q[3] for q in sorted(v, key=lambda q: (q[0], q[1], q[2]))]) for b, v in bytime_t.items()}
        # FX1 (re-review 4, minor b): the CLASS-level block length -- FD1's rule over the class's within-cell lag-1 pairs in frame
        # order, the series and rule of the PMB doc's "within-cell ... block L" column (2026-12-05-mask-correlation.py; hood 24).
        # A bin's pairs are drawn from that same event series, so its dependence is not shorter than the series' own; a bin's own
        # estimate below it is the rule's low power on a thin bin (it declares independence at the first lag inside +-2/sqrt(n),
        # 0.39 on hood's 26 pairs), not a measurement. And a bin whose L hit the rule's n/4 cap carries no estimate at all.
        # So: L = the class's when the bin's is capped, else max(bin's, class's). Conservative: more dependence, more shrinkage.
        l1 = sorted(lag1_t)
        Lc = FD.block_len([q[3] for q in l1]) if l1 else 1
        blk_cls[c] = Lc
        blk[c] = {}
        for b, v in bytime_t.items():
            nb_ = len(v)
            capped = nb_ >= 8 and blk_bin[b] >= nb_ // 4
            blk[c][b] = Lc if capped else max(blk_bin[b], Lc)
        reent[c] = {b: centred_phi(v) for b, v in rbins.items()}
        rho1[c] = lagtab[c][1][0]

    P('## Within-cell ACF by dump-frame lag (continuous view)\n')
    P('phi [pairs]; AR(1) = rho1^k (k dump frames ≈ k·dt_m).\n')
    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    P('| class | ' + ' | '.join(f'k={k}' for k in ks) + ' |\n|---|' + '---|' * len(ks))
    for c in FD.CLASSES:
        P(f'| {c} | ' + ' | '.join(f'{f(lagtab[c][k][0])} [{lagtab[c][k][1]}]' for k in ks) + ' |')
        r1 = rho1[c]
        if not math.isnan(r1):
            P(f'| {c} AR(1) | ' + ' | '.join(f(r1 ** k) for k in ks) + ' |')

    P('\n## Within-cell ACF by CAPTURE time between the two frames (continuous view)\n')
    P('| class | ' + ' | '.join(f'{TBINS[b]:.2f}-{TBINS[b + 1]:.2f} s' for b in range(len(TBINS) - 1)) + ' |\n|---|'
      + '---|' * (len(TBINS) - 1))
    for c in FD.CLASSES:
        P(f'| {c} | ' + ' | '.join(f'{f(timetab[c].get(b, (float("nan"), 0))[0])} [{timetab[c].get(b, (0, 0))[1]}]'
                                   for b in range(len(TBINS) - 1)) + ' |')
        r1 = rho1[c]
        if not math.isnan(r1):
            mids = [0.5 * (TBINS[b] + TBINS[b + 1]) for b in range(len(TBINS) - 1)]
            P(f'| {c} AR(1) at bin mid | ' + ' | '.join(f(r1 ** (m / dt_m)) for m in mids) + ' |')

    P('\n## Re-entry (left the view and came back; same cell at both ends)\n')
    P('| class | gap < 1 s | gap 1-5 s | gap > 5 s |\n|---|---|---|---|')
    for c in FD.CLASSES:
        P(f'| {c} | ' + ' | '.join(f'{f(reent[c].get(b, (float("nan"), 0))[0])} [{reent[c].get(b, (0, 0))[1]}]' for b in range(3))
          + ' |')

    if args.csv:
        with open(args.csv, 'w') as fo:
            fo.write('# ET1 fix round 2 (N2): the ZED mask detector\'s WITHIN-CELL autocorrelation of its detect/miss verdicts, by the CAPTURE\n'
                     '# time between the two frames (continuous view, same visibility cell, each event centred by its cell mean). MEASURED,\n'
                     '# IN-SAMPLE (base world, the two FD1 dump runs, route-dependent). Same schema as mask_pd_by_visibility.csv: kind acf,\n'
                     '# fov_bin = the bin\'s lower edge (ms), range_bin = its upper edge (ms), E = pairs, value = phi (empty: unmeasurable),\n'
                     '# L = the moving-block length of the bin\'s pairs in capture order (FD1\'s block_len; effective pairs = E / L), and\n'
                     '# never below the class-level L (FD1\'s rule on the class\'s within-cell lag-1 series; the class\'s alone where the bin\'s\n'
                     '# hit the rule\'s n/4 cap): a thin bin\'s own estimate is the rule\'s low power, not a measurement (FX1).\n'
                     f'# Written by docs/superpowers/results/2026-12-05-mask-acf.py --csv. dt_m_ms {dt_m * 1000:.1f}\n')
            fo.write('class,kind,fov_bin,range_bin,D,E,value,L\n')
            for c in FD.CLASSES:
                for b in range(len(TBINS) - 1):
                    v, n = timetab[c].get(b, (float('nan'), 0))
                    fo.write(f'{c},acf,{TBINS[b] * 1000:.0f},{TBINS[b + 1] * 1000:.0f},,{n},{"" if math.isnan(v) else f"{v:.4f}"},'
                             f'{blk[c].get(b, 1)}\n')

    txt = '\n'.join(out)
    print(txt)
    if args.out:
        with open(args.out, 'w') as fo:
            fo.write(txt + '\n')


if __name__ == '__main__':
    main()
