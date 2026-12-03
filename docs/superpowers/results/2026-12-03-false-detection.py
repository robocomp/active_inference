#!/usr/bin/env python3
"""FD1: per-class false-detection model of the ZED detector, measured from the retina mask dumps against Webots truth.

    python3 -I docs/superpowers/results/2026-12-03-false-detection.py [--out table.md] [--cache cache.npz]

Offline only: reads the [ZedDump] directories (poses.csv, <stamp>.masks.csv, <stamp>.masks.pts.csv; layout in
retina/src/mask_dump_csv.h on feat/mask-dump) and the BASE world threerooms-piso.wbt. Never reads worlds/heldout.
Writes the numerical tables (markdown) to --out or stdout. Nothing here is fitted; every cut is named where it is used.

Definitions
  mask centre   median (x, y) of the mask's support points (<stamp>.masks.pts.csv, ZED camera frame: x right, y depth,
                z up) placed in the world with the GROUND-TRUTH camera pose of poses.csv (gt_x, gt_y, gt_angle; camera =
                robot - 0.075 m along the heading; heading = -gt_angle; same convention as tools/mask_error/measure_mask_error.py).
  footprint     the truth footprint of every instance of the class: graded layer box for the graded classes (aba_geometry.
                footprints = mesh_extents.layer_box), boundingObject for Desk / RoundTable.
  tolerance     sigma_c = z * sigma_px / f   (z = the mask's median depth, f = 448.1 px, sigma_px = sigma_px_boundary of
                docs/superpowers/results/2026-11-24-step0.md Step 4, per class; chair and hood were not measured there and take
                the refrigerator's 4.51 px, the cleanest box). A mask is TRUE for class c when its centre is within 1 sigma_c
                of the footprint of some instance of c, FALSE otherwise. Sensitivity to this cut is a table of its own.
  in view       an instance is eligible in a frame when it is in the camera's room (room polygon of the ground-truth camera
                position, wbt_rooms.rooms), its footprint centre lies inside the horizontal field of view (hfov 1.9198 rad)
                and 0.3 m < range <= 8 m. Furniture occlusion and the vertical field of view are NOT modelled.
"""
import argparse, csv, math, os, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(REPO, 'tools', 'gt_mesh'), os.path.join(REPO, 'room_concept', 'estimation_scripts', 'scripts')]
import mesh_extents as M            # noqa: E402
import aba_geometry as A            # noqa: E402
import wbt_rooms as W               # noqa: E402
from shapely.geometry import Point, Polygon   # noqa: E402
from scipy.stats import beta as _beta, chi2 as _chi2   # noqa: E402

WBT = '/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso.wbt'
CROSS = '/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing'
DATASETS = [('objects_step0', f'{CROSS}/objects_step0/zed'),
            ('chair_fig_1127', '/home/pbustos/robocomp/components/active_inference/retina/etc/zed_frames_chair_fig_20261127')]
CLASSES = ['chair', 'table', 'refrigerator', 'hood', 'nightstand', 'bed', 'toilet']
# sigma_px_boundary, docs/superpowers/results/2026-11-24-step0.md Step 4 "Measured sensor constants" (bed, table: ceilings)
SIGMA_PX = dict(nightstand=8.56, bed=24.11, toilet=13.05, refrigerator=4.51, table=63.09, chair=4.51, hood=4.51)
EXTRA_TABLES = ('Desk', 'RoundTable')          # table-like Solids the detector calls "table"; boundingObject footprint
HFOV, IMG_W, CAM_BACK = 1.9198, 1280, 0.075
FOCAL = (IMG_W / 2) / math.tan(HFOV / 2)
RANGE_MIN, RANGE_MAX = 0.3, 8.0
RANGE_BINS = [0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 99.0]
SENS = [('0 m', 0.0), ('0.25 m', 0.25), ('0.5 m', 0.5), ('1.0 m', 1.0)]
NBOOT, SEED = 2000, 20261203


# ----------------------------------------------------------------------------- truth
def truth():
    layers = M.world_layers(WBT)
    fps, _ = A.footprints(WBT)
    fp = dict(fps)
    inst = defaultdict(list)       # class -> [(name, polygon)]
    for nm, d in layers.items():
        inst[d['cls']].append((nm, fp[nm]))
    for nm in EXTRA_TABLES:
        inst['table'].append((nm, fp[nm]))
    rooms, _, _ = W.rooms()
    room_polys = {k: Polygon(v['poly']) for k, v in rooms.items()}
    return inst, fps, room_polys


def room_of(room_polys, x, y):
    p = Point(x, y)
    for k, g in room_polys.items():
        if g.contains(p):
            return k
    return 'none'


# ----------------------------------------------------------------------------- data
def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_dataset(tag, d, inst, all_fps, room_polys):
    """-> list of frames (time order); each: dict(t, room, masks=[...], elig={cls: [(name, range, bearing)]})."""
    frames = []
    for row in read_csv(os.path.join(d, 'poses.csv')):
        if row['gt_valid'] != '1':
            continue
        st = row['stamp_ms']
        gx, gy, ga, cz = float(row['gt_x']), float(row['gt_y']), float(row['gt_angle']), float(row['cam_z'])
        h = -ga
        cx, cy = gx - CAM_BACK * math.cos(h), gy - CAM_BACK * math.sin(h)
        fwd, rgt = np.array([math.cos(h), math.sin(h)]), np.array([math.sin(h), -math.cos(h)])
        mp = os.path.join(d, f'{st}.masks.csv')
        if not os.path.exists(mp):
            continue
        rows = read_csv(mp)
        want = [r for r in rows if r['label'] in CLASSES]
        pts = None
        if want:
            pts = np.loadtxt(os.path.join(d, f'{st}.masks.pts.csv'), delimiter=',', skiprows=1, ndmin=2)
        masks = []
        for r in want:
            p = pts[pts[:, 0] == int(r['mask'])][:, 1:4] if pts is not None else np.zeros((0, 3))
            if len(p) == 0:
                continue
            mx, my, mz = np.median(p[:, 0]), np.median(p[:, 1]), np.median(p[:, 2])    # x right, y depth, z up (camera)
            wx, wy = cx + my * fwd[0] + mx * rgt[0], cy + my * fwd[1] + mx * rgt[1]
            masks.append(dict(cls=r['label'], seg=r['segmenter'], conf=float(r['confidence']), npts=int(r['n_points']),
                              depth=float(my), wx=float(wx), wy=float(wy), cam=(cx, cy)))
        room = room_of(room_polys, cx, cy)
        elig = {}
        for c in CLASSES:
            lst = []
            for nm, g in inst[c]:
                ctr = np.array(g.centroid.coords[0])
                v = ctr - np.array([cx, cy])
                rng, dep, lat = float(np.hypot(*v)), float(v @ fwd), float(v @ rgt)
                bearing = math.atan2(lat, dep) if dep > 0 else math.pi
                if room_of(room_polys, *ctr) == room and RANGE_MIN < rng <= RANGE_MAX and abs(bearing) < HFOV / 2:
                    lst.append((nm, rng))
            elig[c] = lst
        frames.append(dict(t=int(st), ds=tag, room=room, masks=masks, elig=elig, cam=(cx, cy), fwd=fwd))
    return frames


# ----------------------------------------------------------------------------- matching
def tol_of(cls, depth, mode):
    """mode: 'sigma' (z*sigma_px/f), ('sigma', k), or ('fixed', metres)."""
    if mode == 'sigma':
        return depth * SIGMA_PX[cls] / FOCAL
    if mode[0] == 'sigma':
        return mode[1] * depth * SIGMA_PX[cls] / FOCAL
    return mode[1]


def match(m, inst, mode):
    """name of the instance of the mask's own class within tolerance, else None."""
    tol = tol_of(m['cls'], m['depth'], mode)
    p = Point(m['wx'], m['wy'])
    best = None
    for nm, g in inst[m['cls']]:
        dd = g.distance(p)
        if dd <= tol and (best is None or dd < best[0]):
            best = (dd, nm)
    return best[1] if best else None


# ----------------------------------------------------------------------------- statistics
def garwood(k, expo, a=0.05):
    lo = 0.0 if k == 0 else _chi2.ppf(a / 2, 2 * k) / 2
    hi = _chi2.ppf(1 - a / 2, 2 * (k + 1)) / 2
    return lo / expo, hi / expo


def clopper(k, n, a=0.05):
    if n == 0:
        return float('nan'), float('nan')
    return (0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1)), (1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k))


def block_len(x):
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


def boot_ratio(num, den, L, rng):
    """moving-block bootstrap 95% interval of sum(num)/sum(den) over a time-ordered series."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n == 0 or den.sum() == 0:
        return float('nan'), float('nan')
    L = max(1, min(L, n))
    nb = math.ceil(n / L)
    out = np.empty(NBOOT)
    for i in range(NBOOT):
        s = rng.integers(0, n - L + 1, nb)
        idx = (s[:, None] + np.arange(L)[None]).ravel()[:n]
        d = den[idx].sum()
        out[i] = num[idx].sum() / d if d > 0 else float('nan')
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def f(x, n=3):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{n}f}'


def iv(lo, hi, n=3):
    return f'[{f(lo, n)}, {f(hi, n)}]'


def med(x):
    return float(np.median(x)) if len(x) else float('nan')


# ----------------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--cache')
    a = ap.parse_args()
    inst, all_fps, room_polys = truth()
    frames = []
    for tag, d in DATASETS:
        frames += load_dataset(tag, d, inst, all_fps, room_polys)
    out = []
    P = out.append
    rng = np.random.default_rng(SEED)

    P('### Truth instances (base world, footprints in Webots metres)\n')
    P('| class | instances (footprint centre) |\n|---|---|')
    for c in CLASSES:
        P(f'| {c} | ' + '; '.join(f'{nm} ({g.centroid.x:.2f}, {g.centroid.y:.2f}) in {room_of(room_polys, g.centroid.x, g.centroid.y)}'
                               for nm, g in inst[c]) + ' |')

    P('\n### Exposure\n')
    P('| dataset | frames | masks of the 7 classes (yolo / semantic) |\n|---|---|---|')
    for tag, _ in DATASETS:
        fr = [x for x in frames if x['ds'] == tag]
        cnt = Counter(m['seg'] for x in fr for m in x['masks'])
        P(f'| {tag} | {len(fr)} | {sum(cnt.values())} ({cnt["yolo"]} / {cnt["semantic"]}) |')
    P(f'| total | {len(frames)} | {sum(len(x["masks"]) for x in frames)} |')
    P('\nFrames by camera room: ' + ', '.join(f'{k} {v}' for k, v in sorted(Counter(x['room'] for x in frames).items())))

    # per-mask verdicts under the primary tolerance
    for x in frames:
        for m in x['masks']:
            m['hit'] = match(m, inst, 'sigma')

    P('\n### Main table (tolerance = 1 sigma_c = z sigma_px / f)\n')
    P('F = frames; false-rate = false masks per frame over ALL frames; Garwood = exact Poisson 95%, boot = moving-block '
      'bootstrap 95% over the time-ordered frames (block = first autocorrelation lag inside +-2/sqrt(n)). '
      'det = (frame, instance) pairs in view with a true mask of the class / pairs in view; CP = Clopper-Pearson, '
      'boot as above. mask-false-fraction = false / all masks of the class.\n')
    P('| class | masks | false | false/frame (Garwood) | false/frame (boot, block) | pairs in view | detected | det rate (CP) | det rate (boot) | false masks / mask (CP) |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    summary = {}
    for c in CLASSES:
        ms = [m for x in frames for m in x['masks'] if m['cls'] == c]
        nfalse = sum(m['hit'] is None for m in ms)
        fser, dser, eser = [], [], []
        for x in frames:
            fser.append(sum(m['hit'] is None for m in x['masks'] if m['cls'] == c))
            e = x['elig'][c]
            names = {m['hit'] for m in x['masks'] if m['cls'] == c and m['hit']}
            eser.append(len(e))
            dser.append(sum(nm in names for nm, _ in e))
        L = block_len(fser)
        Lh = block_len(dser) if sum(eser) else 1
        glo, ghi = garwood(nfalse, len(frames))
        blo, bhi = boot_ratio(fser, np.ones(len(fser)), L, rng)
        E, D = sum(eser), sum(dser)
        clo, chi = clopper(D, E)
        dlo, dhi = boot_ratio(dser, eser, Lh, rng)
        mlo, mhi = clopper(nfalse, len(ms))
        summary[c] = dict(ms=ms, nfalse=nfalse, fser=fser, dser=dser, eser=eser, L=L, Lh=Lh)
        P(f'| {c} | {len(ms)} | {nfalse} | {f(nfalse / len(frames), 4)} {iv(glo, ghi, 4)} | {iv(blo, bhi, 4)} (L={L}) | '
          f'{E} | {D} | {f(D / E if E else float("nan"))} {iv(clo, chi)} | {iv(dlo, dhi)} (L={Lh}) | '
          f'{f(nfalse / len(ms) if ms else float("nan"))} {iv(mlo, mhi)} |')

    P('\n### Likelihood-ratio inputs (per class)\n')
    P('p(mask | object in view) = det rate per (frame, instance). p(false mask) = false per frame. The ratio mixes units '
      '(a probability over a rate), so it is the BM1 odds of "a mask in a frame is the object" only when at most one mask of '
      'the class is expected per frame; the per-mask false fraction above is the unit-free companion.\n')
    P('| class | det rate | false/frame | det rate / (false/frame) | frames with a false mask |\n|---|---|---|---|---|')
    for c in CLASSES:
        s = summary[c]
        E, D = sum(s['eser']), sum(s['dser'])
        fr = s['nfalse'] / len(frames)
        dr = D / E if E else float('nan')
        nz = sum(v > 0 for v in s['fser'])
        P(f'| {c} | {f(dr)} | {f(fr, 4)} | {f(dr / fr if fr > 0 and not math.isnan(dr) else float("nan"), 1)} | {nz} / {len(frames)} |')

    P('\n### Sensitivity of the false verdict to the tolerance\n')
    P('false masks (false per frame). sigma = the primary rule; 2 sigma doubles it; fixed = one metre figure for all classes.\n')
    modes = [('1 sigma_c (primary)', 'sigma'), ('2 sigma_c', ('sigma', 2.0))] + [(f'fixed {n}', ('fixed', v)) for n, v in SENS]
    P('| class | ' + ' | '.join(n for n, _ in modes) + ' |\n|---|' + '---|' * len(modes))
    for c in CLASSES:
        ms = summary[c]['ms']
        cells = []
        for _, md in modes:
            k = sum(match(m, inst, md) is None for m in ms)
            cells.append(f'{k} ({k / len(frames):.4f})')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')
    P('\nDetection rate at the same tolerances:\n')
    P('| class | ' + ' | '.join(n for n, _ in modes) + ' |\n|---|' + '---|' * len(modes))
    for c in CLASSES:
        cells = []
        for _, md in modes:
            E = D = 0
            for x in frames:
                names = {match(m, inst, md) for m in x['masks'] if m['cls'] == c} - {None}
                E += len(x['elig'][c]); D += sum(nm in names for nm, _ in x['elig'][c])
            cells.append(f'{D}/{E} = {D / E:.3f}' if E else 'n/a')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')

    P('\n### Dependence on range (mask depth for false masks; instance range for detections)\n')
    P('| class | ' + ' | '.join(f'{lo:g}-{hi:g} m' if hi < 99 else f'>{lo:g} m' for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:])) +
      ' |\n|---|' + '---|' * (len(RANGE_BINS) - 1))
    for c in CLASSES:
        cells = []
        for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
            ms = [m for m in summary[c]['ms'] if lo <= m['depth'] < hi]
            nf = sum(m['hit'] is None for m in ms)
            E = D = 0
            for x in frames:
                names = {m['hit'] for m in x['masks'] if m['cls'] == c and m['hit']}
                for nm, r in x['elig'][c]:
                    if lo <= r < hi:
                        E += 1; D += nm in names
            cells.append(f'false {nf}/{len(ms)}; det {D}/{E}')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')
    P('\n(false k/n = false masks / all masks of the class in that depth bin; det D/E = detected / in-view pairs in that range bin.)')

    P('\n### Dependence on the camera room\n')
    rooms_seen = sorted({x['room'] for x in frames})
    P('| class | ' + ' | '.join(f'{r} (frames {sum(x["room"] == r for x in frames)})' for r in rooms_seen) + ' |\n|---|' + '---|' * len(rooms_seen))
    for c in CLASSES:
        cells = []
        for r in rooms_seen:
            fr = [x for x in frames if x['room'] == r]
            nf = sum(m['hit'] is None for x in fr for m in x['masks'] if m['cls'] == c)
            nm_ = sum(m['cls'] == c for x in fr for m in x['masks'])
            has = sum(1 for nm, g in inst[c] if room_of(room_polys, g.centroid.x, g.centroid.y) == r)
            cells.append(f'false {nf} of {nm_} masks ({nf / len(fr):.3f}/frame); {has} inst')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')

    P('\n### Frames where the camera room holds NO instance of the class\n')
    P('The clean clutter exposure: every mask of the class here is either through a door or false.\n')
    P('| class | frames | masks | false | false/frame (Garwood) |\n|---|---|---|---|---|')
    for c in CLASSES:
        rs = {k for k, g in room_polys.items() if any(room_of(room_polys, g2.centroid.x, g2.centroid.y) == k for _, g2 in inst[c])}
        fr = [x for x in frames if x['room'] not in rs]
        ms = [m for x in fr for m in x['masks'] if m['cls'] == c]
        nf = sum(m['hit'] is None for m in ms)
        lo, hi = garwood(nf, max(len(fr), 1))
        P(f'| {c} | {len(fr)} | {len(ms)} | {nf} | {f(nf / max(len(fr), 1), 4)} {iv(lo, hi, 4)} |')

    P('\n### By segmenter (false / masks)\n')
    P('| class | yolo | semantic |\n|---|---|---|')
    for c in CLASSES:
        cells = []
        for sg in ('yolo', 'semantic'):
            ms = [m for m in summary[c]['ms'] if m['seg'] == sg]
            cells.append(f'{sum(m["hit"] is None for m in ms)} / {len(ms)}')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')

    P('\n### By dataset (the two runs are separate; a large gap means the pooled number hides a run effect)\n')
    P('| class | ' + ' | '.join(f'{t}: false/frame; det' for t, _ in DATASETS) + ' |\n|---|' + '---|' * len(DATASETS))
    for c in CLASSES:
        cells = []
        for tag, _ in DATASETS:
            fr = [x for x in frames if x['ds'] == tag]
            nf = sum(m['hit'] is None for x in fr for m in x['masks'] if m['cls'] == c)
            E = D = 0
            for x in fr:
                names = {m['hit'] for m in x['masks'] if m['cls'] == c and m['hit']}
                E += len(x['elig'][c]); D += sum(nm in names for nm, _ in x['elig'][c])
            cells.append(f'{nf}/{len(fr)} = {nf / len(fr):.4f}; {D}/{E}')
        P(f'| {c} | ' + ' | '.join(cells) + ' |')

    P('\n### What a false mask sits on, and how it looks\n')
    P('Nearest truth object of ANY class (all furniture footprints of aba_geometry.footprints) to a false mask centre, within 0.5 m; '
      '"none" = no footprint within 0.5 m (wall, floor, unmodelled node). Medians: cloud size n_points, confidence, depth.\n')
    P('| class | false n | on (top 4) | median n_pts false / true | median conf false / true | median depth false / true |\n|---|---|---|---|---|---|')
    for c in CLASSES:
        ms = summary[c]['ms']
        fs = [m for m in ms if m['hit'] is None]
        ts = [m for m in ms if m['hit'] is not None]
        cnt = Counter()
        for m in fs:
            p = Point(m['wx'], m['wy'])
            best = min(((g.distance(p), nm) for nm, g in all_fps), default=(9, 'none'))
            cnt[best[1] if best[0] <= 0.5 else 'none'] += 1
        top = ', '.join(f'{k} {v}' for k, v in cnt.most_common(4)) or '-'
        P(f'| {c} | {len(fs)} | {top} | {f(med([m["npts"] for m in fs]), 0)} / {f(med([m["npts"] for m in ts]), 0)} | '
          f'{f(med([m["conf"] for m in fs]), 2)} / {f(med([m["conf"] for m in ts]), 2)} | '
          f'{f(med([m["depth"] for m in fs]), 2)} / {f(med([m["depth"] for m in ts]), 2)} |')

    P('\n### Class confusion in the other direction (masks of OTHER labels that sit on an instance of each class)\n')
    P('Masks (all 40+ labels are not loaded; only the 7 classes) of a different class of the seven whose centre is within 1 sigma_c '
      'of an instance of this class: e.g. a "table" mask on a chair footprint.\n')
    P('| instance class | other-class masks on it (label: count) |\n|---|---|')
    for c in CLASSES:
        cnt = Counter()
        for x in frames:
            for m in x['masks']:
                if m['cls'] == c:
                    continue
                tol = m['depth'] * SIGMA_PX[m['cls']] / FOCAL
                p = Point(m['wx'], m['wy'])
                if any(g.distance(p) <= tol for _, g in inst[c]):
                    cnt[m['cls']] += 1
        P(f'| {c} | ' + (', '.join(f'{k}: {v}' for k, v in cnt.most_common()) or '-') + ' |')

    txt = '\n'.join(out) + '\n'
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(txt)
    else:
        sys.stdout.write(txt)


if __name__ == '__main__':
    main()
