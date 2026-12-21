#!/usr/bin/env python3
"""lidar_face_score.py OUT_DIR — the A3 pass rule (spec 2026-12-20-lidar-face-observations-design.md §4.2, fixed before the run):
final (w, d) of each sofa / armchair tape against the Webots truth: (1) every |error| <= 2 sigma, (2) mean |error| of lf below base's.
Always printed: the row of the class PRIOR ALONE (no data), the do-nothing score every arm has to beat (12-21, Fable rethink §0), and the
centre error against the Webots pose. Arms: base fr lf both, or those given after OUT_DIR.
A box is the same with its axes swapped and yaw + 90 deg, so the assignment with the smaller total error is scored (both arms alike)."""
# Truth: the Webots protos' own boxes (Sofa.proto 1.80 x 1.00, Armchair.proto 1.10 x 1.00). Until 12-21 the sofa depth was wrongly 0.92, the card's prior mean.
import csv, glob, math, os, sys
TRUTH = {'sofa_11': (1.80, 1.00), 'sofa_12': (1.80, 1.00), 'sofa_17': (1.80, 1.00), 'sofa_25': (1.80, 1.00),
         'sofa_13': (1.10, 1.00), 'sofa_16': (1.10, 1.00)}
CENTRE = {**{k: (.725, -2.798) for k in ('sofa_11', 'sofa_12', 'sofa_17', 'sofa_25')}, **{k: (1.764, -1.123) for k in ('sofa_13', 'sofa_16')}}
# room = world - (-4.2535, 4.628) (tools/stage_a/step1_scene.py); proto origins, so ~cm only
PRIOR = (1.95, .92, .35, .08)   # sofa.concept.toml [prior.footprint]
OTHER = {'bed_28': (.42, .18), 'bed_29': (.42, .18), 'bed_30': (.42, .18)}   # the radiator's visible part: reported, not scored
def final(path):
    row = None
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')): row = r
    return row
def count(path):
    R = [r for r in csv.DictReader(l for l in open(path) if not l.startswith('#'))]
    return len(R), sum(int(r['gn_cap']) for r in R)
def main(out, arms):
    mean = {}
    ok2 = {}
    n2 = {}
    pos = {}
    pw, pd, psw, psd = PRIOR
    pe = [e for g in TRUTH.values() for e in (abs(pw - g[0]), abs(pd - g[1]))]
    pn = sum((abs(pw - g[0]) <= 2 * psw) + (abs(pd - g[1]) <= 2 * psd) for g in TRUTH.values())
    print('tape,arm,w,d,std_w,std_d,err_w,err_d,z_w,z_d,err_xy,z2_xy,yaw_deg,upds,capped')
    for t, gt in {**TRUTH, **OTHER}.items():
        for arm in arms:
            f = glob.glob(os.path.join(out, f'{t}_*_{arm}.csv'))
            r = final(f[0]) if f else None
            n, cap = count(f[0]) if f else (0, 0)
            if r is None: print(f'{t},{arm},MISSING'); ok2[arm] = False; continue
            w, d, sw, sd = (float(r[k]) for k in (W, D, SW, SD))
            if abs(w - gt[0]) + abs(d - gt[1]) > abs(d - gt[0]) + abs(w - gt[1]): w, d, sw, sd = d, w, sd, sw
            ew, ed = w - gt[0], d - gt[1]
            xy = ',,'
            if t in CENTRE:
                ex, ey = float(r['cx']) - CENTRE[t][0], float(r['cy']) - CENTRE[t][1]
                z2 = (ex / float(r['std_cx'])) ** 2 + (ey / float(r['std_cy'])) ** 2
                pos.setdefault(arm, []).append((math.hypot(ex, ey), z2))
                xy = f"{math.hypot(ex, ey):.2f},{z2:.1f},{math.degrees(float(r['yaw'])):.0f}"
            print(f'{t},{arm},{w:.2f},{d:.2f},{sw:.3f},{sd:.3f},{ew:+.2f},{ed:+.2f},{ew/sw:+.1f},{ed/sd:+.1f},{xy},{n},{cap}')
            if t in TRUTH:
                mean.setdefault(arm, []).extend((abs(ew), abs(ed)))
                n2[arm] = n2.get(arm, 0) + (abs(ew) <= 2 * sw) + (abs(ed) <= 2 * sd)
                ok2[arm] = ok2.get(arm, True) and abs(ew) <= 2 * sw and abs(ed) <= 2 * sd
    print(f'PRIOR ALONE: mean |err| {sum(pe)/len(pe):.3f} m over {len(pe)} sizes; within 2 sigma {pn}/{len(pe)}')
    for a, v in mean.items():
        c = pos[a]
        print(f'{a}: mean |err| {sum(v)/len(v):.3f} m over {len(v)} sizes; within 2 sigma {n2[a]}/{len(v)}; all: {ok2[a]}; '
              f'centre err mean {sum(e for e, _ in c)/len(c):.3f} m, z2<=6 (95 %) {sum(z <= 5.99 for _, z in c)}/{len(c)}')
    for a in ('lf', 'both'):
        if a in mean and 'base' in mean:
            print(f"{a}: {'PASS' if ok2[a] and sum(mean[a])/len(mean[a]) < sum(mean['base'])/len(mean['base']) else 'FAIL'}")
W, D, SW, SD = 'w', 'h', 'std_w', 'std_h'
if __name__ == '__main__': main(sys.argv[1], sys.argv[2:] or ['base', 'fr', 'lf', 'both'])
