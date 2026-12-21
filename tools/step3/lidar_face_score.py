#!/usr/bin/env python3
"""lidar_face_score.py OUT_DIR — the A3 pass rule (spec 2026-12-20-lidar-face-observations-design.md §4.2, fixed before the run):
final (w, d) of each sofa / armchair tape against the Webots truth: (1) every |error| <= 2 sigma, (2) mean |error| of lf below base's.
A box is the same with its axes swapped and yaw + 90 deg, so the assignment with the smaller total error is scored (both arms alike)."""
import csv, glob, os, sys
TRUTH = {'sofa_11': (1.80, .92), 'sofa_12': (1.80, .92), 'sofa_17': (1.80, .92), 'sofa_25': (1.80, .92),
         'sofa_13': (1.10, 1.00), 'sofa_16': (1.10, 1.00)}
OTHER = {'bed_28': (.42, .18), 'bed_29': (.42, .18), 'bed_30': (.42, .18)}   # the radiator's visible part: reported, not scored
def final(path):
    row = None
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')): row = r
    return row
def main(out):
    mean = {}
    ok2 = {}
    print('tape,arm,w,d,std_w,std_d,err_w,err_d,z_w,z_d')
    for t, gt in {**TRUTH, **OTHER}.items():
        for arm in ('base', 'fr', 'lf', 'both'):
            f = glob.glob(os.path.join(out, f'{t}_*_{arm}.csv'))
            r = final(f[0]) if f else None
            if r is None: print(f'{t},{arm},MISSING'); ok2[arm] = False; continue
            w, d, sw, sd = (float(r[k]) for k in (W, D, SW, SD))
            if abs(w - gt[0]) + abs(d - gt[1]) > abs(d - gt[0]) + abs(w - gt[1]): w, d, sw, sd = d, w, sd, sw
            ew, ed = w - gt[0], d - gt[1]
            print(f'{t},{arm},{w:.2f},{d:.2f},{sw:.3f},{sd:.3f},{ew:+.2f},{ed:+.2f},{ew/sw:+.1f},{ed/sd:+.1f}')
            if t in TRUTH:
                mean.setdefault(arm, []).extend((abs(ew), abs(ed)))
                ok2[arm] = ok2.get(arm, True) and abs(ew) <= 2 * sw and abs(ed) <= 2 * sd
    for a, v in mean.items(): print(f'{a}: mean |err| {sum(v)/len(v):.3f} m over {len(v)} sizes; all within 2 sigma: {ok2[a]}')
    for a in ('lf', 'both'):
        if a in mean and 'base' in mean:
            print(f"{a}: {'PASS' if ok2[a] and sum(mean[a])/len(mean[a]) < sum(mean['base'])/len(mean['base']) else 'FAIL'}")
W, D, SW, SD = 'w', 'h', 'std_w', 'std_h'
if __name__ == '__main__': main(sys.argv[1])
