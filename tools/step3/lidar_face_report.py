#!/usr/bin/env python3
"""lidar_face_report.py OUT_DIR  -> markdown, one table per tape (arms: base, fr, lf, both).
Columns from the replay CSV (as step0/summ.py): n updates, cap % (gn_cap), final w, d (= csv 'h'), H, std_w, std_d.
For the face files (--lidar-face-diag): per face k, mean m, mean sigma, mean top_share over all updates, mean sum_q.
NEES is NOT computed: nees_persistent.py scores agent run directories, not replay CSVs.
GT (only where the repo states it): sofa_25 = 1.80 x 0.92 x 0.81 (w, d, H)."""
import csv, glob, os, statistics as S, sys
GT = {'sofa_25': (1.80, 0.92, 0.81)}
ARMS = ['base', 'fr', 'lf', 'both']
out = sys.argv[1]
tapes = sorted({os.path.basename(f).rsplit('_', 1)[0] for f in glob.glob(out + '/*_base.csv')})
def rows(p):
    r = []
    for x in csv.DictReader(open(p)):
        if x.get('gn_cap') in (None, ''): break
        r.append(x)
    return r
for t in tapes:
    short = '_'.join(t.split('_')[:2]); gt = GT.get(short)
    print(f"### {t}" + (f"  (GT w x d x H = {gt[0]} x {gt[1]} x {gt[2]})" if gt else "  (no GT)") + "\n")
    print("| arm | n | cap % | w | d | H | std_w | std_d |" + (" |d-0.92| |" if gt else ""))
    print("|---|---|---|---|---|---|---|---|" + ("---|" if gt else ""))
    for a in ARMS:
        r = rows(f"{out}/{t}_{a}.csv")
        if not r: print(f"| {a} | no rows |"); continue
        l = r[-1]; cap = sum(int(x['gn_cap']) for x in r)
        line = f"| {a} | {len(r)} | {100*cap/len(r):.0f} | {float(l['w']):.2f} | {float(l['h']):.2f} | {float(l['H']):.2f} | {float(l['std_w']):.3f} | {float(l['std_h']):.3f} |"
        if gt: line += f" {abs(float(l['h'])-0.92):.2f} |"
        print(line)
    print("\nLiDAR face terms (mean over updates; k=0,1 = the two x faces, k=2,3 = the two y faces; m = predicted presence, 0 = censored):\n")
    print("| arm | updates with term | sum_q | " + " | ".join(f"k{k} m / sigma / top_share" for k in range(4)) + " |")
    print("|---|---|---|---|---|---|---|")
    for a in ARMS:
        p = f"{out}/{t}_{a}.faces"
        d = list(csv.DictReader(open(p))) if os.path.exists(p) else []
        if not d: print(f"| {a} | 0 | - | - | - | - | - |"); continue
        cells = []
        for k in range(4):
            q = [x for x in d if int(x['k']) == k]
            cells.append(f"{S.mean(float(x['m']) for x in q):.2f} / {S.mean(float(x['sigma']) for x in q):.3f} / {S.mean(float(x['top_share']) for x in q):.2f}")
        nupd = len({x['upd'] for x in d})
        print(f"| {a} | {nupd} | {S.mean(float(x['sum_q']) for x in d):.1f} | " + " | ".join(cells) + " |")
    print()
