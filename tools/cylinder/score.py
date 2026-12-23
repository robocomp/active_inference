#!/usr/bin/env python3
"""Task 9 scorer, rules R1-R4 of docs/superpowers/specs/2026-12-23-cylinder-primitive-design.md, applied once, no tuning.
usage: score.py OUTDIR R3_RESULT_TXT R3_CTEST_TXT R4_TXT
CSV columns: stem, truth(cx,cy,H,r), probe(4), front(4), all(4), front_sd(4), all_sd(4), J_probe, J_front, J_all.
Tolerance: B 0.0129 m on cx,cy,r (H report-only); C 0.02 m on cx,cy,H,r. Error = |estimate - truth| per DOF (cx,cy,r as an absolute error each)."""
import sys, math, csv
out, r3f, ctf, r4f = sys.argv[1:5]
TOL = {"B": 0.0129, "C": 0.02}
SCORED = {"B": [0, 1, 3], "C": [0, 1, 2, 3]}          # DOF indices (cx,cy,H,r)
N = ["cx", "cy", "H", "r"]
res = {}; bad = False
for s in "BC":
    rows = [r for r in csv.reader(open(f"{out}/{s}.csv"))]
    print(f"\n== set {s}: {len(rows)} rows, tolerance {TOL[s]} m on {[N[i] for i in SCORED[s]]}" + ("; H report-only" if s == "B" else ""))
    print("stem            | err probe cx cy H r | err front cx cy H r | err all cx cy H r | ok_probe ok_front ok_all")
    cnt = dict(probe=0, front=0, all=0)
    for r in rows:
        v = [float(x) for x in r[1:]]
        if len(v) != 28 or any(math.isnan(x) or math.isinf(x) for x in v): print("BAD ROW", r[0]); bad = True; continue
        T = v[0:4]; E = dict(probe=v[4:8], front=v[8:12], all=v[12:16])
        err = {k: [abs(e[i] - T[i]) for i in range(4)] for k, e in E.items()}
        ok = {k: all(err[k][i] <= TOL[s] for i in SCORED[s]) for k in err}
        for k in cnt: cnt[k] += ok[k]
        f = lambda k: " ".join(f"{x*1000:6.1f}" for x in err[k])
        print(f"{r[0]:15s} | {f('probe')} | {f('front')} | {f('all')} | {int(ok['probe'])} {int(ok['front'])} {int(ok['all'])}")
    n = len(rows); res[s] = (cnt, n)
    import statistics
    for k, idx in (("probe", 4), ("front", 8), ("all", 12)):
        med = [statistics.median(abs(float(r[1+idx+i]) - float(r[1+i])) * 1000 for r in rows) for i in range(4)]
        print(f"median |err| mm {k}: " + "  ".join(f"{N[i]} {med[i]:.1f}" for i in range(4)))
need = 18
def line(name, ok, msg): print(f"{name}: {'PASS' if ok else 'FAIL'} - {msg}"); return ok
print("\n== rules")
v = {}
v["R1"] = line("R1 (probe from truth within tol, >=18/20 per set)", all(res[s][0]['probe'] >= need and res[s][1] == 20 for s in "BC"), ", ".join(f"{s} {res[s][0]['probe']}/{res[s][1]}" for s in "BC"))
v["R2-V5"] = line("R2 V5 (joint solve from birth 'all' within tol, >=18/20 per set)", all(res[s][0]['all'] >= need and res[s][1] == 20 for s in "BC"), ", ".join(f"{s} {res[s][0]['all']}/{res[s][1]}" for s in "BC"))
# V1: frontal cx,cy,r within tol (H excluded for both sets, per the spec)
v1 = {}
for s in "BC":
    c = 0
    for r in csv.reader(open(f"{out}/{s}.csv")):
        x = [float(t) for t in r[1:]]
        c += all(abs(x[8+i] - x[i]) <= TOL[s] for i in (0, 1, 3))
    v1[s] = c
v["R2-V1"] = line("R2 V1 (frontal only: cx, cy, r within tol, >=18/20 per set)", all(v1[s] >= need for s in "BC"), ", ".join(f"{s} {v1[s]}/{res[s][1]}" for s in "BC"))
r3 = open(r3f).read().strip(); ct = open(ctf).read().strip()
v["R3"] = line("R3 (boxes untouched)", ct.startswith("PASS"), f"r3_rows: {r3.splitlines()[0] if r3 else 'none'}; ctest: {ct.splitlines()[0]}")
r4 = open(r4f).read().strip()
v["R4"] = line("R4 (kernels, Tasks 2/3 tests rerun)", r4.startswith("PASS"), r4.splitlines()[0])
print(f"\nVERDICT: {'ALL RULES PASS' if all(v.values()) and not bad else 'FAILED: ' + ', '.join(k for k, x in v.items() if not x) + (' (bad rows)' if bad else '')}")
