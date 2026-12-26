"""Classifies every case by the fixed rule of spec 2026-12-21-truth-stationary. usage: stationary_report.py PROBE_DIR"""
import csv, glob, math, os, re, sys
import numpy as np
P = sys.argv[1]; TOL = np.array([.02, .02, .02, .02, .02, math.radians(2)]); N = ["cx", "cy", "H", "w", "h", "yaw"]
def wrap(d): d = d.copy(); d[5] = math.remainder(d[5], 2*math.pi); return d
rows = []
for f in sorted(glob.glob(f"{P}/*.csv")):
    r = next(csv.reader(open(f))); n = r[0]; v = np.array([float(x) for x in r[1:]])
    nf, EsT, EsE, EfT, EfE, fs, ff = v[:7]; T, E, g, ms, mf = (v[7 + 6*i: 13 + 6*i] for i in range(5))
    m = re.search(r"final theta cx (\S+) cy (\S+) H (\S+) w (\S+) h (\S+) yaw (\S+)", open(f"{P}/{n}.rebirth.log").read())
    rb = np.array([float(x) for x in m.groups()]) if m else np.full(6, np.nan)
    ds, df, de, dr = wrap(ms - T), wrap(mf - T), wrap(E - T), wrap(rb - T)
    out = lambda d: bool(np.any(np.abs(d) > TOL))
    cls = "L" if out(ds) else "P" if out(df) else "I" if out(de) else "none"
    S = "syn_" + ("wall" if "_wall" in n else "free") if n.startswith("syn") else "webots_" + ("true" if "_true_" in n else "yoloe")
    rows.append(dict(n=n, set=S, sensor="live" if n.endswith("live") else "cam", cls=cls, ds=ds, df=df, de=de, dr=dr, dE=EsT - EsE, rb_out=out(dr), nf=nf))
print(f"{len(rows)} cases. Tolerance 2 cm / 2 deg. Classes: L = data minimum (camera+LiDAR terms only) away from the truth; P = it is at the"
      " truth but the wall/axis/outline terms move it; I = both minima at the truth, the engine ends away; none = all at the truth.")
print(f"{'set':<14}{'sensor':<6}{'n':>4} {'L':>4}{'P':>4}{'I':>4}{'none':>5}   truth lower E than estimate   engine-from-truth leaves tol")
for S in ("syn_wall", "syn_free", "webots_true", "webots_yoloe"):
    for k in ("live", "cam"):
        R = [r for r in rows if r["set"] == S and r["sensor"] == k]
        if not R: continue
        c = {x: sum(r["cls"] == x for r in R) for x in ("L", "P", "I", "none")}
        print(f"{S:<14}{k:<6}{len(R):>4} {c['L']:>4}{c['P']:>4}{c['I']:>4}{c['none']:>5}   {sum(r['dE'] < 0 for r in R):>3}/{len(R)}"
              f"                     {sum(r['rb_out'] for r in R):>3}/{len(R)}")
print("\nData-only minimum started at the truth: displacement from the truth, median |.| and median signed (cm, deg); worst |.|")
for S in ("syn_wall", "syn_free", "webots_true", "webots_yoloe"):
    for k in ("live", "cam"):
        R = [r for r in rows if r["set"] == S and r["sensor"] == k]
        if not R: continue
        D = np.array([r["ds"] for r in R]) * [100, 100, 100, 100, 100, 180/math.pi]
        print(f"  {S:<13}{k:<5} " + "  ".join(f"{N[i]} {np.median(abs(D[:, i])):4.1f}/{np.median(D[:, i]):+5.1f}/{abs(D[:, i]).max():5.1f}" for i in range(6)))
print("\nSame for the ENGINE's final estimate (de) and the engine replayed from the truth (dr), median |.|:")
for key, lab in (("de", "estimate"), ("dr", "from truth")):
    for S in ("syn_wall", "syn_free", "webots_true", "webots_yoloe"):
        for k in ("live", "cam"):
            R = [r for r in rows if r["set"] == S and r["sensor"] == k]
            if not R: continue
            D = np.array([r[key] for r in R]) * [100, 100, 100, 100, 100, 180/math.pi]
            print(f"  {lab:<11}{S:<13}{k:<5} " + "  ".join(f"{N[i]} {np.nanmedian(abs(D[:, i])):5.1f}" for i in range(6)))
print("\nPer case: class, data-minimum displacement (cm/deg), E(truth) - E(estimate) nats")
for r in rows: print(f"  {r['n']:<28}{r['cls']:<5}" + " ".join(f"{x:+6.1f}" for x in r["ds"] * [100, 100, 100, 100, 100, 180/math.pi]) + f"   {r['dE']:+10.0f}")
