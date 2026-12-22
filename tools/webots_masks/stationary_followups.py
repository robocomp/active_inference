"""Follow-ups F1/F2 of spec 2026-12-21-truth-stationary (amendment 12-22). usage: stationary_followups.py STATIONARY_DIR"""
import csv, glob, math, sys
import numpy as np
D = sys.argv[1]; TOL = np.array([.02, .02, .02, .02, .02, math.radians(2)]); N = ["cx", "cy", "H", "w", "h", "yaw"]
SC = np.array([100, 100, 100, 100, 100, 180 / math.pi])
def wrap(d): d = np.array(d, float); d[5] = math.remainder(d[5], 2 * math.pi); return d
def setof(n):
    if n.startswith("syn"): return ("syn_wall" if "_wall" in n else "syn_free"), n.rsplit("_", 1)[1]
    return ("webots_true" if "_true_" in n else "webots_yoloe"), n.rsplit("_", 1)[1]
SETS = [(s, k) for s in ("syn_wall", "syn_free", "webots_true", "webots_yoloe") for k in ("live", "cam")]
def base():   # the zero-latent probe's data minimum
    out = {}
    for f in glob.glob(f"{D}/probe/*.csv"):
        r = next(csv.reader(open(f))); v = np.array([float(x) for x in r[1:]]); out[r[0]] = wrap(v[25:31] - v[7:13])
    return out
B = base()
F1 = {}
for f in glob.glob(f"{D}/f1/*.csv"):
    for r in csv.reader(open(f)):
        v = np.array([float(x) for x in r[1:]])
        F1[r[0]] = dict(d=wrap(v[13:19] - v[7:13]), sc=v[19:25], sL=v[25:31], gt=v[67:76].reshape(3, 3), ge=v[76:85].reshape(3, 3), acc=v[5], g=v[6])
print(f"F1 — the data minimum with the shared latents free ({len(F1)} cases). Tolerance 2 cm / 2 deg.")
print(f"{'set':<13}{'sensor':<6}{'n':>3}  outside tol: zero-latent -> latents free   median |dtheta| (cm/deg) latents free")
for S, k in SETS:
    R = [n for n in F1 if setof(n) == (S, k)]
    if not R: continue
    o0 = sum(bool(np.any(abs(B[n]) > TOL)) for n in R if n in B); o1 = sum(bool(np.any(abs(F1[n]["d"]) > TOL)) for n in R)
    M = np.array([F1[n]["d"] for n in R]) * SC
    print(f"{S:<13}{k:<6}{len(R):>3}  {o0:>3} -> {o1:<3}  " + "  ".join(f"{N[i]} {np.median(abs(M[:, i])):4.1f}" for i in range(6)))
print("\nmedian signed: theta displacement | camera shape latent s_cam | LiDAR shape latent s_L  (cm / deg; w, h, H shown)")
for S, k in SETS:
    R = [n for n in F1 if setof(n) == (S, k)]
    if not R: continue
    md = lambda key: np.median(np.array([F1[n][key] for n in R]) * SC, 0)
    d, c, l = md("d"), md("sc"), md("sL")
    print(f"  {S:<13}{k:<5} dθ H {d[2]:+5.1f} w {d[3]:+5.1f} h {d[4]:+5.1f} | s_cam H {c[2]:+5.1f} w {c[3]:+5.1f} h {c[4]:+5.1f} | s_L H {l[2]:+5.1f} w {l[3]:+5.1f} h {l[4]:+5.1f}")
print("\nGN pseudo-gradient vs the energy's gradient, per channel, summed over frames (median cosine; median relative error)")
for S, k in SETS:
    R = [n for n in F1 if setof(n) == (S, k)]
    if not R: continue
    row = []
    for at in ("gt", "ge"):
        for ch, nm in ((0, "cam"), (1, "LiDAR")):
            C = np.array([F1[n][at][ch] for n in R]); ok = C[:, 0] > 0
            row.append(f"{nm}@{'truth' if at == 'gt' else 'est'} cos {np.median(C[ok, 2]):+.2f} err {np.median(C[ok, 1]):.2f} (cos<0: {int((C[ok, 2] < 0).sum())}/{ok.sum()})" if ok.any() else f"{nm} -")
    print(f"  {S:<13}{k:<5} " + " | ".join(row))
print("\nF2 — Webots, zero-latent data minimum with points/rays below 0.12 m removed: median signed displacement (cm/deg)")
F2 = {}
for f in glob.glob(f"{D}/f2/*.csv"):
    r = next(csv.reader(open(f))); v = np.array([float(x) for x in r[1:]]); F2[r[0]] = wrap(v[25:31] - v[7:13])
for S, k in SETS[4:]:
    R = [n for n in F2 if setof(n) == (S, k)]
    if not R: continue
    a = np.median(np.array([B[n] for n in R]) * SC, 0); b = np.median(np.array([F2[n] for n in R]) * SC, 0)
    o0 = sum(bool(np.any(abs(B[n]) > TOL)) for n in R); o1 = sum(bool(np.any(abs(F2[n]) > TOL)) for n in R)
    print(f"  {S:<13}{k:<5} all z: " + " ".join(f"{N[i]} {a[i]:+5.1f}" for i in range(6)) + f"   | z>=0.12: " + " ".join(f"{N[i]} {b[i]:+5.1f}" for i in range(6)) + f"   outside tol {o0}->{o1}/{len(R)}")
