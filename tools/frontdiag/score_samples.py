"""Complement per-sample inspection scorer (rule fixed in Amendment 1). usage: score_samples.py"""
import csv, os, statistics as st
from collections import defaultdict
H = os.path.expanduser("~/replay_tapes/webots_masks"); d = f"{H}/maskprobe/run/S"
Z = ["in", "strip", "out", "na"]; AB = sorted
def setof(n): return "F" if n.startswith("syn_fridge") else "S1" if n.startswith("syn_") else "W"
sets = defaultdict(list)
for n in sorted(x[:-4] for x in os.listdir(d) if x.endswith(".csv") and x.count(".csv") == 1): sets[setof(n)].append(n)
print("# complement per-sample inspection — score (rule: complement-union-probe-design.md, Amendment 1)\n")
for name in ("S1", "W", "F"):
    ns = sets.get(name, []);  print(f"## {name} (n {len(ns)})\n")
    Dz = defaultdict(float); Da = defaultdict(float); E0z = defaultdict(float); E0a = defaultdict(float); Dtot = 0.0
    zs = []   # z of δ=0 samples, energy-weighted summary on strip faces
    print("scene | δ_min cm | drop D | drop by z: in / strip / out / na | E(0) by z: in / strip / out")
    for n in ns:
        tot = defaultdict(float); bz = defaultdict(float); ba = defaultdict(float)
        for r in csv.reader(open(f"{d}/{n}.csv")):
            if r[0] != n: continue
            dl = round(float(r[1]), 4); E = float(r[4]); tot[dl] += E; bz[(dl, r[2])] += E; ba[(dl, r[3])] += E
        dmin = min(tot, key=tot.get); D = tot[0.0] - tot[dmin]; Dtot += D
        for z in Z: Dz[z] += bz[(0.0, z)] - bz[(dmin, z)]; E0z[z] += bz[(0.0, z)]
        for (dl, a), E in ba.items():
            if dl == 0.0: E0a[a] += E
            if dl in (0.0, dmin): Da[a] += E if dl == 0.0 else -E
        print(f"{n} | {100*dmin:+.0f} | {D:.1f} | " + " / ".join(f"{bz[(0.0,z)]-bz[(dmin,z)]:+.1f}" for z in Z) +
              " | " + " / ".join(f"{bz[(0.0,z)]:.1f}" for z in Z[:3]))
    if Dtot <= 0: print("no drop\n"); continue
    sh = {z: Dz[z] / Dtot for z in Z}
    print(f"\ndrop D = {Dtot:.1f}: " + ", ".join(f"{z} {100*sh[z]:+.0f} %" for z in Z))
    E0 = sum(E0z.values()); print("energy at the truth: " + ", ".join(f"{z} {100*E0z[z]/E0:.0f} %" for z in Z if E0 > 0))
    print("drop by viewing angle (cos ψ bin): " + ", ".join(f"{a} {100*Da[a]/Dtot:+.0f} %" for a in sorted(Da)))
    print("energy at the truth by angle: " + ", ".join(f"{a} {100*E0a[a]/E0:.0f} %" for a in sorted(E0a)))
    if name == "S1":
        v = "CONFIRMED (outline strip)" if sh["strip"] >= 0.5 else "REFUTED (projection/geometry mismatch: out)" if sh["out"] >= 0.5 else "MIXED"
        print(f"**verdict (S1): {v}**")
    print()
