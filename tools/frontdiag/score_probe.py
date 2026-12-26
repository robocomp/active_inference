"""Mask-complement probe scorer (rules fixed in spec 2026-12-23-mask-complement-probe-design). usage: score_probe.py OUT_DIR
D0 = complement on (run/D0, latents run/L0), D2 = --no-complement (run/D2, latents in the same csv)."""
import csv, math, os, statistics as st, sys
out = sys.argv[1]
DOF = ["cx", "cy", "H", "w", "h", "yaw"]
def rows(p): return [r for r in csv.reader(open(p))] if os.path.exists(p) else []
def tagged(p): return {r[1]: r for r in rows(p) if len(r) > 1}
def scan(p): return [(float(r[1]), float(r[2])) for r in rows(p)][:-1]   # last row = δ_E
def err(th, tt): return [abs(math.remainder(th[i] - tt[i], 2 * math.pi)) if i == 5 else abs(th[i] - tt[i]) for i in range(6)]
def camdepth(r): return float(r[8]) + float(r[14])    # s_cam[h] + mean b_cam[h]: camera state's depth offset from θ
def lidepth(r): return float(r[20]) + float(r[26])
sets = {"S1": [], "W": [], "F": []}
for n in sorted(x[:-4] for x in os.listdir(f"{out}/run/D2") if x.endswith(".csv") and x.count(".csv") == 1):
    sets["F" if n.startswith("syn_fridge") else "S1" if n.startswith("syn_") else "W"].append(n)
print("# mask-complement probe — score (rules: docs/superpowers/specs/2026-12-23-mask-complement-probe-design.md)\n")
for name, ns in sets.items():
    print(f"## {name} (n {len(ns)})\n")
    print("scene | |err| D0 → D2: cx cy H w h(cm) yaw(°) | C argmin cm | σ_c cm | cam depth @T* D0/D2 cm | LiDAR @T* D0/D2 cm")
    diffs = {k: [] for k in DOF}; wins = {k: 0 for k in DOF}; losses = {k: 0 for k in DOF}
    amin, sig, cT0, cT2, cE0, cE2 = [], [], [], [], [], []
    for n in ns:
        a, b = tagged(f"{out}/run/D0/{n}.csv"), tagged(f"{out}/run/D2/{n}.csv"); l0 = tagged(f"{out}/run/L0/{n}.csv")
        if "E" not in a or "E" not in b: print(n, "| MISSING"); continue
        tt = [float(x) for x in a["T"][4:10]]
        e0, e2 = err([float(x) for x in a["E"][4:10]], tt), err([float(x) for x in b["E"][4:10]], tt)
        for i, k in enumerate(DOF):
            diffs[k].append(e0[i] - e2[i]); wins[k] += e0[i] < e2[i]; losses[k] += e0[i] > e2[i]
        s0, s2 = dict(scan(f"{out}/run/D0/{n}.csv.scan.csv")), dict(scan(f"{out}/run/D2/{n}.csv.scan.csv"))
        C = sorted((d, s0[d] - s2[d]) for d in s0 if d in s2)
        dmin = min(C, key=lambda x: x[1])[0]
        g = lambda d: min(C, key=lambda x: abs(x[0] - d))[1]
        curv = (g(0.02) + g(-0.02) - 2 * g(0.0)) / 2; sc = 0.02 / math.sqrt(curv) if curv > 0 else math.inf
        amin.append(dmin); sig.append(sc)
        c0 = camdepth(l0["LT"]) if "LT" in l0 else math.nan; c2 = camdepth(b["LT"]) if "LT" in b else math.nan
        L0 = lidepth(l0["LT"]) if "LT" in l0 else math.nan; L2 = lidepth(b["LT"]) if "LT" in b else math.nan
        cT0.append(c0); cT2.append(c2)
        f = lambda e, i: f"{100*e[i]:.1f}" if i < 5 else f"{math.degrees(e[i]):.1f}"
        print(f"{n} | {' '.join(f(e0,i) for i in range(6))} → {' '.join(f(e2,i) for i in range(6))} | {100*dmin:+.0f} | "
              f"{100*sc:.1f} | {100*c0:+.1f}/{100*c2:+.1f} | {100*L0:+.1f}/{100*L2:+.1f}")
    m = len(diffs["cx"])
    if not m: continue
    print("\nper DOF (term ON vs OFF): ON better / worse / median(|err ON|−|err OFF|) → verdict")
    for k in DOF:
        md = st.median(diffs[k]); u = math.degrees(md) if k == "yaw" else 100 * md
        v = "helps" if wins[k] >= m / 2 and md < 0 else "hurts" if losses[k] >= m / 2 and md > 0 else "neutral"
        print(f"  {k}: {wins[k]}/{m} better, {losses[k]}/{m} worse, median {u:+.2f} {'°' if k=='yaw' else 'cm'} → {v}")
    cls = lambda d: "at truth" if abs(d) <= 0.02 else "shallow" if d < 0 else "deep"
    cc = {}; [cc.__setitem__(cls(d), cc.get(cls(d), 0) + 1) for d in amin]
    inf = sum(s < 0.08 for s in sig)
    print(f"depth profile C(δ): argmin classes {cc}; depth-informative (σ_c < 8 cm) {inf}/{m}; median σ_c "
          f"{100*st.median(sig):.1f} cm; median argmin {100*st.median(amin):+.0f} cm")
    ok = [(x, y) for x, y in zip(cT0, cT2) if not math.isnan(x) and not math.isnan(y)]
    if ok: print(f"camera depth offset at T*: median ON {100*st.median(x for x,_ in ok):+.1f} cm, OFF {100*st.median(y for _,y in ok):+.1f} cm")
    print()
