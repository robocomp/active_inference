"""Frontal depth diagnostic scorer (spec 2026-12-23-frontal-depth-diagnostic; rules fixed there). usage: score.py OUT_DIR GATE_RUN_DIR"""
import csv, math, os, statistics as st, sys
out, gate = sys.argv[1], sys.argv[2]
CH = ["camera", "lidar", "theta", "latent"]
def rows(p): return [r for r in csv.reader(open(p))] if os.path.exists(p) else []
def load(arm, n):
    d = f"{out}/run/{arm}/{n}"; R = {r[1]: r for r in rows(f"{d}.csv")}
    if "E" not in R or "T" not in R: return None
    f = lambda r: (float(r[3]), [float(x) for x in r[4:10]], [float(x) for x in r[10:14]])
    sc = [(float(r[1]), float(r[2]), [float(x) for x in r[3:9]], [float(x) for x in r[9:13]]) for r in rows(f"{d}.csv.scan.csv")]
    return dict(E=f(R["E"]), T=f(R["T"]), S=[f(R[f"S{k}"]) for k in range(4)], scan=sc, Eraw=R["E"])
def at(scan, d): return min(scan, key=lambda s: abs(s[0] - d))
def wrapd(a): return abs(math.remainder(a, 2 * math.pi))
sets = {"S1": [], "W": [], "F": []}
for n in sorted(x[:-4] for x in os.listdir(f"{out}/run/D0") if x.endswith(".csv") and not x.endswith(".scan.csv") and not x.endswith(".joint.csv")):
    sets["F" if n.startswith("syn_fridge") else "S1" if n.startswith("syn_") else "W"].append(n)
print("# frontal depth diagnostic — score (rules: docs/superpowers/specs/2026-12-23-frontal-depth-diagnostic-design.md)\n")
# bit identity of E against the gate's front row (S1, W)
bad = 0; chk = 0
for n in sets["S1"] + sets["W"]:
    g = [r for r in rows(f"{gate}/{n}.csv") if len(r) > 1 and r[1] == "front"]; a = load("D0", n)
    if not g or a is None: continue
    chk += 1; bad += g[0][21:27] != a["Eraw"][4:10]
print(f"E vs gate front row: {chk - bad}/{chk} identical θ\n")
for name, ns in sets.items():
    cls, med = {}, {k: [] for k in ["dh", "dstar", "sig", "JEmT"]}
    print(f"## {name} (n {len(ns)})")
    print("scene | h_E−h_T cm | J(E)−J(T*) | δ* cm | σ_line cm | ΔE at δ* (cam, LiDAR, θ, latent) | D1 ΔE_cam | class")
    s0_stay = s_better = 0; flat = 0
    for n in ns:
        a, b = load("D0", n), load("D1", n)
        if a is None: print(n, "| MISSING"); continue
        JE, thE, _ = a["E"]; JT, thT, _ = a["T"]; dh = thE[4] - thT[4]
        grid = [s for s in a["scan"][:-1]]; z0 = at(grid, 0.0)
        star = min(grid + a["scan"][-1:], key=lambda s: s[1]); dstar = star[0]
        p, m = at(grid, 0.02), at(grid, -0.02); curv = (p[1] + m[1] - 2 * z0[1]) / 2
        sig = 0.02 / math.sqrt(curv) if curv > 0 else math.inf
        dE = [star[3][i] - z0[3][i] for i in range(4)]
        d1 = None
        if b is not None and b["scan"]:
            s1 = min(b["scan"], key=lambda s: abs(s[0] - dstar)); z1 = at(b["scan"][:-1], 0.0); d1 = s1[3][0] - z1[3][0]
        wrong = abs(dh) > 0.02
        if not wrong: c = "ok"
        elif JT < JE - 1: c = "S"
        elif dstar < -0.02:
            ch = CH[min(range(4), key=lambda i: dE[i])]
            if ch == "camera" and d1 is not None: ch = "camera-boost" if -d1 < 0.5 * (-dE[0]) else "camera-points"
            c = "L-line/" + ch
        else: c = "L-joint"
        cls[c] = cls.get(c, 0) + 1
        sth = a["S"][0][1]; s0_stay += all(abs(sth[i] - thT[i]) <= 0.02 for i in range(5)) and wrapd(sth[5] - thT[5]) <= math.radians(2)
        s_better += any(s[0] < JE - 1 for s in a["S"]); flat += sig >= 0.08
        med["dh"].append(dh); med["dstar"].append(dstar); med["sig"].append(sig); med["JEmT"].append(JE - JT)
        print(f"{n} | {100*dh:+.1f} | {JE-JT:+.1f} | {100*dstar:+.0f} | {100*sig:.1f} | {', '.join(f'{x:+.1f}' for x in dE)} | "
              f"{'' if d1 is None else f'{d1:+.1f}'} | {c}")
    nw = sum(v for k, v in cls.items() if k != "ok")
    top = max(((v, k) for k, v in cls.items() if k != "ok"), default=(0, "-"))
    verdict = top[1] if nw and top[0] >= nw / 2 else "mixed"
    print(f"\nclasses: {cls}; depth-wrong {nw}/{len(ns)}; verdict: {verdict}")
    print(f"medians: h_E−h_T {100*st.median(med['dh']):+.1f} cm, δ* {100*st.median(med['dstar']):+.0f} cm, "
          f"σ_line {100*st.median(med['sig']):.1f} cm, J(E)−J(T*) {st.median(med['JEmT']):+.1f}")
    print(f"solver: start (i) stays within 2 cm/2°: {s0_stay}/{len(ns)}; any start with J < J(E)−1: {s_better}/{len(ns)}")
    if name == "F":
        print(f"fridge flatness: σ_line ≥ 8 cm in {flat}/{len(ns)} → {'FLAT' if flat >= len(ns)/2 else 'NOT FLAT'}")
        if flat < len(ns) / 2:   # name the channel that claims depth: the largest rise from δ=0 to each end of the scan
            for end in (-0.30, 0.30):
                rise = [st.median(at(load('D0', n)['scan'][:-1], end)[3][i] - at(load('D0', n)['scan'][:-1], 0.0)[3][i] for n in ns) for i in range(4)]
                print(f"  δ {end:+.2f}: median channel rise {', '.join(f'{CH[i]} {rise[i]:+.1f}' for i in range(4))}")
    print()
