"""Hard-model silhouette PASS scorer (spec 2026-12-23-soft-silhouette-design.md, Revision 2, rules fixed before scoring). usage: score_silhouette.py
N4 = --no-face-obs --silhouette; N0 = --no-face-obs (complement); N2 = --no-face-obs --no-complement. All in maskprobe/run/<arm>."""
import csv, math, os, statistics as st
MP = os.path.expanduser("~/replay_tapes/webots_masks/maskprobe/run")
DOF = ["cx", "cy", "H", "w", "h", "yaw"]
def tg(p): return {r[1]: r for r in csv.reader(open(p)) if len(r) > 1} if os.path.exists(p) else {}
def err(th, tt): return [abs(math.remainder(th[i] - tt[i], 2 * math.pi)) if i == 5 else abs(th[i] - tt[i]) for i in range(6)]
def cam(r): return float(r[8]) + float(r[14])
def setof(n): return "F" if n.startswith("syn_fridge") else "MPB" if n.startswith("syn_mpb") else "S1" if n.startswith("syn_") else "W"
names = sorted(x[:-4] for x in os.listdir(f"{MP}/N4") if x.endswith(".csv") and x.count(".csv") == 1)
print("# hard-model silhouette (N4) — score (rules: soft-silhouette-design.md, Revision 2)\n")
res = {}
for S in ("S1", "W", "F", "MPB"):
    ns = [n for n in names if setof(n) == S]
    if not ns: continue
    print(f"## {S} (n {len(ns)})\n\nscene | |err| N4: cx cy H w h(cm) yaw(°) | N0 | N2 | cam depth @T* N4/N0/N2 cm")
    acc = {r: ({k: [] for k in DOF}, dict.fromkeys(DOF, 0), dict.fromkeys(DOF, 0)) for r in ("N0", "N2")}; cs = {a: [] for a in ("N4", "N0", "N2")}
    for n in ns:
        R = {a: tg(f"{MP}/{a}/{n}.csv") for a in ("N4", "N0", "N2")}
        if any("E" not in R[a] for a in R): print(n, "| MISSING"); continue
        tt = [float(x) for x in R["N4"]["T"][4:10]]
        e = {a: err([float(x) for x in R[a]["E"][4:10]], tt) for a in R}
        for r in ("N0", "N2"):
            dd, w, l = acc[r]
            for i, k in enumerate(DOF): dd[k].append(e["N4"][i] - e[r][i]); w[k] += e["N4"][i] < e[r][i]; l[k] += e["N4"][i] > e[r][i]
        for a in R: cs[a].append(cam(R[a]["LT"]) if "LT" in R[a] else math.nan)
        f = lambda v: " ".join(f"{100*v[i]:.1f}" if i < 5 else f"{math.degrees(v[i]):.1f}" for i in range(6))
        print(f"{n} | {f(e['N4'])} | {f(e['N0'])} | {f(e['N2'])} | " + "/".join(f"{100*cs[a][-1]:+.1f}" for a in ("N4", "N0", "N2")))
    m = len(acc["N0"][0]["cx"])
    if not m: continue
    res[S] = {}
    for r in ("N0", "N2"):
        dd, w, l = acc[r]; res[S][r] = {}
        print(f"\nper DOF, N4 vs {r}: N4 better / worse / median(|err N4|−|err {r}|) → verdict")
        for k in DOF:
            md = st.median(dd[k]); u = math.degrees(md) if k == "yaw" else 100 * md
            v = "helps" if w[k] >= m / 2 and md < 0 else "hurts" if l[k] >= m / 2 and md > 0 else "neutral"; res[S][r][k] = v
            print(f"  {k}: {w[k]}/{m} better, {l[k]}/{m} worse, median {u:+.2f} {'°' if k=='yaw' else 'cm'} → {v}")
    med = {a: st.median([x for x in cs[a] if not math.isnan(x)]) if any(not math.isnan(x) for x in cs[a]) else math.nan for a in cs}
    res[S]["cam"] = med["N4"]
    print("\ncamera depth offset at T*: median " + ", ".join(f"{a} {100*med[a]:+.1f}" for a in cs) + " cm\n")
print("## Verdict\n")
g = lambda S, r, k: res.get(S, {}).get(r, {}).get(k, "missing")
c1 = "S1" in res and abs(res["S1"]["cam"]) <= 0.02
c2 = g("F", "N0", "h") not in ("hurts", "missing")
c3 = all(g(S, "N0", "h") not in ("hurts", "missing") for S in ("S1", "W"))
print(f"1. S1 camera depth offset at T* within ±2 cm: {100*res.get('S1', {}).get('cam', math.nan):+.1f} cm → {'yes' if c1 else 'NO'}")
print(f"2. F depth h not 'hurts' vs N0: {g('F','N0','h')} → {'yes' if c2 else 'NO'}")
print(f"3. S1 and W depth h not 'hurts' vs N0: S1 {g('S1','N0','h')}, W {g('W','N0','h')} → {'yes' if c3 else 'NO'}")
print(f"\n**{'PASS' if c1 and c2 and c3 else 'FAIL'}** (unit tests reported separately in the implementation report)")
