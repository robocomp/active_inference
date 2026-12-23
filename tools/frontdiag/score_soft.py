"""Soft-silhouette scorer (PASS rules fixed in spec 2026-12-23-soft-silhouette-design, section Test). usage: score_soft.py
D3 = soft silhouette (maskprobe/run/D3). D0 = today (S1/W/F: frontdiag/run/D0 with latents in run/L0; MPB: maskprobe/run/B0).
D2 = complement off (frontdiag/run/D2; MPB: maskprobe/run/B2). Paired rule per DOF as P2: helps / hurts / neutral."""
import csv, math, os, statistics as st
H = os.path.expanduser("~/replay_tapes/webots_masks"); FD = f"{H}/frontdiag/run"; MP = f"{H}/maskprobe/run"
DOF = ["cx", "cy", "H", "w", "h", "yaw"]
def rows(p): return [r for r in csv.reader(open(p))] if os.path.exists(p) else []
def tg(p): return {r[1]: r for r in rows(p) if len(r) > 1}
def err(th, tt): return [abs(math.remainder(th[i] - tt[i], 2 * math.pi)) if i == 5 else abs(th[i] - tt[i]) for i in range(6)]
def cam(r): return float(r[8]) + float(r[14])
def setof(n): return "F" if n.startswith("syn_fridge") else "MPB" if n.startswith("syn_mpb") else "S1" if n.startswith("syn_") else "W"
def ref(n, arm):   # (E/T rows, LT row) for a reference arm
    if setof(n) == "MPB":
        a = tg(f"{MP}/{'B0' if arm == 'D0' else 'B2'}/{n}.csv"); return a, a.get("LT")
    a = tg(f"{FD}/{arm}/{n}.csv"); lt = (tg(f"{FD}/L0/{n}.csv") if arm == "D0" else a).get("LT"); return a, lt
def verdicts(diffs, wins, loss, m):
    out = {}
    for k in DOF:
        md = st.median(diffs[k])
        out[k] = ("helps" if wins[k] >= m / 2 and md < 0 else "hurts" if loss[k] >= m / 2 and md > 0 else "neutral", wins[k], loss[k], md)
    return out
names = sorted(x[:-4] for x in os.listdir(f"{MP}/D3") if x.endswith(".csv") and x.count(".csv") == 1)
print("# soft-silhouette test — score (rules: docs/superpowers/specs/2026-12-23-soft-silhouette-design.md)\n")
res = {}
for S in ("S1", "W", "F", "MPB"):
    ns = [n for n in names if setof(n) == S]
    if not ns: continue
    print(f"## {S} (n {len(ns)})\n\nscene | |err| D3: cx cy H w h(cm) yaw(°) | D0 | D2 | cam depth @T* D3/D0/D2 cm")
    acc = {r: ({k: [] for k in DOF}, dict.fromkeys(DOF, 0), dict.fromkeys(DOF, 0)) for r in ("D0", "D2")}
    c3s, c0s, c2s, h3, h0, h2 = [], [], [], [], [], []
    for n in ns:
        d3 = tg(f"{MP}/D3/{n}.csv"); (a0, l0), (a2, l2) = ref(n, "D0"), ref(n, "D2")
        if "E" not in d3 or "E" not in a0 or "E" not in a2: print(n, "| MISSING"); continue
        tt = [float(x) for x in d3["T"][4:10]]
        e3 = err([float(x) for x in d3["E"][4:10]], tt); e0 = err([float(x) for x in a0["E"][4:10]], tt)
        e2 = err([float(x) for x in a2["E"][4:10]], tt)
        for r, e in (("D0", e0), ("D2", e2)):
            dd, w, l = acc[r]
            for i, k in enumerate(DOF): dd[k].append(e3[i] - e[i]); w[k] += e3[i] < e[i]; l[k] += e3[i] > e[i]
        nan = math.nan
        c3 = cam(d3["LT"]) if "LT" in d3 else nan; c0 = cam(l0) if l0 else nan; c2 = cam(l2) if l2 else nan
        c3s.append(c3); c0s.append(c0); c2s.append(c2); h3.append(e3[4]); h0.append(e0[4]); h2.append(e2[4])
        f = lambda e: " ".join(f"{100*e[i]:.1f}" if i < 5 else f"{math.degrees(e[i]):.1f}" for i in range(6))
        print(f"{n} | {f(e3)} | {f(e0)} | {f(e2)} | {100*c3:+.1f}/{100*c0:+.1f}/{100*c2:+.1f}")
    m = len(acc["D0"][0]["cx"])
    if not m: continue
    res[S] = {}
    for r in ("D0", "D2"):
        v = verdicts(*acc[r], m); res[S][r] = v
        print(f"\nper DOF, D3 vs {r}: D3 better / worse / median(|err D3|−|err {r}|) → verdict")
        for k in DOF:
            vv, w, l, md = v[k]; u = math.degrees(md) if k == "yaw" else 100 * md
            print(f"  {k}: {w}/{m} better, {l}/{m} worse, median {u:+.2f} {'°' if k=='yaw' else 'cm'} → {vv}")
    good = [x for x in c3s if not math.isnan(x)]
    res[S]["cam"] = st.median(good) if good else math.nan
    med = lambda xs: st.median([x for x in xs if not math.isnan(x)]) if any(not math.isnan(x) for x in xs) else math.nan
    print(f"\nmedian depth |err|: D3 {100*st.median(h3):.1f}, D0 {100*st.median(h0):.1f}, D2 {100*st.median(h2):.1f} cm")
    print(f"camera depth offset at T*: median D3 {100*med(c3s):+.1f}, D0 {100*med(c0s):+.1f}, D2 {100*med(c2s):+.1f} cm\n")
print("## Verdict\n")
c1 = "S1" in res and abs(res["S1"]["cam"]) <= 0.02
c2 = "F" in res and res["F"]["D0"]["h"][0] != "hurts"
c3 = all(S in res and res[S]["D0"]["h"][0] == "helps" for S in ("S1", "W"))
print(f"1. S1 camera depth offset at T* within ±2 cm: {100*res.get('S1', {}).get('cam', math.nan):+.1f} cm → {'yes' if c1 else 'NO'}")
print(f"2. F depth h not 'hurts' vs D0: {res.get('F', {}).get('D0', {}).get('h', ('missing',))[0]} → {'yes' if c2 else 'NO'}")
print(f"3. S1 and W depth h 'helps' vs D0: S1 {res.get('S1', {}).get('D0', {}).get('h', ('missing',))[0]}, "
      f"W {res.get('W', {}).get('D0', {}).get('h', ('missing',))[0]} → {'yes' if c3 else 'NO'}")
print(f"\n**{'PASS' if c1 and c2 and c3 else 'FAIL'}**")
