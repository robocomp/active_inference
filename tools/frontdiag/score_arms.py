"""Paired comparison of two arms with P2's rule (helps/hurts/neutral per DOF; camera depth offset at T*). usage: score_arms.py ARM_A ARM_B
Arms: D0 (faces; S1/W/F frontdiag/run/D0 + latents L0, MPB maskprobe/run/B0), D2 (points, no complement; frontdiag/run/D2, MPB B2),
N0/N2/N3/D3 (maskprobe/run/<arm>, latents in the same csv). Verdict reads 'A vs B': helps = A has smaller |err|."""
import csv, math, os, statistics as st, sys
A, B = sys.argv[1], sys.argv[2]
H = os.path.expanduser("~/replay_tapes/webots_masks"); FD = f"{H}/frontdiag/run"; MP = f"{H}/maskprobe/run"
DOF = ["cx", "cy", "H", "w", "h", "yaw"]
def rows(p): return [r for r in csv.reader(open(p))] if os.path.exists(p) else []
def tg(p): return {r[1]: r for r in rows(p) if len(r) > 1}
def err(th, tt): return [abs(math.remainder(th[i] - tt[i], 2 * math.pi)) if i == 5 else abs(th[i] - tt[i]) for i in range(6)]
def cam(r): return float(r[8]) + float(r[14])
def setof(n): return "F" if n.startswith("syn_fridge") else "MPB" if n.startswith("syn_mpb") else "S1" if n.startswith("syn_") else "W"
def load(arm, n):
    if arm in ("D0", "D2"):
        if setof(n) == "MPB": a = tg(f"{MP}/{'B0' if arm == 'D0' else 'B2'}/{n}.csv"); return a, a.get("LT")
        a = tg(f"{FD}/{arm}/{n}.csv"); return a, (tg(f"{FD}/L0/{n}.csv") if arm == "D0" else a).get("LT")
    a = tg(f"{MP}/{arm}/{n}.csv"); return a, a.get("LT")
d = f"{MP}/{A}" if A not in ("D0", "D2") else f"{MP}/{B}"
names = sorted(x[:-4] for x in os.listdir(d) if x.endswith(".csv") and x.count(".csv") == 1)
print(f"# {A} vs {B} — paired per-DOF rule of P2 (docs/superpowers/specs/2026-12-23-mask-complement-probe-design.md)\n")
for S in ("S1", "W", "F", "MPB"):
    ns = [n for n in names if setof(n) == S]
    if not ns: continue
    dd = {k: [] for k in DOF}; w = dict.fromkeys(DOF, 0); l = dict.fromkeys(DOF, 0); ca, cb, ha, hb = [], [], [], []
    for n in ns:
        (a, la), (b, lb) = load(A, n), load(B, n)
        if "E" not in a or "E" not in b: continue
        tt = [float(x) for x in a["T"][4:10]]
        ea, eb = err([float(x) for x in a["E"][4:10]], tt), err([float(x) for x in b["E"][4:10]], tt)
        for i, k in enumerate(DOF): dd[k].append(ea[i] - eb[i]); w[k] += ea[i] < eb[i]; l[k] += ea[i] > eb[i]
        ca.append(cam(la) if la else math.nan); cb.append(cam(lb) if lb else math.nan); ha.append(ea[4]); hb.append(eb[4])
    m = len(dd["cx"])
    print(f"## {S} (paired n {m} of {len(ns)})")
    if not m: print(); continue
    for k in DOF:
        md = st.median(dd[k]); u = math.degrees(md) if k == "yaw" else 100 * md
        v = "helps" if w[k] >= m / 2 and md < 0 else "hurts" if l[k] >= m / 2 and md > 0 else "neutral"
        print(f"  {k}: {A} better {w[k]}/{m}, worse {l[k]}/{m}, median {u:+.2f} {'°' if k=='yaw' else 'cm'} → {v}")
    med = lambda xs: st.median([x for x in xs if not math.isnan(x)]) if any(not math.isnan(x) for x in xs) else math.nan
    print(f"  median depth |err|: {A} {100*st.median(ha):.1f} cm, {B} {100*st.median(hb):.1f} cm")
    print(f"  camera depth offset at T*: median {A} {100*med(ca):+.1f} cm, {B} {100*med(cb):+.1f} cm\n")
