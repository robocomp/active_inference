"""Complement-on-unions probe scorer (rules fixed in spec 2026-12-23-complement-union-probe-design). usage: score_union.py
A: decomposition rows stem,delta,part,k,sign,class,E,n.  B: front-diag rows as the frontal-depth diagnostic (E,T,LE,LT)."""
import csv, math, os, statistics as st
from collections import defaultdict
H = os.path.expanduser("~/replay_tapes/webots_masks"); out = f"{H}/maskprobe"
PART = {0: "seat", 1: "back", 2: "armL", 3: "armR"}
def rows(p): return [r for r in csv.reader(open(p))] if os.path.exists(p) else []
def setof(n): return "F" if n.startswith("syn_fridge") else "MPB" if n.startswith("syn_mpb") else "S1" if n.startswith("syn_") else "W"
print("# complement-on-unions probe — score (rules: docs/superpowers/specs/2026-12-23-complement-union-probe-design.md)\n")
A = sorted(x[:-4] for x in os.listdir(f"{out}/run/A") if x.endswith(".csv"))
sets = defaultdict(list)
for n in A: sets[setof(n)].append(n)
print("## Probe A — the complement's drop from the truth to its own minimum on the depth line\n")
for name in ("S1", "W", "F", "MPB"):
    ns = sets.get(name, [])
    if not ns: continue
    print(f"### {name} (n {len(ns)})\nscene | δ_min cm | drop D | D_self | D_wall | D_other | E(0) self/wall/other | top part×face drops")
    win = defaultdict(int); tot = defaultdict(float); E0c = defaultdict(float); pf_all = defaultdict(float)
    for n in ns:
        R = rows(f"{out}/run/A/{n}.csv")
        if not R: print(n, "| MISSING"); continue
        tot_d = defaultdict(float); cls = defaultdict(float); pf = defaultdict(float)
        for r in R:
            if r[0] != n: continue
            d = round(float(r[1]), 4); E = float(r[6]); tot_d[d] += E; cls[(d, r[5])] += E
            pf[(d, int(r[2]), int(r[3]), int(r[4]))] += E
        dmin = min(tot_d, key=lambda d: tot_d[d]); D = tot_d[0.0] - tot_d[dmin]
        Dc = {c: cls[(0.0, c)] - cls[(dmin, c)] for c in ("self", "wall", "other")}
        keys = {(p, k, s) for (_, p, k, s) in pf}
        drops = sorted(((pf[(0.0, p, k, s)] - pf[(dmin, p, k, s)], p, k, s) for (p, k, s) in keys), reverse=True)[:3]
        top = "; ".join(f"{PART.get(p, p) if name != 'F' else 'box'} k{k}{'+' if s > 0 else '-'} {x:+.1f}" for x, p, k, s in drops)
        for x, p, k, s in drops: pf_all[(PART.get(p, p) if name != 'F' else 'box', k, s)] += x
        lead = max(Dc, key=Dc.get) if D > 0 else "none"
        verdict = lead if D > 0 and Dc[lead] >= D / 2 else ("none" if D <= 0 else "mixed")
        win[verdict] += 1
        for c in Dc: tot[c] += Dc[c]; E0c[c] += cls[(0.0, c)]
        print(f"{n} | {100*dmin:+.0f} | {D:.2f} | {Dc['self']:+.2f} | {Dc['wall']:+.2f} | {Dc['other']:+.2f} | "
              f"{cls[(0.0,'self')]:.2f}/{cls[(0.0,'wall')]:.2f}/{cls[(0.0,'other')]:.2f} | {top}")
    D_all = sum(tot.values())
    lead = max(tot, key=tot.get) if D_all > 0 else "none"
    v = lead if D_all > 0 and tot[lead] >= D_all / 2 else "mixed"
    print(f"\nper-scene verdicts {dict(win)}; set total drop {D_all:.1f} = self {tot['self']:+.1f}, wall {tot['wall']:+.1f}, "
          f"other {tot['other']:+.1f} → **{v}**")
    print("largest part×face drops over the set: " + "; ".join(f"{p} k{k}{'+' if s > 0 else '-'} {x:+.1f}"
          for (p, k, s), x in sorted(pf_all.items(), key=lambda t: -t[1])[:5]) + "\n")
print("## Probe B — backrest-less masks, complement ON (B0) vs OFF (B2)\n")
DOF = ["cx", "cy", "H", "w", "h", "yaw"]
def tg(p): return {r[1]: r for r in rows(p) if len(r) > 1}
def err(th, tt): return [abs(math.remainder(th[i] - tt[i], 2 * math.pi)) if i == 5 else abs(th[i] - tt[i]) for i in range(6)]
def cam(r): return float(r[8]) + float(r[14])
B = sorted(x[:-4] for x in os.listdir(f"{out}/run/B0") if x.endswith(".csv") and x.count(".csv") == 1) if os.path.isdir(f"{out}/run/B0") else []
print("scene | |err| ON: cx cy H w h(cm) yaw(°) | OFF | cam depth @T* ON/OFF cm")
diffs = {k: [] for k in DOF}; wins = dict.fromkeys(DOF, 0); loss = dict.fromkeys(DOF, 0); c0s, c2s, h0, h2 = [], [], [], []
for n in B:
    a, b = tg(f"{out}/run/B0/{n}.csv"), tg(f"{out}/run/B2/{n}.csv")
    if "E" not in a or "E" not in b: print(n, "| MISSING"); continue
    tt = [float(x) for x in a["T"][4:10]]
    e0, e2 = err([float(x) for x in a["E"][4:10]], tt), err([float(x) for x in b["E"][4:10]], tt)
    for i, k in enumerate(DOF): diffs[k].append(e0[i] - e2[i]); wins[k] += e0[i] < e2[i]; loss[k] += e0[i] > e2[i]
    c0 = cam(a["LT"]) if "LT" in a else math.nan; c2 = cam(b["LT"]) if "LT" in b else math.nan
    c0s.append(c0); c2s.append(c2); h0.append(e0[4]); h2.append(e2[4])
    f = lambda e, i: f"{100*e[i]:.1f}" if i < 5 else f"{math.degrees(e[i]):.1f}"
    print(f"{n} | {' '.join(f(e0,i) for i in range(6))} | {' '.join(f(e2,i) for i in range(6))} | {100*c0:+.1f}/{100*c2:+.1f}")
m = len(diffs["cx"])
if m:
    print("\nper DOF (complement ON vs OFF): ON better / worse / median(|err ON|−|err OFF|) → verdict")
    for k in DOF:
        md = st.median(diffs[k]); u = math.degrees(md) if k == "yaw" else 100 * md
        v = "helps" if wins[k] >= m / 2 and md < 0 else "hurts" if loss[k] >= m / 2 and md > 0 else "neutral"
        print(f"  {k}: {wins[k]}/{m} better, {loss[k]}/{m} worse, median {u:+.2f} {'°' if k=='yaw' else 'cm'} → {v}")
    print(f"median depth |err|: ON {100*st.median(h0):.1f} cm, OFF {100*st.median(h2):.1f} cm "
          f"(whole masks S1, from P2: ON 15.0, OFF 0.2)")
    ok = [(x, y) for x, y in zip(c0s, c2s) if not (math.isnan(x) or math.isnan(y))]
    if ok: print(f"camera depth offset at T*: median ON {100*st.median(x for x,_ in ok):+.1f} cm, OFF {100*st.median(y for _,y in ok):+.1f} cm "
                 f"(whole masks S1: −30.1 / 0.0)")
