"""Scores the contact-constraints test once (spec 2026-12-22-contact-constraints-joint-solve + amendment).
usage: contact_score.py RUN_DIR GATE_RUN_DIR TRUTH_ALL TRUTH_NB
Deciding (tag 'front' = the attended frontal look): R-S1 A1 on syn_wall >= 19/20 within 2 cm / 2 deg; R-W A1 on Webots wall scenes
R2 < 1 per class, R3 >= 7/8 for w, d, centre; R-S2 A2 on syn_nb >= 19/20; R-free A1 on syn_free + Webots free: no coordinate's |err|
grows over A0's by more than A0's Laplace sd (GN sd when not PD; none => fail). Webots errors exactly as gate_score / score.py."""
import csv, glob, math, os, sys
import numpy as np
run, gate, tf, tnb = sys.argv[1:5]
FACES = len(sys.argv) > 5 and sys.argv[5] == "faces"   # amendment 12-23: rules on F1/F2, reference F0
BASE, WALL, NB = ("F0", "F1", "F2") if FACES else ("A0", "A1", "A2")
T = {}
for f in (tf, tnb):
    for l in open(f):
        if l.strip(): T[l.split()[0]] = list(map(float, l.split()[1:]))
PRIOR = dict(sofa=((1.95, .35), (0.92, .08)), armchair=((0.85, .12), (0.88, .08)))
nan = float("nan")
COLS = ["stem", "tag", "nf", "nlook", "Vc", "Vl", "best", "J0", "J1", "it0", "it1", "hit0", "hit1", "gnorm", "pd"] + \
       [f"b{i}" for i in range(6)] + [f"t{i}" for i in range(6)] + [f"vl{i}" for i in range(6)] + ["vlxy"] + [f"vg{i}" for i in range(6)] + \
       ["vgxy", "ms_solve", "evals", "ms_all", "ms_eval", "e_att", "e_cont", "e_nb", "r_att", "wall_ok", "npoly", "nnb"]
def load(d):
    rows = {}
    for f in sorted(glob.glob(f"{d}/*.csv")):
        for r in csv.reader(open(f)):
            x = dict(zip(COLS, r)); x.update({k: float(v) for k, v in x.items() if k not in ("stem", "tag")}); rows[(x["stem"], x["tag"])] = x
    return rows
A = {a: load(f"{run}/{a}") for a in ("A0", "A1", "A2", "A2s", "A2f", "F0", "F1", "F2")}
A["A0"].update({k: v for k, v in load(gate).items() if k not in A["A0"]})   # A0 on S1/S1f/W = the gate's run
amod = lambda a, p: math.remainder(a, p)
def sd(d, i):
    v = d[f"vl{i}"] if d["pd"] else nan
    return math.sqrt(v) if v == v and v > 0 else nan
def syn_err(d, t):
    e = [d[f"t{i}"] - t[i] for i in range(5)] + [amod(d["t5"] - t[5], 2 * math.pi)]
    return e, [sd(d, i) for i in range(6)]
def syn_ok(d, t):
    e, _ = syn_err(d, t); return all(abs(x) <= 0.02 for x in e[:5]) and abs(math.degrees(e[5])) <= 2.0
def web_err(d, t, cov="vl"):
    cx, cy, H, w, h, yaw = (d[f"t{i}"] for i in range(6)); tw, td, wyaw = t[3], t[4], t[5]
    ok = d["pd"] or cov == "vg"
    sw, sdd = (math.sqrt(d[f"{cov}3"]), math.sqrt(d[f"{cov}4"])) if ok else (nan, nan)
    if abs(amod(yaw - wyaw, math.pi)) > math.pi / 4: w, h, sw, sdd = h, w, sdd, sw
    dc = np.array([cx - t[0], cy - t[1]]); dist = float(np.hypot(*dc))
    S = np.array([[d[f"{cov}0"], d[f"{cov}xy"]], [d[f"{cov}xy"], d[f"{cov}1"]]])
    sc = math.sqrt(dc @ S @ dc / max(dist**2, 1e-12)) if ok and np.all(np.isfinite(S)) else nan
    return dict(w=w - tw, d=h - td, c=dist, sw=sw, sd=sdd, sc=sc, yaw=math.degrees(amod(yaw - wyaw, 2 * math.pi)),
                raw=dict(w=w, d=h, cx=cx, cy=cy, sw=sw, sd=sdd, scx=math.sqrt(S[0, 0]) if ok else nan, scy=math.sqrt(S[1, 1]) if ok else nan))
P = print
def syn_line(arm, pre, tag):
    L = [(s, d) for (s, tg), d in A[arm].items() if tg == tag and s.startswith(pre) and s.endswith("_live")]
    if not L: return None
    k = sum(syn_ok(d, T[s]) for s, d in L)
    E = np.array([[abs(x) * 100 for x in syn_err(d, T[s])[0][:5]] + [abs(math.degrees(syn_err(d, T[s])[0][5]))] for s, d in L])
    fw = sum(abs(math.degrees(syn_err(d, T[s])[0][5])) > 90 for s, d in L); npd = sum(int(not d["pd"]) for _, d in L)
    cov = sum(all(abs(e) <= 2 * s_ for e, s_ in zip(*syn_err(d, T[s]))) for s, d in L)
    ra = [d.get("r_att", nan) for _, d in L]
    P(f"  {arm:<4} {tag:<5} {pre:<9} {k:>2}/{len(L)}  median |err| cx cy H w h (cm) yaw (deg) " + " ".join(f"{v:5.1f}" for v in np.median(E, axis=0))
      + f" | truth in 2sd all 6: {cov}/{len(L)} | front wrong {fw} notPD {npd}" + (f" | median r_att {np.nanmedian(ra):.2f}" if arm not in ("A0", "F0") else ""))
    return k, len(L), cov
P("SYNTHETIC (exact model). n within 2 cm / 2 deg (front counted)")
res = {}
for pre in ("syn_wall", "syn_free", "syn_nb"):
    for tag in ("front", "all"):
        for arm in (("A0", "F0", "F1", "F2") if FACES else ("A0", "A1", "A2", "A2s", "A2f")):
            r = syn_line(arm, pre, tag)
            if r: res[(arm, pre, tag)] = r
R_S1 = res.get((WALL, "syn_wall", "front"), (0, 0, 0)); R_S2 = res.get((NB, "syn_nb", "front"), (0, 0, 0))
p_s1 = R_S1[0] >= 19 and R_S1[1] == 20; p_s2 = R_S2[0] >= 19 and R_S2[1] == 20
A2s = res.get(("A2s", "syn_nb", "front"), (0, 0, 0))
P(f"\n  R-S1 ({WALL} front, syn_wall, >= 19/20): {R_S1[0]}/{R_S1[1]} {'PASS' if p_s1 else 'FAIL'}")
P(f"  R-S2 ({NB} front, syn_nb, >= 19/20): {R_S2[0]}/{R_S2[1]} {'PASS' if p_s2 else 'FAIL'}")
P(f"  A2s (reported): truth within 2 sd on all six in {A2s[2]}/{A2s[1]} (>= 19 => the covariance does its job)")
# ── Webots ──
P("\nWEBOTS (TRUE masks, true part proportions). R2 mean (err/prior sd)^2 over w, d < 1 per class; R3 truth within 2 sd >= 7/8 for w, d, centre")
def web(arm, kind, tag):
    L = sorted({s for (s, tg) in A[arm] if s.startswith(("sofa", "armchair")) and f"_{kind}" in s and s.endswith("_true_live") and tg == tag})
    if not L: return None
    at = {}
    for s in L:
        key = (s, tag) if tag == "front" else ((s, "good") if (s, "good") in A[arm] else (s, "all"))
        at[s] = web_err(A[arm][key], T[s])
    r2 = {}
    for c in ("sofa", "armchair"):
        (_, sw), (_, sdd) = PRIOR[c]; v = [(at[s]["w"] / sw)**2 for s in L if s.startswith(c)] + [(at[s]["d"] / sdd)**2 for s in L if s.startswith(c)]
        r2[c] = float(np.mean(v)) if v else nan
    r3 = {k: sum(1 for s in L if abs(at[s][k]) <= 2 * at[s][sk]) for k, sk in (("w", "sw"), ("d", "sd"), ("c", "sc"))}
    r4 = -1
    if tag == "all":
        r4 = 0
        for s in L:
            a = at[s]["raw"]; b = web_err(A[arm][(s, "all")], T[s])["raw"] if (s, "good") in A[arm] else a
            r4 += all(abs(b[k] - a[k]) <= a[sk] for k, sk in (("w", "sw"), ("d", "sd"), ("cx", "scx"), ("cy", "scy")))
    med = lambda k: float(np.median([abs(at[s][k]) for s in L])); fw = sum(abs(at[s]["yaw"]) > 90 for s in L)
    ra = [A[arm][(s, tag if tag == "front" else "all")].get("r_att", nan) for s in L]
    P(f"  {arm:<3} {tag:<5} {kind:<4} n {len(L)}: median |err| w/d/c {med('w'):.3f}/{med('d'):.3f}/{med('c'):.3f} m, yaw {np.median([abs(at[s]['yaw']) for s in L]):.1f} deg"
      f" | R2 sofa {r2['sofa']:.2f} arm {r2['armchair']:.2f} | R3 w {r3['w']} d {r3['d']} c {r3['c']}" + (f" | R4 {r4}/{len(L)}" if tag == "all" else "")
      + f" | front wrong {fw}" + (f" | median r_att {np.nanmedian(ra):.2f}" if arm not in ("A0", "F0") else ""))
    return r2, r3, len(L), at
W = {}
for kind in ("wall", "free"):
    for tag in ("front", "all"):
        for arm in (("A0", "F0", "F1") if FACES else ("A0", "A1")):
            W[(arm, kind, tag)] = web(arm, kind, tag)
rw = W[(WALL, "wall", "front")]
p_w = bool(rw) and rw[2] == 8 and all(v < 1 for v in rw[0].values()) and all(v >= 7 for v in rw[1].values())
P(f"\n  R-W ({WALL} front, Webots wall): {'PASS' if p_w else 'FAIL'}")
# ── R-free ──
P(f"\nR-FREE ({WALL} front vs {BASE} front; growth of |err| over A0's Laplace sd, GN sd when not PD)")
bad = []; capt = []
for (s, tg), d1 in A[WALL].items():
    if tg != "front" or not (s.startswith("syn_free") or "_free" in s and s.endswith("_true_live")): continue
    d0 = A[BASE].get((s, "front"))
    if d0 is None: bad.append((s, "no A0")); continue
    if d1.get("r_att", 0) > 0.5: capt.append(f"{s} r {d1['r_att']:.2f}")
    if s.startswith("syn"):
        e0, _ = syn_err(d0, T[s]); e1, _ = syn_err(d1, T[s])
        s0 = [sd(d0, i) if d0["pd"] else math.sqrt(d0[f"vg{i}"]) for i in range(6)]
        for i, nm in enumerate(("cx", "cy", "H", "w", "h", "yaw")):
            if not (s0[i] == s0[i]): bad.append((s, f"{nm}: no A0 sd")); continue
            if abs(e1[i]) - abs(e0[i]) > s0[i]: bad.append((s, f"{nm} {abs(e0[i]):.3f} -> {abs(e1[i]):.3f} (sd {s0[i]:.3f})"))
    else:
        a0 = web_err(d0, T[s], "vl" if d0["pd"] else "vg"); a1 = web_err(d1, T[s])
        for k, sk in (("w", "sw"), ("d", "sd"), ("c", "sc")):
            if not (a0[sk] == a0[sk]): bad.append((s, f"{k}: no A0 sd")); continue
            if abs(a1[k]) - abs(a0[k]) > a0[sk]: bad.append((s, f"{k} {abs(a0[k]):.3f} -> {abs(a1[k]):.3f} (sd {a0[sk]:.3f})"))
nfree = sum(1 for (s, tg) in A[WALL] if tg == "front" and (s.startswith("syn_free") or "_free" in s and s.endswith("_true_live")))
p_free = not bad and nfree == 28
P(f"  scenes {nfree}/28; growth beyond sd: {len(bad)}" + "".join(f"\n    {s}: {m}" for s, m in bad))
P(f"  attached (r_att > 0.5): {len(capt)}" + "".join(f"\n    {c}" for c in capt))
P(f"  R-FREE: {'PASS' if p_free else 'FAIL'}")
# ── reported ──
P("\nREPORTED: yaw spread on syn_wall / syn_nb (A1/A2 front) against 2*gap/w (gap 5 cm)")
for arm, pre in ((WALL, "syn_wall"), (NB, "syn_nb")):
    ys = [abs(math.degrees(syn_err(d, T[s])[0][5])) for (s, tg), d in A[arm].items() if tg == "front" and s.startswith(pre)]
    bound = [math.degrees(2 * 0.05 / T[s][3]) for (s, tg) in A[arm] if tg == "front" and s.startswith(pre)]
    if ys: P(f"  {arm} {pre}: |yaw err| median {np.median(ys):.2f} max {max(ys):.2f} deg; 2gap/w median {np.median(bound):.2f} deg")
allr = [d for a in ((BASE, WALL, NB) if FACES else ("A1", "A2", "A2s", "A2f")) for d in A[a].values()]
if allr: P(f"  run time: median {np.median([d['ms_all'] for d in allr if d['tag'] == 'front']) / 1000:.0f} s front, {np.median([d['ms_all'] for d in allr if d['tag'] == 'all']) / 1000:.0f} s all")
P(f"\nVERDICT: wall contact {'GOES INTO the attended-look solve' if p_s1 and p_w and p_free else 'does NOT go in'} (R-S1 {p_s1}, R-W {p_w}, R-free {p_free}); " +
  (f"neighbours {'go in' if p_s2 else 'do NOT go in'} (R-S2 {p_s2})" if FACES else
   f"neighbours {'go in' if p_s2 and A2s[2] >= 19 else 'go in only with their own covariance carried (design question)' if p_s2 else 'do NOT go in'} (R-S2 {p_s2}, A2s {A2s[2]}/{A2s[1]})"))
