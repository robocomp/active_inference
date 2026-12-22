"""Scores the joint-solve gate once (spec 2026-12-22-joint-solve-gate). usage: gate_score.py OUT_DIR TRUTH_FILE
Synthetic: |err| <= 2 cm (cx cy H w h), <= 2 deg yaw (mod 2pi, front counted) in >= 19/20 per set (wall, free); camera+LiDAR deciding.
Webots: errors and R2-R4 exactly as tools/webots_masks/score.py (w, d along the true axes; centre distance and its sd along the error),
sd = Laplace. R4: 'good' solve vs 'all' solve (bad look added); no bad-look detection => nothing moves (as score.py).
Report-only: the 'front' solve (look 0 alone), and camera-only dumps."""
import csv, glob, math, os, sys
import numpy as np
out, tf = sys.argv[1:3]
T = {l.split()[0]: list(map(float, l.split()[1:])) for l in open(tf) if l.strip()}
PRIOR = dict(sofa=((1.95, .35), (0.92, .08)), armchair=((0.85, .12), (0.88, .08)))
nan = float("nan")
COLS = ["stem", "tag", "nf", "nlook", "Vc", "Vl", "best", "J0", "J1", "it0", "it1", "hit0", "hit1", "gnorm", "pd"] + \
       [f"b{i}" for i in range(6)] + [f"t{i}" for i in range(6)] + [f"vl{i}" for i in range(6)] + ["vlxy"] + [f"vg{i}" for i in range(6)] + ["vgxy", "ms_solve", "evals", "ms_all", "ms_eval"]
rows = {}
for f in sorted(glob.glob(f"{out}/*.csv")):
    for r in csv.reader(open(f)):
        d = dict(zip(COLS, r)); d.update({k: float(v) for k, v in d.items() if k not in ("stem", "tag")}); rows[(d["stem"], d["tag"])] = d
def amod(a, p): return math.remainder(a, p)
def err(d, t, cov="vl"):
    """webots: as score.py err() with Laplace (or GN) sd"""
    if d is None: return None
    cx, cy, H, w, h, yaw = (d[f"t{i}"] for i in range(6)); tw, td, wyaw = t[3], t[4], t[5]
    sw, sd = math.sqrt(d[f"{cov}3"]) if d["pd"] or cov == "vg" else nan, math.sqrt(d[f"{cov}4"]) if d["pd"] or cov == "vg" else nan
    if abs(amod(yaw - wyaw, math.pi)) > math.pi / 4: w, h, sw, sd = h, w, sd, sw
    dc = np.array([cx - t[0], cy - t[1]]); dist = float(np.hypot(*dc))
    S = np.array([[d[f"{cov}0"], d[f"{cov}xy"]], [d[f"{cov}xy"], d[f"{cov}1"]]])
    sc = math.sqrt(dc @ S @ dc / max(dist**2, 1e-12)) if np.all(np.isfinite(S)) else nan
    return dict(w=w - tw, d=h - td, c=dist, sw=sw, sd=sd, sc=sc, yaw=math.degrees(amod(yaw - wyaw, 2 * math.pi)),
                raw=dict(w=w, d=h, cx=cx, cy=cy, sw=sw, sd=sd, scx=math.sqrt(S[0, 0]) if np.isfinite(S[0, 0]) else nan, scy=math.sqrt(S[1, 1]) if np.isfinite(S[1, 1]) else nan))
P = print
# ── synthetic ──
def syn_ok(d, t):
    e = [d[f"t{i}"] - t[i] for i in range(5)]; ey = math.degrees(amod(d["t5"] - t[5], 2 * math.pi))
    return all(abs(x) <= 0.02 for x in e) and abs(ey) <= 2.0, e, ey
P("SYNTHETIC (exact model, 5 looks). per set: n within 2 cm / 2 deg (front counted); median |err| cx cy H w h (cm), yaw (deg); front wrong; cap hit; not PD")
syn_pass = True
for sens in ("live", "cam"):
    for tag in ("all", "front"):
        for st in ("wall", "free"):
            L = [(s, d) for (s, tg), d in rows.items() if tg == tag and s.startswith(f"syn_{st}") and s.endswith(f"_{sens}")]
            if not L: continue
            res = [syn_ok(d, T[s]) for s, d in L]; k = sum(r[0] for r in res)
            E = np.array([[abs(x) * 100 for x in r[1]] + [abs(r[2])] for r in res]); fw = sum(abs(r[2]) > 90 for r in res)
            cap = sum(int(d["hit0"] or d["hit1"]) for _, d in L); npd = sum(int(not d["pd"]) for _, d in L)
            P(f"  {sens:<4} {tag:<5} {st:<4} {k:>2}/{len(L)}  median " + " ".join(f"{v:5.1f}" for v in np.median(E, axis=0)) + f"  front-wrong {fw}  cap {cap}  notPD {npd}")
            if sens == "live" and tag == "all": syn_pass &= k >= 19 and len(L) == 20
P(f"  SYNTHETIC RULE (live, all looks, >= 19/20 each set): {'PASS' if syn_pass else 'FAIL'}")
# ── webots ──
P("\nWEBOTS (true part proportions, 8 sofa + 8 armchair). Laplace sd; R2 mean (err/prior sd)^2 < 1 per class; R3 in 2 sd >= 14/16; R4 >= 14/16")
verdict = {}
for sens in ("live", "cam"):
    for mask in ("true", "yoloe"):
        for tag in ("all", "front"):
            L = sorted({s for (s, tg) in rows if not s.startswith("syn") and s.endswith(f"_{mask}_{sens}") and "_dev" not in s})
            if not L: continue
            at = {}
            for s in L:
                # the scored state = after the good looks: 'good' when a bad look was found, else 'all'
                key = (s, "good") if (s, "good") in rows else (s, "all")
                at[s] = err(rows.get(key if tag == "all" else (s, "front")), T[s])
            r2 = {}
            for c in ("sofa", "armchair"):
                (_, sw), (_, sd) = PRIOR[c]; v = [(at[s]["w"] / sw)**2 for s in L if s.startswith(c)] + [(at[s]["d"] / sd)**2 for s in L if s.startswith(c)]
                r2[c] = float(np.mean(v)) if v else nan
            r3 = {k: sum(1 for s in L if abs(at[s][k]) <= 2 * at[s][sk]) for k, sk in (("w", "sw"), ("d", "sd"), ("c", "sc"))}
            r4 = -1
            if tag == "all":
                r4 = 0
                for s in L:
                    a = at[s]["raw"]; b = err(rows[(s, "all")], T[s])["raw"] if (s, "good") in rows else a
                    r4 += all(abs(b[k] - a[k]) <= a[sk] for k, sk in (("w", "sw"), ("d", "sd"), ("cx", "scx"), ("cy", "scy")))
            p2 = all(v < 1 for v in r2.values()); p3 = all(v >= 14 for v in r3.values()); p4 = r4 >= 14
            rms = lambda k: math.sqrt(np.mean([at[s][k]**2 for s in L])); med = lambda k: float(np.median([abs(at[s][k]) for s in L]))
            fw = sum(abs(at[s]["yaw"]) > 90 for s in L); npd = sum(1 for s in L if math.isnan(at[s]["sw"]))
            P(f"  {sens:<4} {mask:<5} {tag:<5} n {len(L)}: rms w/d/c {rms('w'):.3f}/{rms('d'):.3f}/{rms('c'):.3f}  median {med('w'):.3f}/{med('d'):.3f}/{med('c'):.3f} m"
              f" | R2 sofa {r2['sofa']:.2f} arm {r2['armchair']:.2f} {'PASS' if p2 else 'FAIL'} | R3 w {r3['w']} d {r3['d']} c {r3['c']} {'PASS' if p3 else 'FAIL'}"
              + (f" | R4 {r4}/{len(L)} {'PASS' if p4 else 'FAIL'}" if tag == "all" else "") + f" | front wrong {fw}, notPD {npd}")
            if tag == "all": verdict[(sens, mask)] = (p2, p3, p4, len(L))
            # GN-metric sd beside it (logged, not ruled)
            if tag == "all":
                atg = {s: err(rows[(s, "good") if (s, "good") in rows else (s, "all")], T[s], "vg") for s in L}
                r3g = {k: sum(1 for s in L if abs(atg[s][k]) <= 2 * atg[s][sk]) for k, sk in (("w", "sw"), ("d", "sd"), ("c", "sc"))}
                P(f"        (GN-metric sd: R3 w {r3g['w']} d {r3g['d']} c {r3g['c']}; median Laplace sd w/d/c "
                  f"{np.nanmedian([at[s]['sw'] for s in L]):.3f}/{np.nanmedian([at[s]['sd'] for s in L]):.3f}/{np.nanmedian([at[s]['sc'] for s in L]):.3f} m)")
vt = verdict.get(("live", "true")); vy = verdict.get(("live", "yoloe"))
web_pass = bool(vt) and all(vt[:3]) and vt[3] == 16
P(f"\n  WEBOTS RULE (live, TRUE masks): {'PASS' if web_pass else 'FAIL'}" + (f"; YOLOE {'PASS' if vy and all(vy[:3]) else 'FAIL'}" if vy else ""))
gate = syn_pass and web_pass
P(f"\nGATE: {'PASS -> design the keyframe smoother on this energy (option 1)' if gate else 'FAIL -> size held by the class prior; engine keeps centre, yaw, front, existence (option 3)'}")
if gate and vy and not all(vy[:3]): P("  reading: TRUE passes, YOLOE fails => the smoother is right and the live masks are the next limit")
T_all = [d for d in rows.values()]; P(f"\nrun time: median {np.median([d['ms_all'] for d in T_all]) / 1000:.0f} s per solve set, {np.median([d['ms_eval'] for d in T_all]):.2f} ms per energy evaluation")
