"""Scores the Webots test once (spec 2026-12-21-webots-masks-boxer). usage: score.py REC_DIR ENGINE_DIR BOXER_FUSED.json KIND
KIND = score (the 24 scenes) | dev (the 3 development scenes: a code check, never a result).
Errors after the last GOOD look; w, d along the true axes (the estimate's axis nearest the true width axis is its w); centre = distance.
2 sd for the centre = the sd along the error's direction (ruling written before scoring: a 2-D radius of 2 fails an honest estimate
14 % of the time, so it could not meet 21/24)."""
import csv, json, math, os, sys
from math import comb
import numpy as np
rec, eng, bf, kind = sys.argv[1:5]; B = json.load(open(bf)); ONLY = tuple(sys.argv[5:])   # optional scene-name prefixes
TRUTH = dict(sofa=(1.80, 1.00), armchair=(1.10, 1.00), chair=(0.50, 0.534)); CX = dict(sofa=0.0, armchair=0.0, chair=-0.017)
PRIOR = dict(sofa=((1.95, .35), (0.92, .08)), armchair=((0.85, .12), (0.88, .08)), chair=((0.483, .0926), (0.483, .0926)))
nan = float("nan")
def ang(a): return math.remainder(a, math.pi)            # axis difference, mod 180
def sign_p(k, n): return sum(comb(n, i) for i in range(k, n + 1)) / 2**n
scenes = [s for s in sorted(os.listdir(rec)) if os.path.exists(f"{rec}/{s}/scene.json") and (("_dev" in s) == (kind == "dev")) and (not ONLY or s.startswith(ONLY))]
def truth(s):
    sc = json.load(open(f"{rec}/{s}/scene.json")); v = sc["views"][0]; cls = sc["cls"]; y = v["obj_yaw"]
    c = np.array(v["obj_pos"][:2]) + CX[cls] * np.array([math.cos(y), math.sin(y)])
    return cls, dict(w=TRUTH[cls][0], d=TRUTH[cls][1], c=c, wyaw=y + math.pi / 2, front=y), sc
def err(e, t):
    """e: dict w d cx cy yaw [sw sd cxx cxy cyy]; returns errors and sds along the true axes"""
    if e is None or not np.isfinite(e["w"]): return None
    sw, sd = e.get("sw", nan), e.get("sd", nan); w, d = e["w"], e["d"]
    if abs(ang(e["yaw"] - t["wyaw"])) > math.pi / 4: w, d, sw, sd = d, w, sd, sw
    dc = np.array([e["cx"], e["cy"]]) - t["c"]; dist = float(np.hypot(*dc))
    S = np.array([[e.get("cxx", nan), e.get("cxy", nan)], [e.get("cxy", nan), e.get("cyy", nan)]])
    sc = math.sqrt(dc @ S @ dc / max(dist**2, 1e-12)) if np.all(np.isfinite(S)) else nan
    return dict(w=w - t["w"], d=d - t["d"], c=dist, sw=sw, sd=sd, sc=sc, ayaw=math.degrees(ang(e["yaw"] - t["wyaw"])),
                raw=dict(w=w, d=d, cx=e["cx"], cy=e["cy"], sw=sw, sd=sd, scx=math.sqrt(S[0, 0]) if np.isfinite(S[0, 0]) else nan,
                         scy=math.sqrt(S[1, 1]) if np.isfinite(S[1, 1]) else nan))
def engine_rows(s):
    R = {}
    for r in csv.DictReader(open(f"{eng}/{s}.csv")):
        R.setdefault((r["mask"], r["est"]), {})[int(r["look"])] = {k: float(r[k]) for k in ("w", "d", "cx", "cy", "yaw", "sw", "sd", "cxx", "cxy", "cyy")}
    return R
res = {}   # (method, mask) -> list of per-scene dicts
for s in scenes:
    cls, t, sc = truth(s); good = sum(1 - v["bad"] for v in sc["views"]); lg = good - 1; bad = len(sc["views"]) - 1
    E = engine_rows(s)
    for m in ("true", "yoloe"):
        for meth in ("engine", "engine_cam", "rect"):
            L = E.get((m, meth), {}); res.setdefault((meth, m), []).append(dict(scene=s, cls=cls, at=err(L.get(lg), t), bad=err(L.get(bad), t), t=t))
        bl = B[s][m]["looks"]; bl_g = [x["est"] for x in bl if not x["bad"]]; bl_good = next((e for e in reversed(bl_g) if e), None)
        bl_bad = (bl[-1]["est"] or bl_good) if bl[-1]["bad"] else None   # no detection on the bad look: nothing moves
        res.setdefault(("boxer", m), []).append(dict(scene=s, cls=cls, at=err(bl_good, t), bad=err(bl_bad, t), t=t, front=nan))
    (mw, sw), (md, sd) = PRIOR[cls]
    res.setdefault(("prior", "-"), []).append(dict(scene=s, cls=cls, at=dict(w=mw - t["w"], d=md - t["d"], c=nan, sw=sw, sd=sd, sc=nan, ayaw=nan), bad=None, t=t))
N = len(scenes); out = []
def P(*a): out.append(" ".join(str(x) for x in a))
P(f"Webots test, {kind}: {N} scenes. Errors after the last good look (m). Methods x masks.")
P(f"{'method':<11}{'mask':<6}{'n':>3} {'w rms':>7}{'d rms':>7}{'c rms':>7}  {'w in2sd':>8}{'d in2sd':>8}{'c in2sd':>8}  {'R4':>6}")
def q(e, k): return e[k] if e else nan
for (meth, m), L in res.items():
    ok = [r for r in L if r["at"]]; f = lambda k: math.sqrt(np.nanmean([r["at"][k]**2 for r in ok])) if ok else nan
    in2 = lambda k, sk: sum(1 for r in L if r["at"] and abs(r["at"][k]) <= 2 * r["at"][sk]) if meth not in ("rect",) else -1
    r4 = sum(1 for r in L if r["at"] and r["bad"] and all(abs(r["bad"]["raw"][k] - r["at"]["raw"][k]) <= r["at"]["raw"][sk] for k, sk in (("w", "sw"), ("d", "sd"), ("cx", "scx"), ("cy", "scy")))) if meth in ("engine", "engine_cam", "boxer") else -1
    P(f"{meth:<11}{m:<6}{len(ok):>3} {f('w'):7.3f}{f('d'):7.3f}{f('c'):7.3f}  {in2('w','sw'):>8}{in2('d','sd'):>8}{in2('c','sc'):>8}  {r4:>6}")
P("")
def R1():
    b, e = res[("boxer", "yoloe")], res[("engine", "yoloe")]; r = {}
    for k in ("w", "d", "c"):
        win = sum(1 for x, y in zip(b, e) if x["at"] and (not y["at"] or abs(x["at"][k]) < abs(y["at"][k])))
        r[k] = (win, sign_p(win, N))
    return r
def R2(meth, m):
    r = {}
    for c in ("sofa", "armchair", "chair"):
        L = [x for x in res[(meth, m)] if x["cls"] == c]
        if not L: continue
        (_, sw), (_, sd) = PRIOR[c]
        v = [(x["at"]["w"] / sw)**2 for x in L if x["at"]] + [(x["at"]["d"] / sd)**2 for x in L if x["at"]]
        miss = sum(1 for x in L if not x["at"]); r[c] = (float(np.mean(v)) if v and not miss else float("inf"), miss)
    return r
def R3(meth, m): return {k: sum(1 for x in res[(meth, m)] if x["at"] and abs(x["at"][k]) <= 2 * x["at"][sk]) for k, sk in (("w", "sw"), ("d", "sd"), ("c", "sc"))}
def R4(meth, m): return sum(1 for r in res[(meth, m)] if r["at"] and r["bad"] and all(abs(r["bad"]["raw"][k] - r["at"]["raw"][k]) <= r["at"]["raw"][sk] for k, sk in (("w", "sw"), ("d", "sd"), ("cx", "scx"), ("cy", "scy"))))
need = math.ceil(N * 17 / 24); need3 = math.ceil(N * 21 / 24)   # 24 scenes: 17 and 21; 16 scenes: 12 and 14
r1 = R1(); P(f"R1 Boxer(YOLOE) better than live engine(YOLOE), need >= {need}/{N}: " + ", ".join(f"{k} {w}/{N} p={p:.3f}" for k, (w, p) in r1.items()))
pass1 = all(w >= need for w, _ in r1.values()); P(f"   R1 {'PASS' if pass1 else 'FAIL'}")
verdict = {}
for meth, m in (("boxer", "yoloe"), ("boxer", "true"), ("engine", "yoloe"), ("engine", "true"), ("engine_cam", "yoloe"), ("engine_cam", "true")):
    r2 = R2(meth, m); r3 = R3(meth, m); r4 = R4(meth, m)
    p2 = all(v < 1 for v, _ in r2.values()); p3 = all(v >= need3 for v in r3.values()); p4 = r4 >= need3
    verdict[(meth, m)] = (p2, p3, p4, r2)
    P(f"{meth}/{m}: R2 " + ", ".join(f"{c} {v:.2f}" + (f" ({mi} missing)" if mi else "") for c, (v, mi) in r2.items()) + f" -> {'PASS' if p2 else 'FAIL'}"
      f" | R3 w {r3['w']} d {r3['d']} c {r3['c']} (need {need3}) -> {'PASS' if p3 else 'FAIL'} | R4 {r4}/{N} -> {'PASS' if p4 else 'FAIL'}")
p2, p3, p4, r2 = verdict[("boxer", "yoloe")]
if not pass1: concl = "R1 fails: Boxer does not replace the engine; back to the owner"
elif p2 and p3 and p4: concl = "Boxer passes R1-R4: write the integration design (Boxer measures geometry, masks keep identity and existence)"
elif not p2 and any(v < 1 for v, _ in r2.values()): concl = "R1 passes, R2 fails only for " + ", ".join(c for c, (v, _) in r2.items() if v >= 1) + ": that class keeps its size from the prior; Boxer gives centre and yaw" + ("" if p3 and p4 else " (and R3/R4 fail: its uncertainty must be modelled first)")
elif p2: concl = "R1, R2 pass, R3 or R4 fails: usable, but its uncertainty must be modelled by us first"
else: concl = "R1 passes, R2 fails for every object: not covered by the table; back to the owner"
P("CONCLUSION:", concl)
eT, eY = verdict[("engine", "true")], verdict[("engine", "yoloe")]
hm = ("masks are the live limit" if (eT[0] and eT[1]) and not (eY[0] and eY[1]) else
      "the likelihood is the limit (fails with both)" if not (eT[0] and eT[1]) and not (eY[0] and eY[1]) else
      "passes with both" if (eT[0] and eT[1]) else "passes with YOLOE only (not in the table)")
P("H-mask (live engine R2+R3, TRUE vs YOLOE):", hm)
P("\nPaired |error| YOLOE - TRUE (mean, 90% bootstrap CI), per method:")
rng = np.random.default_rng(0)
for meth in ("engine", "engine_cam", "boxer", "rect"):
    for k in ("w", "d", "c"):
        D = [abs(y["at"][k]) - abs(x["at"][k]) for x, y in zip(res[(meth, "true")], res[(meth, "yoloe")]) if x["at"] and y["at"]]
        if not D: continue
        bs = [np.mean(rng.choice(D, len(D))) for _ in range(4000)]
        P(f"  {meth:<11}{k}: {np.mean(D):+.3f} [{np.percentile(bs, 5):+.3f}, {np.percentile(bs, 95):+.3f}] n={len(D)}")
P("\nOrientation (live engine): front right = engine front within 90 deg of the true front; axis error |yaw| mod 180, median deg")
for meth in ("engine", "engine_cam", "boxer"):
    for m in ("true", "yoloe"):
        L = [r for r in res[(meth, m)] if r["at"]]; ax = np.median([abs(r["at"]["ayaw"]) for r in L]) if L else nan
        fr = ""
        if meth.startswith("engine"):
            ok = 0
            for r in L:
                e = engine_rows(r["scene"])[(m, meth)]; sc = json.load(open(f"{rec}/{r['scene']}/scene.json")); lg = sum(1 - v["bad"] for v in sc["views"]) - 1
                ok += abs(math.remainder(e[lg]["yaw"] - math.pi / 2 - r["t"]["front"], 2 * math.pi)) < math.pi / 2
            fr = f" front right {ok}/{len(L)}"
        P(f"  {meth}/{m}: axis error median {ax:.1f} deg{fr}")
P("\nYOLOE per class (all looks): detections, labels, overlap with the TRUE mask, boundary error px")
for c in ("sofa", "armchair", "chair"):
    D = []
    for s in scenes:
        if not s.startswith(c): continue
        mj = json.load(open(f"{rec}/{s}/masks.json")) if os.path.exists(f"{rec}/{s}/masks.json") else {}
        D += list(mj.values()) if isinstance(mj, dict) else mj
    if not D: continue
    f = [d for d in D if d.get("found")]; labs = {}
    for d in f: labs[d["label"]] = labs.get(d["label"], 0) + 1
    P(f"  {c}: found {len(f)}/{len(D)} labels {labs} iou median {np.median([d['iou'] for d in f]):.3f} min {min(d['iou'] for d in f):.3f}"
      f" edge mean {np.median([d['edge_mean_px'] for d in f]):+.2f} px sd {np.median([d['edge_sd_px'] for d in f]):.2f} px")
P("\nPer scene (|w|,|d|,c error m): engine/yoloe | engine/true | boxer/yoloe | boxer/true | rect/yoloe")
for i, s in enumerate(scenes):
    row = [res[(k, m)][i]["at"] for k, m in (("engine", "yoloe"), ("engine", "true"), ("boxer", "yoloe"), ("boxer", "true"), ("rect", "yoloe"))]
    P(f"  {s:<16}" + " | ".join("  --  " if a is None else f"{abs(a['w']):.2f} {abs(a['d']):.2f} {a['c']:.2f}" for a in row))
print("\n".join(out))
