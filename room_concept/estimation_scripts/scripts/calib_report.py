#!/usr/bin/env python3
"""Offline calibration report (existence + position) for a crossing tour run dir.
usage: calib_report.py <run_dir> [<run_dir> ...]   -> <run_dir>/calib_report.txt, <run_dir>/calib_*.png (or into $CALIB_OUT)
Read-only on the run. Ground truth = the living-world fixture gt_objects.tsv that tour1_report.sh uses, with the
same room_1->world Procrustes fit from the run's gt_error.csv (logic copied from tour1_report.sh; only room_1 is gradable).
Sources: fe_census.csv (existence p per node over time), <tour>/repertory_after_p{1,2}.json (per-node keyframes: room frame
position, class, footprint w,d), keyframe vx,vy (the keyframe's own sigma); logs/ltom_agent.log only for the pass start.
Parsing uses float() (locale-safe). No fitted thresholds; bins are quantile bins."""
import csv, json, math, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

X = "/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing"
GT = os.environ.get("CALIB_GT", X + "/fixtures/three_rooms_objects_tour1/gt_objects.tsv")
PREF = {"refrigerator": "FRIDGE"}
MIN_N = 10  # below this a statistic is not reported ("insufficient data"); a reporting rule, not a model threshold

def fit_room1(path):
    R = list(csv.DictReader(open(path)))
    P = [(float(r["est_x"]), float(r["est_y"]), float(r["gt_x_world"]), float(r["gt_y_world"])) for r in R if float(r["gt_y_world"]) < 7.0]
    n = len(P); ex = sum(p[0] for p in P)/n; ey = sum(p[1] for p in P)/n; gx = sum(p[2] for p in P)/n; gy = sum(p[3] for p in P)/n
    sxx = sum((p[0]-ex)*(p[2]-gx)+(p[1]-ey)*(p[3]-gy) for p in P); sxy = sum((p[0]-ex)*(p[3]-gy)-(p[1]-ey)*(p[2]-gx) for p in P)
    th = math.atan2(sxy, sxx); c, s = math.cos(th), math.sin(th); tx, ty = gx-(c*ex-s*ey), gy-(s*ex+c*ey)
    return th, tx, ty, n

MAN = "/home/pbustos/robocomp/components/active_inference/common/concept_manifest"
def footprint(cls):
    """(w, d) class footprint means from <class>.concept.toml: [prior.footprint] mean_m (+ depth_mean_m), hood: [prior.depth] mean_m."""
    # A class with no single footprint (table: coffee .. dining, [[prior.size_mixture]]) uses its mixture's weighted mean
    # long/short extents — still the class prior, never the node's own estimate (the label rule stays estimate-free).
    sec = None; v = {}; mix = []
    for l in open(f"{MAN}/{cls}.concept.toml", errors="replace"):
        if re.match(r"\s*\[\[prior\.size_mixture\]\]", l): sec = "mix"; mix.append({}); continue
        m = re.match(r"\s*\[\[?([\w.]+)\]\]?", l)
        if m: sec = m.group(1); continue
        m = re.match(r"\s*(weight|long_mean_m|short_mean_m)\s*=\s*([-\d.eE]+)", l)
        if m and sec == "mix": mix[-1][m.group(1)] = float(m.group(2)); continue
        m = re.match(r"\s*(mean_m|depth_mean_m)\s*=\s*([-\d.eE]+)", l)
        if m and sec in ("prior.footprint", "prior.depth"): v.setdefault((sec, m.group(1)), float(m.group(2)))
    if ("prior.footprint", "mean_m") not in v and mix:
        W = sum(c["weight"] for c in mix)
        return sum(c["weight"]*c["long_mean_m"] for c in mix)/W, sum(c["weight"]*c["short_mean_m"] for c in mix)/W
    w = v[("prior.footprint", "mean_m")]
    d = v.get(("prior.footprint", "depth_mean_m"), v.get(("prior.depth", "mean_m"), w))
    return w, d

def fit_rows(P):
    n = len(P); ex = sum(p[0] for p in P)/n; ey = sum(p[1] for p in P)/n; gx = sum(p[2] for p in P)/n; gy = sum(p[3] for p in P)/n
    sxx = sum((p[0]-ex)*(p[2]-gx)+(p[1]-ey)*(p[3]-gy) for p in P); sxy = sum((p[0]-ex)*(p[3]-gy)-(p[1]-ey)*(p[2]-gx) for p in P)
    th = math.atan2(sxy, sxx); c, s = math.cos(th), math.sin(th); tx, ty = gx-(c*ex-s*ey), gy-(s*ex+c*ey)
    r = sorted(math.hypot(p[2]-(c*p[0]-s*p[1]+tx), p[3]-(s*p[0]+c*p[1]+ty)) for p in P)
    return dict(th=th, c=c, s=s, t=(tx, ty), n=n, med=r[len(r)//2], mx=r[-1])

DOOR2_X = -1.705  # DOOR_2 world x (threerooms-piso-living.wbt): room_2 is x < this, room_3 x > this, both y >= 7 (tour1_report SIDES)
def room_fits(path):
    P = [(float(r["est_x"]), float(r["est_y"]), float(r["gt_x_world"]), float(r["gt_y_world"])) for r in csv.DictReader(open(path))]
    sel = {1: [p for p in P if p[3] < 7.0], 2: [p for p in P if p[3] >= 7.0 and p[2] < DOOR2_X], 3: [p for p in P if p[3] >= 7.0 and p[2] >= DOOR2_X]}
    return {k: fit_rows(v) for k, v in sel.items() if len(v) >= 3}

def room_fits_from_columns(path):
    """Per-room room->world fits from the gt_error.csv columns room_name,room_est_x,room_est_y (the robot's pose in the CURRENT
    room's own frame, read from the RT edge room->robot by ground_truth_log.cpp) vs gt_{x,y}_world. {} when the columns are absent
    (older runs) or empty, so the caller keeps the single-frame assumption."""
    with open(path) as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames or not {"room_name", "room_est_x", "room_est_y"} <= set(rd.fieldnames): return {}
        by = {}
        for r in rd:
            m = re.fullmatch(r"room(?:_(\d+))?", r["room_name"].strip())
            if not m: continue
            try: p = (float(r["room_est_x"]), float(r["room_est_y"]), float(r["gt_x_world"]), float(r["gt_y_world"]))
            except ValueError: continue
            if all(math.isfinite(v) for v in p): by.setdefault(int(m.group(1) or 1), []).append(p)
    return {k: fit_rows(v) for k, v in by.items() if len(v) >= 3}

def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),)*2
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h, c+h

def rank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); i = 0
    while i < len(a):
        j = i
        while j+1 < len(a) and a[o[j+1]] == a[o[i]]: j += 1
        r[o[i:j+1]] = (i+j)/2+1; i = j+1
    return r

def auroc(p, y):
    p = np.asarray(p); y = np.asarray(y, bool); n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0: return None
    r = rank(p); return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)

def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and ra.std() > 0 and rb.std() > 0 else None

def chi2_q(q, k):  # Wilson-Hilferty approx quantile (scipy-free)
    z = {0.025: -1.959964, 0.975: 1.959964}[q]
    return k*(1-2/(9*k)+z*math.sqrt(2/(9*k)))**3

def qbins(x, nb):
    e = np.unique(np.quantile(x, np.linspace(0, 1, nb+1))); idx = np.clip(np.searchsorted(e, x, side="right")-1, 0, len(e)-2)
    return idx, len(e)-1

def reliability(p, y, name, out, L):
    p = np.asarray(p, float); y = np.asarray(y, float); n = len(p)
    L.append(f"  [{name}] n={n} samples, real={int(y.sum())}, phantom={int(n-y.sum())}")
    if n < MIN_N: L.append("    insufficient data (n < %d): no reliability diagram / ECE" % MIN_N); return
    nb = min(5, n//MIN_N); nb = max(nb, 1); idx, nb = qbins(p, nb); ece = 0; rows = []
    for b in range(nb):
        m = idx == b; k = int(y[m].sum()); nn = int(m.sum())
        if nn == 0: continue
        lo, hi = wilson(k, nn); mp = float(p[m].mean()); fr = k/nn; ece += nn/n*abs(mp-fr); rows.append((mp, fr, lo, hi, nn))
        L.append(f"    bin {b}: n={nn:4d} mean p={mp:.3f}  frac real={fr:.3f}  Wilson95=[{lo:.3f},{hi:.3f}]")
    L.append(f"    ECE (quantile bins, {len(rows)} bins) = {ece:.4f}")
    a = auroc(p, y)
    L.append("    AUROC(p, real-vs-phantom) = " + (f"{a:.3f}" if a is not None else "undefined (one class only)"))
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot([0, 1], [0, 1], "k:", lw=1)
    for mp, fr, lo, hi, nn in rows: ax.errorbar(mp, fr, yerr=[[max(0.0, fr-lo)], [max(0.0, hi-fr)]], fmt="o", color="#1f6feb", capsize=3)
    ax.set_xlabel("published existence p (bin mean)"); ax.set_ylabel("fraction real"); ax.set_title(f"{name}  n={n}  ECE={ece:.3f}", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)

def main_run(run):
    d = run.rstrip("/"); name = os.path.basename(d); L = []
    o = os.environ.get("CALIB_OUT", d)   # where the report + pngs go (default: the run dir); inputs are always read from d
    tour = re.sub(r"_p\d$", "", name); ps = re.search(r"_p(\d)$", name).group(1)
    rep = f"{X}/{tour}/repertory_after_p{ps}.json"
    L += [f"CALIBRATION REPORT {name}", f"sources: {d}/fe_census.csv (existence p), {rep} (per-node keyframes, class, footprint),",
          f"         {d}/logs/ltom_agent.log (RT-cov sigma lines), {d}/gt_error.csv (room_1->world fit), {GT} (living-world GT)", ""]
    gt = [l.split() for l in open(GT) if l.strip()]; gt = [(g[0], float(g[1]), float(g[2])) for g in gt if len(g) >= 3 and not (float(g[1]) == 0 and float(g[2]) == 0)]
    F = room_fits(d+"/gt_error.csv")
    FC = room_fits_from_columns(d+"/gt_error.csv")   # fits from the robot's pose in each room's OWN frame (new columns), when logged
    graded = {1} | set(FC)
    L.append(f"{len(gt)} GT objects with a pose. Per-room room->world rigid fits from gt_error.csv (est_* vs gt_*_world, rows where the TRUE robot is in that room by world position):")
    for k, f in sorted(F.items()): L.append(f"  room_{k}: {f['n']} rows, yaw {f['th']:+.4f} rad, t ({f['t'][0]:+.3f},{f['t'][1]:+.3f}), fit residual median {f['med']:.3f} m, max {f['mx']:.3f} m")
    if FC:
        L.append("  Per-room room->world fits from the robot's pose in each room's OWN frame (gt_error.csv room_name,room_est_x,room_est_y vs gt_*_world); these REPLACE the lines above for the rooms listed:")
        for k, f in sorted(FC.items()):
            L.append(f"  room_{k} (own frame): {f['n']} rows, yaw {f['th']:+.4f} rad, t ({f['t'][0]:+.3f},{f['t'][1]:+.3f}), fit residual median {f['med']:.3f} m, max {f['mx']:.3f} m")
        F = {**F, **FC}
        L.append(f"  Rooms graded: {sorted(graded)} (room_1 always; the others because their own-frame pose was logged).")
    else:
        L.append("  CAVEAT: gt_error.csv holds ONE continuous estimate frame (est_* never resets at a crossing; proto_room.csv likewise). No log records the robot's pose in")
        L.append("  the room_2/room_3 frames themselves, so 'room_k frame == the est frame while the robot is in room_k' is an ASSUMPTION; the node-to-GT distances below test it.")
    E = {e["name"]: e for e in json.load(open(rep))["entries"]}
    C = {}
    for r in csv.DictReader(open(d+"/fe_census.csv")):
        if r["node_type"] != "object" or r["obj_exist_prob"] in ("", "nan"): continue
        C.setdefault(r["node_name"], []).append((float(r["t_wall_s"]), float(r["obj_exist_prob"])))
    L.append(f"census: {len(C)} object nodes, {sum(len(v) for v in C.values())} samples (the census has no covariance column)")
    L += ["", "LABEL RULE (sigma-free): a node is REAL if a same-class GT object (class prefix, refrigerator->FRIDGE) lies within",
          "  half-diag(class footprint) + median fit residual of the node's room, i.e. sqrt(w^2+d^2)/2 + res_room, with w,d the [prior.footprint]",
          "  means in common/concept_manifest/<class>.concept.toml; else PHANTOM. Node position = newest keyframe (room frame -> world via that room's fit).",
          "  Doors are not graded (no door GT in the fixture); nodes with no repertory entry are not graded.", ""]
    lab = {}; skipped = []; detail = []; ftest = []
    for nm, p in sorted(C.items()):
        e = E.get(nm)
        if e is None: skipped.append((nm, "no repertory entry (doors / non-LTOM nodes)")); continue
        k = max(e["keyframes"], key=lambda k: k["t_ms"]) if e["keyframes"] else None
        if k is None: skipped.append((nm, "no keyframe")); continue
        f = F.get(k["room_key"])
        if f is None: skipped.append((nm, f"room_key {k['room_key']}: no fit")); continue
        pre = PREF.get(e["cls"], e["cls"].upper()); G = [g for g in gt if g[0].startswith(pre)]
        if not G: skipped.append((nm, f"no {pre}* GT object")); continue
        w_, d_ = footprint(e["cls"]); hd = 0.5*math.hypot(w_, d_); tol = hd+f["med"]
        x, y = f["c"]*k["x"]-f["s"]*k["y"]+f["t"][0], f["s"]*k["x"]+f["c"]*k["y"]+f["t"][1]
        g = min(G, key=lambda g: math.hypot(g[1]-x, g[2]-y)); dist = math.hypot(g[1]-x, g[2]-y); isreal = dist <= tol
        if k["room_key"] not in graded:
            detail.append(f"  {nm:<16} room_{k['room_key']} -> {g[0]:<12} dist {dist:.2f} m  tol {tol:.2f}  UNGRADED (room frame not established, see FRAME TEST)"); ftest.append((nm, dist, tol)); continue
        lab[nm] = isreal
        detail.append(f"  {nm:<16} room_{k['room_key']} -> {g[0]:<12} dist {dist:.2f} m  tol {tol:.2f} (half-diag {hd:.2f} [{w_:.2f}x{d_:.2f}] + res {f['med']:.2f})  {'REAL' if isreal else 'PHANTOM'}")
    L.append(f"graded nodes: {len(lab)} (real {sum(lab.values())}, phantom {len(lab)-sum(lab.values())}); not graded: {len(skipped)}")
    L += detail
    if ftest and not FC:
        nin = sum(1 for _, dd, tt in ftest if dd <= tt)
        L.append(f"FRAME TEST: assuming room_k frame == est frame while the robot is in room_k, {nin} of {len(ftest)} room_2/room_3 nodes land within tolerance of a same-class GT object")
        L.append("  (nearest distances 1-9 m otherwise). That is the test tour1_report.sh uses; it FAILS here, so room_2/room_3 frames are not recoverable from these logs and those nodes are excluded from the statistics.")
    L.append("not graded: " + "; ".join(f"{a} ({b})" for a, b in skipped)); L.append("")
    L.append("== 1. EXISTENCE CALIBRATION (samples within a node are strongly correlated; effective n is closer to the node count)")
    ps_all = [p for nm in lab for _, p in C[nm]]; ys_all = [lab[nm] for nm in lab for _ in C[nm]]
    reliability(ps_all, ys_all, "all samples", o+"/calib_exist_all.png", L)
    reliability([C[nm][-1][1] for nm in lab], [lab[nm] for nm in lab], "last value per node", o+"/calib_exist_last.png", L)
    # position
    L += ["", "== 2. POSITION CALIBRATION (real nodes only)",
          "source: error = |keyframe position (room frame -> world via that room's fit) - nearest same-class GT| from the repertory keyframes (each keyframe = one sample);",
          "        sigma = the KEYFRAME's own variances vx,vy (room frame; the very numbers ltom's 'RT-cov' line prints when it cuts or republishes that keyframe).",
          "        Only keyframes cut IN THIS PASS are graded (t >= this run's first ltom_agent.log line): the repertory also carries every earlier pass's",
          "        keyframes, which this pass's beliefs never produced. Errors are rotated into the room frame (error includes room-transform error).",
          "        RC1 (2026-12-11): before, sigma was the ltom log line NEAREST IN TIME; in a warm pass every inherited keyframe was paired with the",
          "        reload line (the NEWEST keyframe's sigma) and graded through this pass's room fits — tour9w_p2's chair NEES 4.60 had no pass-2 sample in it."]
    t_pass = next((float(m.group(1)) for line in open(d+"/logs/ltom_agent.log", errors="replace") if (m := re.match(r"(\d+\.\d+) ", line))), 0.0)
    rows = []; inherited = 0
    for nm in lab:
        if not lab[nm]: continue
        e = E[nm]; pre = PREF.get(e["cls"], e["cls"].upper()); G = [g for g in gt if g[0].startswith(pre)]
        for k in e["keyframes"]:
            f = F.get(k["room_key"])
            if f is None or not (k.get("vx", 0) > 0 and k.get("vy", 0) > 0): continue
            if k["t_ms"]/1000 < t_pass: inherited += 1; continue
            x, y = f["c"]*k["x"]-f["s"]*k["y"]+f["t"][0], f["s"]*k["x"]+f["c"]*k["y"]+f["t"][1]
            g = min(G, key=lambda g: math.hypot(g[1]-x, g[2]-y)); dx, dy = x-g[1], y-g[2]
            ex_, ey_ = f["c"]*dx+f["s"]*dy, -f["s"]*dx+f["c"]*dy
            rows.append((e["cls"], nm, math.hypot(dx, dy), ex_, ey_, math.sqrt(k["vx"]), math.sqrt(k["vy"])))
    L.append(f"samples: {len(rows)} keyframes cut in this pass, from {len({r[1] for r in rows})} real nodes; {inherited} keyframes inherited from earlier passes NOT graded")
    if len(rows) < MIN_N: L.append("  insufficient data (n < %d) for binned error / Spearman" % MIN_N)
    else:
        err = np.array([r[2] for r in rows]); sg = np.array([math.hypot(r[5], r[6]) for r in rows]); idx, nb = qbins(sg, min(5, len(rows)//MIN_N or 1))
        L.append("  error vs sigma (sigma = hypot(sx,sy), quantile bins):")
        for b in range(nb):
            m = idx == b; L.append(f"    bin {b}: n={int(m.sum()):3d} sigma mean {sg[m].mean()*100:.1f} cm  mean|err| {err[m].mean()*100:.1f} cm  RMS {math.sqrt((err[m]**2).mean())*100:.1f} cm")
        rho = spearman(sg, err); L.append("  Spearman(sigma, |error|) = " + (f"{rho:+.3f}" if rho is not None else "undefined"))
        fig, ax = plt.subplots(figsize=(5, 4)); ax.scatter(sg*100, err*100, c="#1f6feb", s=18); ax.set_xlabel("published sigma hypot(sx,sy) [cm]"); ax.set_ylabel("|position error| [cm]")
        ax.set_title(f"{name} position error vs sigma (n={len(rows)})", fontsize=9); fig.tight_layout(); fig.savefig(o+"/calib_position.png", dpi=110); plt.close(fig)
    L.append("  NEES-like normalised error (e^2/sigma^2 per axis, x and y pooled; expected mean 1 if calibrated; 95% interval from chi2 with n_axis dof):")
    for cls in sorted({r[0] for r in rows}):
        v = np.array([q for r in rows if r[0] == cls for q in ((r[3]/r[5])**2, (r[4]/r[6])**2)]); n = len(v)
        if n < MIN_N: L.append(f"    {cls:<13} n_axis={n}: insufficient data (mean would be {v.mean():.2f})"); continue
        lo, hi = chi2_q(0.025, n)/n, chi2_q(0.975, n)/n
        L.append(f"    {cls:<13} n_axis={n:3d} mean NEES {v.mean():8.2f}  95% interval for a calibrated filter [{lo:.2f},{hi:.2f}]  -> " + ("inside" if lo <= v.mean() <= hi else ("OVERCONFIDENT (sigma too small)" if v.mean() > hi else "UNDERCONFIDENT")))
    L += ["", "LIMITS: the keyframe store keeps few positions per node (1-7), cut only when a sighting leaves the last keyframe's chi2 ball (so a pass that",
          "  agrees with memory cuts none, and a cut keyframe is often a belief seconds after birth, not a settled one); samples are",
          "  not independent; the label is sigma-free but its tolerance includes each room's est-frame fit residual, and room_2/3 are ungraded (the room frame == est frame assumption fails the FRAME TEST);",
          "  GT is one point per object (no footprint); position error includes the room-transform error."]
    open(o+"/calib_report.txt", "w").write("\n".join(L)+"\n"); print("\n".join(L))

if __name__ == "__main__":
    for r in sys.argv[1:]: main_run(r)
