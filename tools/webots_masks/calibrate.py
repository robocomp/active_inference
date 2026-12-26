"""Freezes Boxer's error model from the OLD offline views (spec 2026-12-21-webots-masks-boxer, amended): per quantity q in
w, d, centre, err = bias_object + k_q * sigma_boxer * noise. S_q = mean over the 3 objects of (mean error)^2 (the noise in the
mean is left in: errs on the larger side); k_q^2 = sum (err - object mean)^2 / sigma^2 / (n - objects).
usage: calibrate.py boxer_bgmask.json OUT.json   (run with GT_MASK=gt_mask_bg.png so View loads the same masks)"""
import json, math, sys
import numpy as np
sys.path.insert(0, "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/tools/box_detectors")
from common import View
R = [r for r in json.load(open(sys.argv[1]))["rows"] if r["cond"] in ("full", "twin", "cut")]
E = {q: [] for q in ("w", "d", "c")}
for r in R:
    f, n = r["view"].split("/"); v = View(f, n); s = math.exp(r["logvar"]/2); obj = v.cls
    c, sn = math.cos(v.yaw), math.sin(v.yaw); dx, dy = r["cx"] - v.centre[0], r["cy"] - v.centre[1]
    E["w"].append((obj, r["ew"], s)); E["d"].append((obj, r["ed"], s))
    E["c"] += [(obj + "/u", c*dx + sn*dy, s), (obj + "/v", -sn*dx + c*dy, s)]     # centre error along the object's two axes
out = dict(source=sys.argv[1], rows=len(R), conds=["full", "twin", "cut"])
for q, L in E.items():
    objs = sorted({o for o, _, _ in L}); m = {o: np.mean([e for oo, e, _ in L if oo == o]) for o in objs}
    k2 = sum((e - m[o])**2/s**2 for o, e, s in L)/(len(L) - len(objs)); S = float(np.mean([m[o]**2 for o in objs]))
    out[q] = dict(k=math.sqrt(k2), S=S, sd_bias=math.sqrt(S), n=len(L), object_means={o: float(m[o]) for o in objs},
                  rms_err=float(np.sqrt(np.mean([e*e for _, e, _ in L]))), median_sigma=float(np.median([s for _, _, s in L])))
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
