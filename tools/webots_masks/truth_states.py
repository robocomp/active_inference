"""Truth in the engine's state convention for every dump name (spec 2026-12-21-truth-stationary):
<scene>_<mask>_<live|cam> cx cy H w h yaw, yaw = object yaw + 90 deg, centre = the mesh box centre. usage: truth_states.py REC_DIR OUT"""
import json, math, os, sys
T = dict(sofa=(1.80, 1.00), armchair=(1.10, 1.00), chair=(0.50, 0.534)); CX = dict(sofa=0.0, armchair=0.0, chair=-0.017); H = dict(sofa=0.805, armchair=0.805, chair=0.999)
rec = sys.argv[1]; L = []
for s in sorted(os.listdir(rec)):
    if not os.path.exists(f"{rec}/{s}/scene.json"): continue
    sc = json.load(open(f"{rec}/{s}/scene.json")); v = sc["views"][0]; c = sc["cls"]; y = v["obj_yaw"]
    x0 = v["obj_pos"][0] + CX[c]*math.cos(y); y0 = v["obj_pos"][1] + CX[c]*math.sin(y)
    for m in ("true", "yoloe"):
        for k in ("live", "cam"): L.append(f"{s}_{m}_{k} {x0:.6f} {y0:.6f} {H[c]:.6f} {T[c][0]:.6f} {T[c][1]:.6f} {y + math.pi/2:.6f}")
open(sys.argv[2], "w").write("\n".join(L) + "\n"); print(len(L), "truth lines")
