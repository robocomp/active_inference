"""Writes SCENE/looks.txt for every recorded scene: the true robot pose and the BELIEVED pose = true + a constant error per look
(1 cm per axis, 0.5 deg; seeded by scene id and look), the same for every method (spec 2026-12-21-webots-masks-boxer).
usage: prep.py REC_DIR"""
import json, math, os, sys, zlib
import numpy as np
rec = sys.argv[1]
for s in sorted(os.listdir(rec)):
    if not os.path.exists(f"{rec}/{s}/scene.json"): continue
    sc = json.load(open(f"{rec}/{s}/scene.json")); L = ["# name bad true_x true_y true_yaw bel_x bel_y bel_yaw (node frame, forward +y)"]
    for k, v in enumerate(sc["views"]):
        g = np.random.default_rng([zlib.crc32(s.encode()), k]); e = g.normal(size=3) * [0.01, 0.01, math.radians(0.5)]
        x, y = v["robot_pos"][:2]; q = v["robot_quat"]; yaw = 2*math.atan2(q[2], q[3])
        L.append(f"{v['name']} {v['bad']} {x:.6f} {y:.6f} {yaw:.7f} {x+e[0]:.6f} {y+e[1]:.6f} {yaw+e[2]:.7f}")
    open(f"{rec}/{s}/looks.txt", "w").write("\n".join(L) + "\n")
print("ok")
