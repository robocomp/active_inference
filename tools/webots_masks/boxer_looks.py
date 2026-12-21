"""Boxer, one box per look, on the recorded scenes (spec 2026-12-21-webots-masks-boxer). The camera is placed at the BELIEVED
pose of looks.txt; the 2D prompt is the tight box of the mask (true or YOLOE). Raw output only: no truth is read here.
usage: boxer_looks.py REC_DIR OUT.json [SCENE_SUBSTRING...]"""
import json, math, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/tools/box_detectors")
from common import View, F, W, H
from run_boxer_test import net, S
from loaders.base_loader import BaseLoader
from utils.tw.pose import PoseTW
CAM = (0.0, -0.075, 0.9775)    # ZED in the node frame, height above the floor (the harness's; measured 0.973 on the dev floors)

def look_view(d, x, y, yaw, mask):
    v = object.__new__(View); c, s = math.cos(yaw), math.sin(yaw); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    v.C = np.array([x, y, 0.0]) + Rz @ CAM
    v.R = np.stack([Rz @ [1, 0, 0], -(Rz @ [0, 0, 1]), Rz @ [0, 1, 0]], 1)
    v.rgb = cv2.cvtColor(cv2.imread(f"{d}/rgb.png"), cv2.COLOR_BGR2RGB)
    dep = cv2.imread(f"{d}/depth.tiff", cv2.IMREAD_UNCHANGED).astype(np.float32); v.depth = np.where(np.isfinite(dep), dep, 0)
    v.mask = cv2.imread(f"{d}/mask_{mask}.png", 0) > 0; v.cx, v.cy = (W - 1) / 2, (H - 1) / 2
    return v

def raw(v):
    """run_boxer_test.infer without its truth matching: extents a (box x), b (box y), h, centre, yaw of box x, log-variance"""
    ys, xs = np.nonzero(v.mask); box = np.array([[xs.min(), xs.max(), ys.min(), ys.max()]], np.float32)
    h, w = v.mask.shape; sx, sy = S/w, S/h
    img = torch.from_numpy(cv2.resize(v.rgb, (S, S), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1).float()/255
    dep = cv2.resize(v.depth, (S, S), interpolation=cv2.INTER_NEAREST)
    fx, fy, cx, cy = F*sx, F*sy, (v.cx + .5)*sx - .5, (v.cy + .5)*sy - .5
    R, t = v.R.astype(np.float32), np.zeros(3, np.float32)
    datum = dict(img0=img[None], cam0=BaseLoader.pinhole_from_K(S, S, fx, fy, cx, cy).float(),
                 T_world_rig0=PoseTW(torch.from_numpy(np.concatenate([R.flatten(), t])).float()),
                 sdp_w=BaseLoader.sdp_from_depth(dep, fx, fy, cx, cy, R, t).float(),
                 bb2d=torch.from_numpy(box*np.array([sx, sx, sy, sy], np.float32)))
    with torch.autocast("cuda", dtype=torch.bfloat16): out = net(datum)
    o = out["obbs_pr_w"]; bb = o.bb3_object[0].float().cpu().numpy()[0]; T = o.T_world_object
    RR, tt = T.R[0].float().cpu().numpy()[0], T.t[0].float().cpu().numpy()[0] + v.C
    return dict(a=float(bb[1]-bb[0]), b=float(bb[3]-bb[2]), h=float(bb[5]-bb[4]), cx=float(tt[0]), cy=float(tt[1]), zc=float(tt[2]),
                yaw=math.atan2(RR[1, 0], RR[0, 0]), up=float(RR[2, 2]), logvar=float(out["obbs_pr_logvar"][0, 0, 0].float().cpu()),
                range=float(np.hypot(tt[0] - v.C[0], tt[1] - v.C[1])), box2d=box[0].tolist())

rec = sys.argv[1]; sub = tuple(sys.argv[3:]) or ("",); res = {}
for s in sorted(os.listdir(rec)):
    if not any(p in s for p in sub) or not os.path.exists(f"{rec}/{s}/looks.txt"): continue
    res[s] = {}
    for m in ("true", "yoloe"):
        L = []
        for line in open(f"{rec}/{s}/looks.txt"):
            if line.startswith("#"): continue
            n, bad, tx, ty, tyaw, bx, by, byaw = line.split(); v = look_view(f"{rec}/{s}/{n}", float(bx), float(by), float(byaw), m)
            L.append(dict(name=n, bad=int(bad), **(raw(v) if v.mask.any() else dict(missing=True))))
        res[s][m] = L
    print(s, "done", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=0)
