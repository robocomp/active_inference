"""Boxer on the recorded views. usage: run_boxer_test.py dev|score OUT.json"""
import sys, time, json, math
import numpy as np, torch, cv2
from common import *
sys.path.insert(0, f"{MODELS}/boxer")
from boxernet.boxernet import BoxerNet
from loaders.base_loader import BaseLoader
from utils.tw.pose import PoseTW

net = BoxerNet.load_from_checkpoint(f"{MODELS}/boxer/ckpts/boxernet_hw960in2x6d768-c88128f8.ckpt", device="cuda")
S = net.hw if isinstance(net.hw, int) else net.hw[0]

def infer(v, boxes):
    h, w = v.mask.shape; sx, sy = S/w, S/h
    img = torch.from_numpy(cv2.resize(v.rgb, (S, S), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1).float()/255
    dep = cv2.resize(v.depth, (S, S), interpolation=cv2.INTER_NEAREST)
    fx, fy, cx, cy = F*sx, F*sy, (v.cx + .5)*sx - .5, (v.cy + .5)*sy - .5
    R, t = v.R.astype(np.float32), np.zeros(3, np.float32)      # origin at the camera: bfloat16 rounds far coordinates to ~3 cm
    datum = dict(img0=img[None], cam0=BaseLoader.pinhole_from_K(S, S, fx, fy, cx, cy).float(),
                 T_world_rig0=PoseTW(torch.from_numpy(np.concatenate([R.flatten(), t])).float()),
                 sdp_w=BaseLoader.sdp_from_depth(dep, fx, fy, cx, cy, R, t).float(),
                 bb2d=torch.from_numpy(np.asarray(boxes, np.float32)*np.array([sx, sx, sy, sy], np.float32)))
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16): out = net(datum)
    torch.cuda.synchronize(); ms = 1e3*(time.perf_counter() - t0)
    o = out["obbs_pr_w"]; bb = o.bb3_object[0].float().cpu().numpy(); T = o.T_world_object
    RR, tt = T.R[0].float().cpu().numpy(), T.t[0].float().cpu().numpy() + v.C; lv = out["obbs_pr_logvar"][0, :, 0].float().cpu().numpy()
    res = []
    for i in range(len(boxes)):
        r = match(v, tt[i, 0], tt[i, 1], tt[i, 2], bb[i, 1]-bb[i, 0], bb[i, 3]-bb[i, 2], bb[i, 5]-bb[i, 4], math.atan2(RR[i, 1, 0], RR[i, 0, 0]))
        r.update(logvar=float(lv[i]), ms=ms, up=float(RR[i, 2, 2])); res.append({k: (x if isinstance(x, str) else float(x)) for k, x in r.items()})
    return res

def windows(v):
    x0, x1 = v.box2d()[:2]; w = x1 - x0 + 1; N = 720
    if w > N: return
    yield "twin", 0.0, "", int(np.clip(round((x0 + x1)/2 - N/2), 0, W - N))
    for f in (.25, .5):
        l = int(round(x0 + f*w)); r = int(round(x1 + 1 - f*w)) - N           # window start for a cut on the left / on the right
        if 0 <= l <= W - N: yield "cut", f, "L", l
        if 0 <= r <= W - N: yield "cut", f, "R", r

if __name__ == "__main__":
    dev = sys.argv[1] == "dev"; rows = []; rng = np.random.default_rng(0)
    for v in views():
        if ((v.folder, v.name) == DEV) != dev: continue
        infer(v, [v.box2d()])                                                # warm-up, not timed in the report
        rows += [dict(cond="full", **r) for r in infer(v, [v.box2d()])]
        rows.append(dict(cond="baseline", **baseline(v)))
        b = v.box2d(); s = .05*np.array([b[1]-b[0]]*2 + [b[3]-b[2]]*2)
        J = b + rng.normal(size=(10, 4))*s; J[:, :2] = J[:, :2].clip(0, W-1); J[:, 2:] = J[:, 2:].clip(0, H-1)
        rows += [dict(cond="jitter", **r) for r in infer(v, J)]
        if (v.folder, v.name) == BORDER_CUT: continue
        for cond, f, side, a in windows(v):
            c = v.window(a, a + 720); rows += [dict(cond=cond, frac=f, side=side, **r) for r in infer(c, [c.box2d()])]
    json.dump(dict(rows=rows, gpu_mb=torch.cuda.max_memory_allocated()/2**20, gpu_reserved_mb=torch.cuda.max_memory_reserved()/2**20), open(sys.argv[2], "w"), indent=0, default=float)
    if dev:
        for r in rows: print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})
    print(len(rows), "rows, GPU MB", torch.cuda.max_memory_allocated()/2**20)
