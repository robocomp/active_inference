"""Part 2: front and seat height from the masked depth points inside a given box (spec, Part 2)."""
import math, numpy as np
from common import *
SIG, TAU, NEFF = .05, .15, 100.
CARD = dict(sofa=(.571, .034), armchair=(.571, .034), chair=(.588, .0507))

def parts(c, s):   # (x across the width, y towards the back, w, h, z0, z1), fractions of the box — the class cards
    if c == "chair":
        L = [(sx*.4585, sy*.4585, .083, .083, 0, s-.066) for sx in (-1, 1) for sy in (-1, 1)]
        return [(0, -.058, 1, .884, s-.066, s), (0, .442, 1, .116, s, 1)] + L
    return [(0, -.1775, .844, .645, 0, s), (0, .3225, 1, .355, 0, 1), (-.461, 0, .078, 1, 0, .8), (.461, 0, .078, 1, 0, .8)]

def dist(P, B, dims):
    ds = []
    for x, y, w, h, z0, z1 in B:
        c = np.array([x, y, (z0+z1)/2])*dims; e = np.array([w, h, z1-z0])*dims/2
        q = np.abs(P - c) - e; ds.append(np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0))
    return np.abs(np.min(ds, 0))                 # signed union distance -> distance to its surface

def fit(v, cx, cy, zc, w, d, H, yaw, rng):
    P = v.points(); P = P[rng.choice(len(P), min(4000, len(P)), replace=False)]
    s0, sd = CARD[v.cls]; best = None
    for k in range(4):
        a = yaw + k*math.pi/2; f = np.array([math.cos(a), math.sin(a)]); l = np.array([-f[1], f[0]])   # f = front
        r = P[:, :2] - [cx, cy]; dims = np.array([w, d, H] if k % 2 == 0 else [d, w, H])
        X = np.stack([r @ l, -(r @ f), P[:, 2] - (zc - H/2)], 1)
        for s in np.arange(.35, .8, .01):
            E = np.minimum(dist(X, parts(v.cls, s), dims)**2, TAU**2).mean()/(2*SIG**2) + (s-s0)**2/(2*sd**2)/NEFF
            if best is None or E < best[0]: best = (E, k, s, zc - H/2 + s*H)
    _, k, s, z = best
    return dict(view=v.key, cls=v.cls, k=k, front_ok=int(k == 0), s=float(s), seat=float(z), eseat=float(z - SEAT[v.cls]), sd_seat=sd*H)

if __name__ == "__main__":
    import json, sys
    boxes = {r["view"]: r for r in json.load(open(sys.argv[1]))["rows"] if r["cond"] == "full"}; out = []
    for v in views():
        if v.key not in boxes: continue
        r = boxes[v.key]
        out.append(dict(cond="true_box", **fit(v, *v.centre, v.h/2, v.w, v.d, v.h, v.yaw, np.random.default_rng(0))))
        out.append(dict(cond="boxer_box", **fit(v, r["cx"], r["cy"], r["zc"], r["w"], r["d"], r["H"], r["yaw"], np.random.default_rng(0))))
    json.dump(out, open(sys.argv[2], "w"), indent=0, default=float); print(len(out), "rows")
