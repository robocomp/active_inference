"""Draws the scenes of the Webots mask test from the measured free floor (spec 2026-12-21-webots-masks-boxer-design.md).
usage: scenes.py MAP_PTS.npy OUT.json"""
import sys, json, math, numpy as np
from scipy.ndimage import distance_transform_edt
P = np.load(sys.argv[1]); S = 0.02; X0, Y0, NX, NY = -9.0, -0.5, 460, 510
SIZE = dict(sofa=(1.80, 1.00), armchair=(1.10, 1.00), chair=(0.50, 0.534)); ZC = dict(sofa=0.0, armchair=0.0, chair=-0.017)
DIST = dict(sofa=(2.4, 2.1, 1.8, 2.7, 1.5), armchair=(2.4, 2.1, 1.8, 2.7, 1.5), chair=(2.0, 1.7, 1.4, 2.3, 1.2)); BEAR = (0, 35, 70, -35, -70)
cnt = np.zeros((NY, NX)); Q = P[(P[:, 2] > .1) & (P[:, 2] < 1.6)]
i, j = ((Q[:, 1]-Y0)/S).astype(int), ((Q[:, 0]-X0)/S).astype(int); ok = (i >= 0) & (i < NY) & (j >= 0) & (j < NX); np.add.at(cnt, (i[ok], j[ok]), 1)
occ = cnt >= 2
def box(x0, x1, y0, y1): occ[int((y0-Y0)/S):int((y1-Y0)/S), int((x0-X0)/S):int((x1-X0)/S)] = True
box(-4.40, -4.20, .8, 2.6); box(-4.40, -4.03, 4.95, 7.2)               # the two partitions, solid
box(-.75, -.1, 1.2, 2.8); box(-1.1, -.1, 5.4, 7.1); box(-.5, 0, 4.7, 5.2)   # TV stand, desk, charger: lower than the LiDAR can see near by
box(-2.7, -1.1, 0, .27)                                                 # heater
clear = distance_transform_edt(~occ)*S
at = lambda x, y: clear[int(np.clip((y-Y0)/S, 0, NY-1)), int(np.clip((x-X0)/S, 0, NX-1))]
def inside(x, y): return -4.20 < x < -.11 and .02 < y < 7.11                # the living area, between the measured wall faces
def foot(cls, x, y, yaw, gap):
    w, d = SIZE[cls]; c, s = math.cos(yaw), math.sin(yaw)
    return min(at(x + c*a*d - s*b*w, y + s*a*d + c*b*w) if inside(x + c*a*d - s*b*w, y + s*a*d + c*b*w) else 0 for a in np.linspace(-.5, .5, 9) for b in np.linspace(-.5, .5, 9)) >= gap
def los(cls, x, y, cx, cy):
    r = math.hypot(x-cx, y-cy); stop = .5*max(SIZE[cls])/r
    return all(at(cx + (x-cx)*t, cy + (y-cy)*t) > .06 for t in np.linspace(min(stop, .9), 1, 40))
def looks(cls, x, y, yaw):
    out = []
    for b in BEAR:
        o = []
        for r in DIST[cls]:
            a = yaw + math.radians(b); cx, cy = x + r*math.cos(a), y + r*math.sin(a)
            if inside(cx, cy) and at(cx, cy) > .40 and los(cls, cx, cy, x, y): o.append(r)
        out.append(dict(bearing=b, dist=o))
    return out
WALLS = [("north", -math.pi/2, lambda u: (-3.0 + 1.9*u, None), 7.12), ("south", math.pi/2, lambda u: (-3.1 + 2.7*u, None), .27), ("west", 0.0, lambda u: (None,   .95 + 1.6*u), -4.20)]
rng = np.random.default_rng(20261221); scenes = []
for cls in ("sofa", "armchair", "chair"):
    n = dict(wall=0, free=0, dev=0); tries = 0
    while n["wall"] < 4 or n["free"] < 4 or n["dev"] < 1:
        tries += 1
        if tries > 200000: raise SystemExit(f"{cls}: no room {n}")
        kind = "wall" if n["wall"] < 4 else "free"
        if kind == "wall":
            name, yaw, f, line = WALLS[rng.integers(3)]; fx, fy = f(rng.random()); d = SIZE[cls][1]/2 + .05
            x, y = (fx, line - d) if name == "north" else (fx, line + d) if name == "south" else (line + d, fy)
            if not foot(cls, x, y, yaw, 0.02): continue
        else:
            name = "open"; x, y, yaw = rng.uniform(-3.4, -1.4), rng.uniform(1.6, 5.6), rng.uniform(-math.pi, math.pi)
            if not foot(cls, x, y, yaw, .30): continue
        L = looks(cls, x, y, yaw)
        if not L[0]["dist"] or sum(bool(l["dist"]) for l in L) < 4: continue
        if any(s["cls"] == cls and math.hypot(s["x"]-x, s["y"]-y) < .25 for s in scenes): continue
        k = kind if n[kind] < 4 else "dev"; n[k] += 1
        ox = ZC[cls]                                                     # x, y above = centre of the footprint; the node origin is shifted for the chair
        scenes.append(dict(id=f"{cls}_{k}{n[k]}", cls=cls, kind=k, where=name, x=float(x), y=float(y), yaw=float(yaw), node=[float(x - math.cos(yaw)*ox), float(y - math.sin(yaw)*ox)], looks=L))
json.dump(scenes, open(sys.argv[2], "w"), indent=0)
for s in scenes: print(s["id"], s["where"], round(s["x"], 2), round(s["y"], 2), round(math.degrees(s["yaw"])), [(l["bearing"], l["dist"][:1]) for l in s["looks"]])
