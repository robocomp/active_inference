"""Boxer's looks fused by a Kalman filter (spec 2026-12-21-webots-masks-boxer). State (cx, cy, w, d, bx, by, bw, bd): the b's are
the shared per-object bias, N(0, S_q), admitted not corrected. Per look: z = (cx, cy, e_w, e_d), noise (k_q sigma)^2 (+ pose error
on the centre: 1 cm, 0.5 deg x range). Box axes are matched to the FIRST box's axes (mod 90 deg); both w/d assignments are filtered
and the likelier over the good looks is reported for every look (the bad one included). No truth is read.
usage: fuse.py boxer_looks.json boxer_calib.json OUT.json"""
import json, math, sys
import numpy as np
PRIOR = dict(sofa=((1.95, .35), (0.92, .08)), armchair=((0.85, .12), (0.88, .08)), chair=((0.483, .0926), (0.483, .0926)))
B = json.load(open(sys.argv[1])); K = json.load(open(sys.argv[2])); out = {}
Hm = np.zeros((4, 8)); Hm[0, 0] = Hm[1, 1] = Hm[2, 2] = Hm[3, 3] = 1; Hm[0, 4] = Hm[1, 5] = Hm[2, 6] = Hm[3, 7] = 1
def run(looks, cls, swap):
    (mw, sw), (md, sd) = PRIOR[cls]; kc, kw, kd = K["c"]["k"], K["w"]["k"], K["d"]["k"]
    x = np.array([0, 0, mw, md, 0, 0, 0, 0], float); P = np.diag([1e4, 1e4, sw**2, sd**2, K["c"]["S"], K["c"]["S"], K["w"]["S"], K["d"]["S"]])
    th0 = None; ll = 0.0; res = []
    for l in looks:
        if l.get("missing"): res.append(None); continue
        if th0 is None: th0 = l["yaw"]
        q = round((l["yaw"] - th0) / (math.pi / 2)); e1, e2 = (l["a"], l["b"]) if q % 2 == 0 else (l["b"], l["a"])
        ew, ed = (e2, e1) if swap else (e1, e2); s2 = math.exp(l["logvar"]); pos = 0.01**2 + (l["range"] * math.radians(0.5))**2
        z = np.array([l["cx"], l["cy"], ew, ed]); R = np.diag([kc**2 * s2 + pos, kc**2 * s2 + pos, kw**2 * s2, kd**2 * s2])
        nu = z - Hm @ x; Sm = Hm @ P @ Hm.T + R; Kg = P @ Hm.T @ np.linalg.inv(Sm)
        if not l["bad"]: ll += -0.5 * (nu[2:] @ np.linalg.solve(Sm[2:, 2:], nu[2:]) + math.log(np.linalg.det(2 * math.pi * Sm[2:, 2:])))   # size part only: the centre's is the same under both
        x = x + Kg @ nu; P = (np.eye(8) - Kg @ Hm) @ P
        res.append(dict(w=x[2], d=x[3], cx=x[0], cy=x[1], sw=math.sqrt(P[2, 2]), sd=math.sqrt(P[3, 3]), cxx=P[0, 0], cxy=P[0, 1], cyy=P[1, 1],
                        yaw=th0 + (math.pi / 2 if swap else 0.0)))   # direction of the w axis (the engine's yaw means the same)
    return ll, res
for s, M in B.items():
    cls = s.split("_")[0]; out[s] = {}
    for m, looks in M.items():
        (l0, r0), (l1, r1) = run(looks, cls, False), run(looks, cls, True)
        out[s][m] = dict(swap=bool(l1 > l0), ll=[l0, l1], looks=[dict(name=l["name"], bad=l["bad"], est=e) for l, e in zip(looks, r1 if l1 > l0 else r0)])
json.dump(out, open(sys.argv[3], "w"), indent=0, default=float); print(len(out), "scenes fused")
