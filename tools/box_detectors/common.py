"""Shared geometry for the Boxer / CuTR offline test (spec 2026-12-21-box-detector-test-design.md)."""
import json, math, os
import cv2, numpy as np

ROOT = "/home/pbustos/replay_tapes/box_detectors"
MODELS = "/home/pbustos/models3d"
DEV = ("chair", "v_d1.2_a+60")
BORDER_CUT = ("sofa", "v_d1.8_a-60")
TRUTH = dict(sofa=(1.80, 1.00, 0.805), armchair=(1.10, 1.00, 0.805), chair=(0.50, 0.534, 0.999))      # w, d, H
CENTRE = dict(sofa=(0.0, 0.0), armchair=(0.0, 0.0), chair=(-0.017, 0.0))                               # mesh box centre, object frame
PRIOR = dict(sofa=((1.95, .35), (0.92, .08)), chair=((0.483, .0926), (0.483, .0926)), armchair=((0.85, .12), (0.88, .08)))
SEAT = dict(sofa=0.45, armchair=0.45, chair=0.50)
W, H = 1280, 720
F = (W / 2) / math.tan(1.9198 / 2)

def cls(folder): return "chair" if folder.startswith("chair") else folder

def quat_R(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

class View:
    def __init__(self, folder, name):
        d = f"{ROOT}/frames/{folder}"
        meta = json.load(open(f"{d}/meta.json")); v = next(v for v in meta["views"] if v["name"] == name)
        self.folder, self.name, self.cls = folder, name, cls(folder)
        R = quat_R(v["robot_quat"])
        self.C = np.array(v["robot_pos"]) + R @ (np.array(meta["zed"]["mount_in_robot"]) + [0, 0, 0.0325])
        self.R = np.stack([R @ [1, 0, 0], -(R @ [0, 0, 1]), R @ [0, 1, 0]], 1)     # OpenCV camera axes in world
        self.rgb = cv2.cvtColor(cv2.imread(f"{d}/{name}/zed_rgb_raw.png"), cv2.COLOR_BGR2RGB)
        dep = cv2.imread(f"{d}/{name}/zed_depth_raw.tiff", cv2.IMREAD_UNCHANGED).astype(np.float32)
        self.depth = np.where(np.isfinite(dep), dep, 0)
        self.mask = cv2.imread(f"{d}/{name}/{os.environ.get('GT_MASK', 'gt_mask.png')}", 0) > 0   # GT_MASK=gt_mask_bg.png: the erratum masks
        self.cx, self.cy = (W - 1) / 2, (H - 1) / 2
        self.yaw = meta["target_yaw"]; c, s = math.cos(self.yaw), math.sin(self.yaw)
        ox, oy = CENTRE[self.cls]
        self.centre = np.array([meta["target_pos"][0] + c*ox - s*oy, meta["target_pos"][1] + s*ox + c*oy])
        self.w, self.d, self.h = TRUTH[self.cls]
    @property
    def key(self): return f"{self.folder}/{self.name}"
    def window(self, x0, x1):
        """An exact pinhole crop: the principal point shifts, nothing is resampled."""
        o = object.__new__(View); o.__dict__.update(self.__dict__)
        o.rgb, o.depth, o.mask = self.rgb[:, x0:x1], self.depth[:, x0:x1], self.mask[:, x0:x1]
        o.cx = self.cx - x0
        return o
    def box2d(self):
        ys, xs = np.nonzero(self.mask)
        return np.array([xs.min(), xs.max(), ys.min(), ys.max()], np.float32)
    def points(self):
        ys, xs = np.nonzero(self.mask & (self.depth > 0)); z = self.depth[ys, xs]
        return np.stack([(xs - self.cx)*z/F, (ys - self.cy)*z/F, z], 1) @ self.R.T + self.C

def views():
    for folder in ("sofa", "armchair", "chair_open", "chair"):
        for v in json.load(open(f"{ROOT}/frames/{folder}/meta.json"))["views"]:
            if os.path.exists(f"{ROOT}/frames/{folder}/{v['name']}/gt_mask.png"): yield View(folder, v["name"])

def corners(centre, wdh, yaw, zc):
    """8 corners; depth axis = +x of the object frame (front), width axis = +y."""
    w, d, h = wdh; s = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]) * [d, w, h]
    c_, s_ = math.cos(yaw), math.sin(yaw)
    return s @ np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]).T + [centre[0], centre[1], zc]

def match(v, cx, cy, zc, a, b, h, yaw):
    """a = extent along the box x axis (at `yaw`), b along y. Quarter turns are equal: take the one nearest the truth."""
    k = round((yaw - v.yaw) / (math.pi/2)); e = yaw - v.yaw - k*math.pi/2
    d, w = (a, b) if k % 2 == 0 else (b, a)
    ce = np.array([cx, cy]) - v.centre
    P = corners((cx, cy), (w, d, h), v.yaw + e, zc); G = corners(v.centre, (v.w, v.d, v.h), v.yaw, v.h/2)
    return dict(view=v.key, cls=v.cls, w=w, d=d, H=h, ew=w - v.w, ed=d - v.d, eH=h - v.h, ec=float(np.hypot(*ce)),
                eyaw=math.degrees(e), corner=float(np.linalg.norm(P - G, axis=1).mean()), cx=cx, cy=cy, zc=zc, yaw=v.yaw + e)

def baseline(v):
    P = v.points(); best = None
    for t in np.radians(np.arange(0, 90, 0.5)):
        c, s = math.cos(t), math.sin(t); q = P[:, :2] @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(q, 1, 0), np.percentile(q, 99, 0); e = hi - lo
        if best is None or e.prod() < best[0]: best = (e.prod(), t, (lo + hi)/2, e)
    _, t, m, e = best; c, s = math.cos(t), math.sin(t); top = np.percentile(P[:, 2], 99)
    return match(v, c*m[0] - s*m[1], s*m[0] + c*m[1], top/2, e[0], e[1], top, t)
