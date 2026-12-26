#!/usr/bin/env python3
"""Stage-1 focus scorer (spec docs/superpowers/specs/2026-12-26-focus-selection-design.md, section 6: "The metric (fixed before any run)").

    python3 -E -s -m tools.existence.focus_score tourER [tourEQ tourEO ...] [--out DIR] [--crossing DIR]

Per run <name> it reads <crossing>/<name>_p1/{controller_focus.csv, logs/controller.log, tracklogs/*_track_log.csv, gt_pose.tsv, legs.tsv} and
the GT objects fixture, and prints S (stability, split focused / unfocused) and A (accuracy of the focused object) SIDE BY SIDE; they are
never summed. A run without controller_focus.csv (tourEO, tourEQ) gets S over all objects and F4 only: the baselines.

REUSE. The node -> GT mapping, drift / flip / identity definitions and the room fits are crossing/tour_stability_score.py's (imported by
path; that file and tourEN_EO_score.py live uncommitted in the main checkout and are neither copied nor modified). Its score() returns
per-node totals only, so the per-STEP split by focus is re-derived here from the SAME documented definitions, and a consistency check
prints (mine vs score()) for drift moving / still, size drift and flips: they must agree.

SCORER CONVENTIONS (decisions of this scorer; none is a model parameter, none gates anything)
  clocks      controller stamp_ms = std::chrono::system_clock epoch ms (controller_session.cpp, focus rows); track-log wall_ms and
              gt_pose t_ms are epoch ms of the same machine. No offset is applied; the run prints a lag scan that CHECKS it (speed
              cross-correlation, focus log vs gt_pose; room-frame robot pose of the track logs mapped to world vs gt_pose).
  GT heading  gt_pose.tsv yaw is the body yaw whose forward axis is +y (measured on tourEQ / tourEO: direction of travel = yaw + pi/2,
              median 1.59 / 1.58 rad). The robot footprint (robot frame: x right, y forward) is therefore rotated by gt_yaw.
  footprint   the controller's own: RobotFootprint::shadow() compiled hull (common/robot_footprint/robot_footprint.cpp:25), 8 vertices,
              |x|max 0.284, |y|max 0.230, which controller_robot_body.cpp cross-checks the shadow_footprint.obj mesh against
              (1 mm). focus_selector's place_body = body.at_pose_yaw(pos, yaw, with_margin=false): the bare hull, no safety margin.
  F1 sweep    L = 1.5 m (Controller.BlockageLookahead). The robot's ACTUAL swept body over the next L of TRANSLATION travel from gt_pose.tsv
              starting at the cycle's stamp: the gt_pose polyline (linear interpolation of position and unwrapped yaw), cut at arc length
              L, sampled so that no step exceeds 0.05 m of translation or 0.05 rad of yaw (<= 1.6 cm of vertex motion). If less than L
              remains in the run the sweep is what remains (counted). True clearance = min over the sampled placements of the
              convex-convex distance between the body and the GT object's footprint (0 = overlap). Candidate GT objects = the ones a
              concept agent can represent and whose footprint is known (bench classes with a pose + SOFA_* + ARMCHAIR_*); TABLE_1/1B have
              no pose and are absent (a cycle whose true nearest is one of them cannot be seen). Hit = the path-slot node maps (via
              score()'s node->GT) to the GT object of least clearance. A slot node with no GT (phantom, unmapped id) is a miss.
              Cycles with no path slot (no route, r NaN) are counted apart and are not in the curve. The curve's clearance bins
              (0,.1,.2,.3,.5,.75,1,1.5,2,inf) are presentation only, nothing is cut.
  F2          sequence of path-slot node ids over the logged cycles that HAVE a slot. A switch = the id differs from the previous cycle's.
              switches/min = switches / (last - first stamp of cycles with a slot). Dwell = time from the first cycle of a run of one id to
              the first cycle of the next id. Same-object switch = both ids map to the same non-empty GT object.
  F3          per cycle (r_touch not NaN): top r / second r over distinct objects; cycles with second == 0 counted apart (ratio inf), and
              cycles with top == 0 counted apart (ratio undefined).
  F4          (a) logs/controller.log '[CTRL] fps=.. period mean .. ms WORST .. ms' lines, whole run, as quantiles (the log carries no stamps
              so idle and driving lines cannot be separated without a cut; the sequence is also given in 5 equal slices of lines);
              (b) the focus log's own control-cycle counter / stamp (cycles per second), ER only.
  focused     an object is focused from each logged cycle at which it held the path or the target slot until the next logged cycle. A
              published step (rows k-1 -> k of a node's track log) is focused if its END time falls in such an interval; steps before the
              first / after the last logged cycle are 'unlogged' (reported, in neither group). Identity events (S3) are by node: a node
              is focused if it ever held a slot; held-at-end is by real object (focused if any of its nodes ever held a slot).
  A rows      the focus rows (one per cycle per node) with path_focus or target_focus = 1; the published pose = the node's last track-log
              row with wall_ms <= the cycle stamp, mapped to world by the room fit of that row's own room id. GT = node's mapped GT object.
  A1          e_xy (world centre distance), e_yaw (wrapped to the class period, as tour_stability_score), e_size (sum of |sorted dims| diff,
              as tour_stability_score's iview_e_dims_m), median and row count. Also at the 'interaction view' rows (score()'s definition:
              measured row, robot still, object within 2.0 m and +-30 deg of heading = robot yaw + pi/2), re-derived here per row.
  A2          both rectangles (published, GT) in world; for each, the face (edge) nearest the robot centre (GT robot pose at the stamp, or
              at wall_ms for interaction rows). Signed distance of that face = n . (robot - a), n = the face's outward normal (positive =
              robot outside). A2 = d_published - d_GT in metres (positive = the published face is farther than the true one: the object
              looks farther away than it is). Also the displacement of the two faces' nearest points in the robot frame (forward, lateral).
              Caveat: the sofa agent's w/d axis convention is unchecked (tourEN_EO_score), so its A2 may be quarter-turn wrong.
  ids         node and room ids are 17-digit int64: node ids are str / Int64 here, never float. PRE-EXISTING ISSUE: tour_stability_score
              .score() converts room ids to float64 (TROOM / fits_f), which rounds ids above 2^53 (spacing 4 near 3.5e16); distinct rooms
              would collide only if their ids differ by < 4, which they do not in these runs, but the code is not clean.
"""
from __future__ import annotations

import argparse
import importlib
import math
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

CROSSING = Path("/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing")
L_LOOKAHEAD = 1.5                      # Controller.BlockageLookahead (m), the controller's own look-ahead
STEP_M, STEP_RAD = 0.05, 0.05          # sweep sampling, presentation of an exact quantity
CLEAR_BINS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, math.inf)
# RobotFootprint::shadow(), robot frame x right / y forward, CCW (common/robot_footprint/robot_footprint.cpp:25)
BODY = np.array([[-0.284, -0.100], [-0.220, -0.230], [0.220, -0.230], [0.284, -0.100],
                 [0.284, 0.100], [0.220, 0.230], [-0.220, 0.230], [-0.284, 0.100]])
RE_CTRL = re.compile(r"\[CTRL\] fps=(?P<fps>[0-9.]+) cpu=(?P<cpu>[0-9]+)% period mean (?P<pm>[0-9.]+) ms\s+WORST (?P<w>[0-9.]+) ms")


# ------------------------------------------------------------------------------------------------------------------ geometry
def wrap(a, p=2 * math.pi):
    return (a + p / 2) % p - p / 2


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rect(cx, cy, yaw, w, d):
    """Rectangle, CCW, w along the local x axis, d along local y, rotated by yaw (the engine frame of tools/bench/gt.py)."""
    loc = np.array([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])
    return loc @ rot(yaw).T + np.array([cx, cy])


def body_at(x, y, gt_yaw):
    """The controller's footprint at a GT pose (forward axis +y in the robot frame, yaw = gt_pose yaw)."""
    return BODY @ rot(gt_yaw).T + np.array([x, y])


def _point_seg(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _normals(poly):
    e = np.roll(poly, -1, axis=-2) - poly
    n = np.stack([e[..., 1], -e[..., 0]], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-18)


def convex_distance(bodies, obj):
    """Distance from each of P convex CCW polygons `bodies` [P,N,2] to one convex CCW polygon `obj` [M,2]; 0 when they overlap."""
    P = bodies.shape[0]
    # separating axis over every edge normal of both
    axes = np.concatenate([_normals(bodies), np.broadcast_to(_normals(obj), (P,) + obj.shape)], axis=1)       # [P,K,2]
    pb = np.einsum("pnc,pkc->pkn", bodies, axes)
    po = np.einsum("mc,pkc->pkm", obj, axes)
    gap = np.maximum(pb.min(-1) - po.max(-1), po.min(-1) - pb.max(-1))                                         # [P,K]
    sep = gap.max(-1) > 0
    out = np.zeros(P)
    if sep.any():
        B = bodies[sep]
        oa, ob = obj, np.roll(obj, -1, axis=0)
        d1 = _point_seg(B[:, :, None, :], oa[None, None], ob[None, None]).min((1, 2))                          # body vertices -> obj edges
        ba, bb = B, np.roll(B, -1, axis=1)
        d2 = _point_seg(obj[None, :, None, :], ba[:, None], bb[:, None]).min((1, 2))                           # obj vertices -> body edges
        out[sep] = np.minimum(d1, d2)
    return out


def nearest_face(poly, p):
    """(signed distance of the face nearest p, nearest point on it). Outward normal of a CCW edge a->b is (dy,-dx)/|e|."""
    a, b = poly, np.roll(poly, -1, axis=0)
    d = _point_seg(np.broadcast_to(p, a.shape), a, b)
    i = int(np.argmin(d))
    e = b[i] - a[i]
    n = np.array([e[1], -e[0]]) / max(np.linalg.norm(e), 1e-18)
    t = float(np.clip(np.dot(p - a[i], e) / max(np.dot(e, e), 1e-18), 0.0, 1.0))
    return float(np.dot(n, p - a[i])), a[i] + t * e


def a2_error(robot_xy, robot_gt_yaw, pub_poly, gt_poly):
    """(A2 = d_pub - d_gt, forward, lateral) of the displacement pub_foot - gt_foot in the robot frame (forward = yaw + pi/2, lateral = right)."""
    r = np.asarray(robot_xy, float)
    dp, fp = nearest_face(pub_poly, r)
    dg, fg = nearest_face(gt_poly, r)
    h = robot_gt_yaw + math.pi / 2
    v = fp - fg
    return dp - dg, float(v[0] * math.cos(h) + v[1] * math.sin(h)), float(v[0] * math.sin(h) - v[1] * math.cos(h))


# ------------------------------------------------------------------------------------------------------------------ swept body
class Gt:
    """gt_pose.tsv as arrays (t in ms, x, y, yaw unwrapped)."""

    def __init__(self, t, x, y, yaw):
        self.t, self.x, self.y = np.asarray(t, float), np.asarray(x, float), np.asarray(y, float)
        self.yaw = np.unwrap(np.asarray(yaw, float))

    @staticmethod
    def read(path):
        df = pd.read_csv(path, sep="\t")
        df = df.sort_values("t_ms").drop_duplicates("t_ms")
        return Gt(df["t_ms"], df["x"], df["y"], df["yaw"])

    def at(self, t_ms):
        if not (self.t[0] <= t_ms <= self.t[-1]):
            return None
        return float(np.interp(t_ms, self.t, self.x)), float(np.interp(t_ms, self.t, self.y)), float(np.interp(t_ms, self.t, self.yaw))

    def sweep(self, t_ms, L=L_LOOKAHEAD):
        """Placements [(x,y,yaw)] of the body over the next L of translation travel from t_ms, and the travel actually covered."""
        p0 = self.at(t_ms)
        if p0 is None:
            return None, 0.0
        k = int(np.searchsorted(self.t, t_ms, side="right"))
        pts = [p0] + [(self.x[i], self.y[i], self.yaw[i]) for i in range(k, len(self.t))]
        out, travel = [p0], 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            f = 1.0
            if travel + seg > L:
                f = (L - travel) / seg if seg > 0 else 0.0
            n = max(1, math.ceil(max(f * seg / STEP_M, abs(b[2] - a[2]) * f / STEP_RAD)))
            for j in range(1, n + 1):
                u = f * j / n
                out.append((a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])))
            travel += f * seg
            if travel >= L or f < 1.0:
                break
        return out, travel


def true_clearances(placements, footprints):
    """{gt name: min over placements of the exact convex body-footprint distance}."""
    bodies = np.stack([body_at(*p) for p in placements])
    out = {}
    for name, poly in footprints.items():
        out[name] = float(convex_distance(bodies, poly).min())
    return out


# ------------------------------------------------------------------------------------------------------------------ F metrics
def read_focus(path):
    df = pd.read_csv(path, dtype={"node_id": "string", "node_name": "string", "plan_target_id": "string"})
    for c in ("stamp_ms", "cycle"):
        df[c] = df[c].astype("int64")
    return df


def curve_of(df, bins=CLEAR_BINS):
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = df[(df["clearance"] >= lo) & (df["clearance"] < hi)] if len(df) else df
        rows.append(dict(clearance_lo=lo, clearance_hi=hi, cycles=len(m), hits=int(m["hit"].sum()) if len(m) else 0,
                         hit_frac=float(m["hit"].mean()) if len(m) else math.nan))
    return pd.DataFrame(rows)


def f1_curve(focus, gt: Gt, footprints, node_gt, L=L_LOOKAHEAD, bins=CLEAR_BINS):
    """rows per cycle with a path slot: (stamp, clearance of the true nearest, true nearest name, slot node id, slot GT, hit). Counts of cycles apart."""
    recs, no_slot, no_gt_pose, short = [], 0, 0, 0
    for cyc, g in focus.groupby("cycle", sort=True):
        slot = g[g["path_focus"] == 1]
        if len(slot) == 0:
            no_slot += 1
            continue
        t = int(g["stamp_ms"].iloc[0])
        pl, travel = gt.sweep(t, L)
        if pl is None:
            no_gt_pose += 1
            continue
        short += travel < L
        cl = true_clearances(pl, footprints)
        near = min(cl, key=lambda k: (cl[k], k))
        nid = str(slot["node_id"].iloc[0])
        sg = node_gt.get(nid, "")
        recs.append(dict(stamp_ms=t, cycle=int(cyc), clearance=cl[near], true_nearest=near, slot_id=nid, slot_name=str(slot["node_name"].iloc[0]),
                         slot_gt=sg, top_r=float(g["r_touch"].max()), hit=bool(sg == near), sweep_m=travel))
    df = pd.DataFrame(recs)
    rows = curve_of(df, bins).to_dict('records') if len(df) else []
    return df, pd.DataFrame(rows), dict(cycles_with_slot=len(df), cycles_no_slot=no_slot, cycles_outside_gt_pose=no_gt_pose,
                                        cycles_sweep_shorter_than_L=int(short), hit_all=float(df["hit"].mean()) if len(df) else math.nan)


def f2_switching(focus, node_gt):
    s = focus[focus["path_focus"] == 1].sort_values(["stamp_ms", "cycle"]).drop_duplicates("cycle")
    ids, ts = s["node_id"].astype(str).tolist(), s["stamp_ms"].tolist()
    res = dict(cycles_with_slot=len(ids), switches=0, same_object=0, diff_object=0, unmapped=0, span_min=math.nan, per_min=math.nan,
               same_object_per_min=math.nan, dwell_s=[])
    if len(ids) < 2:
        return res
    start = ts[0]
    for i in range(1, len(ids)):
        if ids[i] != ids[i - 1]:
            res["switches"] += 1
            a, b = node_gt.get(ids[i - 1], ""), node_gt.get(ids[i], "")
            if a and b and a == b:
                res["same_object"] += 1
            elif a and b:
                res["diff_object"] += 1
            else:
                res["unmapped"] += 1
            res["dwell_s"].append((ts[i] - start) / 1000.0)
            start = ts[i]
    res["span_min"] = (ts[-1] - ts[0]) / 60000.0
    res["per_min"] = res["switches"] / res["span_min"] if res["span_min"] > 0 else math.nan
    res["same_object_per_min"] = res["same_object"] / res["span_min"] if res["span_min"] > 0 else math.nan
    return res


def f3_margin(focus):
    ratios, second0, top0, n = [], 0, 0, 0
    for cyc, g in focus.groupby("cycle", sort=True):
        r = np.sort(g["r_touch"].dropna().to_numpy())[::-1]
        if len(r) == 0:
            continue
        n += 1
        if r[0] <= 0:
            top0 += 1
        elif len(r) < 2 or r[1] <= 0:
            second0 += 1
        else:
            ratios.append(float(r[0] / r[1]))
    return dict(cycles=n, top_zero=top0, second_zero=second0, ratios=np.array(ratios))


def f4_rate(controller_log, focus=None):
    out = dict(lines=0)
    p = Path(controller_log)
    if p.exists():
        m = [RE_CTRL.search(ln) for ln in p.read_text(errors="replace").splitlines()]
        v = np.array([[float(x["fps"]), float(x["pm"]), float(x["w"]), float(x["cpu"])] for x in m if x])
        out.update(lines=len(v), fps=v[:, 0] if len(v) else v, pm=v[:, 1] if len(v) else v, worst=v[:, 2] if len(v) else v)
    if focus is not None and len(focus):
        c = focus.drop_duplicates("cycle").sort_values("cycle")
        dt = np.diff(c["stamp_ms"].to_numpy(float)) / 1000.0
        dc = np.diff(c["cycle"].to_numpy(float))
        ok = dt > 0
        out["cycle_rate_hz"] = float(dc[ok].sum() / dt[ok].sum()) if ok.any() else math.nan
        out["cycle_rate_inst"] = dc[ok] / dt[ok]
    return out


def quantiles(a, qs=(0, 5, 25, 50, 75, 95, 100)):
    a = np.asarray(a, float)
    return {q: float(np.percentile(a, q)) for q in qs} if len(a) else {}


# ------------------------------------------------------------------------------------------------------------------ focused timeline
class FocusTimeline:
    """Per node: the flag at each logged cycle, held until the next logged cycle."""

    def __init__(self, focus):
        cyc = focus.drop_duplicates("cycle").sort_values("stamp_ms")
        self.stamps = cyc["stamp_ms"].to_numpy()
        self.cycle_index = {int(c): i for i, c in enumerate(cyc["cycle"])}
        self.flag = defaultdict(set)
        f = focus[(focus["path_focus"] == 1) | (focus["target_focus"] == 1)]
        for nid, c in zip(f["node_id"].astype(str), f["cycle"]):
            self.flag[nid].add(self.cycle_index[int(c)])
        self.ever = {n: True for n in self.flag}

    def state(self, nid, t_ms):
        """'focused' | 'unfocused' | 'unlogged' for a step ending at t_ms."""
        if len(self.stamps) == 0 or t_ms < self.stamps[0] or t_ms > self.stamps[-1]:
            return "unlogged"
        i = int(np.searchsorted(self.stamps, t_ms, side="right")) - 1
        return "focused" if i in self.flag.get(nid, ()) else "unfocused"


# ------------------------------------------------------------------------------------------------------------------ focus rule v2
# Spec docs/superpowers/specs/2026-12-26-focus-rule-v2-design.md sections 2 and 5. The path slot is the first object the robot
# reaches inside the planner's clearance radius R; the TRUE focus is the same rule applied to the GT footprints along the actual
# next L of travel. Doors are scored by their two jamb posts (the robot passes through the opening, it can hit only the frame).
class Door(NamedTuple):
    """A Webots Door: centre, yaw (rotation 0 0 +-1 theta -> yaw = +-theta), opening width (size y) and leaf/frame thickness t (size x).
    The opening runs along the local y axis; the wall normal is the local x axis."""
    cx: float
    cy: float
    yaw: float
    width: float
    t: float


WBT_DOORS = Path("/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt")
CONFIG_R_DEFAULT = 0.9                 # Planner.ClearancePref when the run has no overlay config (printed as a note)
_NUM = r"([-+0-9.eE]+)"


def read_wbt_doors(path=WBT_DOORS):
    """{'DOOR_k': Door} from `DEF DOOR_k Door { ... translation x y z ... rotation 0 0 +-1 th ... size t w h }`. `hidden ...` fields (the
    leaf joint) are ignored: only the lines that START with translation / rotation / size count. Read-only data."""
    txt = Path(path).read_text()
    out = {}
    for m in re.finditer(r"DEF\s+(DOOR_\d+)\s+Door\s*\{", txt):
        i, depth = m.end(), 1
        while i < len(txt) and depth:
            depth += (txt[i] == "{") - (txt[i] == "}")
            i += 1
        body = txt[m.end():i - 1]
        t = re.search(rf"^\s*translation\s+{_NUM}\s+{_NUM}\s+{_NUM}", body, re.M)
        r = re.search(rf"^\s*rotation\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}", body, re.M)
        z = re.search(rf"^\s*size\s+{_NUM}\s+{_NUM}\s+{_NUM}", body, re.M)
        if not (t and r and z):
            continue
        az, th = float(r.group(3)), float(r.group(4))
        out[m.group(1)] = Door(float(t.group(1)), float(t.group(2)), th * (1.0 if az >= 0 else -1.0), float(z.group(2)), float(z.group(1)))
    return out


def door_posts(door):
    """The two jamb squares t x t centred at +-(w/2 + t/2) along the opening axis (local y)."""
    off = door.width / 2 + door.t / 2
    c, s = math.cos(door.yaw), math.sin(door.yaw)
    return [rect(door.cx - sgn * off * s, door.cy + sgn * off * c, door.yaw, door.t, door.t) for sgn in (-1.0, 1.0)]


def doors_crossed(path_xy, doors):
    """Names of the doors whose OPENING segment (|local y| < w/2 on the door's plane) the polyline crosses, in order of first crossing."""
    P = np.asarray(path_xy, float)
    hits = []
    for name, d in doors.items():
        c, s = math.cos(d.yaw), math.sin(d.yaw)
        q = P - np.array([d.cx, d.cy])
        lx, ly = c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]
        for i in range(len(P) - 1):
            if lx[i] * lx[i + 1] <= 0 and lx[i] != lx[i + 1]:
                u = lx[i] / (lx[i] - lx[i + 1])
                if abs(ly[i] + u * (ly[i + 1] - ly[i])) < d.width / 2:
                    hits.append((i + u, name))
                    break
    return [n for _, n in sorted(hits)]


def log_to_world(row, gt_pose):
    """Rigid map from the controller log frame onto the world: the logged pose (robot_x, robot_y, robot_yaw) lands on `gt_pose` (x, y, yaw).
    Both yaws are body yaws with forward = yaw + pi/2 (measured on tourER: direction of travel in the log = robot_yaw + 1.56 rad median)."""
    lx, ly, lyaw = float(row["robot_x"]), float(row["robot_y"]), float(row["robot_yaw"])
    gx, gy, gyaw = gt_pose
    R = rot(gyaw - lyaw)
    return lambda p: (np.asarray(p, float) - np.array([lx, ly])) @ R.T + np.array([gx, gy])


def arc_lengths(placements):
    xy = np.array([(p[0], p[1]) for p in placements], float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(len(xy))


def _parts(poly):
    return [poly] if np.ndim(poly) == 2 else list(poly)


def point_poly_distance(P, poly):
    """Distance from each point of P [N,2] to a convex CCW polygon (0 inside)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    d = _point_seg(P[:, None, :], a[None], b[None]).min(1)
    e = b - a
    cr = e[None, :, 0] * (P[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (P[:, None, 0] - a[None, :, 0])
    return np.where((cr >= 0).all(1), 0.0, d)


def true_focus(placements, arcs, footprints, R=CONFIG_R_DEFAULT):
    """The v2 rule on the truth: the GT object (or door, via its posts: footprints[name] may be a list of polygons) whose footprint first
    comes within R of the robot CENTRE over the swept placements. Smallest arc length; ties: smaller distance there, then name; '' if none."""
    C = np.array([(p[0], p[1]) for p in placements], float)
    best = None
    for name, poly in footprints.items():
        d = np.min([point_poly_distance(C, q) for q in _parts(poly)], axis=0)
        ins = np.flatnonzero(d <= R)
        if len(ins):
            i = int(ins[0])
            key = (float(arcs[i]), float(d[i]), name)
            best = key if best is None or key < best else best
    return best[2] if best else ""


def true_clearance_of(placements, poly):
    bodies = np.stack([body_at(*p) for p in placements])
    return float(min(convex_distance(bodies, q).min() for q in _parts(poly)))


def mapped_centroids(focus, gt: Gt):
    """focus rows + (wx, wy): the logged polygon-mean centre (obj_cx, obj_cy) carried to the world by that cycle's rigid map. Rows outside gt_pose dropped."""
    out = []
    for _, g in focus.groupby("cycle", sort=True):
        pose = gt.at(float(g["stamp_ms"].iloc[0]))
        ok = g[["obj_cx", "obj_cy"]].notna().all(axis=1) if pose is not None else None
        if pose is None or not ok.any():
            continue
        g = g[ok]
        w = log_to_world(g.iloc[0], pose)(g[["obj_cx", "obj_cy"]].to_numpy(float))
        out.append(g.assign(wx=w[:, 0], wy=w[:, 1]))
    return pd.concat(out) if out else focus.iloc[:0].assign(wx=[], wy=[])


def map_door_nodes(cent, doors):
    """{node id: GT door}: for nodes named door*, the GT door whose centre is nearest the node's median mapped centroid, mapped only if that
    distance < w/2 (inside the opening's extent: a fact of the door's geometry, not a fitted cut). Others stay unmapped (misses)."""
    out = {}
    c = cent[cent["node_name"].astype(str).str.startswith("door")]
    for nid, g in c.groupby(c["node_id"].astype(str)):
        p = np.array([g["wx"].median(), g["wy"].median()])
        name, d = min(((n, math.hypot(p[0] - dr.cx, p[1] - dr.cy)) for n, dr in doors.items()), key=lambda t: t[1])
        if d < doors[name].width / 2:
            out[nid] = name
    return out


def f1_v2(focus, gt: Gt, footprints, node_gt, R=CONFIG_R_DEFAULT, L=L_LOOKAHEAD, plan_door=None):
    """F1 by the v2 rule: per cycle hit = (slot maps to the true focus) or (slot empty and true focus empty). Returns (per-cycle df, summary).
    plan_door {cycle: GT door the cycle's plan_target door is} adds the DOOR DOUBLE-COUNT-FREE figures: the same score EXCLUDING the cycles whose
    true focus is that door (the plan already names it; counting it again as a path-slot success double counts one fact)."""
    plan_door = plan_door or {}
    recs, outside = [], 0
    for cyc, g in focus.groupby("cycle", sort=True):
        t = int(g["stamp_ms"].iloc[0])
        pl, travel = gt.sweep(t, L)
        if pl is None:
            outside += 1
            continue
        tf = true_focus(pl, arc_lengths(pl), footprints, R)
        slot = g[g["path_focus"] == 1].sort_values("node_id")
        nid = str(slot["node_id"].iloc[0]) if len(slot) else ""
        sg = node_gt.get(nid, "") if nid else ""
        name = str(slot["node_name"].iloc[0]) if len(slot) else ""
        hit = (sg == tf and tf != "") if nid else tf == ""
        recs.append(dict(stamp_ms=t, cycle=int(cyc), slot_id=nid, slot_name=name, slot_gt=sg, true_focus=tf,
                         clearance=true_clearance_of(pl, footprints[tf]) if tf else math.nan, hit=bool(hit),
                         door_slot=name.startswith("door"), sweep_m=travel, plan_door_gt=plan_door.get(int(cyc), "")))
    df = pd.DataFrame(recs, columns=["stamp_ms", "cycle", "slot_id", "slot_name", "slot_gt", "true_focus", "clearance", "hit", "door_slot", "sweep_m", "plan_door_gt"])
    f, e = df[df["true_focus"] != ""], df[df["true_focus"] == ""]
    d = df[df["door_slot"]]
    x = df[~((df["true_focus"] != "") & (df["true_focus"] == df["plan_door_gt"]))]
    xf, xe = x[x["true_focus"] != ""], x[x["true_focus"] == ""]
    return df, dict(excl_cycles=len(x), excl_removed=len(df) - len(x), excl_hit_all=float(x["hit"].mean()) if len(x) else math.nan,
                    excl_filled_truth=len(xf), excl_filled_hits=int(xf["hit"].sum()), excl_empty_truth=len(xe), excl_empty_hits=int(xe["hit"].sum()),
                    cycles=len(df), cycles_outside_gt_pose=outside, hit_all=float(df["hit"].mean()) if len(df) else math.nan,
                    filled_truth=len(f), filled_hits=int(f["hit"].sum()), empty_truth=len(e), empty_hits=int(e["hit"].sum()),
                    door_slot_cycles=len(d), door_slot_mapped=int((d["slot_gt"] != "").sum()), door_slot_unmapped=int((d["slot_gt"] == "").sum()))


def read_clearance_pref(crossing: Path, name):
    """(R, note): Planner.ClearancePref the run actually used. Order: <crossing>/<name>_pins.txt line "controller: <n>:ClearancePref = <v>"
    (the run's recorded pins), then the overlay controller config, then 0.9 with a note."""
    pins = crossing / f"{name}_pins.txt"
    if pins.exists():
        for line in pins.read_text().splitlines():
            m = re.match(r"\s*controller:\s*\d+:ClearancePref\s*=\s*([-+0-9.eE]+)\s*$", line)
            if m:
                return float(m.group(1)), f"R = Planner.ClearancePref = {float(m.group(1))} from {pins}"
    p = crossing / f"{name}_ov" / "fleet" / "controller" / "etc" / "config.toml"
    if p.exists():
        try:
            v = tomllib.loads(p.read_text())["Planner"]["ClearancePref"]
            return float(v), f"R = Planner.ClearancePref = {float(v)} from {p}"
        except (KeyError, tomllib.TOMLDecodeError):
            pass
    return CONFIG_R_DEFAULT, f"no ClearancePref in {pins} or {p}: R = {CONFIG_R_DEFAULT} assumed (the tour config's value)"


V2_COLUMNS = ("q_zone", "s_enter_m", "obj_cx", "obj_cy", "plan_step", "plan_target", "plan_target_id")


def leg_crossed(legs, gt: Gt, doors, t_ms):
    """(leg number or None, GT doors the gt_pose polyline crossed through their openings during the leg containing t_ms)."""
    if legs is None:
        return None, []
    leg = next((int(r.leg) for r in legs.itertuples() if r.t0_ms <= t_ms <= r.t1_ms), None)
    if leg is None:
        return None, []
    r = legs[legs["leg"] == leg].iloc[0]
    m = (gt.t >= r.t0_ms) & (gt.t <= r.t1_ms)
    return leg, (doors_crossed(np.stack([gt.x[m], gt.y[m]], 1), doors) if m.sum() > 1 else [])


def plan_door_by_cycle(focus, legs, gt: Gt, doors):
    """{cycle: GT door}: for cycles whose plan_target is a door (name door*), the door the robot crossed in that cycle's leg (legs.tsv /
    doors_crossed), only when exactly one was crossed. Plan doors are never soft objects, so this is the only identity available."""
    out, cache = {}, {}
    pt = focus["plan_target"].fillna("").astype(str)
    for cyc, g in focus[pt.str.startswith("door")].groupby("cycle"):
        t = int(g["stamp_ms"].iloc[0])
        leg, crossed = leg_crossed(legs, gt, doors, t)
        if leg is not None and len(crossed) == 1:
            out[int(cyc)] = crossed[0]
    return out


def plan_steps(focus, legs, node_gt, door_map, doors, gt: Gt, cent):
    """PLAN-SLOT COVERAGE per mission step: a step is a CONTIGUOUS RUN of one plan_step label (a repeated label later in the log is a second
    step). Per step: cycles, cycles with plan_target set, the target name(s)/node id(s), the GT door the robot crossed in the step's leg.
    plan_target comes from the executor state that defines the step, and plan doors are never soft objects, so the target has no logged position
    in general: its GT identity (mapped_gt, match) exists only for ids that DO appear in a logged object row (positioned)."""
    ps = focus["plan_step"].fillna("").astype(str)
    run = (ps != ps.shift()).cumsum()
    f = focus[ps != ""].assign(_run=run[ps != ""])
    known = set(cent["node_id"].astype(str)) if len(cent) else set()
    rows, arows = [], []
    for _, g in f.groupby("_run", sort=True):
        step = str(g["plan_step"].iloc[0])
        t0, t1 = int(g["stamp_ms"].min()), int(g["stamp_ms"].max())
        leg, crossed = leg_crossed(legs, gt, doors, t0)
        tg = g[g["plan_target"].fillna("").astype(str) != ""]
        ids = sorted({str(i) for i in tg["plan_target_id"].astype(str) if str(i) not in ("0", "")})
        positioned = [i for i in ids if i in known]
        mapped = sorted({door_map.get(i) or node_gt.get(i, "") for i in positioned} - {""})
        rows.append(dict(step=step, leg=leg, cycles=g["cycle"].nunique(), cycles_with_target=tg["cycle"].nunique(),
                         targets=sorted(set(tg["plan_target"].astype(str))), ids=ids, positioned=positioned, mapped_gt=mapped, crossed=crossed,
                         match=bool(mapped) and len(crossed) == 1 and mapped == crossed))
        if len(cent) and positioned and len(crossed) == 1:
            c = cent[(cent["node_id"].astype(str).isin(positioned)) & (cent["stamp_ms"] >= t0) & (cent["stamp_ms"] <= t1)]
            door = doors[crossed[0]]
            for x in c.itertuples():
                if str(x.node_name).startswith("door"):
                    arows.append(dict(step=step, node_id=str(x.node_id), e_xy=math.hypot(x.wx - door.cx, x.wy - door.cy)))
    return pd.DataFrame(rows), pd.DataFrame(arows, columns=["step", "node_id", "e_xy"])


def v2_section(P, name, crossing, focus, gtp: Gt, node_gt, fp, run: Path, legs, doors=None):
    """Print the v2 block. Called only when the focus log has the v2 columns."""
    doors = read_wbt_doors() if doors is None else doors
    R, note = read_clearance_pref(crossing, name)
    P("\n--- F1v2  path slot (v2 rule: first object reached inside the planner's clearance radius) vs the same rule on the GT")
    P(f"  {note}")
    cent = mapped_centroids(focus, gtp)
    dmap = map_door_nodes(cent, doors)
    ng = dict(node_gt)
    ng.update(dmap)
    fp2 = dict(fp)
    fp2.update({k: door_posts(d) for k, d in doors.items()})
    # frame check: median residual of mapped centroids of non-door nodes against their GT object (rectangle centre)
    res = []
    for r_ in cent.itertuples():
        g = node_gt.get(str(r_.node_id), "")
        if g in fp and not str(r_.node_name).startswith("door"):
            res.append(math.hypot(r_.wx - fp[g][:, 0].mean(), r_.wy - fp[g][:, 1].mean()))
    cyc = focus.drop_duplicates("cycle").sort_values("cycle")
    dx, dy = np.diff(cyc["robot_x"].to_numpy(float)), np.diff(cyc["robot_y"].to_numpy(float))
    sp = np.hypot(dx, dy)
    mv = (sp > 0.03) & (sp < 0.3)
    dtr = wrap(np.arctan2(dy, dx)[mv] - cyc["robot_yaw"].to_numpy(float)[:-1][mv])
    P(f"  yaw convention check: median (direction of travel - logged robot_yaw) = {med(dtr):.3f} rad over {int(mv.sum())} steps (pi/2 = 1.571 expected)")
    P(f"  log -> world (rigid per cycle, yaw convention forward = yaw + pi/2): median residual of mapped object centroids vs their GT object "
      f"centre {med(res):.3f} m over {len(res)} rows")
    nd_ = cent[cent["node_name"].astype(str).str.startswith("door")]
    P(f"  door nodes {nd_['node_id'].astype(str).nunique()}: mapped to a GT door {len(dmap)} "
      + "  ".join(f"{k}->{v}" for k, v in sorted(dmap.items())) + f";  unmapped (count as misses) "
      + ", ".join(sorted(set(nd_['node_id'].astype(str)) - set(dmap))))
    pdoor = plan_door_by_cycle(focus, legs, gtp, doors)
    df, s = f1_v2(focus, gtp, fp2, ng, R, plan_door=pdoor)
    P(f"  cycles {s['cycles']} (outside gt_pose {s['cycles_outside_gt_pose']})   hit overall {s['hit_all']:.3f}")
    P(f"  filled-truth cycles {s['filled_truth']}: hits {s['filled_hits']} = {s['filled_hits'] / max(1, s['filled_truth']):.3f}")
    P(f"  empty-truth  cycles {s['empty_truth']}: hits {s['empty_hits']} = {s['empty_hits'] / max(1, s['empty_truth']):.3f}")
    P(f"  EXCLUDING the {s['excl_removed']} cycles whose true focus is the door named by the cycle's plan_target "
      f"(plan door -> GT door by the leg's crossed door; {len(pdoor)} cycles have such a plan door): {s['excl_cycles']} cycles, hit overall {s['excl_hit_all']:.3f}")
    P(f"    filled-truth {s['excl_filled_truth']}: hits {s['excl_filled_hits']} = {s['excl_filled_hits'] / max(1, s['excl_filled_truth']):.3f};"
      f"  empty-truth {s['excl_empty_truth']}: hits {s['excl_empty_hits']} = {s['excl_empty_hits'] / max(1, s['excl_empty_truth']):.3f}")
    P(f"  door-slot cycles {s['door_slot_cycles']}: mapped to a GT door {s['door_slot_mapped']}, unmapped {s['door_slot_unmapped']}")
    P("  clearance bin (m) of the true focus   cycles   hits   hit fraction")
    for _, x in curve_of(df[df["true_focus"] != ""]).iterrows():
        P(f"  [{x.clearance_lo:5.2f}, {x.clearance_hi:5.2f})   {int(x.cycles):8d} {int(x.hits):6d}   {x.hit_frac:.3f}")
    if len(df):
        P("  true-focus share of cycles: " + ", ".join(f"{k or '(empty)'}:{v}" for k, v in df["true_focus"].value_counts().head(8).items()))
    ps, pa = plan_steps(focus, legs, node_gt, dmap, doors, gtp, cent)
    P("\n--- plan-slot COVERAGE  per mission step (contiguous run of one plan_step label): cycles with plan_target set / cycles in the step")
    P("  This is coverage only: plan_target comes from the same executor state that defines the step, so it cannot be wrong about the step.")
    P("  Door identity / accuracy needs the door's pose in the log: plan doors are not soft objects and carry no position, so no GT identity is claimed here.")
    if len(ps) == 0:
        P("  no plan_step rows in the log")
    for x in ps.itertuples():
        ident = (f"  -> GT {x.mapped_gt or '(unmapped)'}" + ("  MATCH" if x.match else "")) if x.positioned else ""
        P(f"  {x.step:<24} leg {x.leg if x.leg is not None else '-'}  cycles with target {x.cycles_with_target}/{x.cycles}  targets {x.targets}  ids {x.ids}"
          f"  GT door crossed in the leg {x.crossed or '(none)'}" + ident)
    P("\n--- A (plan-slot doors)  e_xy of the mapped door centroid vs the GT door crossed in the step's leg")
    if len(pa):
        P(f"  rows {len(pa)}   median e_xy {med(pa['e_xy']):.3f} m")
        for (st, nid), g in pa.groupby(["step", "node_id"]):
            P(f"  {st:<24} node {nid}  rows {len(g)}  median e_xy {med(g['e_xy']):.3f} m")
    else:
        P("  rows 0")
    return dict(F1v2=df, F1v2_summary=s, plan=ps, plan_A=pa)


# ------------------------------------------------------------------------------------------------------------------ the scorer
def load_tss(crossing: Path):
    sys.path.insert(0, str(crossing))
    return importlib.import_module("tour_stability_score")


def gt_footprints(tss, gts, gt_tsv):
    """GT footprints (rectangles) of the objects the concept agents can represent. SOFA_*/ARMCHAIR_* are not bench classes: their
    footprint comes from the .wbt exactly as tourEN_EO_score.sofa_section does (node yaw, ex along x)."""
    from tools.bench.gt import parse_wbt, node_size, externprotos, quat_yaw
    out = {}
    for o in gts:
        if o.cls in tss.AGENT_CLASS.values() and math.isfinite(o.x) and o.w and o.d and math.isfinite(o.yaw):
            out[o.name] = rect(o.x, o.y, o.yaw, o.w, o.d)
    LIVING = tss.base.LIVING
    defs, protos, wdir = parse_wbt(LIVING), externprotos(LIVING), Path(LIVING).parent
    for ln in Path(gt_tsv).read_text().splitlines():
        f = ln.split()
        if len(f) >= 8 and f[0] in tss.base.SOFA_GT and f[0] in defs:
            x, y, _z, qx, qy, qz, qw = (float(v) for v in f[1:8])
            th = quat_yaw(qx, qy, qz, qw)
            sz = node_size(defs[f[0]], wdir, protos)
            cx, cy = sz.centre
            out[f[0]] = rect(x + math.cos(th) * cx - math.sin(th) * cy, y + math.sin(th) * cx + math.cos(th) * cy, th, sz.ex, sz.ey)
    return out


def _gt_for_a2(o, fp):
    return fp.get(o.name) if o is not None else None


def steps_table(tss, r, nd, timeline):
    """Per published step of every node mapped to a real GT: drift, flip and the focus state of the step's end. Definitions of
    tour_stability_score.score() (moving = net robot displacement/rotation over the step widened to >= 1 s, same room, speed > 0.05 m/s
    or yaw rate > 0.1 rad/s). Room ids are compared as int64."""
    frames, gts = r["frames"], r["gt"]
    traj = pd.concat([f[["wall_ms", "room_id", "robot_x", "robot_y", "robot_yaw"]] for f in frames.values()]).dropna()
    traj = traj.sort_values("wall_ms").drop_duplicates("wall_ms").reset_index(drop=True)
    tw = traj["wall_ms"].to_numpy()
    TX, TY, TYAW = (traj[c].to_numpy(float) for c in ("robot_x", "robot_y", "robot_yaw"))
    TROOM = traj["room_id"].astype("int64").to_numpy()

    def motion(t0, t1, room):
        mid = 0.5 * (t0 + t1)
        a, b = min(t0, mid - 500.0), max(t1, mid + 500.0)
        i0, i1 = np.searchsorted(tw, a), np.searchsorted(tw, b, side="right")
        k = np.arange(i0, i1)
        k = k[TROOM[k] == room] if len(k) else k
        if len(k) < 2:
            return 0.0, 0.0, (b - a) / 1000.0
        j0, j1 = k[0], k[-1]
        dt = max((tw[j1] - tw[j0]) / 1000.0, 1e-3)
        return math.hypot(TX[j1] - TX[j0], TY[j1] - TY[j0]), abs(wrap(TYAW[j1] - TYAW[j0])), dt

    gt_by = {o.name: o for o in gts}
    id2gt = dict(zip(nd["id"].astype(str), nd["gt"]))
    real = {o.name for o in gts if any(o in tss.candidates(a, gts) for a in tss.AGENT_CLASS)}
    steps, rowsout = [], []
    for agent, f in frames.items():
        for nid, rr in f.groupby("node_id"):
            sid = str(int(nid))
            gname = id2gt.get(sid, "")
            if gname not in real:
                continue
            o = gt_by.get(gname)
            p = tss.period(agent, o)
            rr = rr.sort_values("wall_ms")
            a = rr[["wall_ms", "room_id", "cx", "cy", "yaw", "w", "d", "h", "measured", "robot_x", "robot_y", "robot_yaw"]].to_numpy(float)
            rid = rr["room_id"].astype("Int64").to_numpy()
            for k in range(1, len(a)):
                t0, t1 = a[k - 1], a[k]
                if rid[k - 1] != rid[k] or not (t1[0] > t0[0]):
                    continue
                dpos, drot, wdt = motion(t0[0], t1[0], int(rid[k]))
                moving = dpos / wdt > tss.V_MOVE or drot / wdt > tss.W_MOVE
                travel = math.hypot(t1[9] - t0[9], t1[10] - t0[10]) if moving else 0.0
                steps.append(dict(id=sid, gt=gname, agent=agent, t_ms=t1[0], moving=moving, robot_m=travel,
                                  dc_cm=100 * math.hypot(t1[2] - t0[2], t1[3] - t0[3]),
                                  ds_cm=100 * (abs(t1[5] - t0[5]) + abs(t1[6] - t0[6])),
                                  flip=abs(wrap(t1[4] - t0[4], p)) > tss.FLIP,
                                  state=timeline.state(sid, t1[0]) if timeline is not None else "all"))
            # interaction-view rows (accuracy), the definition of tour_stability_score
            if o is not None:
                for k, row in enumerate(a):
                    if row[8] != 1 or pd.isna(rid[k]):
                        continue
                    rx, ry, ryaw = row[9], row[10], row[11]
                    vx, vy = row[2] - rx, row[3] - ry
                    if math.hypot(vx, vy) > tss.R_VIEW or abs(wrap(math.atan2(vy, vx) - (ryaw + math.pi / 2))) > tss.HALF_FOV:
                        continue
                    dpos, drot, wdt = motion(row[0], row[0], int(rid[k]))
                    if dpos / wdt > tss.V_MOVE or drot / wdt > tss.W_MOVE:
                        continue
                    rowsout.append(dict(id=sid, gt=gname, agent=agent, t_ms=row[0], room=int(rid[k]), cx=row[2], cy=row[3], yaw=row[4],
                                        w=row[5], d=row[6]))
    return pd.DataFrame(steps), pd.DataFrame(rowsout)


def pose_errors(tss, fits, gt_by, fp, gtp: Gt, rows, key_t="t_ms"):
    """A1 + A2 for published rows (columns id, gt, agent, t_ms (the time the robot pose is read), room, cx, cy, yaw, w, d)."""
    out = []
    for r in rows.itertuples(index=False):
        o = gt_by.get(r.gt)
        fit = fits.get(int(r.room))
        pose = gtp.at(r.t_ms)
        if o is None or fit is None or not fit.gradable or pose is None or not math.isfinite(o.x):
            continue
        wx, wy, wyaw = fit.to_world(r.cx, r.cy, r.yaw)
        p = tss.period(r.agent, o)
        e_yaw = abs(wrap(wyaw - o.yaw, p)) if o.yaw_note is None and p > 0 else math.nan   # p == 0: any yaw is the same (round table), no yaw error
        e_size = (abs(sorted([r.w, r.d])[0] - sorted([o.w, o.d])[0]) + abs(sorted([r.w, r.d])[1] - sorted([o.w, o.d])[1])) if o.w and o.d else math.nan
        a2 = (math.nan,) * 3
        if r.gt in fp:
            a2 = a2_error((pose[0], pose[1]), pose[2], rect(wx, wy, wyaw, r.w, r.d), fp[r.gt])
        out.append(dict(id=r.id, gt=r.gt, agent=r.agent, t_ms=r.t_ms, e_xy=math.hypot(wx - o.x, wy - o.y), e_yaw=e_yaw, e_size=e_size,
                        a2=a2[0], a2_fwd=a2[1], a2_lat=a2[2]))
    return pd.DataFrame(out)


def focused_rows(focus, frames):
    """The published row of each flagged node as of each cycle stamp (last track-log row with wall_ms <= stamp)."""
    f = focus[(focus["path_focus"] == 1) | (focus["target_focus"] == 1)]
    byid = {}
    for agent, fr in frames.items():
        for nid, rr in fr.groupby("node_id"):
            rr = rr.sort_values("wall_ms")
            byid[str(int(nid))] = (agent, rr["wall_ms"].to_numpy(),
                                   rr[["room_id", "cx", "cy", "yaw", "w", "d", "measured"]].to_numpy(dtype=object))
    recs, missing = [], 0
    for r in f.itertuples(index=False):
        e = byid.get(str(r.node_id))
        if e is None:
            missing += 1
            continue
        i = int(np.searchsorted(e[1], r.stamp_ms, side="right")) - 1
        if i < 0 or pd.isna(e[2][i][0]):
            missing += 1
            continue
        rm, cx, cy, yaw, w, d, meas = e[2][i]
        recs.append(dict(id=str(r.node_id), agent=e[0], t_ms=r.stamp_ms, room=int(rm), cx=float(cx), cy=float(cy), yaw=float(yaw), w=float(w), d=float(d),
                         measured=int(meas) if not pd.isna(meas) else -1,
                         slot="target" if r.target_focus == 1 else "path"))
    return pd.DataFrame(recs), missing


def clock_check(tss, r, focus, gtp: Gt):
    """Lag scans: (1) track-log robot pose via the room fit vs gt_pose at the same wall_ms; (2) speed of the focus log vs gt_pose."""
    fits = r["fits"]
    tr = pd.concat([f[["wall_ms", "room_id", "robot_x", "robot_y"]] for f in r["frames"].values()]).dropna()
    tr = tr.drop_duplicates("wall_ms").sort_values("wall_ms")
    tr = tr.iloc[:: max(1, len(tr) // 4000)]
    res = {}
    W = []
    for t, rid, x, y in zip(tr["wall_ms"], tr["room_id"].astype("int64"), tr["robot_x"], tr["robot_y"]):
        fit = fits.get(int(rid))
        if fit is not None and fit.gradable:
            wx, wy, _ = fit.to_world(x, y, 0.0)
            W.append((t, wx, wy))
    if W:
        for lag in range(-3000, 3001, 500):
            e = [math.hypot(wx - gtp.at(t + lag)[0], wy - gtp.at(t + lag)[1]) for t, wx, wy in W if gtp.at(t + lag)]
            res[lag] = float(np.median(e)) if e else math.nan
    out = dict(trk_vs_gt={k: v for k, v in res.items()})
    if focus is not None and len(focus):
        c = focus.drop_duplicates("cycle").sort_values("stamp_ms")
        t = c["stamp_ms"].to_numpy(float)
        x, y = c["robot_x"].to_numpy(float), c["robot_y"].to_numpy(float)
        v = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t) / 1000.0, 1e-3)
        v = np.where(v < 2.0, v, 0.0)                                  # a room change is a jump of the frame, not motion
        tm = 0.5 * (t[1:] + t[:-1])
        grid = np.arange(tm[0], tm[-1], 1000.0)
        vg = np.interp(grid, tm, v)
        gv = np.hypot(np.diff(gtp.x), np.diff(gtp.y)) / np.maximum(np.diff(gtp.t) / 1000.0, 1e-3)
        gtm = 0.5 * (gtp.t[1:] + gtp.t[:-1])
        best = {}
        for lag in range(-4000, 4001, 250):
            gg = np.interp(grid + lag, gtm, gv)
            best[lag] = float(np.corrcoef(vg, gg)[0, 1]) if vg.std() > 0 and gg.std() > 0 else math.nan
        out["speed_corr"] = best
    return out


def fmt_q(q):
    return "  ".join(f"p{k}={v:.3f}" for k, v in q.items()) if q else "(none)"


def med(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else math.nan


def score_run(name, crossing: Path, tss, w):
    P = lambda s="": print(s, file=w)
    run = crossing / f"{name}_p1"
    gt_tsv = tss.base.gt_path(name, None)
    P(f"\n{'=' * 100}\n=== {name}   (gt: {gt_tsv})")
    focus_path = run / "controller_focus.csv"
    focus = read_focus(focus_path) if focus_path.exists() else None
    r = tss.base.score_run(name, gt_tsv)
    s = tss.score(name, gt_tsv)
    nd, gts = s["nodes"], r["gt"]
    gtp = Gt.read(run / "gt_pose.tsv")
    node_gt = {str(i): g for i, g in zip(nd["id"], nd["gt"])}
    timeline = FocusTimeline(focus) if focus is not None else None
    fp = gt_footprints(tss, gts, gt_tsv)
    gt_by = {o.name: o for o in gts}
    fits = r["fits"]
    real = {o.name for o in gts if any(o in tss.candidates(a, gts) for a in tss.AGENT_CLASS)}
    steps, ivrows = steps_table(tss, r, nd, timeline)

    # ---------------------------------------------------------------- F4 first: the gate
    P("\n--- F4  controller rate ([CTRL] lines of logs/controller.log; whole run)")
    f4 = f4_rate(run / "logs" / "controller.log", focus)
    if f4["lines"]:
        P(f"  lines {f4['lines']}   fps    {fmt_q(quantiles(f4['fps']))}")
        P(f"                  period mean ms  {fmt_q(quantiles(f4['pm']))}")
        P(f"                  WORST ms        {fmt_q(quantiles(f4['worst']))}")
        sl = np.array_split(f4["fps"], 5)
        P("  median fps by fifth of the lines: " + "  ".join(f"{np.median(x):.1f}" for x in sl if len(x)))
    if "cycle_rate_hz" in f4:
        P(f"  focus-log control-cycle counter / stamp: {f4['cycle_rate_hz']:.2f} cycles/s overall; instantaneous {fmt_q(quantiles(f4['cycle_rate_inst']))}")

    # ---------------------------------------------------------------- clocks
    cc = clock_check(tss, r, focus, gtp)
    P("\n--- clock alignment (epoch ms everywhere; lag = shift of the gt_pose time axis, ms)")
    P("  track-log robot pose (room fit -> world) vs gt_pose, median distance m by lag: " + "  ".join(f"{k:+d}:{v:.3f}" for k, v in cc["trk_vs_gt"].items()))
    if "speed_corr" in cc:
        b = max(cc["speed_corr"], key=lambda k: -1 if math.isnan(cc["speed_corr"][k]) else cc["speed_corr"][k])
        P(f"  focus-log speed vs gt_pose speed, correlation by lag: best lag {b:+d} ms (r={cc['speed_corr'][b]:.3f}; lag 0: r={cc['speed_corr'].get(0, math.nan):.3f})")

    # ---------------------------------------------------------------- S
    P("\n--- S  stability (mapped real objects; tour_stability_score definitions; per step of the published pose)")
    for st in (["focused", "unfocused", "unlogged"] if timeline is not None else ["all"]):
        m = steps[steps["state"] == st] if len(steps) else steps
        mv, sl = m[m["moving"]] if len(m) else m, m[~m["moving"]] if len(m) else m
        rm = float(mv["robot_m"].sum()) if len(mv) else 0.0
        P(f"  {st:<10} steps {len(m):6d} (moving {len(mv)}, still {len(sl)})   drift moving {mv['dc_cm'].sum():9.1f} cm"
          f"  = {mv['dc_cm'].sum() / rm if rm > 0 else math.nan:7.2f} cm/m over {rm:7.1f} m of robot travel;  still {sl['dc_cm'].sum():8.1f} cm;"
          f"  size moving {mv['ds_cm'].sum():8.1f} cm   S2 yaw flips {int(m['flip'].sum()) if len(m) else 0}")
    if len(steps):
        tot = steps
        P(f"  consistency vs tour_stability_score.score(): drift moving {tot[tot.moving]['dc_cm'].sum():.1f} / {s['totals']['drift_moving_cm']:.1f}   still "
          f"{tot[~tot.moving]['dc_cm'].sum():.1f} / {s['totals']['drift_still_cm']:.1f}   size moving {tot[tot.moving]['ds_cm'].sum():.1f} / "
          f"{s['totals']['size_drift_moving_cm']:.1f}   flips {int(tot['flip'].sum())} / {s['totals']['flips']}   (mine / score())")
    # S3 identity
    nd = nd.copy()
    nd["id"] = nd["id"].astype(str)
    nd["focused"] = nd["id"].map(lambda i: bool(timeline and i in timeline.ever)) if timeline is not None else False
    P("  S3 identity (nodes by 'ever held a slot'):")
    for st, m in (([("focused", nd[nd["focused"]]), ("unfocused", nd[~nd["focused"]])]) if timeline is not None else [("all", nd)]):
        on_real = m[m["gt"].isin(real)]
        fr = 0
        for _, x in on_real[on_real["end"] == "removed"].iterrows():
            same = nd[(nd["gt"] == x["gt"]) & (nd["id"] != x["id"]) & (nd["t"] >= x["t_end"]) & (nd["t"] <= x["t_end"] + 5.0)]
            fr += len(same) > 0
        ph = int((m["gt"] == "").sum())
        P(f"    {st:<10} births on real {len(on_real):3d}  false removals (re-born < 5 s) {fr:3d}  removed {int((on_real['end'] == 'removed').sum()):3d}  "
          f"merged {int((on_real['end'] == 'merged').sum()):3d}  phantom births {ph:3d}")
    held = {}
    for g in sorted(real):
        n_ = nd[nd["gt"] == g].sort_values("t")
        if len(n_):
            held[g] = (n_["end"].iloc[-1] == "held", bool(n_["focused"].any()), len(n_))
    if timeline is not None:
        for flag in (True, False):
            hs = [v for v in held.values() if v[1] == flag]
            P(f"    objects {'focused' if flag else 'unfocused':<9}: {len(hs):3d} seen, held at end {sum(v[0] for v in hs):3d}, births per object "
              f"{(sum(v[2] for v in hs) / len(hs)) if hs else math.nan:.2f}")
    else:
        P(f"    objects seen {len(held)}, held at end {sum(v[0] for v in held.values())}, births per object {sum(v[2] for v in held.values()) / max(1, len(held)):.2f}")

    # ---------------------------------------------------------------- A
    P("\n--- A  accuracy")
    iv = pose_errors(tss, fits, gt_by, fp, gtp, ivrows) if len(ivrows) else pd.DataFrame()
    def line(label, d):
        if len(d) == 0:
            P(f"  {label:<24} rows 0")
            return
        P(f"  {label:<24} rows {len(d):6d}   e_xy {med(d['e_xy']):.3f} m   e_yaw {med(d['e_yaw']):.3f} rad   e_size {med(d['e_size']):.3f} m   "
          f"A2 {med(d['a2']):+.3f} m (median |A2| {med(np.abs(d['a2'])):.3f})   fwd {med(d['a2_fwd']):+.3f}  lat {med(d['a2_lat']):+.3f}")
    fa = pd.DataFrame()
    if focus is not None:
        fr_, miss = focused_rows(focus, r["frames"])
        fr_ = fr_.merge(nd[["id", "gt"]], on="id", how="left")
        fr_ = fr_[fr_["gt"].isin(real)]
        fa = pose_errors(tss, fits, gt_by, fp, gtp, fr_)
        fa = fa.merge(fr_[["id", "t_ms", "slot", "measured"]].drop_duplicates(["id", "t_ms"]), on=["id", "t_ms"], how="left")
        P(f"  (focus rows with no track-log row at or before the stamp: {miss} (doors have no track log; nodes born later); rows on nodes with no real GT: excluded)")
        line("focused (any slot)", fa)
        for sl_ in ("path", "target"):
            line(f"focused, {sl_} slot", fa[fa["slot"] == sl_])
        line("focused, measured==1", fa[fa["measured"] == 1])
        line("focused, measured==0", fa[fa["measured"] == 0])
        P("  focused rows per GT object (median e_xy m, rows):  " + "  ".join(f"{g}:{med(d['e_xy']):.2f}/{len(d)}" for g, d in fa.groupby("gt")))
    line("interaction view", iv)
    P(f"  (interaction-view rows of score(): {s['totals']['n_iview']}; re-derived here: {len(ivrows)})")

    # ---------------------------------------------------------------- F1-F3
    summary = dict(name=name, f4=f4, S=steps, A_focus=fa, A_iview=iv)
    if focus is not None and len(focus):
        P("\n--- F1  relevance: path slot vs the GT object truly nearest the swept body (L = 1.5 m, from gt_pose)")
        df1, curve, c1 = f1_curve(focus, gtp, fp, node_gt)
        P(f"  cycles with a slot {c1['cycles_with_slot']}, without {c1['cycles_no_slot']}, outside gt_pose {c1['cycles_outside_gt_pose']}, sweep shorter than L {c1['cycles_sweep_shorter_than_L']}")
        P(f"  hit overall {c1['hit_all']:.3f}")
        P("  clearance bin (m)        cycles   hits   hit fraction")
        for _, x in curve.iterrows():
            P(f"  [{x.clearance_lo:5.2f}, {x.clearance_hi:5.2f})   {int(x.cycles):8d} {int(x.hits):6d}   {x.hit_frac:.3f}")
        if len(df1):
            miss1 = df1[~df1["hit"]]
            door = df1["slot_name"].str.startswith("door")
            P(f"  slot kinds: door nodes (no GT footprint in gt_objects.tsv) {int(door.sum())}, other nodes with no GT mapping {int(((df1['slot_gt'] == '') & ~door).sum())}, mapped real objects {int((df1['slot_gt'] != '').sum())}")
            P(f"  misses: slot GT = '' {int((miss1['slot_gt'] == '').sum())}, slot GT = another real object {int((miss1['slot_gt'] != '').sum())}")
            seen = set(node_gt.values()) - {""}
            ns = ~df1["true_nearest"].isin(seen)
            P(f"  cycles whose true-nearest object was never born as a node (unhittable): {int(ns.sum())}; hit fraction over the other cycles: {df1[~ns]['hit'].mean():.3f}")
            tie = df1["top_r"] <= 0
            P(f"  cycles whose top r_touch == 0 (the slot is then the lowest node id, a tie-break, not evidence): {int(tie.sum())}")
            cz = curve_of(df1[~tie])
            P("  same curve over cycles with top r_touch > 0 (diagnostic; the table above is the metric):")
            for _, x in cz.iterrows():
                P(f"  [{x.clearance_lo:5.2f}, {x.clearance_hi:5.2f})   {int(x.cycles):8d} {int(x.hits):6d}   {x.hit_frac:.3f}")
            P("  true-nearest object share of cycles: " + ", ".join(f"{k}:{v}" for k, v in df1['true_nearest'].value_counts().head(8).items()))
        summary.update(F1=df1, F1_curve=curve)
        P("\n--- F2  switching of the path slot")
        f2 = f2_switching(focus, node_gt)
        P(f"  cycles with slot {f2['cycles_with_slot']}  span {f2['span_min']:.2f} min  switches {f2['switches']} = {f2['per_min']:.2f}/min")
        P(f"  same real object (two ids, one GT) {f2['same_object']} = {f2['same_object_per_min']:.2f}/min;  between different real objects {f2['diff_object']};  involving an unmapped id {f2['unmapped']}")
        P(f"  dwell s {fmt_q(quantiles(f2['dwell_s']))}  (n={len(f2['dwell_s'])})")
        summary["F2"] = f2
        P("\n--- F3  margin: top r_touch / second per cycle")
        f3 = f3_margin(focus)
        P(f"  cycles {f3['cycles']}   top == 0: {f3['top_zero']}   second == 0 (top > 0): {f3['second_zero']}   ratio defined: {len(f3['ratios'])}")
        P(f"  ratio {fmt_q(quantiles(f3['ratios']))}")
        summary["F3"] = f3
    if focus is not None and len(focus):
        if all(c in focus.columns for c in V2_COLUMNS):
            legs_p = run / "legs.tsv"
            summary.update(v2_section(P, name, crossing, focus, gtp, node_gt, fp, run, pd.read_csv(legs_p, sep="\t") if legs_p.exists() else None))
        else:
            P("\n--- F1v2 / F1-plan / A(plan doors): SKIPPED, the focus log has no v2 columns (" + ", ".join(c for c in V2_COLUMNS if c not in focus.columns) + " missing)")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--out", help="directory for the CSVs (and report.txt)")
    ap.add_argument("--crossing", default=str(CROSSING))
    a = ap.parse_args(argv)
    crossing = Path(a.crossing)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    tss = load_tss(crossing)
    pd.set_option("display.width", 250)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    w = sys.stdout
    for n in a.names:
        sm = score_run(n, crossing, tss, w)
        if out:
            for k in ("S", "A_focus", "A_iview", "F1", "F1_curve"):
                if k in sm and isinstance(sm[k], pd.DataFrame) and len(sm[k]):
                    sm[k].to_csv(out / f"{n}_{k}.csv", index=False)


if __name__ == "__main__":
    main()
