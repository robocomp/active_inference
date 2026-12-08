#!/usr/bin/env python3
"""Ground truth, standpoints and frames for the parked test and the A/B/A visit (shared-engine plan rev 2, Task P1).

    aba_geometry.py plan  <wbt> <DEF> [--live]            standpoints A, B (world) as JSON on stdout
    aba_geometry.py truth <wbt> <DEF> [--live]            the object's graded ground truth as JSON
    aba_geometry.py to_room <x> <y> <yaw>                 a WORLD pose -> the published frame of the room the robot is in now
                                                          (live: room_concept/tmp/sdf_localizer/gt_error.csv + tmp/proto_room.csv)
    aba_geometry.py query_pose <sx> <sy> <cx> <cy>       a WORLD standpoint and object centre -> the standpoint in the published
                                                          room frame and the heading facing the centre (math convention, the
                                                          engine's Standpoint yaw) — the gain query's pose
    aba_geometry.py choose_table <wbt>                   the K2c visit table by its rule (choose_table), every table listed
    aba_geometry.py room_of <x> <y>                      the fixture's graph room of a world point (by the room polygons)
    aba_geometry.py choose_chair <wbt>                   the K2b visit chair by its rule (choose_chair), every chair listed
    aba_geometry.py turn_reach                           the controller's rasterised turn-in-place reach + goal tolerance (A6)
    aba_geometry.py turn_room <wbt>                      the face step's pre-flight: clearance of the robot's pose now minus the
                                                          turn reach (exit 1 when the controller will refuse the turn)
    aba_geometry.py heading_tol                          the controller's heading goal tolerance (deg, align_yaw_tol_rad)
    aba_geometry.py face <x> <y>                          the turn (deg, + = left) that points the robot (Webots pose now) at the
                                                          world point (x, y)
--live reads the object's pose from Webots (webots_object.py get) instead of the .wbt file.

GROUND TRUTH (spec 2026-11-23 shared-engine, "Graded quantities" + AuRo A3 amendment): the extent of the mesh surfaces the
likelihood fits. Nightstand = body box, toilet = footprint of bowl + tank (tools/gt_mesh/mesh_extents.py); bed = w 1.766 (frame
union blanket), h (depth) 2.09-2.12 (frame incl. headboard: an interval), H 0.72 (blanket top), centred on the mattress centre
(the frame envelope is +-1.06 about it: docs/superpowers/results/2026-11-25-bed-depth-diagnosis.md section 0).
theta = (cx, cy, H, w, h, yaw): w along the wall, h = depth away from it, R(yaw)·y = the direction front -> back (spec "State
naming"). The BACK direction is READ, per object, from the world's registered FRONT-AXIS file (world_truth.front_axes; room writes it): the object's
own local axis of the class's back face. SC2 (2026-12-04) removed the earlier rule "the local axis nearest the outward normal of the
nearest room-polygon edge": it assumed every object stands against a wall, which is false in a world we have not seen.

STANDPOINTS (the rule, stated in docs/superpowers/results/2026-11-25-p1-predictions.md):
  * nominal: A is 1.5 m in front of the object's FRONT face, on the front normal through the centre, so its range to the centre
    is z0 = h/2 + 1.5; B is 45 deg round the centre at the SAME range (the spec's "same range": then rho's |dz| term is zero
    along an arc and the prediction rests on the bearing change alone).
  * feasible(p): the robot's disc of radius r = circumscribed body radius 0.3252 m (ROBOT_GEOMETRY.md: it must turn in place to
    face the object) + the controller's RouteSafetyMargin (controller/etc/config.toml) lies inside the room polygon and clear
    of every footprint in the room, the object's own included. A geometric feasibility test, not a tuning threshold.
  * feasible(p), A5 (auro ruling 2026-12-06): the disc ALSO clears the wall segments at each door opening of the object's room (the
    jambs: door_jambs). Its radius is the CONTROLLER'S OWN for turning in place, the check behind "turning N deg would bring the body
    into a wall or obstacle" (controller_relative_motion.h:349, free = GridPlanner::pose_free): the footprint swept over every heading
    = circumscribed radius 0.3252 (robot_footprint, Shadow) + FootprintSafetyMarginM (controller_runtime_types.h:73, 0.05 m; not set
    in controller/etc/config.toml) = turn_radius(). That is SMALLER than the room/furniture r above (0.3252 + RouteSafetyMargin 0.10).
  * feasible(p), A6 (proposed 2026-12-08, awaits auro): the robot ARRIVES anywhere within the controller's goal tolerance of p
    (goal_threshold 0.25 m: aba_runlog.controller_goal_tolerance) and must TURN IN PLACE there to face the object. The turn is
    refused unless the controller's rasterised test (GridPlanner::pose_free) finds every heading free, and that test is coarser
    than the disc above: the robot's position snaps to its 0.06 m cell and the footprint (+ margin) covers every cell it clips.
    turn_reach() computes, with the controller's own hull, margin, cell and heading count, the farthest point the test can
    reach (0.514 m on Shadow at 0.06 m, vs 0.375 for the bare disc). So the standpoint disc is r_stand = turn_reach() + goal
    tolerance (0.764 m) against walls, footprints and jambs. Live evidence it was missing: chairaba1/2 (12-07/08) arrivals
    0.285-0.59 m off the standpoint and face turns refused ("no motion escapes") at CHAIR_2 and CHAIR_5.
  * chosen range: z = the feasible range nearest z0 (1 cm grid, ties to the smaller) at which A AND one B side are both
    feasible; B's side is the feasible one, and when both are, the one with more clearance. No view-change threshold: rho is
    whatever the logged path gives; the planned values are reported for the registered prediction.
FRAMES: the agents' theta and the controller's go_to poses are in the PUBLISHED room frame. room_concept's est_x/est_y
(gt_error.csv) are its INTERNAL frame; published = R(g_theta)·internal + g with the gauge (g_x, g_y, g_theta) it logs in
proto_room.csv (as c3a_objects.py, 11-22 frame fix). internal <- world is fitted per visit: rotation = circular mean of
est_theta − (gt_theta − pi/2) (gt_error's gt_theta is the Webots yaw + pi/2), translation = mean residual of the positions.
"""
import bisect, csv, json, math, os, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools', 'gt_mesh'))
B = '/home/pbustos/robocomp/components/active_inference'
LIVE_GT_ERROR = f'{B}/room_concept/tmp/sdf_localizer/gt_error.csv'
LIVE_PROTO_ROOM = f'{B}/room_concept/tmp/proto_room.csv'
ROBOT_CIRCUMSCRIBED_M = 0.3252          # ROBOT_GEOMETRY.md: circumscribed body radius of the shipping footprint
FRONT_CLEARANCE_M = 1.5                 # the brief: A is 1.5 m in front of the object
B_ANGLE_RAD = math.pi / 4               # the brief: B is 45 deg round the object at the same range
GRID_M = 0.01

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def route_safety_margin(cfg=f'{B}/controller/etc/config.toml'):
    for line in open(cfg):
        m = re.match(r'\s*RouteSafetyMargin\s*=\s*([-+0-9.eE]+)', line)
        if m: return float(m.group(1))
    raise KeyError(f'RouteSafetyMargin not in {cfg}')


def footprint_safety_margin(cfg=f'{B}/controller/etc/config.toml', header=f'{B}/controller/src/controller_runtime_types.h'):
    """The controller's FootprintSafetyMarginM: the config's `Controller.FootprintSafetyMarginM`/`FootprintSafetyMarginM` if set, else the
    default compiled into controller_runtime_types.h (`float footprint_safety_margin_m = 0.05f;`, line 73). Returns (value, source)."""
    for line in open(cfg):
        m = re.match(r'\s*(?:Controller\.)?FootprintSafetyMarginM\s*=\s*([-+0-9.eE]+)', line)
        if m: return float(m.group(1)), cfg
    for i, line in enumerate(open(header), 1):
        m = re.search(r'footprint_safety_margin_m\s*=\s*([-+0-9.eE]+)f?\s*;', line)
        if m: return float(m.group(1)), f'{header}:{i}'
    raise KeyError(f'FootprintSafetyMarginM neither in {cfg} nor as a default in {header}')


def turn_radius():
    """The radius the controller needs free to TURN IN PLACE: the circumscribed body radius (the footprint swept over every heading) plus
    FootprintSafetyMarginM; the controller's pose_free test (controller_relative_motion.h:349) at every swept heading."""
    return ROBOT_CIRCUMSCRIBED_M + footprint_safety_margin()[0]


def _controller_cell_size(cfg=f'{B}/controller/etc/config.toml'):
    """The controller planner's grid cell (m): [Planner] CellSize in controller/etc/config.toml."""
    sect = None
    for line in open(cfg):
        m = re.match(r'\s*\[([^\]]+)\]', line)
        if m: sect = m.group(1).strip(); continue
        m = re.match(r'\s*CellSize\s*=\s*([-+0-9.eE]+)', line)
        if m and sect == 'Planner': return float(m.group(1))
    raise KeyError(f'[Planner] CellSize not in {cfg}')


def _controller_hull(src=f'{B}/common/robot_footprint/robot_footprint.cpp'):
    """[(x, y)] the compiled Shadow hull (RobotFootprint::shadow(), robot frame, x right, y forward, CCW). The live controller
    loads shadow_footprint.obj and logs it identical to this (\"vs compiled shadow(): ... +0.0000\")."""
    txt = open(src).read()
    body = txt[txt.index('RobotFootprint RobotFootprint::shadow()'):]
    body = body[body.index('f.poly_ = {'):body.index('};')]
    return [(float(a), float(b)) for a, b in re.findall(r'\{\s*([-+0-9.]+)f?\s*,\s*([-+0-9.]+)f?\s*\}', body)]


def _controller_headings(hdr=f'{B}/controller/src/grid_planner.h'):
    for line in open(hdr):
        m = re.search(r'kHeadings\s*=\s*(\d+)', line)
        if m: return int(m.group(1))
    raise KeyError(f'kHeadings not in {hdr}')


def _fp_contains(poly, margin, px, py):
    """RobotFootprint::contains: inside every edge pushed outward by the margin (CCW polygon)."""
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]; bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay; ln = math.hypot(ex, ey)
        if ln < 1e-9: continue
        if (ex * (py - ay) - ey * (px - ax)) / ln < -margin: return False
    return True


def cell_offsets_yaw(poly, margin, cs, yaw):
    """RobotFootprint::cell_offsets_yaw, line for line: the cells (ix, iy) whose centre or any corner lies in the footprint at
    room yaw `yaw` (the body's forward axis is +y, hence the quarter turn)."""
    theta = yaw - 1.57079633
    r = max(math.hypot(x, y) for x, y in poly) + margin
    span = int(math.ceil(r / cs)) + 1
    c, s = math.cos(-theta), math.sin(-theta)
    out = []
    for iy in range(-span, span + 1):
        for ix in range(-span, span + 1):
            for dx, dy in ((0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                wx, wy = (ix + dx) * cs, (iy + dy) * cs
                if _fp_contains(poly, margin, c * wx - s * wy, s * wx + c * wy):
                    out.append((ix, iy)); break
    return out


def turn_reach(n_sub=24):
    """(m) The farthest an obstacle point can be from the robot centre and still make the controller refuse a turn in place:
    the robot anywhere in its grid cell, over every heading bucket, the farthest point of every footprint cell. A disc of this
    radius clear of everything GUARANTEES pose_free at every heading. Computed from the controller's own hull, margin
    (FootprintSafetyMarginM), cell (Planner.CellSize) and heading count — nothing typed in here."""
    poly = _controller_hull(); margin = footprint_safety_margin()[0]; cs = _controller_cell_size(); nh = _controller_headings()
    worst = 0.0
    for h in range(nh):
        off = cell_offsets_yaw(poly, margin, cs, 2 * math.pi * h / nh)
        for a in range(n_sub):
            for b in range(n_sub):
                px, py = (a + 0.5) / n_sub * cs, (b + 0.5) / n_sub * cs
                for ix, iy in off:
                    x0, y0 = ix * cs, iy * cs
                    dx = max(abs(x0 - px), abs(x0 + cs - px)); dy = max(abs(y0 - py), abs(y0 + cs - py))
                    d = math.hypot(dx, dy)
                    if d > worst: worst = d
    return worst


def standpoint_radius():
    """(r_stand, parts) A6: the standpoint disc = turn_reach() + the controller's goal tolerance (the arrival radius)."""
    import aba_runlog
    tol, tol_src = aba_runlog.controller_goal_tolerance(B)
    reach = turn_reach()
    return reach + tol, dict(turn_reach=reach, goal_tol=tol, goal_tol_src=tol_src)


def door_jambs(wbt, polys, room, reach=None):
    """[shapely LineString] the wall segments at each door opening of `room` (a shapely Polygon of the object's room): for every door of the
    world (world_truth.doors: centre + width, the sealed json's or the base world's) within 0.5 m of the room, the wall line runs along the
    nearest room-polygon edge's direction through the door centre; the two jambs are the segments from c +- w/2 outward along it, `reach`
    long (default 2 turn radii: farther than that a wall is the room polygon's business). Nothing is keyed by door name or coordinates."""
    import world_truth as WT
    from shapely.geometry import LineString, Point
    reach = 2 * turn_radius() if reach is None else reach
    out = []
    for name, d in WT.doors(wbt).items():
        c = np.array(d['c'], float); w = float(d['width'])
        if room.distance(Point(*c)) > 0.5: continue
        best = None                                   # the polygon edge nearest the door centre gives the wall direction
        for P in polys.values():
            for a, b in zip(P, np.roll(P, -1, axis=0)):
                e = b - a; L = float(np.hypot(*e))
                if L < 1e-9: continue
                t = min(max(float((c - a) @ e) / (L * L), 0.0), 1.0)
                dist = float(np.hypot(*(a + t * e - c)))
                if (best is None or dist < best[0] - 1e-9 or (abs(dist - best[0]) <= 1e-9 and L > best[2])): best = (dist, e / L, L)
        u = best[1]
        for s in (+1, -1):
            out.append(LineString([tuple(c + s * (w / 2) * u), tuple(c + s * (w / 2 + reach) * u)]))
    return out


def webots_pose(defn):
    """(x, y, yaw, z) of a Webots node now (webots_object.py get: x y z qx qy qz qw)."""
    out = subprocess.run([sys.executable, os.path.join(HERE, 'webots_object.py'), 'get', defn], capture_output=True,
                         text=True, check=True).stdout.split()
    x, y, z, qx, qy, qz, qw = map(float, out[0:7])
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)), z


def robot_pose():
    """(x, y, yaw) of the robot in Webots now (tp.py get)."""
    out = subprocess.run([sys.executable, os.path.join(HERE, 'tp.py'), 'get'], capture_output=True, text=True,
                         check=True).stdout.split()
    return float(out[0]), float(out[1]), float(out[out.index('yaw') + 1])


# ------------------------------------------------------------------------------------------------ the front-axis registry
class FrontAxisError(LookupError):
    """The world has no registered front-axis file, or it has no entry for this object. Never caught by the scorers: a truth with a
    guessed back face grades every yaw error of that object against the wrong label."""


_AXES = {'+x': (1.0, 0.0), '-x': (-1.0, 0.0), '+y': (0.0, 1.0), '-y': (0.0, -1.0)}


def back_axis(wbt, key, front=None):
    """The object's LOCAL back axis (ax, ay), node frame before yaw. Read from world_truth.front_axes(wbt) (room's registered
    <stem>_front_axes.json; keyed by DEF with the Webots name as alias), or from `front` ({key: '+x'|'-x'|'+y'|'-y'}, for tests).
    A missing file or a missing key is a FrontAxisError: there is no fallback rule."""
    if front is None:
        import world_truth as WT
        try: front = WT.front_axes(wbt)
        except (OSError, ValueError, KeyError) as e: raise FrontAxisError(f'{wbt}: {type(e).__name__}: {e}') from e
    if key not in front: raise FrontAxisError(f'{key}: not in the front-axis registry of {wbt} (an object without an entry has no back face)')
    return _AXES[front[key]]


# AuRo A3 (spec "Graded quantities", 11-25) is COMPUTED per node by mesh_extents.bed_a3 from the node's own PROTO meshes and scale (SC3). The
# per-world registered override file (truth/<stem>_extent_overrides.json, world_truth.extent_overrides) is kept as a CROSS-CHECK of that rule
# on the base bed, not read by the truth: OVERRIDE_CLASSES names the classes whose graded box would REQUIRE an entry (none today).
OVERRIDE_CLASSES = ()


class ExtentOverrideError(LookupError):
    """A class that requires a registered extent override has none for this object (no file, or no entry)."""


def extent_override(wbt, keys, cls):
    """dict(w, h=(lo, hi), H) for an object of a class in OVERRIDE_CLASSES, from world_truth.extent_overrides(wbt), looked up under each of
    `keys` (DEF, then Webots name). None for any other class (the file is not even opened). A missing file or entry is an
    ExtentOverrideError, not a fallback to the mesh."""
    if cls not in OVERRIDE_CLASSES: return None
    import world_truth as WT
    try: ov = WT.extent_overrides(wbt)
    except (OSError, ValueError, KeyError) as e: raise ExtentOverrideError(f'{wbt}: class {cls} requires an extent override: {type(e).__name__}: {e}') from e
    for k in keys:
        if k in ov: return ov[k]
    raise ExtentOverrideError(f'{keys}: class {cls} requires an extent override and the registry of {wbt} has no entry for it')


class YawSymmetryError(LookupError):
    """The world has no registered yaw-symmetry file, or it names a period the scorers have no group for."""


def yaw_symmetry_of(wbt, defn, nm):
    """The [shape] symmetry of one object FROM THE REGISTRY (world_truth.yaw_symmetry: {key: period_deg}; keys are DEFs), not from the class
    manifest: 180 -> 'c2v' (a rectangle: yaw modulo 180, the w<->h image at 90 included in the scorers' c2v), absent -> 'none' (full 360).
    The object is looked up under its `defn`, its Webots name `nm`, and the DEF of any graded-class node of that name."""
    import mesh_extents as M, world_truth as WT
    try: reg = WT.yaw_symmetry(wbt)
    except (OSError, ValueError, KeyError) as e: raise YawSymmetryError(f'{wbt}: {type(e).__name__}: {e}') from e
    txt = open(wbt).read()
    # the DEFs of the node(s) called `nm`: candidates are the DEF chunks that mention the name, confirmed by parsing the node itself
    cands = [m.group(1) for m in re.finditer(r'DEF (\w+) \w+ \{', txt) if f'name "{nm}"' in txt[m.start():m.start() + 6000]]
    keys = {defn, nm} | {d for d in cands if (lambda n: n is not None and M._name(n) == nm)(M.def_node(wbt, d))}
    per = {reg[k] for k in keys if k in reg}
    if not per: return 'none'
    if per == {180.0}: return 'c2v'
    raise YawSymmetryError(f'{defn}: registered yaw period {sorted(per)} deg has no symmetry group here (only 180 -> c2v)')


# ------------------------------------------------------------------------------------------------ the room and its furniture
def world_rooms(wbt=None):
    """{room: (N, 2) polygon}: THE single call site of the room reader, now world_truth.rooms(wbt) (array-equal to wbt_rooms.rooms()
    on the base world). A world with a sealed <stem>_gt.json is read from it."""
    import world_truth as WT
    return WT.rooms(wbt)


def room_polygons(wbt=None):
    return {k: np.asarray(v, float) for k, v in world_rooms(wbt).items()}


def _point_in(poly, p):
    import wbt_rooms as W
    return bool(W.inside(poly, np.asarray([p], float))[0])


def footprints(wbt):
    """[(name, shapely polygon)] of everything standing on the floor that the furniture parser can read, plus [(name, why)]
    of the nodes it could not. Graded classes use their graded layer (the bed its A3 frame box); PROTO nodes without a
    boundingObject in the world use the one in their cached PROTO file."""
    import furniture as F
    import mesh_extents as M
    from shapely.geometry import MultiPoint, box
    text = open(wbt).read()
    protos = {os.path.basename(u)[:-len('.proto')]: u for u in re.findall(r'EXTERNPROTO\s+"([^"]+)"', text)}
    t = F.tokens(text); i = 0; top = []
    while i < len(t):
        if t[i] == 'EXTERNPROTO': i += 2; continue
        if t[i] == 'DEF': i += 2; continue
        if i + 1 < len(t) and t[i + 1] == '{': n, i = F.parse_node(t, i); top.append(n)
        else: i += 1
    skip_types = {'Wall', 'Door', 'Floor', 'Ceiling', 'PointLight', 'TexturedBackground', 'TexturedBackgroundLight',
                  'WorldInfo', 'Viewpoint', 'Shadow', 'BeerBottle', 'PortraitPainting', 'PhotoFrame'}
    out, failed = [], []

    def name(n):
        v = n.get('name')
        while isinstance(v, list) and v: v = v[0]
        return v.strip('"') if isinstance(v, str) else n['_type']

    def visit(n):
        if n['_type'] == 'Group':
            for c in n.get('children', []):
                if isinstance(c, dict): visit(c)
            return
        nm = name(n)
        if n['_type'] in skip_types or nm in F.SKIP or 'translation' not in n: return
        x, y, _, yaw = F.T(n)
        try:
            cls = M.classify(n)
            if cls == 'bed':
                A = M.bed_a3(n, wbt)
                ex, ey = max(A['union'][0], A['env'][0]), max(A['union'][1], A['env'][1])
                g = box(-ex / 2, -ey / 2, ex / 2, ey / 2)
                out.append((nm, F.place(g, x, y, yaw))); return
            if cls is not None:
                b = M.layer_box(cls, n, wbt)
                if b is not None:
                    g = box(b[4] - b[0] / 2, b[5] - b[1] / 2, b[4] + b[0] / 2, b[5] + b[1] / 2)
                    out.append((nm, F.place(g, x, y, yaw))); return
            bo = n.get('boundingObject')
            if bo is None and n['_type'] in protos:
                pt = F.tokens(open(M.asset(protos[n['_type']].split('/projects/objects/')[1])).read())
                k = pt.index('boundingObject')
                bo, _ = F.parse_value(pt, k + 1)
            if isinstance(bo, dict) and bo['_type'] == 'Mesh':
                u = bo['url'][0]; u = (u[0] if isinstance(u, list) else u).strip('"')
                p = os.path.join(os.path.dirname(wbt), u)
                if u.endswith('.dae'): g = F.dae_footprint(p)
                else:
                    v = M.file_vertices(p); v = v[(v[:, 2] >= F.Z_MIN) & (v[:, 2] <= F.Z_MAX)]
                    g = MultiPoint([tuple(q) for q in v[:, :2]]).convex_hull
                if g is None: raise ValueError('empty mesh footprint')
                out.append((nm, F.place(g, x, y, yaw))); return
            gs = F.prims(bo)
            if not gs: raise ValueError(f'no boundingObject primitive ({n["_type"]})')
            from shapely.ops import unary_union
            out.append((nm, F.place(unary_union(gs), x, y, yaw)))
        except Exception as e:   # reported, never silent: a missing footprint makes a standpoint look freer than it is
            failed.append((nm, f'{type(e).__name__}: {e}', [round(x, 3), round(y, 3)]))

    for n in top: visit(n)
    return out, failed


# ------------------------------------------------------------------------------------------------ ground truth
def chair_geometry(node=None, wbt=None):
    """The chair PROTO of `node` as the countable chair grades it (K2b): the OVERALL box of its visual coordinates (seat, legs,
    backrest: (lx, ly, z0, z1, ox, oy) in the object frame, mesh_extents.box_of), the backrest's side as a local unit axis
    (the side of the vertices above the seat top, snapped to the nearest of +-x, +-y: derived from the mesh, a cross-check of the
    front-axis file, not a source of truth), and the seat layer box (mesh_extents' chair layer: the spec's graded seat).
    PER NODE (SC2): the PROTO is the one the node's type names in the world's EXTERNPROTO lines, and the node's own scale
    (mesh_extents.instance_scale) is applied to all three; with no node it is the Webots R2025a Chair.proto at unit scale."""
    import mesh_extents as M
    t = open(M.proto_path(node, wbt, M.PROTO_OF['chair'])).read()
    s = M.instance_scale(node, wbt, t)
    v = np.vstack([np.array(m.split(), float).reshape(-1, 3) for m in re.findall(r'coord Coordinate \{\s*point \[([^\]]*)\]', t)]) * s
    box = M.box_of(v)
    seat = M.layer_box('chair', node, wbt)
    above = v[v[:, 2] > seat[3]]
    d = above[:, :2].mean(0) - np.array([box[4], box[5]])
    back_local = max(([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]), key=lambda a: float(np.dot(a, d)))
    return box, back_local, seat


def object_truth(wbt, defn, live=False, front=None):
    """The graded truth of one object. The back face comes from the world's registered front-axis file (world_truth.front_axes), keyed
    by `defn` (the DEF, else the Webots name); `front` replaces that dict (tests)."""
    import furniture as F
    import mesh_extents as M
    nm, cls, x, y, z, yaw, node = M.graded(wbt, defn)
    la = back_axis(wbt, defn, front)        # first: an object with no registered back face stops here, before any geometry
    pose_src = 'wbt'
    if live:
        x, y, yaw, z = webots_pose(defn); pose_src = 'webots'
    b = M.layer_box(cls, node, wbt)
    seat = None
    if cls == 'chair':
        # the countable chair's theta is the OVERALL footprint box (K2b, 03e44148: w, h overall), so its truth is the whole
        # chair; the seat layer (the spec's graded quantity) is kept as a second field
        b, _, seat_b = chair_geometry(node, wbt)
        sx, sy = M.to_world(x, y, yaw, seat_b[4], seat_b[5])
        seat = dict(cx=sx, cy=sy, top=z + seat_b[3], w=seat_b[1], h=seat_b[0])
    cx, cy = M.to_world(x, y, yaw, b[4], b[5])
    polys = room_polygons(wbt)
    room = next((k for k, p in polys.items() if _point_in(p, (cx, cy))), None)
    if room is None: raise ValueError(f'{defn}: centre ({cx:.3f}, {cy:.3f}) is in no room polygon')
    # the BACK is the object's own local axis the front-axis file names for it (no wall is consulted), taken into the world
    back = np.array([math.cos(yaw) * la[0] - math.sin(yaw) * la[1], math.sin(yaw) * la[0] + math.cos(yaw) * la[1]])
    lx_dir = np.array([math.cos(yaw), math.sin(yaw)])
    along_x = abs(float(lx_dir @ back)) >= abs(float(np.array([-math.sin(yaw), math.cos(yaw)]) @ back))
    h_mesh, w_mesh = (b[0], b[1]) if along_x else (b[1], b[0])
    if cls == 'bed':
        # AuRo A3 rule, per node from its own PROTO meshes with its scale (mesh_extents.bed_a3): w = outer width of frame u blanket,
        # h = frame depth incl. the headboard (mesh extent .. the PROTO's collision envelope), H = blanket top; depth = the back axis
        A = M.bed_a3(node, wbt); d = 0 if along_x else 1
        w, h, H = A['union'][1 - d], tuple(sorted((A['frame'][d], A['env'][d]))), z + A['top']
        src = 'AuRo A3 rule from the node\'s PROTO meshes (mesh_extents.bed_a3)'
    else:
        w, h, H, src = w_mesh, (h_mesh, h_mesh), z + b[3], f'mesh layer ({M.__name__}.layer_box)'
    # vertical span as the engine publishes it (countable_vertical_span.h): H = the body's TOP above the floor for every class;
    # z0 = its underside (0 for a floor-standing object; the canopy's underside for the hood, whose node hangs at origin z)
    z0 = 0.0 if cls in ('bed', 'table') else z + b[2]
    extra = {}
    if seat: extra['seat'] = seat
    if cls == 'table':
        # the table stands on the floor: z0 = 0; its graded layer is the TOP slab (mesh_extents: the vertices above the largest
        # z gap), so H = the top surface and the slab's underside gives the top_under proportion the engine infers (context)
        extra['top'] = dict(z_under=z + b[2], top_under=(z + b[2]) / (z + b[3]))
    # [shape] symmetry from the world's registry (world_truth.yaw_symmetry), not the class manifest (SC2 follow-up 12-04)
    sym = yaw_symmetry_of(wbt, defn, nm)
    extra['symmetry'] = sym
    return dict(defn=defn, name=nm, cls=cls, room_poly=room, pose_src=pose_src, origin=[x, y, yaw, z], z0=z0, cx=cx, cy=cy,
                back=[float(back[0]), float(back[1])], yaw_theta_world=math.atan2(-back[0], back[1]),
                w=w, h=list(h), H=H, back_local=[la[0], la[1]], source=src if seat is None else 'Chair.proto visual coordinates (overall box)',
                **extra)


# ------------------------------------------------------------------------------------------------ standpoints
def standpoint_clearance(p, room, inner, obst, jambs, r, r_turn):
    """Clearance (m, >= 0 feasible; -1 infeasible) of a standpoint disc: inside the room shrunk by r, clear of every footprint by r, and
    (A5) at least r_turn (turn_radius) from every door jamb. `obst` = [(name, polygon)], `jambs` = door_jambs()."""
    from shapely.geometry import Point
    P = Point(*p)
    if not inner.contains(P): return -1.0
    if any(j.distance(P) < r_turn for j in jambs): return -1.0
    return min([room.exterior.distance(P) - r] + [g.distance(P) - r for _, g in obst])


def plan(wbt, defn, live=False):
    from shapely.geometry import Point, Polygon
    T = object_truth(wbt, defn, live)
    r_drive = ROBOT_CIRCUMSCRIBED_M + route_safety_margin()
    r_stand, stand_parts = standpoint_radius()
    r = max(r_drive, r_stand)          # A6: the disc must hold the turn wherever the robot arrives
    polys = room_polygons(wbt)
    room = Polygon(polys[T['room_poly']])
    inner = room.buffer(-r)
    r_turn = max(turn_radius(), r_stand)
    jambs = door_jambs(wbt, polys, room)
    fps, failed = footprints(wbt)
    obst = [(n, g) for n, g in fps if g.intersects(room.buffer(0.5))]
    c = np.array([T['cx'], T['cy']]); f = -np.array(T['back'])
    hmax = max(T['h'])
    z0 = hmax / 2 + FRONT_CLEARANCE_M

    def rot(v, a): return np.array([math.cos(a) * v[0] - math.sin(a) * v[1], math.sin(a) * v[0] + math.cos(a) * v[1]])

    def clearance(p): return standpoint_clearance(p, room, inner, obst, jambs, r, r_turn)

    cands = []
    for k in range(int(round((max(z0 * 2.5, 4.0)) / GRID_M)) + 1):
        z = k * GRID_M
        if z <= hmax / 2: continue
        A = c + z * f
        if clearance(A) < 0: continue
        sides = [(s, c + z * rot(f, s * B_ANGLE_RAD)) for s in (+1, -1)]
        sides = [(s, p, clearance(p)) for s, p in sides if clearance(p) >= 0]
        if not sides: continue
        s, Bp, cl = max(sides, key=lambda q: q[2])
        cands.append((abs(z - z0), z, A, s, Bp))
    if not cands:
        return dict(truth=T, feasible=False, why='no range with both A and a B side feasible', r_clear=r, r_drive=r_drive,
                    r_stand=r_stand, stand_parts=stand_parts, z0=z0, footprints_failed=failed)
    _, z, A, s, Bp = min(cands, key=lambda q: (q[0], q[1]))
    face = lambda p: math.atan2(-(c - p)[0], (c - p)[1])     # Webots/robot yaw: 0 faces +y, CCW positive
    import aba_model as V
    plan_rho = V.planned_rho(A, Bp, c, T['w'], max(T['h']), np.array(T['back']))
    # a node whose footprint could not be read is listed with its origin's distance to the nearer standpoint (an
    # unreadable node far from both changes nothing; a near one makes the plan suspect)
    unread = [dict(name=n, why=w, origin=o, dist_to_standpoint_m=round(min(math.hypot(o[0] - p[0], o[1] - p[1]) for p in (A, Bp)), 2))
              for n, w, o in failed]
    return dict(truth=T, feasible=True, r_clear=r, r_drive=r_drive, r_stand=r_stand, stand_parts=stand_parts, r_turn=r_turn, n_jambs=len(jambs), z0=z0, z=z, moved_m=z - z0, side=s,
                A=[float(A[0]), float(A[1]), face(A)], B=[float(Bp[0]), float(Bp[1]), face(Bp)],
                planned_rho=plan_rho, obstacles=[n for n, _ in obst], footprints_failed=unread)


# ------------------------------------------------------------------------------------------------ the visit chair (K2b)
CHAIR_DEFS = ('CHAIR_0', 'CHAIR_1', 'CHAIR_2', 'CHAIR_3', 'CHAIR_4', 'CHAIR_5')
TABLE_NAMES = ('Table', 'Desk', 'RoundTable', 'WoodenTable')


def table_occlusion(plan_, wbt):
    """Fraction of the floor-plane sight lines from A and from B to 9 points of the chair's footprint (corners, edge midpoints,
    centre) that cross a TABLE footprint (Table*, Desk, RoundTable, WoodenTable), and the same for any other footprint."""
    from shapely.geometry import LineString
    T = plan_['truth']
    fps, _ = footprints(wbt)
    me = T['name']
    tables = [g for n, g in fps if n != me and n.startswith(TABLE_NAMES)]
    others = [g for n, g in fps if n != me]
    yaw = T['yaw_theta_world']; c = np.array([T['cx'], T['cy']])
    ux = np.array([math.cos(yaw), math.sin(yaw)]); uy = np.array([-math.sin(yaw), math.cos(yaw)])
    pts = [c + i * 0.5 * T['w'] * ux + j * 0.5 * T['h'][0] * uy for i in (-1, 0, 1) for j in (-1, 0, 1)]
    out = {}
    for name in ('A', 'B'):
        s = np.array(plan_[name][:2])
        lines = [LineString([tuple(s), tuple(p)]) for p in pts]
        out[name] = (sum(any(l.crosses(g) or l.within(g) for g in tables) for l in lines) / len(lines),
                     sum(any(l.crosses(g) for g in others) for l in lines) / len(lines))
    return out


def choose_chair(wbt):
    """THE VISIT-CHAIR RULE, written before any run (K2b live validation):
      1. the chair stands on the floor: its node's translation z >= 0 up to the world file's roundoff (1e-6 m). The countable
         chair is floor-anchored; a chair sunk below the floor (CHAIR_1, CHAIR_2 at z = -0.3) is not the object it models;
      2. A and B are both feasible under the unchanged standpoint rule (plan());
      3. among those, the smallest mean over A and B of the fraction of sight lines crossing ANY other footprint (table_occlusion's
         second term; proposed 2026-12-08, awaits auro: chairaba1 CHAIR_1 was chosen on the table term alone and its sight lines
         ran through other chairs); ties: the smaller |moved| of the standpoint range, then the DEF order.
    Every chair is listed with its numbers; the other chairs stay in the scene (association with neighbours is tested)."""
    rows = []
    for d in CHAIR_DEFS:
        p = plan(wbt, d)
        T = p['truth']
        on_floor = T['origin'][3] >= -1e-6
        occ = table_occlusion(p, wbt) if p['feasible'] else None
        rows.append(dict(defn=d, room=T['room_poly'], z=T['origin'][3], on_floor=on_floor, feasible=p['feasible'],
                         moved=p.get('moved_m'), occ=occ, plan=p))
    ok = [r for r in rows if r['on_floor'] and r['feasible']]
    ok.sort(key=lambda r: (0.5 * (r['occ']['A'][1] + r['occ']['B'][1]), abs(r['moved']), r['defn']))
    return rows, (ok[0]['defn'] if ok else None)


# ------------------------------------------------------------------------------------------------ the visit table (K2c)
def world_tables(wbt):
    """[(DEF or '', name, type, x, y, z)] of every Table / Desk / RoundTable node of the world (top level and inside Groups)."""
    import furniture as F
    t = F.tokens(open(wbt).read()); out = []

    def name(n):
        v = n.get('name')
        while isinstance(v, list) and v: v = v[0]
        return v.strip('"') if isinstance(v, str) else n['_type']

    def visit(n, d):
        if n['_type'] == 'Group':
            for c in n.get('children', []):
                if isinstance(c, dict): visit(c, '')
            return
        nm = name(n)
        if n['_type'] == 'Desk' or nm.startswith(TABLE_NAMES):
            x, y, z, _ = F.T(n); out.append((d, nm, n['_type'], x, y, z))
    i = 0
    while i < len(t):
        if t[i] == 'EXTERNPROTO': i += 2; continue
        if t[i] == 'DEF' and i + 3 < len(t) and t[i + 3] == '{': d = t[i + 1]; i += 2
        else: d = ''
        if i + 1 < len(t) and t[i + 1] == '{': n, i = F.parse_node(t, i); visit(n, d)
        else: i += 1
    return out


def choose_table(wbt):
    """THE VISIT-TABLE RULE, written before any run (K2c live validation):
      1. a BOX-topped table: the class fits a box (top + four legs, c2v). A round top (RoundTable: cylinder top) has no box truth —
         every yaw of the same box fits it, a symmetry the c2v group does not hold — so it is excluded, not scored;
      2. it has a DEF (the live pose is read with webots_object.py get; the Desk PROTO has none);
      3. it stands on the floor (node translation z >= 0 up to the world file's roundoff, 1e-6 m);
      4. A and B are both feasible under the unchanged standpoint rule;
      5. among those, the smallest mean over A and B of the fraction of floor-plane sight lines to 9 points of its top crossing
         ANY other footprint (a table's occluders are the chairs round it, not other tables); ties: the smaller |moved|, then DEF."""
    rows = []
    # DEF names of nodes nested in Groups are dropped by the furniture parser: find them by name (mesh_extents.graded resolves a DEF)
    import mesh_extents as M
    def_of = {}
    for d in re.findall(r'DEF (\w+) \w+ \{', open(wbt).read()):
        try: def_of[M.graded(wbt, d)[0]] = d
        except Exception: pass
    for d, nm, ty, x, y, z in world_tables(wbt):
        d = d or def_of.get(nm, '')
        r = dict(defn=d or '(no DEF)', name=nm, type=ty, xy=(x, y), z=z, box=not nm.startswith('RoundTable'), has_def=bool(d),
                 on_floor=z >= -1e-6, feasible=None, moved=None, occ=None)
        if r['box'] and r['has_def']:
            p = plan(wbt, d)
            r['feasible'] = p['feasible']
            if p['feasible']:
                r['moved'] = p['moved_m']; r['occ'] = table_occlusion(p, wbt)
        rows.append(r)
    ok = [r for r in rows if r['box'] and r['has_def'] and r['on_floor'] and r['feasible']]
    ok.sort(key=lambda r: (0.5 * (r['occ']['A'][1] + r['occ']['B'][1]), abs(r['moved']), r['defn']))
    return rows, (ok[0]['defn'] if ok else None)


# ------------------------------------------------------------------------------------------------ frames
def read_gt_error(path):
    rows = []
    if not os.path.exists(path): return rows
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((int(r['ts_ms']), float(r['est_x']), float(r['est_y']), float(r['est_theta']),
                             float(r['gt_x_world']), float(r['gt_y_world']), float(r['gt_theta'])))
            except (KeyError, ValueError):
                continue
    return rows


def read_gauge(path):
    G = []
    if not os.path.exists(path): return G
    with open(path) as fh:
        for r in csv.DictReader(fh):
            try: G.append((int(r['ts_ms']), float(r['gauge_x']), float(r['gauge_y']), float(r['gauge_theta'])))
            except (KeyError, ValueError): pass
    return G


def fit_world_to_internal(rows):
    """(phi, t, rms): internal = R(phi)·world + t, from (ts, ex, ey, eth, gx, gy, gth) rows of ONE visit."""
    if not rows: raise ValueError('no gt_error rows in the window')
    d = [wrap(eth - (gth - math.pi / 2)) for _, _, _, eth, _, _, gth in rows]
    phi = math.atan2(sum(math.sin(a) for a in d), sum(math.cos(a) for a in d))
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    W = np.array([[g[4], g[5]] for g in rows]); E = np.array([[g[1], g[2]] for g in rows])
    t = (E - W @ R.T).mean(0)
    rms = float(np.sqrt(np.mean(np.sum((W @ R.T + t - E) ** 2, 1))))
    return phi, t, rms


class Frames:
    """world <-> published room frame for one visit: a fit on gt_error rows of the window, the gauge at a time."""
    def __init__(self, gt_rows, gauge_rows, t0_ms, t1_ms):
        win = [r for r in gt_rows if t0_ms <= r[0] <= t1_ms]
        self.phi, self.t, self.rms = fit_world_to_internal(win)
        self.n = len(win)
        self.G = gauge_rows; self.Gts = [g[0] for g in gauge_rows]

    def gauge(self, t_ms):
        if not self.G: return 0.0, 0.0, 0.0
        _, gx, gy, gth = self.G[max(bisect.bisect_right(self.Gts, t_ms) - 1, 0)]
        return gx, gy, gth

    def world_to_pub(self, x, y, yaw, t_ms):
        c, s = math.cos(self.phi), math.sin(self.phi)
        ix, iy = c * x - s * y + self.t[0], s * x + c * y + self.t[1]
        gx, gy, gth = self.gauge(t_ms); c, s = math.cos(gth), math.sin(gth)
        return c * ix - s * iy + gx, s * ix + c * iy + gy, wrap(yaw + self.phi + gth)

    def pub_to_world(self, x, y, yaw, t_ms):
        gx, gy, gth = self.gauge(t_ms); c, s = math.cos(gth), math.sin(gth)
        dx, dy = x - gx, y - gy
        ix, iy = c * dx + s * dy, -s * dx + c * dy
        c, s = math.cos(self.phi), math.sin(self.phi)
        dx, dy = ix - self.t[0], iy - self.t[1]
        return c * dx + s * dy, -s * dx + c * dy, wrap(yaw - self.phi - gth)


def main(argv):
    cmd = argv[0]
    if cmd in ('plan', 'truth'):
        live = '--live' in argv
        wbt, defn = [a for a in argv[1:] if not a.startswith('--')][:2]
        print(json.dumps(plan(wbt, defn, live) if cmd == 'plan' else object_truth(wbt, defn, live), indent=1))
        return 0
    if cmd == 'to_room':
        x, y, yaw = map(float, argv[1:4])
        rows = read_gt_error(LIVE_GT_ERROR)
        t1 = rows[-1][0]
        window_s = float(os.environ.get('ABA_FIT_WINDOW_S', '8'))
        fr = Frames(rows, read_gauge(LIVE_PROTO_ROOM), t1 - int(window_s * 1000), t1)
        px, py, pyaw = fr.world_to_pub(x, y, yaw, t1)
        print(f'{px:.4f} {py:.4f} {pyaw:.4f} fit_n={fr.n} fit_rms={fr.rms:.4f} phi={fr.phi:.4f}')
        return 0
    if cmd == 'query_pose':
        # a standpoint (world) and the object centre (world) -> the standpoint in the published room frame and the heading
        # that faces the centre THERE, in the engine's Standpoint convention (math heading atan2(dy, dx), 0 = +x; the
        # convention of rc::nbv::face_viewpoint, which the offer uses)
        sx, sy, cx, cy = map(float, argv[1:5])
        rows = read_gt_error(LIVE_GT_ERROR); t1 = rows[-1][0]
        window_s = float(os.environ.get('ABA_FIT_WINDOW_S', '8'))
        fr = Frames(rows, read_gauge(LIVE_PROTO_ROOM), t1 - int(window_s * 1000), t1)
        px, py, _ = fr.world_to_pub(sx, sy, 0.0, t1); qx, qy, _ = fr.world_to_pub(cx, cy, 0.0, t1)
        print(f'{px:.4f} {py:.4f} {math.atan2(qy - py, qx - px):.6f}')
        return 0
    if cmd == 'choose_table':
        rows, pick = choose_table(argv[1])
        for r in rows:
            why = ('ROUND top: excluded (no box truth)' if not r['box'] else 'no DEF: excluded' if not r['has_def']
                   else 'SUNK below the floor' if not r['on_floor'] else 'plan INFEASIBLE' if not r['feasible'] else
                   f"feasible, range moved {r['moved']:+.2f} m, occluded sight lines (any furniture) A {r['occ']['A'][1]:.2f} "
                   f"B {r['occ']['B'][1]:.2f} (tables A {r['occ']['A'][0]:.2f} B {r['occ']['B'][0]:.2f})")
            print(f"{r['defn']} ({r['name']}, {r['type']}) at ({r['xy'][0]:.3f}, {r['xy'][1]:.3f}) z {r['z']:+.3f}: {why}")
        print(f'chosen: {pick}')
        return 0
    if cmd == 'room_of':
        # the room a world point lies in, by the world's own room polygons (wbt_rooms), in the warm-tour fixture's GRAPH names:
        # wbt_rooms' room_1 = room_1 (kitchen), room_3 = room_2 (bedroom), room_2 = room_3 (bathroom) (three_rooms_door0). The door
        # lines alone (x > DOOR_2) put a kitchen point east of x = -1.705 (CHAIR_1, -1.449) in the bathroom.
        x, y = float(argv[1]), float(argv[2])
        graph = {'room_1': 'room_1', 'room_3': 'room_2', 'room_2': 'room_3'}
        import wbt_rooms as W
        polys = room_polygons(W.WBT)   # the base world (WBT_PATH overrides); SC2 made wbt required by world_truth.rooms
        r = next((k for k, p in polys.items() if _point_in(p, (x, y))), None)
        print(graph.get(r, 'none')); return 0 if r else 1
    if cmd == 'choose_chair':
        rows, pick = choose_chair(argv[1])
        for r in rows:
            o = r['occ']
            print(f"{r['defn']}: room {r['room']} (wbt name), node z {r['z']:+.3f} -> {'on the floor' if r['on_floor'] else 'SUNK below the floor'}; "
                  f"plan {'feasible' if r['feasible'] else 'INFEASIBLE'}"
                  + (f", range moved {r['moved']:+.2f} m, table-occluded sight lines A {o['A'][0]:.2f} B {o['B'][0]:.2f} "
                     f"(any furniture A {o['A'][1]:.2f} B {o['B'][1]:.2f})" if o else ''))
        print(f'chosen: {pick}')
        return 0
    if cmd == 'heading_tol':
        # the controller's own heading goal tolerance: |yaw error| under which its goal alignment is done
        # (controller/src/controller_types.h align_yaw_tol_rad; the config sets no key for it), in degrees
        hdr = f'{B}/controller/src/controller_types.h'
        for line in open(hdr):
            m = re.match(r'\s*float\s+align_yaw_tol_rad\s*=\s*([-+0-9.eE]+)f?\s*;', line)
            if m: print(f'{math.degrees(float(m.group(1))):.3f}'); return 0
        print(f'align_yaw_tol_rad not found in {hdr}', file=sys.stderr); return 1
    if cmd == 'turn_reach':
        r_stand, parts = standpoint_radius()
        print(f"turn_reach {parts['turn_reach']:.4f} m (hull + FootprintSafetyMarginM {footprint_safety_margin()[0]} + cell "
              f"{_controller_cell_size()} m x {_controller_headings()} headings) + goal tolerance {parts['goal_tol']:.3f} m "
              f"= standpoint disc {r_stand:.4f} m")
        return 0
    if cmd == 'turn_room':
        # PRE-FLIGHT for a face turn (A6): clearance (m) of the robot's CURRENT Webots pose against walls and footprints, minus
        # turn_reach(). < 0 => the controller will refuse the turn here: skip the face step instead of retrying it.
        from shapely.geometry import Point, Polygon
        wbt = argv[1]; x, y, _ = robot_pose(); P = Point(x, y)
        reach = turn_reach()
        polys = room_polygons(wbt)
        room = next((Polygon(p) for p in polys.values() if _point_in(p, (x, y))), None)
        if room is None: print('nan no_room'); return 1
        fps, _ = footprints(wbt)
        d = min([room.exterior.distance(P)] + [g.distance(P) for _, g in fps if g.intersects(room.buffer(0.5))])
        print(f'{d - reach:.4f} reach={reach:.4f} nearest={d:.4f}')
        return 0 if d - reach >= 0 else 1
    if cmd == 'face':
        tx, ty = float(argv[1]), float(argv[2])
        x, y, yaw = robot_pose()
        want = math.atan2(-(tx - x), ty - y)
        print(f'{math.degrees(wrap(want - yaw)):.1f}')
        return 0
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
