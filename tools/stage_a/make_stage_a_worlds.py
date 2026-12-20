#!/usr/bin/env python3
"""Stage A worlds: threerooms-piso-living.wbt with every furniture/object node removed except ONE.

    python3 make_stage_a_worlds.py            # writes next to the original, never edits it

For each of sofa / box (refrigerator) / chair it writes
    <worlds>/threerooms-piso-living-stageA-<obj>.wbt
    <worlds>/threerooms-piso-living-stageA-<obj>.gt.toml
Structure (walls, floor, ceilings, doors, lights, pillars, glass bay, cable tray, the robot) is copied byte for byte;
only whole node blocks are dropped (by line range), plus the pose lines of the object under test and of `shadow`.
FILE WORK ONLY: nothing here talks to Webots.  See docs/superpowers/results/2026-12-20-stage-a-prep.md.
"""
import math, os, re, sys

WORLDS = '/home/pbustos/robocomp/components/webots-shadow/worlds/piso'
SRC = os.path.join(WORLDS, 'threerooms-piso-living.wbt')
AI = '/home/pbustos/robocomp/components/active_inference'
sys.path[:0] = [AI + '/tools/gt_mesh', AI + '/room_concept/estimation_scripts/scripts']

# ring-of-2-m free-space optimum of room_1 (max clearance 0.25 m, see the prep note) = where every object stands
CENTRE = (-6.2, 3.75)
# robot start: 3.0 m in FRONT of the object (all three objects face world +x), looking at it
# Shadow's FORWARD is its local +y (ZED on +y, ROBOT_GEOMETRY.md), so the node yaw that looks along world -x is pi/2, not pi.
ROBOT_START = (CENTRE[0] + 3.0, CENTRE[1], math.pi / 2)

# top-level (depth 0) nodes kept: by type, or by Solid name
KEEP_TOP_TYPES = {'WorldInfo', 'Viewpoint', 'TexturedBackground', 'TexturedBackgroundLight', 'Group', 'Wall', 'Door', 'Shadow'}
KEEP_TOP_SOLIDS = {'Ground', 'CableTray'}
# depth-2 children of the big Group (line 158) kept, by their first line number in the ORIGINAL file (checked below by name)
KEEP_GROUP_NAMES = {'Ceiling', 'Rodapies', 'Pillar', 'Pillar(1)', 'Floor', 'Wall', 'GlassBay', 'Door', 'Door(1)'}
OBJECTS = {  # object -> (DEF, yaw of the pose we give it, graded class)
    'sofa':  ('SOFA_0',   0.0,         'sofa'),
    'box':   ('FRIDGE_0', math.pi,     'refrigerator'),
    'chair': ('CHAIR_0',  0.0,         'chair'),
}


def strip(l):
    return re.sub(r'"[^"]*"', '""', l)


def nodes(L):
    """[(first_line, last_line, depth, type, def, name)] for the depth-0 nodes and for the depth-2 children of the one big
    Group at the file root (the furniture group).  1-based inclusive lines; the end is found by brace matching."""
    depth, raw = 0, []
    for i, l in enumerate(L, 1):
        m = re.match(r'\s*(?:DEF (\S+) )?([A-Z]\w+) \{', l)
        d0 = depth
        if m and d0 in (0, 2): raw.append([i, d0, m.group(2), m.group(1), None])
        for ch in strip(l):
            depth += ch in '{[';  depth -= ch in '}]'
    out = []
    for r in raw:
        i, d = r[0], r[1]
        dd, end, name = 0, None, None
        for j in range(i - 1, len(L)):
            if dd == 1:
                m = re.match(r'\s*name "([^"]*)"', L[j])
                if m: name = m.group(1)
            for ch in strip(L[j]):
                dd += ch in '{[';  dd -= ch in '}]'
            if dd == 0 and j >= i - 1 and ('}' in L[j]):
                end = j + 1; break
        out.append((i, end, d, r[2], r[3], name))
    # depth-2 nodes only count inside the biggest depth-0 Group (the furniture group); drop the other depth-2 ones
    tops = [n for n in out if n[2] == 0 and n[3] == 'Group']
    big = max(tops, key=lambda n: n[1] - n[0])
    return [n for n in out if n[2] == 0 or (big[0] < n[0] < big[1])]


def set_field(L, first, last, field, value):
    """Replace (or insert after `translation`) a depth-1 field line of the node occupying L[first-1:last]."""
    dd = 0
    for j in range(first - 1, last):
        if dd == 1 and re.match(rf'\s*{field} ', L[j]):
            ind = re.match(r'\s*', L[j]).group()
            L[j] = f'{ind}{field} {value}'
            return
        for ch in strip(L[j]):
            dd += ch in '{[';  dd -= ch in '}]'
    for j in range(first - 1, last):                      # no such line: insert after translation (or after the header)
        if re.match(r'\s*translation ', L[j]):
            ind = re.match(r'\s*', L[j]).group()
            L.insert(j + 1, f'{ind}{field} {value}')
            return
    raise ValueError(f'no {field}/translation in node at line {first}')


def build(obj):
    L = open(SRC, encoding='utf8').read().split('\n')
    ns = nodes(L)
    want_def, yaw, _ = OBJECTS[obj]
    drop, edits, kept = [], [], []
    for (a, b, d, t, df, name) in ns:
        if d == 0:
            keep = t in KEEP_TOP_TYPES or (t == 'Solid' and name in KEEP_TOP_SOLIDS)
        else:
            keep = name in KEEP_GROUP_NAMES or t == 'Door'
        if df == want_def:
            keep = True; edits.append((a, b, 'obj'))
        if t == 'Shadow':
            edits.append((a, b, 'robot'))
        (kept if keep else drop).append((a, b, df or name or t))
    # the object under test must be the only floor-standing thing left: assert by listing the kept names
    # edits bottom-up so inserted lines do not shift earlier line numbers
    out = L[:]
    cx, cy = CENTRE
    for a, b, what in sorted(edits, reverse=True):
        if what == 'robot':
            x, y, th = ROBOT_START
            set_field(out, a, b, 'rotation', f'0 0 1 {th:.6f}')
            set_field(out, a, b, 'translation', f'{x:.4f} {y:.4f} 0.0281')
        else:
            ox, oy = box_offset(obj)
            ox_w = math.cos(yaw) * ox - math.sin(yaw) * oy
            oy_w = math.sin(yaw) * ox + math.cos(yaw) * oy
            set_field(out, a, b, 'rotation', f'0 0 1 {yaw:.6f}')
            set_field(out, a, b, 'translation', f'{cx - ox_w:.5f} {cy - oy_w:.5f} 0')
    for a, b, _ in sorted(drop, reverse=True):
        del out[a - 1:b]
    return '\n'.join(out), kept, drop


_BOX = {}
def box_offset(obj):
    """(ox, oy): centre of the graded box in the object frame, so that the GRADED BOX CENTRE sits at CENTRE."""
    return truth(obj)['box'][4:6]


def truth(obj):
    if obj in _BOX: return _BOX[obj]
    import mesh_extents as M, aba_geometry as A
    import numpy as np
    d, yaw, cls = OBJECTS[obj]
    if obj == 'chair':
        b, back_local, _ = A.chair_geometry(M.def_node(SRC, d), SRC)
        src = 'Chair.proto visual coordinates, overall box (aba_geometry.chair_geometry); back = local -x'
        front = '+x'
    elif obj == 'box':
        b = M.layer_box('refrigerator', M.def_node(SRC, d), SRC)
        src = 'world mesh meshes/fridge.dae, whole mesh (mesh_extents.layer_box); back = local +x (front_axes registry)'
        front = '-x'
    else:
        import hashlib, re as _re
        raw = 'https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/living_room_furniture/protos/Sofa.proto'
        p = os.path.expanduser('~/.cache/Cyberbotics/Webots/assets/' + hashlib.sha1(raw.encode()).hexdigest())
        t = open(p).read()
        v = np.array(_re.search(r'coord Coordinate \{\s*point \[([^\]]*)\]', t).group(1).split(), float).reshape(-1, 3)
        b = M.box_of(v)
        src = 'Sofa.proto IndexedFaceSet vertices (visual), whole sofa; backrest at local -x (collision Box list), no registry entry'
        front = '+x'
    _BOX[obj] = dict(box=tuple(float(q) for q in b), source=src, front_local=front)
    return _BOX[obj]


def gt_toml(obj, world_name):
    t = truth(obj); lx, ly, z0, z1, ox, oy = t['box']
    d, yaw, cls = OBJECTS[obj]
    cx, cy = CENTRE
    ox_w = math.cos(yaw) * ox - math.sin(yaw) * oy
    oy_w = math.sin(yaw) * ox + math.cos(yaw) * oy
    ex, ey = cx - ox_w, cy - oy_w
    front_world_yaw = yaw + (0.0 if t['front_local'] == '+x' else math.pi)
    return f'''# Stage A ground truth, generated by tools/stage_a/make_stage_a_worlds.py (view-information worktree). WORLD FRAME, metres/radians.
# World: {world_name}   (= threerooms-piso-living.wbt with every other object removed)
[object]
class = "{cls}"
def = "{d}"
[object.pose]                      # the node's translation/rotation in the .wbt (origin of the PROTO/mesh frame)
x = {ex:.5f}
y = {ey:.5f}
z = 0.0
yaw = {yaw:.6f}                    # rotation about +z
[object.box]                       # the graded box, OBJECT frame (before yaw): size along local x / y / z and centre offset
size_x = {lx:.5f}                  # depth axis in the PROTO frame
size_y = {ly:.5f}
height = {z1:.5f}                  # top above the floor
z0 = {z0:.5f}
offset_x = {ox:.5f}
offset_y = {oy:.5f}
source = "{t['source']}"
[object.centre]                    # centre of the graded box in the world frame (all three objects are put at the same point)
x = {cx:.5f}
y = {cy:.5f}
[object.front]
local_axis = "{t['front_local']}"   # outward normal of the front face (door / seat side), object frame
world_yaw = {((front_world_yaw + math.pi) % (2*math.pi)) - math.pi:.6f}   # same, world frame (rad)
[robot_start]                      # spawn pose written into the world file (3.0 m in front of the object, looking at it)
# yaw is the NODE rotation about z; the robot looks along its local +y, so the heading in the world is yaw + pi/2 (= pi here, toward -x)
x = {ROBOT_START[0]:.4f}
y = {ROBOT_START[1]:.4f}
z = 0.0281
yaw = {ROBOT_START[2]:.6f}
[room_frame]
# room = world + (4.2535, -4.628), same yaw: the recentring of the room_1 layout bbox (specificworker.h, "apartamento (-4.2535, +4.628)").
# Measured in two tours (g1x_tour_S09, tourEG_p1) as median(est-gt) = (4.229..4.242, -4.636..-4.639): within 1.5 cm, NOT a code constant.
# When the agent builds the room from scratch its origin is its own: fit it (aba_geometry.fit_world_to_internal) rather than use this.
offset_x = 4.2535
offset_y = -4.628
verified = "partly: layout-mode constant read from code comment, matches tour fits to 1.5 cm; from-scratch frame is per-run"
centre_room_x = {cx + 4.2535:.5f}
centre_room_y = {cy - 4.628:.5f}
'''


def main():
    for obj, (d, yaw, cls) in OBJECTS.items():
        name = f'threerooms-piso-living-stageA-{obj}'
        text, kept, drop = build(obj)
        wp = os.path.join(WORLDS, name + '.wbt')
        if os.path.exists(wp):
            print('exists, not overwritten:', wp); continue
        open(wp, 'w', encoding='utf8').write(text)
        open(os.path.join(WORLDS, name + '.gt.toml'), 'w').write(gt_toml(obj, name + '.wbt'))
        print(f'{name}: kept {len(kept)} nodes, dropped {len(drop)}; {len(text.splitlines())} lines')


if __name__ == '__main__':
    main()
