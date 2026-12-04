#!/usr/bin/env python3
"""SC2: the object truth no longer assumes the base world.   python3 -I test_world_agnostic_truth.py
Synthetic worlds written to a temp dir: scale by each route, the chair box per node, the back face from a registry and its errors.
Every expected number is computed by hand from the vertices written into the synthetic files, not from the code under test."""
import json, math, os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools', 'gt_mesh'))
import mesh_extents as M
import aba_geometry as G

FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {detail}' if detail else ''))
    if not ok: FAILS.append(name)


def close(a, b, tol=1e-9): return all(abs(x - y) <= tol for x, y in zip(a, b))


def world(tmp, body, protos=()):
    """Write a world file + a unit-cube-ish mesh (x 0..1, y 0..2, z 0..3); returns the .wbt path."""
    with open(os.path.join(tmp, 'm.obj'), 'w') as f:
        f.write('o m\n' + ''.join(f'v {x} {y} {z}\n' for x in (0, 1) for y in (0, 2) for z in (0, 3)))
    lines = ['#VRML_SIM R2025a utf8'] + [f'EXTERNPROTO "{p}"' for p in protos] + [body]
    path = os.path.join(tmp, 'syn.wbt'); open(path, 'w').write('\n'.join(lines))
    return path


SHAPE = 'Shape { geometry Mesh { url [ "m.obj" ] } }'


def box_of_node(wbt, d, cls):
    n = M.graded(wbt, d)[6]
    return M.layer_box(cls, n, wbt)


def scale_routes():
    with tempfile.TemporaryDirectory() as t:
        # unscaled reference: the mesh box is 1 x 2 x 3, centre (0.5, 1.0), z 0..3
        w0 = world(t, f'DEF NIGHTSTAND_A Solid {{ translation 0 0 0 children [ {SHAPE} ] name "nightstand_a" }}')
        check('scale: none -> the mesh itself, unchanged',
              close(box_of_node(w0, 'NIGHTSTAND_A', 'nightstand'), (1, 2, 0, 3, 0.5, 1.0)))
        # route 1: the node's own scale (SFVec3f)
        w1 = world(t, f'DEF NIGHTSTAND_A Solid {{ scale 2 3 0.5 children [ {SHAPE} ] name "nightstand_a" }}')
        check('scale route 1: the node scale field (vec3)',
              close(box_of_node(w1, 'NIGHTSTAND_A', 'nightstand'), (2, 6, 0, 1.5, 1.0, 3.0)))
        w1b = world(t, f'DEF NIGHTSTAND_A Solid {{ scale 2 children [ {SHAPE} ] name "nightstand_a" }}')
        check('scale route 1: a one-number scale is uniform',
              close(box_of_node(w1b, 'NIGHTSTAND_A', 'nightstand'), (2, 4, 0, 6, 1.0, 2.0)))
        # route 2: a Transform scale between the node and its mesh, composed down the tree
        w2 = world(t, f'DEF NIGHTSTAND_A Solid {{ children [ Transform {{ scale 2 1 1 children [ Transform {{ scale 1 3 2 children [ {SHAPE} ] }} ] }} ] name "nightstand_a" }}')
        check('scale route 2: nested Transform scales multiply',
              close(box_of_node(w2, 'NIGHTSTAND_A', 'nightstand'), (2, 6, 0, 6, 1.0, 3.0)))
        w21 = world(t, f'DEF NIGHTSTAND_A Solid {{ scale 2 2 2 children [ Transform {{ scale 1 3 1 children [ {SHAPE} ] }} ] name "nightstand_a" }}')
        check('scale: route 1 x route 2',
              close(box_of_node(w21, 'NIGHTSTAND_A', 'nightstand'), (2, 12, 0, 6, 1.0, 6.0)))
        # the hood reads an IndexedFaceSet in the node: its Transform scale too
        ifs = 'Shape { geometry IndexedFaceSet { coord Coordinate { point [ 0 0 0 1 0 0 1 2 0 0 2 3 ] } } }'
        wh = world(t, f'DEF HOOD_A Solid {{ children [ Transform {{ scale 2 1 1 children [ {ifs} ] }} ] name "KitchenHood" }}')
        n = M.def_node(wh, 'HOOD_A')
        check('scale route 2 on an IndexedFaceSet', close(M.layer_box('hood', n, wh), (2, 2, 0, 3, 1.0, 1.0)))
        # a table keeps its z split under a z scale (the ratio of the gaps is scale-free)
        with open(os.path.join(t, 'tab.obj'), 'w') as f:
            f.write('o t\n' + ''.join(f'v {x} {y} {z}\n' for x in (0, 1) for y in (0, 1) for z in (0.0, 0.1, 0.2, 1.0, 1.05)))
        wt = world(t, 'DEF TABLE_A Solid { scale 1 1 2 children [ Shape { geometry Mesh { url [ "tab.obj" ] } } ] name "Table1" }')
        b = M.layer_box('table', M.graded(wt, 'TABLE_A')[6], wt)
        check('scale: the table top slab is z-scaled (z 2.0 .. 2.1)', close(b, (1, 1, 2.0, 2.1, 0.5, 0.5)), str(b))
        # a mirrored or collapsed scale has no graded box here
        wm = world(t, f'DEF NIGHTSTAND_A Solid {{ scale -1 1 1 children [ {SHAPE} ] name "nightstand_a" }}')
        try: box_of_node(wm, 'NIGHTSTAND_A', 'nightstand'); ok = False
        except ValueError: ok = True
        check('scale: a negative component is refused', ok)


PROTO_TOILET = '''#VRML_SIM R2025a utf8
PROTO Toilet [
  field SFVec3f translation 0 0 0
  field SFRotation rotation 0 0 1 0
  field SFFloat scale %s
]
{
  Transform { scale 0.5 children [ Shape { geometry IndexedFaceSet { coord Coordinate { point [ 0 0 0 2 0 0 2 4 0 0 4 1 ] } } } ] }
}
'''
PROTO_CHAIR = '''#VRML_SIM R2025a utf8
PROTO Chair [ field SFVec3f translation 0 0 0 ]
{
  Solid { children [
    DEF SEAT Shape { geometry IndexedFaceSet { coord Coordinate { point [ -1 -1 0.4 1 -1 0.4 1 1 0.4 -1 1 0.4 -1 -1 0.45 1 -1 0.45 1 1 0.45 -1 1 0.45 -1 -1 1 1 -1 1 1 1 1 -1 1 1 ] } } }
    Shape { geometry IndexedFaceSet { coord Coordinate { point [ 1 -1 0.5 1.2 -1 0.5 1.2 1 1.5 1 1 1.5 ] } } }
  ] }
}
'''


def proto_routes():
    with tempfile.TemporaryDirectory() as t:
        # route 3: a PROTO scale field. Toilet.proto is local (EXTERNPROTO path); its inner Transform scale 0.5 is route 3's inner part
        p = os.path.join(t, 'Toilet.proto'); open(p, 'w').write(PROTO_TOILET % '1')
        w = world(t, 'DEF T Toilet { }', protos=(p,))
        b = M.layer_box('toilet', M.graded(w, 'T')[6], w)
        check('proto: the toilet reads the node\'s own PROTO file (inner Transform 0.5)', close(b, (1, 2, 0, 0.5, 0.5, 1.0)), str(b))
        w = world(t, 'DEF T Toilet { scale 3 }', protos=(p,))
        b = M.layer_box('toilet', M.graded(w, 'T')[6], w)
        check('scale route 3: the PROTO scale field given on the instance', close(b, (3, 6, 0, 1.5, 1.5, 3.0)), str(b))
        open(p, 'w').write(PROTO_TOILET % '2')
        w = world(t, 'DEF T Toilet { }', protos=(p,))
        b = M.layer_box('toilet', M.graded(w, 'T')[6], w)
        check('scale route 3: the PROTO field default when the instance omits it', close(b, (2, 4, 0, 1.0, 1.0, 2.0)), str(b))
        # the chair: the box is the node's own PROTO, not the R2025a Chair.proto
        cp = os.path.join(t, 'Chair.proto'); open(cp, 'w').write(PROTO_CHAIR)
        w = world(t, 'DEF C Chair { }', protos=(cp,))
        node = M.graded(w, 'C')[6]
        box, back_local, seat = G.chair_geometry(node, w)
        check('chair box per node: overall box of the node\'s PROTO coordinates', close(box, (2.2, 2, 0.4, 1.5, 0.1, 0), 1e-9), str(box))
        check('chair box per node: seat layer of the node\'s PROTO', close(seat, (2, 2, 0.4, 0.45, 0, 0), 1e-9), str(seat))
        check('chair box per node: backrest side from the vertices above the seat', back_local == [1.0, 0.0], str(back_local))
        d = M.box_of(np.array([[0, 0, 0], [1, 1, 1.0]]))      # sanity of the helper used above
        w = world(t, 'DEF C Chair { scale 2 }', protos=(cp,))
        box2, _, seat2 = G.chair_geometry(M.graded(w, 'C')[6], w)
        check('chair box per node: the node scale applies to the box and the seat',
              close(box2, (4.4, 4, 0.8, 3.0, 0.2, 0)) and close(seat2, (4, 4, 0.8, 0.9, 0, 0)), str(box2))
        # a chair in a world that does not declare Chair: the Webots default PROTO, at unit scale
        b0, _, s0 = G.chair_geometry()
        check('chair box: no node -> the Webots default', abs(b0[0] - 0.534) < 1e-3 and abs(b0[1] - 0.5) < 1e-3, str(b0[:2]))


def front_axes():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    with tempfile.TemporaryDirectory() as t:
        w = world(t, f'DEF NIGHTSTAND_A Solid {{ translation 5 5 0 rotation 0 0 1 {math.pi / 2} children [ {SHAPE} ] name "nightstand_a" }}')
        G.world_rooms = lambda wbt=None: {'room_1': sq}
        registry_files(t, 'syn', yaw_symmetry={'objects': {}})
        T = G.object_truth(w, 'NIGHTSTAND_A', front={'NIGHTSTAND_A': '+y'})
        # yaw pi/2: local +y -> world -x. The object stands at the room's CENTRE: no nearest wall could name it.
        check('front axis: the back is the registered local axis taken into the world', close(T['back'], (-1.0, 0.0), 1e-12), str(T['back']))
        T2 = G.object_truth(w, 'NIGHTSTAND_A', front={'NIGHTSTAND_A': '-x'})
        check('front axis: another registry entry gives another back (h along x then)', close(T2['back'], (0.0, -1.0), 1e-12) and abs(T2['h'][0] - 1.0) < 1e-12 and abs(T2['w'] - 2.0) < 1e-12, str((T2['back'], T2['w'], T2['h'])))
        for what, kw in (('a DEF missing from the registry', dict(front={'OTHER': '+x'})), ('no registered file for the world', {})):
            try: G.object_truth(w, 'NIGHTSTAND_A', **kw); ok = False
            except G.FrontAxisError: ok = True
            check(f'front axis: {what} is an error, not a fallback', ok)
        import world_truth as WT
        check('front axis: the registry is read through world_truth (one reader)', G.back_axis.__globals__.get('_AXES') is not None and WT.front_axes.__module__ == 'world_truth')


def registry_files(tmp, stem, **files):
    os.makedirs(os.path.join(tmp, 'registry'), exist_ok=True)
    for what, d in files.items():
        with open(os.path.join(tmp, 'registry', f'{stem}_{what}.json'), 'w') as f: json.dump(d, f)


def extent_overrides_and_yaw_registry():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    G.world_rooms = lambda wbt=None: {'room_1': sq}
    with tempfile.TemporaryDirectory() as t:
        body = ('DEF BED_X Bed { translation 3 3 0 name "bed_x" }\nDEF BED_Y Bed { translation 7 7 0 name "bed_y" }\n'
                f'DEF NIGHTSTAND_A Solid {{ translation 5 5 0 children [ {SHAPE} ] name "nightstand_a" }}\n'
                'DEF TABLE_X Solid { translation 2 8 0 children [ Shape { geometry Mesh { url [ "tab.obj" ] } } ] name "Table1" }')
        w = world(t, body)
        with open(os.path.join(t, 'tab.obj'), 'w') as f:
            f.write('o t\n' + ''.join(f'v {x} {y} {z}\n' for x in (0, 1) for y in (0, 1) for z in (0.0, 0.1, 0.2, 1.0, 1.05)))
        front = {k: '+x' for k in ('BED_X', 'BED_Y', 'NIGHTSTAND_A', 'TABLE_X', 'Table1')}
        # no registry files at all: the bed (requires an override) is an error; the nightstand (does not) is not
        try: G.object_truth(w, 'BED_X', front=front); ok = False
        except G.ExtentOverrideError: ok = True
        check('override: a bed without a registered override is an error (no file)', ok)
        try: G.object_truth(w, 'NIGHTSTAND_A', front=front); ok = False
        except G.YawSymmetryError: ok = True      # the only thing it needs is the yaw registry, never the override file
        check('override: a nightstand never opens the override file (its first missing registry is the yaw one)', ok)
        registry_files(t, 'syn', extent_overrides={'objects': [dict(key='BED_X', w=1.5, h=[2.0, 2.2], H=0.6)]},
                       yaw_symmetry={'objects': {'TABLE_X': 180}})
        T = G.object_truth(w, 'BED_X', front=front)
        check('override: the bed truth is the registered w, h interval, H', (T['w'], T['h'], T['H']) == (1.5, [2.0, 2.2], 0.6), str((T['w'], T['h'], T['H'])))
        try: G.object_truth(w, 'BED_Y', front=front); ok = False
        except G.ExtentOverrideError: ok = True
        check('override: a second bed with no entry is an error, not the first bed\'s numbers (no class constant)', ok)
        check('override: a nightstand with the file present ignores it', G.object_truth(w, 'NIGHTSTAND_A', front=front)['symmetry'] == 'none')
        check('yaw registry: a listed period-180 object is c2v; the manifest is not read',
              G.object_truth(w, 'TABLE_X', front=front)['symmetry'] == 'c2v' and G.object_truth(w, 'Table1', front=front)['symmetry'] == 'c2v')
        registry_files(t, 'syn', yaw_symmetry={'objects': {'TABLE_X': 90}})
        try: G.object_truth(w, 'TABLE_X', front=front); ok = False
        except G.YawSymmetryError: ok = True
        check('yaw registry: a period with no group here (90) is an error', ok)
        os.remove(os.path.join(t, 'registry', 'syn_yaw_symmetry.json'))
        try: G.object_truth(w, 'TABLE_X', front=front); ok = False
        except G.YawSymmetryError: ok = True
        check('yaw registry: no file is an error', ok)


def registry_equals_old_rule():
    """The coordinator's assertion: on the base world every registered back_local equals what the removed nearest-wall rule gave."""
    p = os.path.join(HERE, '..', 'truth', 'threerooms-piso_front_axes.json')
    d = json.load(open(p))['objects']
    bad = [o['key'] for o in d if o['back_local'] != o['old_nearest_wall_rule']]
    check(f'base-world registry: back_local == old nearest-wall result on all {len(d)} objects', not bad, str(bad))


def rooms_single_call_site():
    import inspect
    src = inspect.getsource(G)
    check('rooms: aba_geometry reads rooms through world_truth.rooms at ONE call site (world_rooms)', src.count('WT.rooms(') == 1)


if __name__ == '__main__':
    scale_routes(); proto_routes(); front_axes(); extent_overrides_and_yaw_registry(); registry_equals_old_rule(); rooms_single_call_site()
    print(f'{len(FAILS)} failed'); sys.exit(1 if FAILS else 0)
