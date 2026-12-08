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
_ORIG_ROOMS = G.world_rooms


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
        except M.LayerError as e: ok = 'nightstand_a' in str(e)
        check('scale: a negative component is refused, naming the node', ok)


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
        body = ('DEF BED_X Bed { translation 3 3 0 name "bed_x" }\nDEF BED_Y Bed { translation 7 7 0 scale 2 name "bed_y" }\n'
                f'DEF NIGHTSTAND_A Solid {{ translation 5 5 0 children [ {SHAPE} ] name "nightstand_a" }}\n'
                'DEF TABLE_X Solid { translation 2 8 0 children [ Shape { geometry Mesh { url [ "tab.obj" ] } } ] name "Table1" }')
        w = world(t, body)
        with open(os.path.join(t, 'tab.obj'), 'w') as f:
            f.write('o t\n' + ''.join(f'v {x} {y} {z}\n' for x in (0, 1) for y in (0, 1) for z in (0.0, 0.1, 0.2, 1.0, 1.05)))
        front = {k: '+x' for k in ('BED_X', 'BED_Y', 'NIGHTSTAND_A', 'TABLE_X', 'Table1')}
        registry_files(t, 'syn', yaw_symmetry={'objects': {'TABLE_X': 180}})      # no extent-override file anywhere in this world
        X = G.object_truth(w, 'BED_X', front=front); Y = G.object_truth(w, 'BED_Y', front=front)
        check('bed rule: a bed needs no override file; the rule reads its own meshes', X['source'].startswith('AuRo A3 rule') and X['w'] > 1.0, str((X['w'], X['h'], X['H'])))
        check('bed rule: a scale-2 bed is exactly twice the unit bed (no class constant)',
              Y['w'] == 2 * X['w'] and Y['h'] == [2 * v for v in X['h']] and Y['H'] == 2 * X['H'], str((X['w'], Y['w'])))
        check('override: a nightstand with the file absent is fine', G.object_truth(w, 'NIGHTSTAND_A', front=front)['symmetry'] == 'none')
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


BED_PROTO = '''#VRML_SIM R2025a utf8
PROTO Bed [
  field SFVec3f translation 0 0 0
  field SFFloat scale %s
]
{
  Solid { children [
    DEF MATTRESS Shape { geometry Mesh { url "mat.obj" } }
    DEF BLANKET Shape { appearance PBRAppearance { baseColor 1 1 1 } geometry Mesh { url "blk.obj" } }
    DEF FRAME Shape { geometry Mesh { url [ "frm.obj" ] } }
  ]
  boundingObject Group { children [
    Pose { translation 0 0 0.2 children [ Box { size 2.0 1.0 0.4 } ] }
    Pose { translation 1.05 0 0.3 children [ Box { size 0.1 1.0 0.6 } ] }
  ] } }
}
'''


def box_obj(path, name, lo, hi):
    with open(path, 'w') as f:
        f.write(f'o {name}\n' + ''.join(f'v {x} {y} {z}\n' for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])))


def bed_rule():
    with tempfile.TemporaryDirectory() as t:
        box_obj(os.path.join(t, 'mat.obj'), 'mattress', (-0.9, -0.4, 0.3), (0.9, 0.4, 0.5))
        box_obj(os.path.join(t, 'frm.obj'), 'frame', (-1.0, -0.5, 0.0), (1.0, 0.5, 1.2))
        box_obj(os.path.join(t, 'blk.obj'), 'blanket', (-0.5, -0.6, 0.45), (0.9, 0.4, 0.7))
        p = os.path.join(t, 'Bed.proto'); open(p, 'w').write(BED_PROTO % '1')
        w = world(t, 'DEF B Bed { }', protos=(p,))
        A = M.bed_a3(M.graded(w, 'B')[6], w)
        # width = union of frame (y -0.5..0.5) and blanket (y -0.6..0.4) = 1.1; frame depth 2.0 (x), envelope: boxes -1.0..1.1 -> max 1.1+... = 2.1+0.1
        env_x = (1.05 + 0.05) - (-1.0)          # boxes: [-1, 1] and [1.0, 1.1]: x from -1.0 to 1.1
        check('bed rule: union width 1.1, frame depth 2.0, collision envelope 2.1, blanket top 0.7',
              close((A['union'][1], A['frame'][0], A['env'][0], A['top']), (1.1, 2.0, env_x, 0.7), 1e-9), str(A))
        open(p, 'w').write(BED_PROTO % '1.5')
        w = world(t, 'DEF B Bed { }', protos=(p,))
        A = M.bed_a3(M.graded(w, 'B')[6], w)
        check('bed rule: a local PROTO copy with its own scale field default (1.5)', close((A['union'][1], A['frame'][0], A['top']), (1.65, 3.0, 1.05), 1e-9), str(A))
        w = world(t, 'DEF B Bed { scale 2 }', protos=(p,))
        A = M.bed_a3(M.graded(w, 'B')[6], w)
        check('bed rule: the instance scale beats the PROTO default (2)', close((A['union'][1], A['frame'][0], A['top']), (2.2, 4.0, 1.4), 1e-9), str(A))
        # the registered file cross-check on the base bed: the rule reproduces it to the half-unit of its last digit
        import world_truth as WT
        G.world_rooms = _ORIG_ROOMS
        base = os.environ.get('WBT_PATH', '/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso.wbt')
        T = G.object_truth(base, 'BED_1'); ov = WT.extent_overrides(base)['BED_1']
        half = lambda x: 0.5 * 10.0 ** -len(repr(float(x)).split('.')[1].rstrip('0') or '0') if '.' in repr(float(x)) else 0.5
        ok = (abs(T['w'] - ov['w']) <= half(ov['w']) and abs(T['h'][0] - ov['h'][0]) <= half(ov['h'][0]) and abs(T['h'][1] - ov['h'][1]) <= half(ov['h'][1])
              and abs(T['H'] - ov['H']) <= half(ov['H']))
        check('bed rule == registered override on the base bed (to the half unit of the file\'s last digit)', ok,
              f"rule w {T['w']:.6f} h {T['h'][0]:.4f}..{T['h'][1]:.4f} H {T['H']:.6f}; file w {ov['w']} h {ov['h']} H {ov['H']}")


PROTO_TABLE = '''#VRML_SIM R2025a utf8
PROTO Table [
  field SFVec3f translation 0 0 0
  field SFVec3f size 1 1.8 0.74
  field SFFloat frameThickness 0.05
]
{ Solid { } }
'''
PROTO_DESK = '''#VRML_SIM R2025a utf8
PROTO Desk [ field SFVec3f translation 0 0 0 field SFFloat scale 1 ]
{ Solid { children [ Shape { geometry IndexedFaceSet { coord Coordinate { point [ -1 -1 0 1 -1 0 1 1 0 -1 1 0 -1 -1 0.1 1 -1 0.1 1 1 0.1 -1 1 0.1 -0.5 -0.5 0.9 0.5 -0.5 0.9 0.5 0.5 0.9 -0.5 0.5 0.9 -0.5 -0.5 1 0.5 -0.5 1 0.5 0.5 1 -0.5 0.5 1 ] } } } ] } }
'''


def table_forms():
    with tempfile.TemporaryDirectory() as t:
        tp = os.path.join(t, 'Table.proto'); open(tp, 'w').write(PROTO_TABLE)
        w = world(t, 'DEF T Table { size 2 1 0.8 frameThickness 0.1 }', protos=(tp,))
        check('table form: the library Table PROTO (parametric tray)', close(M.layer_box('table', M.graded(w, 'T')[6], w), (2, 1, 0.7, 0.8, 0, 0)))
        w = world(t, 'DEF T Table { scale 2 }', protos=(tp,))
        check('table form: the library Table PROTO, default size, with a node scale', close(M.layer_box('table', M.graded(w, 'T')[6], w), (2.0, 3.6, 2 * 0.69, 2 * 0.74, 0, 0), 1e-9))
        dp = os.path.join(t, 'Desk.proto'); open(dp, 'w').write(PROTO_DESK)
        w = world(t, 'DEF D Desk { scale 2 }', protos=(dp,))
        check('table form: the library Desk PROTO (top slab above the largest z gap), with a scale', close(M.layer_box('table', M.graded(w, 'D')[6], w), (2, 2, 1.8, 2.0, 0, 0), 1e-9), str(M.layer_box('table', M.graded(w, 'D')[6], w)))
        # a Transform with translation + rotation between the Solid and its Mesh is applied, not only its scale
        body = f'DEF NIGHTSTAND_A Solid {{ children [ Transform {{ translation 1 2 0 rotation 0 0 1 {math.pi / 2} children [ Pose {{ children [ {SHAPE} ] }} ] }} ] name "nightstand_a" }}'
        w = world(t, body)
        b = M.layer_box('nightstand', M.graded(w, 'NIGHTSTAND_A')[6], w)
        check('solid form: a Mesh under nested Transform(translation, rotation)/Pose/Shape is placed', close(b, (2, 1, 0, 3, 0.0, 2.5), 1e-9), str(b))
        # unhandled forms raise, naming the node
        cases = (('a table Solid with no mesh', 'DEF Z Solid { name "tablezero" children [ Shape { geometry Box { size 1 1 1 } } ] }', 'table', 'tablezero'),
                 ('a hood with no IndexedFaceSet', 'DEF H Solid { name "hoodzero" children [ Shape { geometry Box { size 1 1 1 } } ] }', 'hood', 'hoodzero'),
                 ('a nightstand with no mesh', 'DEF N Solid { name "nightzero" children [ ] }', 'nightstand', 'nightzero'),
                 ('a class with no layer', 'DEF N Solid { name "other" children [ ] }', 'sofa', 'other'))
        for what, body, cls, nm in cases:
            w = world(t, body); key = body.split()[1]
            n = M.def_node(w, key)
            try: M.layer_box(cls, n, w); ok = False
            except M.LayerError as e: ok = nm in str(e)
            check(f'unhandled form raises LayerError naming the node: {what}', ok)
        w = world(t, 'DEF W WoodenTable { }', protos=('https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/tables/protos/WoodenTable.proto',))
        try: M.layer_box('table', M.def_node(w, 'W'), w); ok = False
        except M.LayerError as e: ok = 'WoodenTable' in str(e)
        check('table form: a library PROTO that is not in the asset cache is a LayerError naming it', ok)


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
    scale_routes(); proto_routes(); front_axes(); extent_overrides_and_yaw_registry(); bed_rule(); table_forms(); registry_equals_old_rule(); rooms_single_call_site()
    print(f'{len(FAILS)} failed'); sys.exit(1 if FAILS else 0)
