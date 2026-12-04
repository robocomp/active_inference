#!/usr/bin/env python3
"""ONE reader of a Webots world's ground truth for every object scorer (AuRo registry, 2026-12-04).

    rooms(wbt)         {room_name: (N, 2) float array}   room polygons, world frame
    doors(wbt)         {DOOR_k: {'c': (x, y), 'width': w}}
    front_axes(wbt)    {key: '+x' | '-x' | '+y' | '-y'}  the LOCAL axis of each object's back face (registered file)
    yaw_symmetry(wbt)  {key: period_deg}                 objects whose yaw is graded modulo period_deg (registered file)
    extent_overrides(wbt) {key: {'w','h':(lo,hi),'H'}}   registered graded boxes where the rule is not the mesh layer (SC2; DEF + name alias)

Where the truth comes from, per world:
  - a world with a sealed ground-truth file next to it (<stem>_gt.json, e.g. worlds/heldout/heldout-1_gt.json): rooms and
    doors are READ from that file. Nothing is rasterised and no constant of another world is used.
  - the base world (threerooms-piso.wbt, no gt json): rooms and doors come from wbt_rooms exactly as before (its seeds and
    door lines are that world's constants), so every base-world number reproduces bit-for-bit.
Registered files are looked up as <world_dir>/registry/<stem>_<what>.json first, then
<estimation_scripts>/truth/<stem>_<what>.json. A world with no registered file is an ERROR, never a default: a scorer that
silently fell back to a rule (the old nearest-wall back) is exactly what the registry replaced.
"""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRUTH_DIR = os.path.join(HERE, '..', 'truth')


def _stem(wbt):
    return os.path.splitext(os.path.basename(wbt))[0]


def gt_json_path(wbt):
    """The sealed ground-truth file of this world, or None (the base world has none)."""
    p = os.path.join(os.path.dirname(os.path.abspath(wbt)), _stem(wbt) + '_gt.json')
    return p if os.path.exists(p) else None


def _gt(wbt):
    p = gt_json_path(wbt)
    return None if p is None else json.load(open(p))


def _wbt_rooms(wbt):
    """wbt_rooms for THIS file: its module defaults are the base world's; a different file must be passed explicitly."""
    import wbt_rooms as W
    if os.path.abspath(wbt) != os.path.abspath(W.WBT):
        raise ValueError(f'{wbt}: no <stem>_gt.json next to it and it is not wbt_rooms.WBT ({W.WBT}); wbt_rooms\' seeds and '
                         'door lines are that world\'s constants, so they cannot describe this one')
    return W.rooms()


def rooms(wbt):
    g = _gt(wbt)
    if g is not None:
        return {k: np.asarray(v['polygon_world'], float) for k, v in g['rooms'].items()}
    R, _, _ = _wbt_rooms(wbt)
    return {k: np.asarray(v['poly'], float) for k, v in R.items()}


def doors(wbt):
    g = _gt(wbt)
    if g is not None:
        return {k: {'c': tuple(map(float, v['pose_xy'])), 'width': float(v['width'])} for k, v in g['doors'].items()}
    _, D, _ = _wbt_rooms(wbt)
    return D


def _registered(wbt, what):
    name = f'{_stem(wbt)}_{what}.json'
    for p in (os.path.join(os.path.dirname(os.path.abspath(wbt)), 'registry', name), os.path.join(TRUTH_DIR, name)):
        if os.path.exists(p):
            return json.load(open(p)), p
    raise FileNotFoundError(f'{wbt}: no registered {what} file ({name} in <world_dir>/registry/ or {os.path.abspath(TRUTH_DIR)})')


def front_axes(wbt):
    d, p = _registered(wbt, 'front_axes')
    out = {}
    for o in d['objects']:
        if o['back_local'] not in ('+x', '-x', '+y', '-y'): raise ValueError(f'{p}: {o["key"]}: bad back_local {o["back_local"]!r}')
        for k in {o['key'], o.get('def'), o.get('name')} - {None}: out[k] = o['back_local']
    return out


def extent_overrides(wbt):
    """{key: dict(w, h=(lo, hi), H)} from <stem>_extent_overrides.json, keyed by DEF with the Webots name as alias. A missing file raises
    FileNotFoundError like the others; whether that is an error for a given world is the caller's: a class that does not require an
    override never calls this (aba_geometry.OVERRIDE_CLASSES)."""
    d, p = _registered(wbt, 'extent_overrides')
    out = {}
    for o in d['objects']:
        h = o['h']; v = dict(w=float(o['w']), h=(float(h[0]), float(h[-1])), H=float(o['H']))
        for k in {o['key'], o.get('def'), o.get('name')} - {None}: out[k] = v
    return out


def yaw_symmetry(wbt):
    d, _ = _registered(wbt, 'yaw_symmetry')
    return {k: float(v) for k, v in d['objects'].items()}


def back_local_vector(axis):
    return {'+x': (1.0, 0.0), '-x': (-1.0, 0.0), '+y': (0.0, 1.0), '-y': (0.0, -1.0)}[axis]


if __name__ == '__main__':
    import sys
    w = sys.argv[1] if len(sys.argv) > 1 else None
    if w is None:
        import wbt_rooms as W; w = W.WBT
    print('world', w, '| gt json', gt_json_path(w))
    for k, P in rooms(w).items(): print(f'  {k}: {len(P)} vertices')
    for k, v in doors(w).items(): print(f'  {k}: {v}')
    print('  front axes:', len(front_axes(w)), 'keys | yaw symmetry:', yaw_symmetry(w))
