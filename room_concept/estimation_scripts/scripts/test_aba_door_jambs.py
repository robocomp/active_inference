#!/usr/bin/env python3
"""A5 (auro ruling 2026-12-06): a standpoint's disc must clear the door jambs by the controller's turn-in-place radius.
python3 -I test_aba_door_jambs.py
Synthetic world written to a temp dir (<stem>_gt.json: one 4 x 4 room, one door of width 1 on the wall line y = 0.3, i.e. the room polygon is
drawn 0.3 m OUTSIDE the wall line, as when a sealed polygon traces the door frame's outer face). Every expected number is plain
distance arithmetic on those coordinates, not the code under test's output."""
import json, math, os, sys, tempfile

import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aba_geometry as G

FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {detail}' if detail else ''))
    if not ok: FAILS.append(name)


def main():
    # 1. the radius is the controller's: 0.3252 (robot_footprint circumscribed) + 0.05 (FootprintSafetyMarginM default), not the route margin's 0.10
    m, src = G.footprint_safety_margin()
    check('turn radius = 0.3252 + FootprintSafetyMarginM (0.05, controller_runtime_types.h:73)', abs(G.turn_radius() - 0.3752) < 1e-9 and m == 0.05 and src.endswith('controller_runtime_types.h:73'), f'{G.turn_radius()} {src}')
    check('it is smaller than the room/furniture radius 0.3252 + RouteSafetyMargin', G.turn_radius() < G.ROBOT_CIRCUMSCRIBED_M + G.route_safety_margin())
    with tempfile.TemporaryDirectory() as t:
        gt = dict(rooms={'room_a': dict(polygon_world=[[0, 0], [4, 0], [4, 4], [0, 4]])},
                  doors={'DOOR_X': dict(pose_xy=[2.0, 0.3], width=1.0)})
        json.dump(gt, open(os.path.join(t, 'syn_gt.json'), 'w'))
        wbt = os.path.join(t, 'syn.wbt'); open(wbt, 'w').write('#VRML_SIM R2025a utf8\n')
        polys = G.room_polygons(wbt)
        room = Polygon(polys['room_a'])
        jambs = G.door_jambs(wbt, polys, room)
        # 2. two jambs, on the wall line y = 0.3, at x = 1.5 and 2.5 (the door centre +- width/2), running outward along the wall
        ends = sorted((round(j.coords[0][0], 9), round(j.coords[0][1], 9)) for j in jambs)
        check('two jambs at the opening edges (1.5, 0.3) and (2.5, 0.3), wall direction from the polygon edge', ends == [(1.5, 0.3), (2.5, 0.3)], str(ends))
        r = G.ROBOT_CIRCUMSCRIBED_M + G.route_safety_margin(); rt = G.turn_radius()
        inner = room.buffer(-r)
        # 3. the standpoint (1.5, 0.65): 0.65 m from the polygon edge y = 0 (>= r = 0.4252: the OLD rule accepts) and 0.35 m from the jamb
        #    (1.5, 0.3) (< 0.3752: the body turning in place would touch the wall end) -> the new rule rejects
        p = (1.5, 0.65)
        check('geometry: edge distance 0.65 >= r, jamb distance 0.35 < turn radius', 0.65 >= r and 0.35 < rt)
        old = G.standpoint_clearance(p, room, inner, [], [], r, rt)
        new = G.standpoint_clearance(p, room, inner, [], jambs, r, rt)
        check('old rule (no jambs) accepts it', old >= 0, f'{old}')
        check('new rule rejects it', new == -1.0, f'{new}')
        # 4. 0.40 m from the jamb (>= 0.3752): both accept, and the clearance is unchanged by the jamb test
        q = (1.5, 0.70)
        check('a standpoint 0.40 m from the jamb is still accepted, same clearance', G.standpoint_clearance(q, room, inner, [], jambs, r, rt) == G.standpoint_clearance(q, room, inner, [], [], r, rt) >= 0)
        # 5. a point level with the opening centre, 0.5 m beyond the wall line, is >= 0.5 from both jambs: accepted
        c = (2.0, 0.8)
        check('in front of the opening centre (0.5 from either jamb) accepted', G.standpoint_clearance(c, room, inner, [], jambs, r, rt) >= 0)
        # 6. a door of ANOTHER room (far from this polygon) contributes no jamb
        gt['doors']['DOOR_FAR'] = dict(pose_xy=[20.0, 20.0], width=1.0)
        json.dump(gt, open(os.path.join(t, 'syn_gt.json'), 'w'))
        check('a door more than 0.5 m from the room adds no jamb', len(G.door_jambs(wbt, polys, room)) == 2)
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
