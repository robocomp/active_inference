#!/usr/bin/env python3
"""A6 (proposed 2026-12-08, awaits auro): a standpoint's disc must hold the controller's RASTERISED turn-in-place test wherever the
robot arrives, i.e. r_stand = turn_reach() + the goal tolerance; the chair rule ranks on sight lines through ANY footprint.
python3 -I test_aba_turn_gate.py
Expected numbers are plain geometry on synthetic inputs, except check 4, which pins the value the controller's OWN C++
(common/robot_footprint RobotFootprint::cell_offsets_yaw, compiled into a harness on 2026-12-08) gave for the live config: if the
hull, margin, cell or heading count changes, re-measure rather than edit the number."""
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
    # 1. the rasteriser, on a 0.1 x 0.1 square centred on the robot, margin 0, cell 0.1, yaw = 90 deg (no rotation in the body
    #    frame): the square [-0.05, 0.05]^2 holds the corner (0, 0) of the four cells around the origin and nothing else
    sq = [(-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05)]
    got = sorted(G.cell_offsets_yaw(sq, 0.0, 0.1, math.pi / 2))
    check('cell_offsets_yaw: a 0.1 m square covers the 4 cells sharing the origin corner', got == [(-1, -1), (-1, 0), (0, -1), (0, 0)], str(got))
    # 2. a margin grows it: 0.06 m pushes the square's edges to +-0.11, past the first ring's far corners at +-0.1
    got = G.cell_offsets_yaw(sq, 0.06, 0.1, math.pi / 2)
    check('the margin grows the covered set (16 cells at +-0.11 with cell 0.1)', len(got) == 16, str(len(got)))
    # 3. bounds: the reach is at least the margined circumscribed radius and at most that plus two cell diagonals (the robot's own
    #    cell + a clipped footprint cell)
    hull = G._controller_hull(); m = G.footprint_safety_margin()[0]; cs = G._controller_cell_size()
    rc = max(math.hypot(x, y) for x, y in hull) + m
    reach = G.turn_reach()
    check('circumscribed + margin <= turn_reach <= that + 2 cell diagonals', rc <= reach <= rc + 2 * cs * math.sqrt(2), f'{rc:.4f} {reach:.4f}')
    # 4. the controller's own C++ on the live config (Shadow hull, FootprintSafetyMarginM 0.05, Planner.CellSize 0.06, 8 headings)
    check('turn_reach == the controller C++ harness 0.5144 m (live config)', abs(reach - 0.5144) < 5e-4 and cs == 0.06 and m == 0.05, f'{reach:.4f}')
    r_stand, parts = G.standpoint_radius()
    check('standpoint disc = turn_reach + goal tolerance 0.25', abs(r_stand - (reach + 0.25)) < 1e-9 and parts['goal_tol'] == 0.25, f'{r_stand:.4f}')
    # 5. the gate on a synthetic room: 6 x 6 room, a 1 x 1 box at (3, 3); a standpoint is feasible iff its distance to the box
    #    and to the walls is at least r_stand (plain distances: the box face is at x = 3.5)
    room = Polygon([(0, 0), (6, 0), (6, 6), (0, 6)])
    box = Polygon([(2.5, 2.5), (3.5, 2.5), (3.5, 3.5), (2.5, 3.5)])
    inner = room.buffer(-r_stand)
    near = (3.5 + r_stand - 0.05, 3.0); far = (3.5 + r_stand + 0.05, 3.0)
    cl = lambda p: G.standpoint_clearance(p, room, inner, [('box', box)], [], r_stand, r_stand)
    check('a standpoint 5 cm inside the disc of the box is infeasible', cl(near) < 0, f'{cl(near):.4f}')
    check('one 5 cm outside it is feasible, clearance 0.05', abs(cl(far) - 0.05) < 1e-9, f'{cl(far):.4f}')
    check('the old drive disc (0.4252) would have passed the near one: the gate is what changed', G.standpoint_clearance(
        near, room, room.buffer(-0.4252), [('box', box)], [], 0.4252, G.turn_radius()) >= 0)
    # 6. the chair rule ranks on the ANY-footprint term: chair X has no table in view but other chairs in every sight line,
    #    chair Y the reverse; with the any-footprint term Y (0.2) beats X (1.0); on the table term alone X would win
    rows = {'CHAIR_X': dict(A=(0.0, 1.0), B=(0.0, 1.0)), 'CHAIR_Y': dict(A=(0.2, 0.2), B=(0.2, 0.2))}
    saved = (G.plan, G.table_occlusion, G.CHAIR_DEFS)
    try:
        G.CHAIR_DEFS = ('CHAIR_X', 'CHAIR_Y')
        G.plan = lambda wbt, d: dict(feasible=True, moved_m=0.0, truth=dict(room_poly='r', origin=(0, 0, 0, 0.0), name=d))
        G.table_occlusion = lambda p, wbt: rows[p['truth']['name']]
        _, pick = G.choose_chair('unused.wbt')
    finally:
        G.plan, G.table_occlusion, G.CHAIR_DEFS = saved
    check('choose_chair ranks on sight lines through any footprint', pick == 'CHAIR_Y', str(pick))
    print(f'{len(FAILS)} failed' if FAILS else 'all passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
