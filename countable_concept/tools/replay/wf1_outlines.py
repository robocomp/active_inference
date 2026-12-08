#!/usr/bin/env python3
# WF1 round 1 (review I1): S01–S12 first-visit dumps carry NO room outline (recorded before CW1 staged it). This writes, per dump, the
# wbt room outline of the visit in the dump's published room frame (aba_geometry.Frames at the visit's t_out, the transform
# first_visit_nees.py maps the truth with), one "x y" per line, for `replay --outline FILE` (COUNTERFACTUAL: the world's outline
# stands in for the room_concept outline the live agent would have staged). Run: python3 -I wf1_outlines.py OUT_DIR [CROSSING_DIR]
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'room_concept', 'estimation_scripts', 'scripts'))
import first_visit_nees as F, aba_geometry as G
# the tour runs (S01–S12): argv[2], else the scorer's own default location
CROSS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(F.__file__), '..', 'crossing')
OUT = sys.argv[1]
polys = G.room_polygons(F.DEFAULT_WBT)
cap = {}
orig = F.R.match_node_to_truth
def patched(run, rows, S, T):
    m = orig(run, rows, S, T); cap['T'] = T; cap['m'] = m; cap['S'] = S; return m
F.R.match_node_to_truth = patched
n = 0
def runner(dump, replay_bin, cache):
    global n
    T, m = cap['T'], cap['m']; fr = m['frames']; t_out = cap['S']['A1']['t_dwell1_ms']
    P = polys[T['room_poly']]
    with open(os.path.join(OUT, os.path.basename(str(dump))[:-4] + '.txt'), 'w') as f:
        for x, y in P:
            px, py, _ = fr.world_to_pub(float(x), float(y), 0.0, t_out)
            f.write(f'{px:.6f} {py:.6f}\n')
    n += 1
    return [], 1, 'outline only'
for i in range(1, 13):
    F.score_tour(f'{CROSS}/g1x_tour_S{i:02d}', F.DEFAULT_WBT, 'none', '/tmp/none', False,
                 {'nightstand', 'bed', 'toilet', 'refrigerator', 'chair'}, runner=runner, counterfactual=True, say=lambda *a, **k: None)
print('outlines written:', n)
