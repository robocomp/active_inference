#!/usr/bin/env python3
"""OC1 part A (IN-SAMPLE): S01..S12 COUNTERFACTUAL first-visit replay, the wall-parallel term as is vs wall_parallel_precision = 0.

Usage (python3 -I): 2026-12-04-parallel-term-check.py WRAP_ON WRAP_OFF CACHE_DIR
  WRAP_ON / WRAP_OFF: replay wrappers (the CB1 round-1 protocol: --allow-defaults --placement common/concept_manifest --rebirth
  cb1/rebirth_r1.txt). WRAP_OFF sets the seed's params.wall_parallel_precision = 0 — the accumulate_wall_prior guard skips the term;
  nothing else changes. Both are the HEAD (f595d067) engine.
Uses first_visit_nees.score_tour / summarise unchanged (the registered statistic and the scorer's own aggregation), and adds, from
the per-visit records, the signed yaw error (e[5], estimate − truth, rad) mean / rms per class and the listed visits.
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', '..', 'room_concept', 'estimation_scripts', 'scripts')))
import first_visit_nees as F

CROSS = '/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing'
TOURS = [f'{CROSS}/g1x_tour_S{i:02d}' for i in range(1, 13)]
CLASSES = ('nightstand', 'bed', 'toilet', 'refrigerator', 'chair')
LIST = ('chair_9', 'chair_26', 'chair_59', 'chair_70', 'nightstand_6')


def run(wrap, cache, yaw_var, draw):
    recs = []
    for t in TOURS:
        recs += F.score_tour(t, F.DEFAULT_WBT, wrap, cache, False, set(CLASSES), counterfactual=True, yaw_var=yaw_var, draw=draw,
                             say=lambda *a, **k: None)
    return recs


def main(argv):
    wrap_on, wrap_off, cache = argv[0], argv[1], argv[2]
    out = {}
    for name, wrap in (('on', wrap_on), ('off', wrap_off)):
        for yv, dr in (('within', 'last'), ('reported', 'last'), ('within', 'birth')):
            out[(name, yv, dr)] = run(wrap, os.path.join(cache, name), yv, dr)
    print('IN-SAMPLE (S01..S12, COUNTERFACTUAL replay; not the registered grade). on = HEAD f595d067, off = wall_parallel_precision 0')
    print(f"{'class':13s} {'term':4s} {'n':>3s} {'NEES reg':>9s} {'NEES rep':>9s} {'NEES birth':>10s} {'yaw e2/P':>9s} {'yaw e mean':>11s} {'yaw e rms':>10s} {'band':>15s}")
    for c in CLASSES:
        for name in ('on', 'off'):
            s_w = F.summarise(out[(name, 'within', 'last')], c)
            s_r = F.summarise(out[(name, 'reported', 'last')], c)
            s_b = F.summarise(out[(name, 'within', 'birth')], c)
            ok = [r for r in out[(name, 'within', 'last')] if r['cls'] == c and r['status'] == 'ok']
            ey = [r['e'][5] for r in ok]
            m = sum(ey) / len(ey) if ey else math.nan
            rms = math.sqrt(sum(x * x for x in ey) / len(ey)) if ey else math.nan
            lo, hi = F.pass_band(s_w['graded']) if s_w['graded'] else (math.nan, math.nan)
            print(f"{c:13s} {name:4s} {s_w['graded']:3d} {s_w['mean']:9.3f} {s_r['mean']:9.3f} {s_b['mean']:10.3f} {s_w['perdof'][5]:9.3f} "
                  f"{math.degrees(m):+10.3f}d {math.degrees(rms):9.3f}d  [{lo:.3f}, {hi:.3f}]")
    print('per-DOF e^2/P (registered draw):')
    for c in CLASSES:
        for name in ('on', 'off'):
            s = F.summarise(out[(name, 'within', 'last')], c)
            print(f"  {c:13s} {name:4s} " + '  '.join(f'{d} {v:.3f}' for d, v in zip(F.DOFS, s['perdof'])))
    print('listed visits: NEES/DOF registered / reported / birth, yaw error (deg), yaw e2/P')
    for v in LIST:
        for name in ('on', 'off'):
            row = []
            for key in (('within', 'last'), ('reported', 'last'), ('within', 'birth')):
                r = [r for r in out[(name,) + key] if r.get('node') == v and r['status'] == 'ok']
                row.append(f"{r[0]['nees']:.3f}" if r else 'n/a')
            r = [r for r in out[(name, 'within', 'last')] if r.get('node') == v and r['status'] == 'ok']
            extra = f"  yaw err {math.degrees(r[0]['e'][5]):+8.2f}d  e2/P {r[0]['perdof'][5]:.3f}" if r else ''
            print(f"  {v:13s} {name:4s} {' / '.join(row)}{extra}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
