"""Scores the multi-view run with the rules fixed in the spec (section 5). usage: score.py OUT_DIR"""
import csv, glob, math, sys, collections
R = collections.defaultdict(dict)
for f in glob.glob(sys.argv[1] + '/part_*.csv'):
    for r in csv.DictReader(open(f)):
        R[(r['shape'], r['place'], r['view'], r['mask'], int(r['sofa']))][(r['est'], int(r['look']))] = {k: float(v) for k, v in r.items() if k not in ('shape', 'place', 'view', 'mask', 'est')}
LAST = {'V1': 0, 'V3': 2, 'V5': 4, 'V8': 7}
conds = sorted({k[:4] for k in R}); PRIOR = {'w': 1.95, 'd': .92}
def errs(run, est, look):
    t, e = run[('truth', -1)], run[(est, look)]
    return {'w': abs(e['w'] - t['w']), 'd': abs(e['d'] - t['d']), 'c': math.hypot(e['cx'] - t['cx'], e['cy'] - t['cy'])}
def inside(run, est, look):
    t, e = run[('truth', -1)], run[(est, look)]; x, y = e['cx'] - t['cx'], e['cy'] - t['cy']
    det = e['cxx'] * e['cyy'] - e['cxy'] ** 2; m = (e['cyy'] * x * x - 2 * e['cxy'] * x * y + e['cxx'] * y * y) / det if det > 0 else math.inf
    return {'w': abs(e['w'] - t['w']) <= 2 * e['sw'], 'd': abs(e['d'] - t['d']) <= 2 * e['sd'], 'c': m <= 6.18}   # 95.45 % of a 2-D normal
print('cell: nearer than the prior /20 , truth inside 2 sd /20 , mean error cm.  * = good (>=16 and >=17; the reference has no sd: first only)')
for est in ('engine', 'engine_cam', 'box', 'reference'):
    print('\n==', est)
    for c in conds:
        if c[3] == 'BAD': continue
        runs = [R[c + (i,)] for i in range(20) if c + (i,) in R]; L = 0 if est == 'reference' else LAST[c[2]]; row = []
        for q in 'wdc':
            near = ins = 0; tot = 0.
            for r in runs:
                e = errs(r, est, L)[q]; b = errs(r, 'birth_cam' if est == 'engine_cam' else 'birth', -1)['c'] if q == 'c' else abs(PRIOR[q] - r[('truth', -1)][q])
                near += e < b; tot += e; ins += est != 'reference' and inside(r, est, L)[q]
            good = near >= 16 and (est == 'reference' or ins >= 17)
            row.append(f"{q} {near:2d},{'--' if est == 'reference' else format(ins, '2d')},{100 * tot / len(runs):5.1f}{'*' if good else ' '}")
        turned = '' if est in ('box', 'reference') else ' yaw>10deg: %d' % sum(abs(math.remainder(r[(est, L)]['yaw'] - r[('truth', -1)]['yaw'], 2 * math.pi)) > math.radians(10) for r in runs)
        print(f"{' '.join(c):22s} n={len(runs)} | " + ' | '.join(row) + ' |' + turned)
print('\n== more views help: V5 error below V1 (of 20; needs >=16)')
for est in ('engine', 'engine_cam', 'box'):
    for c in conds:
        if c[2] != 'V5' or c[3] == 'BAD': continue
        n = {q: sum(errs(R[c + (i,)], est, 4)[q] < errs(R[(c[0], c[1], 'V1', c[3], i)], est, 0)[q] for i in range(20)) for q in 'wdc'}; print(f'{est:10s}', ' '.join(c), n)
print('\n== bad last look: sofas where w, d, cx, cy all move <= 1 sd; largest move in sd; largest move in m')
for est in ('engine', 'engine_cam', 'box'):
    for c in conds:
        if c[3] != 'BAD': continue
        ok, ms, mm = 0, 0., 0.
        for i in range(20):
            a, b = R[c + (i,)][(est, 3)], R[c + (i,)][(est, 4)]
            s = [abs(a[k] - b[k]) / v for k, v in (('w', a['sw']), ('d', a['sd']), ('cx', math.sqrt(a['cxx'])), ('cy', math.sqrt(a['cyy'])))]
            ok += max(s) <= 1; ms = max(ms, *s); mm = max(mm, *(abs(a[k] - b[k]) for k in ('w', 'd', 'cx', 'cy')))
        print(f'{est:10s}', ' '.join(c), ok, f'{ms:.1f} sd {mm:.2f} m')
