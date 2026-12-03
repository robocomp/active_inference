#!/usr/bin/env python3
"""PD1 (2026-12-03): where the non-yaw NEES excess and the unmatched visits come from (nightstand, bed, toilet). Offline, measurement only.
    python3 -I 2026-12-03-perdof-breakdown.py [--tours DIR] [--base-cache DIR] [--after-cache DIR]
Reuses the registered scorer (first_visit_nees.score_tour: same visits, rows, replay, frame fit) with an injected runner that reads the
scorer's CACHE instead of running a binary (the worktree replay binary was rebuilt by CW1, so the scorer's bit-identity gate rejects
fresh runs at HEAD; same device as 2026-11-27-yaw-check.py). BASE = the cache of the binary that scored g1x_tour_nees.txt (HEAD 9dfbf82d,
--theta-cov, every row dth_live = dP_live = 0). AFTER = the cache WD1 round 1 wrote for its replay (ee372a16, the 2-D wall latent;
--counterfactual, so no bit-identity). AFTER is optional: skipped when its cache directory is absent.
Python float()/int() only (no locale)."""
import math, os, sys, csv
from pathlib import Path
import numpy as np

SCR = '/home/pbustos/robocomp/components/active_inference.worktrees/shared-engine/room_concept/estimation_scripts/scripts'
sys.path.insert(0, SCR)
import first_visit_nees as F
R, G = F.R, F.G
TOURS = '/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing'
BASE_CACHE = os.path.expanduser('~/.cache/first_visit_nees')
AFTER_CACHE = ('/tmp/claude-1000/-home-pbustos-robocomp-components-active-inference-chair-concept/'
               '4f658c0f-b2ab-436b-8611-7d4e8ef6597a/scratchpad/wd1/cache_after')
CLASSES = ('nightstand', 'bed', 'toilet')
DOFS = F.DOFS
PRIOR = {  # class priors as written in common/concept_manifest/<cls>.concept.toml (measured on these very Webots models)
    'bed': dict(w=1.75, h=2.10, H=0.65), 'nightstand': dict(w=0.51, h=0.51, H=0.62), 'toilet': None}


def make_runner(gate):
    """runner(dump, replay_bin, cache) -> (rows, rc, err): the oldest cached csv of this dump with exit 0 and the S_i_j columns; with gate
    also every row dth_live = dP_live = 0 (the scorer's own bit-identity gate, applied to the whole file)."""
    def runner(dump, replay_bin, cache):
        stem = Path(dump).stem; best = None
        for c in sorted(Path(cache).glob(f'{stem}_*.csv')):
            rcp = c.with_suffix('.rc')
            if not rcp.exists() or int(rcp.read_text()) != 0: continue
            with open(c) as fh: rows = list(csv.DictReader(fh))
            if not rows or 'S_0_0' not in rows[0]: continue
            if gate:
                try:
                    if any(float(r['dth_live']) != 0.0 or float(r['dP_live']) != 0.0 for r in rows): continue
                except (TypeError, ValueError): continue
            if best is None or c.stat().st_mtime < best[0]: best = (c.stat().st_mtime, rows)
        return ([], 1, 'no cached replay') if best is None else (best[1], 0, '')
    return runner


def full_visit(run, rec, runner, cache, wbt):
    """(e, Pg, est, truth_pub, T, frames) of an 'ok' record, recomputed as score_tour did (asserted equal to rec['e'])."""
    cr, legacy = F.class_rows(run, rec['cls'])
    ups = R.updates(cr, rec['node']); inside = [u for u in ups if u['t'] <= rec['t_out']]; k = len(inside) - 1
    rr, rc, _ = runner(F.dump_for(run, rec['node'])[0], None, cache)
    row = rr[k]; P = F.cov_from_row(row); est = [float(row[c]) for c in DOFS]; sig = [math.sqrt(P[i, i]) for i in range(6)]
    T = G.object_truth(wbt, rec['key'])
    m = R.match_node_to_truth(run, cr, {'A1': {'t_claim_ms': rec['t_in'], 't_dwell1_ms': rec['t_out']}, 'A2': {'t_dwell1_ms': rec['t_out']}}, T)
    truth_pub = m['frames'].world_to_pub(T['cx'], T['cy'], T['yaw_theta_world'], rec['t_out'])
    e, Pg = F.graded_error_full(est, sig, P, T, truth_pub)
    assert np.allclose(e, rec['e'], atol=1e-9), (rec['key'], e, rec['e'])
    return np.asarray(e), Pg, np.asarray(est), truth_pub, T


def decompose(e, P):
    """Per-DOF attributions of the full-P NEES q = e' P^-1 e (the sum over DOF is q in each):
       marg  e_k^2 / P_kk                      (the registered per-DOF statistic; does NOT sum to q)
       sym   e_k (P^-1 e)_k                    (order-free; each cross-term shared equally; can be negative)
       chol  z_k^2, z = L^-1 e, L L' = P       (sequential conditionals in the order cx cy H w h yaw: yaw is last = yaw GIVEN the rest)
       cholY the same with yaw FIRST (yaw marginal, the others conditioned on it)"""
    e = np.asarray(e, float); P = np.asarray(P, float)
    marg = e ** 2 / np.diag(P)
    sym = e * np.linalg.solve(P, e)
    z = np.linalg.solve(np.linalg.cholesky(P), e); chol = z ** 2
    o = [5, 0, 1, 2, 3, 4]; zY = np.linalg.solve(np.linalg.cholesky(P[np.ix_(o, o)]), e[o]); cholY = np.zeros(6); cholY[o] = zY ** 2
    return dict(marg=marg, sym=sym, chol=chol, cholY=cholY, q=float(e @ np.linalg.solve(P, e)))


def gather(runner, cache, counterfactual, tours, wbt):
    recs, vis = [], []
    for k in range(1, 13):
        run = R.run_path(f'{tours}/g1x_tour_S{k:02d}')
        rs = F.score_tour(run, wbt, None, cache, only=set(CLASSES), runner=runner, counterfactual=counterfactual, say=lambda *a: None)
        for r in rs:
            r['tour'] = f'S{k:02d}'; r['runp'] = run; recs.append(r)
            if r['status'] != 'ok': continue
            e, Pg, est, tp, T = full_visit(run, r, runner, cache, wbt)
            d = decompose(e, Pg)
            assert abs(d['q'] / 6 - r['nees']) < 1e-9 * max(1, r['nees']), (r['key'], d['q'] / 6, r['nees'])
            # error in the object's own axes: local x = along the wall, local y = toward the back (theta convention: back = (-sin th, cos th))
            th = tp[2]; ux = np.array([math.cos(th), math.sin(th)]); uy = np.array([-math.sin(th), math.cos(th)])
            r.update(dec=d, e=e, P=Pg, est=est, truth=np.asarray(tp), T=T, sig=np.sqrt(np.diag(Pg)),
                     e_along=float(e[:2] @ ux), e_back=float(e[:2] @ uy)); vis.append(r)
    return recs, vis


def md(rows, head):
    print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
    for r in rows: print('| ' + ' | '.join(str(x) for x in r) + ' |')


def f(x, n=2): return f'{x:.{n}f}'


def q1(vis, tag):
    print(f'\n### Q1 [{tag}, IN-SAMPLE] per-DOF decomposition of the first-visit NEES, class means (n graded visits)\n')
    rows = []
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]; n = len(vs)
        if not n: continue
        lo, hi = F.pass_band(n)
        q = np.mean([v['dec']['q'] / 6 for v in vs])
        for name in ('marg', 'sym', 'chol', 'cholY'):
            m = np.mean([v['dec'][name] for v in vs], 0)
            rows.append([c, n, f'[{lo:.3f}, {hi:.3f}]', f(q, 3), name, *[f(x) for x in m],
                         f(m.sum() / 6, 3) if name != 'marg' else '(not additive)'])
    md(rows, ['class', 'n', 'band', 'NEES/DOF', 'attribution', *DOFS, 'sum/6'])
    print('\nattributions: marg = e_k^2/P_kk (registered per-DOF); sym = e_k (P^-1 e)_k (order-free, cross-terms shared equally, sums to the '
          'NEES); chol = Cholesky order cx cy H w h yaw (yaw = conditional on the other five); cholY = yaw first (yaw = marginal, '
          'the rest conditional on it).')


def pervisit(vis, tag):
    print(f'\n### per visit [{tag}, IN-SAMPLE]: NEES/DOF and the order-free per-DOF terms (sym), plus marginal yaw e^2/P\n')
    rows = []
    for v in sorted(vis, key=lambda v: (v['cls'], v['tour'], v['key'])):
        d = v['dec']
        rows.append([v['cls'], v['tour'], v['key'], v['node'], f(d['q'] / 6, 2), *[f(x, 1) for x in d['sym']], f(d['marg'][5], 1)])
    md(rows, ['class', 'tour', 'instance', 'node', 'NEES/DOF', *[f'a_{d}' for d in DOFS], 'yaw e^2/P'])


def q2(vis, tag):
    print(f'\n### Q2 [{tag}, IN-SAMPLE] signed error per DOF per instance: bias or spread (e = estimate - truth, published frame)\n')
    rows = []
    for c in CLASSES:
        for key in sorted({v['key'] for v in vis if v['cls'] == c}):
            vs = [v for v in vis if v['key'] == key]; n = len(vs)
            E = np.array([v['e'] for v in vs]); S = np.array([v['sig'] for v in vs])
            for k in range(5):
                if c == 'bed' and k == 4 and False: pass
                e = E[:, k]; rs = math.sqrt(np.mean(S[:, k] ** 2)); mu = float(e.mean()); sd = float(e.std(ddof=1)) if n > 1 else float('nan')
                t = mu / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float('nan')
                z2 = e ** 2 / S[:, k] ** 2
                rows.append([key, n, DOFS[k], f(float(np.mean(z2))), f(float(np.median(z2))), f(float(z2.max() / z2.sum()), 2), f(mu * 100, 1), f(sd * 100, 1), f(rs * 100, 1),
                             f(math.sqrt(np.mean(e ** 2)) / rs), f(mu / rs), f(sd / rs), f(t, 1), f'{int((e > 0).sum())}/{int((e < 0).sum())}'])
    md(rows, ['instance', 'n', 'DOF', 'mean e^2/P_kk', 'median e^2/P_kk', 'largest visit share of sum', 'mean e cm', 'sd e cm', 'rms sigma cm', 'rms(e)/rms(sigma)', 'mean e / rms sigma (bias)',
              'sd e / rms sigma (spread)', 't of the mean', '+/-'])
    print('\n(units: cm; for cx, cy that is the published frame; H, w, h metres*100.)')
    print(f'\n#### [{tag}] cx, cy error in the object axes (along = local x along the wall, back = toward the wall behind it), cm\n')
    rows = []
    for key in sorted({v['key'] for v in vis}):
        vs = [v for v in vis if v['key'] == key]; ea = np.array([v['e_along'] for v in vs]) * 100; eb = np.array([v['e_back'] for v in vs]) * 100
        sa = np.array([math.sqrt(v['P'][0, 0] + v['P'][1, 1]) / math.sqrt(2) for v in vs]) * 100
        rows.append([key, len(vs), f(ea.mean(), 1), f(ea.std(ddof=1) if len(vs) > 1 else float('nan'), 1), f(eb.mean(), 1),
                     f(eb.std(ddof=1) if len(vs) > 1 else float('nan'), 1), f(np.sqrt((sa ** 2).mean()), 1)])
    md(rows, ['instance', 'n', 'mean e_along', 'sd e_along', 'mean e_back', 'sd e_back', 'rms sigma_xy (isotropic mean)'])
    print(f'\n#### [{tag}] sizes: estimate against truth against the class prior (m)\n')
    rows = []
    for key in sorted({v['key'] for v in vis}):
        vs = [v for v in vis if v['key'] == key]; c = vs[0]['cls']; T = vs[0]['T']; est = np.array([v['est'] for v in vs])
        pr = PRIOR.get(c) or {}
        h0, h1 = T['h']
        rows.append([key, len(vs), f"{f(T['H'], 3)} / {f(est[:, 2].mean(), 3)} / {pr.get('H', '-')}",
                     f"{f(T['w'], 3)} / {f(est[:, 3].mean(), 3)} / {pr.get('w', '-')}",
                     f"[{f(h0, 3)}, {f(h1, 3)}] / {f(est[:, 4].mean(), 3)} / {pr.get('h', '-')}"])
    md(rows, ['instance', 'n', 'H truth / est / prior', 'w truth / est / prior', 'h truth (interval) / est / prior'])


def q3(vis, tag):
    print(f'\n### Q3 [{tag}, IN-SAMPLE] counterfactual ceiling (arithmetic on the order-free terms, no engine change)\n')
    print('Each term a_k = e_k (P^-1 e)_k; "term -> 1" replaces a_k by 1 in every visit (what a calibrated model gives in expectation), the NEES/DOF is '
          '(sum a - sum replaced + #replaced)/6, averaged over visits. Greedy order = largest class-mean excess first.\n')
    rows = []
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]; n = len(vs)
        if not n: continue
        lo, hi = F.pass_band(n)
        A = np.array([v['dec']['sym'] for v in vs]); cur = A.copy(); base = cur.sum(1).mean() / 6
        steps = [('as measured', base)]
        order = list(np.argsort(-(A.mean(0) - 1))); done = []
        cur2 = A.copy(); cur2[:, 5] = 1.0; steps.append(('yaw -> 1', cur2.sum(1).mean() / 6)); done.append(5)
        for k in range(5):  # each other DOF alone, after yaw
            cc = cur2.copy(); cc[:, k] = 1.0; steps.append((f'yaw + {DOFS[k]} -> 1', cc.sum(1).mean() / 6))
        cum = A.copy(); names = []
        for k in order:
            cum[:, k] = 1.0; names.append(DOFS[k]); m = cum.sum(1).mean() / 6
            steps.append((f'cumulative greedy: {"+".join(names)} -> 1', m))
        for s, m in steps: rows.append([c, n, f'[{lo:.3f}, {hi:.3f}]', s, f(m, 3), 'IN BAND' if lo <= m <= hi else ('above' if m > hi else 'below')])
    md(rows, ['class', 'n', 'band', 'counterfactual', 'mean NEES/DOF', 'vs band'])
    print('\nSame with the Cholesky terms, yaw LAST (yaw conditional on the other five replaced by 1; the others as measured):\n')
    rows = []
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]; n = len(vs)
        if not n: continue
        lo, hi = F.pass_band(n); Z = np.array([v['dec']['chol'] for v in vs]); Z2 = Z.copy(); Z2[:, 5] = 1.0
        rows.append([c, n, f'[{lo:.3f}, {hi:.3f}]', f(Z.sum(1).mean() / 6, 3), f(Z2.sum(1).mean() / 6, 3), f(Z[:, :5].sum(1).mean() / 6 + 1 / 6 * 0, 3)])
    md(rows, ['class', 'n', 'band', 'as measured', 'yaw|rest -> 1', 'the five non-yaw terms alone /6 (yaw dropped)'])


def log_evidence(run, cls, t_in, t_out, truth_xy, rad=0.6):
    """The class agent's own console log (logs/<cls>_concept.log; its tracker line is written every ~3 s, so these are SAMPLES, not frames):
    inside the stay [t_in, t_out] (epoch ms), the number of tracker samples, those with >= 1 countable detection anywhere, the detection
    samples whose xy lies within `rad` m of the truth (published frame ~ the log's room frame), the 'births HELD' notices, and the births
    reported."""
    import re
    p = Path(run) / 'logs' / f'{cls}_concept.log'
    if not p.exists(): return None
    samp = anyd = near = held = births = 0
    for ln in open(p, errors='replace'):
        m = re.match(r'(\d+\.\d+) ', ln)
        if not m: continue
        t = float(m.group(1)) * 1000
        if not (t_in <= t <= t_out): continue
        if '[tracker] instances=' in ln:
            samp += 1; d = int(re.search(r'countable_dets=(\d+)', ln).group(1)); anyd += d > 0; births += int(re.search(r'births=(\d+)', ln).group(1))
        mm = re.search(r'det slice=\d+ xy=\(([-\d.]+),([-\d.]+)\)', ln)
        if mm and math.hypot(float(mm.group(1)) - truth_xy[0], float(mm.group(2)) - truth_xy[1]) < rad: near += 1
        if 'births HELD' in ln: held += 1
    return dict(samples=samp, with_det=anyd, near=near, held=held, births=births)


def q3b(vis, tag):
    print(f'\n### Q3b [{tag}, IN-SAMPLE] bias removed: full-P NEES/DOF with e_k replaced by e_k minus the instance mean of e_k, for the named DOF\n')
    print('This is what the SAME scatter would score if the repeated per-instance offset were zero (an in-sample ceiling, not a fix). Removing a '
          'mean of n visits shrinks the scatter by (n-1)/n by itself, so the number is slightly optimistic (n 8 to 11: 9 to 12 percent on those terms).\n')
    sets = [('none', []), ('H, w', [2, 3]), ('H', [2]), ('w', [3]), ('cx, cy', [0, 1]), ('H, w, cx, cy, h', [0, 1, 2, 3, 4]), ('all five non-yaw', [0, 1, 2, 3, 4])]
    rows = []
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]
        if not vs: continue
        lo, hi = F.pass_band(len(vs)); out = [c, len(vs), f'[{lo:.3f}, {hi:.3f}]']
        for name, ks in sets[:6]:
            tot = []
            for v in vs:
                e = v['e'].copy()
                for k in ks:
                    mu = np.mean([w['e'][k] for w in vs if w['key'] == v['key']]); e[k] -= mu
                tot.append(float(e @ np.linalg.solve(v['P'], e)) / 6)
            out.append(f(np.mean(tot), 3))
        for ks in ([0, 1, 2, 3, 4], [2, 3]):   # bias removed AND the yaw term -> 1 (order-free term of the bias-removed error)
            tot = []
            for v in vs:
                e = v['e'].copy()
                for k in ks:
                    e[k] -= np.mean([w['e'][k] for w in vs if w['key'] == v['key']])
                a = e * np.linalg.solve(v['P'], e); a[5] = 1.0; tot.append(float(a.sum()) / 6)
            out.append(f(np.mean(tot), 3))
        rows.append(out)
    md(rows, ['class', 'n', 'band', *[('bias removed: ' + n if n != 'none' else 'as measured') for n, _ in sets[:6]],
              'bias removed (H, w, cx, cy, h) AND yaw term -> 1', 'bias removed (H, w) AND yaw term -> 1'])


def yawtab(vis, tag):
    print(f'\n### yaw scale [{tag}, IN-SAMPLE]: rms e_yaw against rms sigma_yaw, and the marginal z^2 if YC1\'s measured wall-direction rms were added to sigma_yaw in quadrature\n')
    print('YC1 (2026-11-27, 37 visits): the staged wall edge\'s direction error has rms 0.74 deg in room_3 (nightstand, bed) and 1.00 deg in room_2 (toilet); '
          'those two numbers are taken from that file, not fitted here. Marginal arithmetic only (the cross terms of P are ignored).\n')
    rows = []
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]
        if not vs: continue
        ey = np.degrees([v['e'][5] for v in vs]); sy = np.degrees([v['sig'][5] for v in vs]); w = 1.00 if c == 'toilet' else 0.74
        z2 = np.mean(ey ** 2 / sy ** 2); z2w = np.mean(ey ** 2 / (sy ** 2 + w ** 2)); med = np.median(ey ** 2 / sy ** 2)
        rows.append([c, len(vs), f(math.sqrt(np.mean(ey ** 2))), f(math.sqrt(np.mean(sy ** 2))), f(float(np.mean(ey)), 2), f(z2), f(med), f(w), f(z2w)])
    md(rows, ['class', 'n', 'rms e_yaw deg', 'rms sigma_yaw deg', 'mean e_yaw deg', 'mean e^2/P_yaw', 'median e^2/P_yaw', 'wall rms deg (YC1)', 'mean e^2/(P_yaw + wall^2)'])


def q4b(recs, runner, cache, wbt):
    print('\n### Q4b [BASE] the two "no full P" visits (counted as failures by the registered rule, same as unmatched)\n')
    rows = []
    for r in recs:
        if r['status'] != 'no full P': continue
        run = r['runp']; cr, _ = F.class_rows(run, r['cls']); ups = R.updates(cr, r['node']); inside = [u for u in ups if u['t'] <= r['t_out']]; k = len(inside) - 1
        dump = F.dump_for(run, r['node'])[0]; rr, rc, _ = runner(dump, None, cache)
        cyc = F.update_cycles(run, r['cls'])[r['node']]
        tail = [(u['t'] - r['t_out']) / 1000 for u in ups[len(rr):]]
        ok = all(int(rr[j]['upd']) == j and int(rr[j]['cycle']) == cyc[j] for j in range(min(len(rr), len(cyc))))
        # diagnostic only: the draw found BY CYCLE NUMBER (dump row whose cycle equals the ai2 draw's cycle, gated and lidar_only equal), the one
        # ai2 row the dump lacks being skipped; the scorer's index rule (k-th update = k-th dump row) is NOT met, so this is not the registered grade
        q = None; first_bad = next((j for j in range(min(len(rr), len(cyc))) if int(rr[j]['cycle']) != cyc[j]), None)
        by_cycle = {int(x['cycle']): x for x in rr}
        row = by_cycle.get(cyc[k])
        if row is not None and int(row['gated']) == ups[k]['gated'] and int(row['lidar_only']) == ups[k]['lidar_only']:
            P = F.cov_from_row(row); est = [float(row[c]) for c in DOFS]; T = G.object_truth(wbt, r['key'])
            m = R.match_node_to_truth(run, cr, {'A1': {'t_claim_ms': r['t_in'], 't_dwell1_ms': r['t_out']}, 'A2': {'t_dwell1_ms': r['t_out']}}, T)
            tp = m['frames'].world_to_pub(T['cx'], T['cy'], T['yaw_theta_world'], r['t_out'])
            e, Pg = F.graded_error_full(est, [math.sqrt(P[i, i]) for i in range(6)], P, T, tp); q = float(e @ np.linalg.solve(Pg, e)) / 6
        rows.append([r['tour'], r['key'], r['node'], len(rr), len(ups), k + 1, f'first mismatch at update {first_bad}', f'{rc}',
                     f"{ups[first_bad]['t'] - ups[first_bad - 1]['t']} ms between ai2 rows {first_bad - 1} and {first_bad}" if first_bad else '-', f(q, 3) if q is not None else '-', r['why'][:60]])
    md(rows, ['tour', 'instance', 'node', 'dump rows', 'ai2 updates', 'updates up to the draw', 'dump cycles against ai2 cycles', 'replay rc',
              'time gap of the ai2 pair there', 'NEES/DOF of the draw found by cycle number (diagnostic, not the registered index rule)', 'scorer says'])


def q4(recs, tag, wbt):
    print(f'\n### Q4 [{tag}] unmatched visits (status unmatched; 12 tours x instances of nightstand, bed, toilet)\n')
    rows = []
    for r in recs:
        if r['status'] != 'unmatched': continue
        run = r['runp']; c = r['cls']; cr, _ = F.class_rows(run, c)
        T = G.object_truth(wbt, r['key'])
        m = R.match_node_to_truth(run, cr, {'A1': {'t_claim_ms': r['t_in'], 't_dwell1_ms': r['t_out']}, 'A2': {'t_dwell1_ms': r['t_out']}}, T)
        fr = m['frames']
        info = []
        for node in sorted({d['node'] for d in cr}):
            ups = R.updates(cr, node)
            if not ups: continue
            t0 = ups[0]['t']; inside = [u for u in ups if u['t'] <= r['t_out']]
            d = inside[-1] if inside else ups[-1]
            when = 'in stay' if t0 >= r['t_in'] and inside else ('before stay' if t0 < r['t_in'] else 'AFTER stay')
            if not inside: when = 'born after the stay'
            # distance of the posterior to this truth and to every other instance of the class
            others = {}
            for key2, nm2, c2 in F.instances(wbt):
                if c2 != c: continue
                try: T2 = G.object_truth(wbt, key2)
                except ValueError: continue
                p2 = fr.world_to_pub(T2['cx'], T2['cy'], 0.0, r['t_out'])
                vx, vy = d['sig'][0] ** 2 + fr.rms ** 2, d['sig'][1] ** 2 + fr.rms ** 2
                others[key2] = ((d['est'][0] - p2[0]) ** 2 / vx + (d['est'][1] - p2[1]) ** 2 / vy,
                                math.hypot(d['est'][0] - p2[0], d['est'][1] - p2[1]))
            info.append((node, t0, when, len(inside), others))
        # which instances' visits did each node serve in this tour (matched records)
        matched_to = {x['node']: x['key'] for x in recs if x['tour'] == r['tour'] and x['cls'] == c and x['status'] in ('ok', 'duplicate') and x.get('node')}
        desc = []
        for node, t0, when, nin, others in info:
            od = '; '.join(f"{k} d2 {v[0]:.1f} ({v[1] * 100:.0f} cm)" for k, v in sorted(others.items()))
            desc.append(f"{node} [{when}, {nin} upd in stay, matched to {matched_to.get(node, '-')}] {od}")
        ev = log_evidence(run, c, r['t_in'], r['t_out'], fr.world_to_pub(T['cx'], T['cy'], 0.0, r['t_out'])[:2]) if fr else None
        evs = '-' if ev is None else f"{ev['with_det']}/{ev['samples']} samples with a det, {ev['near']} within 0.6 m of it, births {ev['births']}, HELD {ev['held']}"
        rows.append([r['tour'], r['key'], r['room'], f"{(r['t_out'] - r['t_in']) / 1000:.0f} s", f(r['d2'], 1) if math.isfinite(r['d2']) else 'inf',
                     evs, ' ‖ '.join(desc) if desc else '(no node of the class exists)'])
    md(rows, ['tour', 'instance', 'room', 'stay', 'nearest d2 (gate 9.21)', 'agent log in the stay (3 s samples)', 'every node of the class at the end of the stay: distance of its posterior to each instance'])


def main(argv):
    tours, base_cache, after_cache = TOURS, BASE_CACHE, AFTER_CACHE
    i = 0
    while i < len(argv):
        if argv[i] == '--tours': tours = argv[i + 1]; i += 1
        elif argv[i] == '--base-cache': base_cache = argv[i + 1]; i += 1
        elif argv[i] == '--after-cache': after_cache = argv[i + 1]; i += 1
        i += 1
    wbt = F.DEFAULT_WBT
    recs, vis = gather(make_runner(True), base_cache, False, tours, wbt)
    print('# PD1 raw output (BASE = the batch binary, registered statistic)')
    for c in CLASSES:
        vs = [v for v in vis if v['cls'] == c]
        print(f'{c}: graded {len(vs)}  mean NEES/DOF {np.mean([v["nees"] for v in vs]):.3f}  per-DOF marg ' +
              ' '.join(f'{d} {x:.3f}' for d, x in zip(DOFS, np.mean([v["dec"]["marg"] for v in vs], 0))))
    for c in CLASSES:
        q = sorted((v['nees'] for v in vis if v['cls'] == c), reverse=True)
        print(f'{c}: median NEES/DOF {np.median(q):.3f}; largest three visits {", ".join(f"{x:.2f}" for x in q[:3])} carry {sum(q[:3]) / sum(q):.0%} of the sum')
    q1(vis, 'BASE'); pervisit(vis, 'BASE'); q2(vis, 'BASE'); q3(vis, 'BASE'); q3b(vis, 'BASE'); yawtab(vis, 'BASE'); q4(recs, 'BASE', wbt); q4b(recs, make_runner(True), base_cache, wbt)
    if os.path.isdir(after_cache):
        recs_a, vis_a = gather(make_runner(False), after_cache, True, tours, wbt)
        print('\n\n# AFTER (WD1 round 1 replay, counterfactual replay, in-sample)')
        for c in CLASSES:
            vs = [v for v in vis_a if v['cls'] == c]
            print(f'{c}: graded {len(vs)}  mean NEES/DOF {np.mean([v["nees"] for v in vs]):.3f}')
        q1(vis_a, 'AFTER'); pervisit(vis_a, 'AFTER'); q2(vis_a, 'AFTER'); q3(vis_a, 'AFTER'); q3b(vis_a, 'AFTER'); yawtab(vis_a, 'AFTER')
    else:
        print('\n(AFTER cache absent: skipped)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
