#!/usr/bin/env python3
"""Why do masks next to a tracked node go unassigned? Per detection whose nearest track (by e_raw) is within 0.5 m and which the LIVE
tracker assigned to no track, classify why its pair with that nearest track failed the association gate.

usage: python3 -I tools/existence/gate_why.py CENSUS_DIR tour... --class chair
reads <CENSUS_DIR>/<tour>/gate_<class>.csv (tracker_replay --gate-csv: one row per (detection, track) pair with e_raw_m <= 1.5).
Reasons, tested in this order:
  z gate     z_rejected
  no cov     the track has no covariance: the metric fallback gate failed
  centre     m2_centre > gate_mahalanobis (the shape statistic is not needed to fail); 'raw ok' = m2_centre_raw would have passed,
             i.e. the failure is the prediction offset (the visible-centroid prediction), not the track
  shape      m2_centre <= gate_mahalanobis but m2_centre + shape_t > gate
  lost       the pair is ok (passes the gate) but the greedy 1-to-1 gave the track to another detection (or the live gate differed)
gate_mahalanobis is read from rows whose shape dof is 0 (their gate IS it); if none, 9.0 (the live default); --gate-m overrides.
"""
import csv, math, os, sys
from collections import defaultdict

REASONS = ["z gate", "no cov", "centre", "shape", "lost"]


def med(v):
    v = sorted(x for x in v if x == x)
    return f"{v[len(v) // 2]:.3g}" if v else "n/a"


BREAK = ["t_self", "t_out", "t_top", "t_bot"]


def breakdown(rs):
    if not rs or "t_out" not in rs[0]:
        return
    cm = lambda k: [100 * r[k] for r in rs]
    sq = lambda k: [100 * math.sqrt(r[k]) if r[k] >= 0 else float("nan") for r in rs]
    print("   shape failures, medians: " + " ".join(f"{k} {med([r[k] for r in rs])}" for k in BREAK))
    print("      excess x (cm): " + " ".join(f"{k} {med(cm(k))}" for k in ("x_out", "x_top", "x_bot"))
          + "   sqrt(v) (cm): " + " ".join(f"{k} {med(sq(k))}" for k in ("v_out", "v_top", "v_bot"))
          + f"   n_pts {med([r['n_pts'] for r in rs])}  world_fraction {med([r['world_fraction'] for r in rs])}")
    print("      share where the term ALONE exceeds the joint gate: "
          + " ".join(f"{k} {sum(1 for r in rs if r[k] > r['gate']) / len(rs):.1%}" for k in BREAK))


def main(root, tours, cls, gm_arg):
    for tour in tours:
        path = os.path.join(root, tour, f"gate_{cls}.csv")
        print(f"== {tour} {cls}")
        if not os.path.exists(path):
            print("   (no gate csv)")
            continue
        dets = defaultdict(list)   # (stamp, cycle, det) -> rows
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                for k in list(r):
                    if k not in ("stamp_ms", "track_id"):
                        r[k] = float(r[k])
                dets[(r["stamp_ms"], r["cycle"], r["det"])].append(r)
        gm = gm_arg
        if gm is None and any("gate_mahalanobis" in rows[0] for rows in dets.values()):
            gm = next(r["gate_mahalanobis"] for rows in dets.values() for r in rows)   # the params' centre gate, a CSV column
        if gm is None:
            g0 = [r["gate"] for rows in dets.values() for r in rows if r["shape_k"] == 0 and r["gate"] == r["gate"] and r["has_cov"] == 1]
            gm = min(g0) if g0 else 9.0   # TrackerParams default; a joint gate with k > 0 is larger, so it cannot be read back as gate_mahalanobis
        n_dets = len(dets)
        live_pairs = [r for rows in dets.values() for r in rows if r["assigned_live"] == 1]
        print(f"   live-assigned pairs: {len(live_pairs)}, of which no-cov fallback (has_cov=0): {sum(1 for r in live_pairs if r['has_cov'] == 0)}")
        n_live = sum(1 for rows in dets.values() if any(r["assigned_live"] == 1 for r in rows))
        near = n_far = 0
        by = defaultdict(list)
        for rows in dets.values():
            if any(r["assigned_live"] == 1 for r in rows):
                continue
            r = min(rows, key=lambda x: x["e_raw_m"])
            if r["e_raw_m"] > 0.5:
                n_far += 1
                continue
            near += 1
            if r["z_rejected"] == 1:
                why = "z gate"
            elif r["has_cov"] == 0:
                why = "no cov"
            elif r["ok"] == 1:
                why = "lost"
            elif not (r["m2_centre"] <= gm):
                why = "centre"
            else:
                why = "shape"
            by[why].append(r)
        print(f"   dets with a track within 1.5 m: {n_dets}; assigned live: {n_live}; unassigned with nearest > 0.5 m: {n_far}; "
              f"unassigned with nearest <= 0.5 m: {near}; gate_mahalanobis {gm:.4g}")
        if not near:
            continue
        print(f"   {'reason':8} {'n':>5} {'share':>6} | medians: {'e_raw':>6} {'e_pred':>6} {'m2_c':>7} {'m2_raw':>7} {'shp_t':>6} {'gate':>6} {'sqrtSxx':>7} | raw-ok")
        for why in REASONS:
            rs = by.get(why, [])
            if not rs:
                continue
            rawok = ""
            if why == "centre":
                p = [r for r in rs if r["m2_centre_raw"] <= gm]
                rawok = f"{len(p)}/{len(rs)} would pass without the prediction"
            if why == "shape":
                breakdown(rs)
            print(f"   {why:8} {len(rs):5d} {len(rs) / near:6.1%} | {'':9}{med([r['e_raw_m'] for r in rs]):>6} {med([r['e_pred_m'] for r in rs]):>6} "
                  f"{med([r['m2_centre'] for r in rs]):>7} {med([r['m2_centre_raw'] for r in rs]):>7} {med([r['shape_t'] for r in rs]):>6} "
                  f"{med([r['gate'] for r in rs]):>6} {med([math.sqrt(r['S_xx']) if r['S_xx'] == r['S_xx'] and r['S_xx'] >= 0 else float('nan') for r in rs]):>7} | {rawok}")


if __name__ == "__main__":
    a = sys.argv[1:]
    cls, gm = None, None
    if "--class" in a:
        i = a.index("--class"); cls = a[i + 1]; del a[i:i + 2]
    if "--gate-m" in a:
        i = a.index("--gate-m"); gm = float(a[i + 1]); del a[i:i + 2]
    if len(a) < 2 or cls is None:
        sys.exit(__doc__)
    main(a[0], a[1:], cls, gm)
