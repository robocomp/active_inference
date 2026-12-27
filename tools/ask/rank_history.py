#!/usr/bin/env python3
"""ASK WHEN UNSURE, step 1 acceptance (spec 2026-12-27): do the history signals point at the objects the robot should ask about?

    rank_history.py NODES.csv REPLAY.csv...     NODES.csv: accept_score's <run>_nodes.csv (node id -> ground truth, one line per birth)
                                                REPLAY.csv: tracker_replay --csv, one per agent

Prints every held node (one with measured rows that was not merged away) with its views, unexplained views, rate and wandering, ranked by
the unexplained rate; then the ranking by wandering in units of the belief's own sigma. The ground truth is used to read the table, never to
compute it. Ids are read as text (17 digits do not fit a float)."""
import csv, math, sys
from collections import Counter

births, gt = Counter(), {}
for r in csv.DictReader(open(sys.argv[1])):
    gt[r["id"]] = r
    births[(r["gt"], r["room_id"], r["agent"])] += 1
last = {}
for f in sys.argv[2:]:
    for r in csv.DictReader(open(f)):
        if r["measured"] == "1" and r["replayed"] == "1": last[r["node_id"]] = r
rows = []
for i, r in last.items():
    n = gt.get(i)
    if n is None or n["end"].startswith("merge"): continue
    f = lambda k: float(r[k])
    v, u = f("n_views"), f("n_unexplained")
    ratio = {k: f("wander_" + k) / math.sqrt(max(f(c), 1e-12)) for k, c in (("w", "c33"), ("d", "c44"), ("x", "c00"), ("y", "c11"))}
    rows.append(dict(node=r["node"], gt=n["gt"] or "-", births=births[(n["gt"], n["room_id"], n["agent"])], end=n["end"], life=float(n["life_s"]), views=v, un=u,
                     rate=(1 + u) / (2 + max(v, u)), ww=f("wander_w"), wd=f("wander_d"), wx=f("wander_x"), wy=f("wander_y"),
                     ratio=max((x for x in ratio.values() if math.isfinite(x)), default=float("nan"))))
def show(title, key):
    print(title)
    print(f"{'node':18s}{'object':15s}{'births':>6s}{'views':>7s}{'unexpl':>7s}{'rate':>6s}{'w sd':>7s}{'d sd':>7s}{'x sd':>7s}{'y sd':>7s}{'/sigma':>7s}  end")
    for r in sorted(rows, key=lambda r: -(r[key] if math.isfinite(r[key]) else -1)):
        print(f"{r['node']:18s}{r['gt']:15s}{r['births']:6d}{r['views']:7.1f}{r['un']:7.2f}{r['rate']:6.2f}{r['ww']:7.3f}{r['wd']:7.3f}{r['wx']:7.3f}{r['wy']:7.3f}{r['ratio']:7.1f}  {r['end']}")
show("== by unexplained rate", "rate"); print(); show("== by wandering / sigma", "ratio")
