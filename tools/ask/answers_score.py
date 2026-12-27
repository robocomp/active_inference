#!/usr/bin/env python3
"""ASK WHEN UNSURE, step 2 acceptance (plan 2026-12-27 step 2, Task 6): one scripted-answer replay, scored against its row.

    answers_score.py NAME ANSWERS.csv REPLAY.out NODES.csv      ANSWERS.csv: tracker_replay --answers-csv; REPLAY.out: its stdout;
                                                                 NODES.csv: accept_score's <run>_nodes.csv (the LIVE run's births)

Per answered object, from the moment of the answer to its last row. births_on_it are the REPLAY'S OWN decisions; the live run's births on
the same real object in the same room, after the same moment, stand beside them. Ids are read as text."""
import csv, re, sys

name, acsv, out, nodes = sys.argv[1:5]
gt = {r["id"]: r for r in csv.DictReader(open(nodes))}
by = {}
for r in csv.DictReader(open(acsv)): by.setdefault(r["node_id"], []).append(r)
text = open(out).read()
print(f"== {name}")
for l in re.findall(r"^(?:ANSWER|DENIALS).*$", text, re.M): print("  " + l)
for i, rows in by.items():
    f = lambda r, k: float(r[k])
    a, z, g = rows[0], rows[-1], gt.get(i)
    t0 = int(a["stamp_ms"]) / 1000.0
    live = [r for r in gt.values() if g and r["gt"] == g["gt"] and r["room_id"] == g["room_id"] and r["agent"] == g["agent"] and float(r["t"]) > t0]
    span = lambda k: f"{min(f(r, k) for r in rows):.3f}..{max(f(r, k) for r in rows):.3f}"
    print(f"  {a['node']} ({g['gt'] if g else '?'}) answered at {f(a,'t_s'):.0f} s, last row {f(z,'t_s'):.0f} s, {len(rows)} rows; views {f(a,'views'):.1f} -> {f(z,'views'):.1f}")
    print(f"    births on it afterwards: replay {z['births_on_it']}, live {len(live)}")
    print(f"    w {span('w')}  d {span('d')}  held w/d/h/pose at the end {z['held_w']}{z['held_d']}{z['held_h']}{z['held_pose']}")
    print(f"    centre ({f(a,'cx'):.2f},{f(a,'cy'):.2f}) -> ({f(z,'cx'):.2f},{f(z,'cy'):.2f})")
    print(f"    L_cls min {min(f(r,'L_cls') for r in rows):.2f}; Lambda {f(a,'lambda'):.1f} -> {f(z,'lambda'):.1f}; kept to the end: {'yes' if z['kept'] == '1' else 'NO'}")
    seen = {}
    for r in rows:
        for q in r["contested"].strip("-"):
            seen.setdefault(q, r)
    for q, r in seen.items(): print(f"    CONTESTED {q} at {f(r,'t_s'):.0f} s, {f(r,'views') - f(a,'views'):.1f} views after the answer")
    if not seen: print("    never contested; lowest log-odds " + ", ".join(f"{k[2:]} {min(f(r,k) for r in rows):.2f}" for k in ("L_w", "L_d", "L_h", "L_cls_answer", "L_exist") if a[k] != "nan"))
