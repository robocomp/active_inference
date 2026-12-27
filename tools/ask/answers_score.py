#!/usr/bin/env python3
"""ASK WHEN UNSURE, step 2 acceptance (plan 2026-12-27 step 2, Task 6): one scripted-answer replay, scored against its row.

    answers_score.py NAME ANSWERS.csv REPLAY.out NODES.csv BASE.out   ANSWERS.csv: tracker_replay --answers-csv; REPLAY.out: its stdout;
                                                                 NODES.csv: accept_score's <run>_nodes.csv (the LIVE run's births);
                                                                 BASE.out: the same tape replayed without answers

Per answered object, from the moment of the answer. Births are the REPLAY'S OWN decisions, with and without the answers, counted on the
REAL object: a birth belongs to the nearest true object of the room it was decided in. (births_on_it in ANSWERS.csv counts those inside the
BELIEVED box, which misses the ones around a misplaced one.) The true centres are recovered, in the frame of each room node, from the
distances NODES.csv holds. Ids are read as text."""
import collections, csv, math, re, sys

name, acsv, out, nodes, base = sys.argv[1:6]
gt = {r["id"]: r for r in csv.DictReader(open(nodes))}
by = {}
for r in csv.DictReader(open(acsv)): by.setdefault(r["node_id"], []).append(r)
text = open(out).read()

def births(path):
    """[(kind, cycle, x, y, id)]"""
    return [(k, int(c), float(x), float(y), i) for k, c, x, y, i in
            re.findall(r"^(live|replay) +cycle +(\d+) t= *[-\d.]+s +\(([-+\d.]+),([-+\d.]+)\) +born(?: id=(\d+))?", open(path).read(), re.M)]

live_births = [(c, gt[i]["room_id"]) for k, c, _, _, i in births(base) if k == "live" and i in gt]
room_at = lambda cycle: min(live_births, key=lambda b: abs(b[0] - cycle))[1]          # the room node of the nearest live birth in time

def true_centres():
    pts = collections.defaultdict(list)
    for r in gt.values():
        if r["agent"] == "sofa_concept" and r["gt"]: pts[r["room_id"], r["gt"]].append((float(r["x"]), float(r["y"]), float(r["dist"])))
    res = {}
    for k, v in pts.items():
        err = lambda c: math.sqrt(sum((math.hypot(x - c[0], y - c[1]) - d) ** 2 for x, y, d in v) / len(v))
        c, h = min(((i * 0.1, j * 0.1) for i in range(-80, 81) for j in range(-80, 81)), key=err), 0.05
        while h > 1e-3:
            n = min(((c[0] + a * h, c[1] + b * h) for a in (-1, 0, 1) for b in (-1, 0, 1)), key=err)
            if n == c: h /= 2
            c = n
        if len(v) >= 3: res[k] = (c, err(c))
    return res

centres = true_centres()
def centre(room, obj):
    """from this visit's own room node, else from another visit's: the remembered frame agrees to about 5 cm (ARMCHAIR_0, two visits)"""
    return centres.get((room, obj)) or next(v for k, v in centres.items() if k[1] == obj)
def on(path, obj, room, after):
    """replay births after `after` in room node `room` whose nearest true object is `obj`"""
    near = {o: centre(room, o)[0] for o in {k[1] for k in centres}}
    return [c for k, c, x, y, _ in births(path) if k == "replay" and c > after and room_at(c) == room
            and min(near, key=lambda o: math.dist(near[o], (x, y))) == obj and math.dist(near[obj], (x, y)) < 1.5]
print(f"== {name}")
for l in re.findall(r"^(?:ANSWER|DENIALS).*$", text, re.M): print("  " + l)
for i, rows in by.items():
    f = lambda r, k: float(r[k])
    a, z, g = rows[0], rows[-1], gt.get(i)
    t0 = int(a["stamp_ms"]) / 1000.0
    c0 = int(a["cycle"])
    live = [r for r in gt.values() if g and r["gt"] == g["gt"] and r["room_id"] == g["room_id"] and r["agent"] == g["agent"] and float(r["t"]) > t0]
    span = lambda k: f"{min(f(r, k) for r in rows):.3f}..{max(f(r, k) for r in rows):.3f}"
    print(f"  {a['node']} ({g['gt'] if g else '?'}) answered at {f(a,'t_s'):.0f} s, last row {f(z,'t_s'):.0f} s, {len(rows)} rows; views {f(a,'views'):.1f} -> {f(z,'views'):.1f}")
    if g:
        w, b = on(out, g["gt"], g["room_id"], c0), on(base, g["gt"], g["room_id"], c0)
        print(f"    births on the real object, same room visit: {len(w)} with the answer (cycles {w}), {len(b)} without, live {len(live)}; inside the believed box {z['births_on_it']}")
        for room in sorted({r["room_id"] for r in gt.values() if r["agent"] == g["agent"] and r["gt"] == g["gt"] and float(r["t"]) > t0} - {g["room_id"]}):
            print(f"      room node {room} (another visit): {len(on(out, g['gt'], room, c0))} with the answer, {len(on(base, g['gt'], room, c0))} without")
        d = lambda r: math.dist(centre(g["room_id"], g["gt"])[0], (f(r, "cx"), f(r, "cy")))
        print(f"    centre error {d(a):.2f} m at the answer -> {d(z):.2f} m at the end")
    print(f"    w {span('w')}  d {span('d')}  held w/d/h/pose at the end {z['held_w']}{z['held_d']}{z['held_h']}{z['held_pose']}")
    print(f"    centre ({f(a,'cx'):.2f},{f(a,'cy'):.2f}) -> ({f(z,'cx'):.2f},{f(z,'cy'):.2f})")
    print(f"    L_cls min {min(f(r,'L_cls') for r in rows):.2f}; Lambda {f(a,'lambda'):.1f} -> {f(z,'lambda'):.1f}; kept to the end: {'yes' if z['kept'] == '1' else 'NO'}")
    seen = {}
    for r in rows:
        for q in r["contested"].strip("-"):
            seen.setdefault(q, r)
    for q, r in seen.items(): print(f"    CONTESTED {q} at {f(r,'t_s'):.0f} s, {f(r,'views') - f(a,'views'):.1f} views after the answer")
    if not seen: print("    never contested; lowest log-odds " + ", ".join(f"{k[2:]} {min(f(r,k) for r in rows):.2f}" for k in ("L_w", "L_d", "L_h", "L_cls_answer", "L_exist") if a[k] != "nan"))
