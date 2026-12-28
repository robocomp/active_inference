#!/usr/bin/env python3
"""score.py RUN_DIR : compare belief.jsonl with truth.csv of one trial (see run_trial.sh).

World -> room comes from the robot's true pose and its estimated pose in the room, so the robot's own
localisation error is included. "In view" is geometry only (camera field of view), not occlusion.
"""
import bisect, csv, glob, json, math, sqlite3, sys
import numpy as np
D = sys.argv[1]; HALF_FOV = math.radians(float(sys.argv[2]) if len(sys.argv) > 2 else 45)
B = [json.loads(l) for l in open(D + "/belief.jsonl")]
T = [r for r in csv.DictReader(open(D + "/truth.csv"))]
rx, ry, _, _, yaw = open(D + "/robot.txt").readline().split()[:5]; rx, ry, yaw = map(float, (rx, ry, yaw))
def pose(m): return np.array(m).reshape(4, 4)
W = np.array([[math.cos(yaw), -math.sin(yaw), rx], [math.sin(yaw), math.cos(yaw), ry], [0, 0, 1]])
first = pose(next(b["room_robot"] for b in B if b.get("room_robot")))
R = np.array([[first[0, 0], first[0, 1], first[0, 3]], [first[1, 0], first[1, 1], first[1, 3]], [0, 0, 1]])
M = R @ np.linalg.inv(W)
host = [int(t["host_ms"]) for t in T]
rows = []
for b in B:
    i = bisect.bisect_left(host, b["host_ms"])
    if i in (0, len(host)) or host[i] - host[i - 1] > 1000: continue
    f = (b["host_ms"] - host[i - 1]) / max(1, host[i] - host[i - 1]); a, c = T[i - 1], T[i]
    x, y = (float(a[k]) * (1 - f) + float(c[k]) * f for k in "xy")
    p = M @ [x, y, 1]; cam = np.linalg.inv(pose(b["room_zed"])) @ [p[0], p[1], 1, 1]
    seen = abs(math.atan2(cam[0], cam[1])) < HALF_FOV and cam[1] > 0
    who = next((q for q in b["people"] if q["human_detection_alive"] and q.get("xyz")), None)
    rows.append(dict(ms=b["host_ms"], bearing=abs(math.degrees(math.atan2(cam[0], cam[1]))), yaw=math.atan2(pose(b["room_robot"])[1, 0], pose(b["room_robot"])[0, 0]),
                     t=(b["host_ms"] - host[0]) / 1000, do=c["do"], step=int(c["step"]), post=c["posture"], p=p[:2], who=who, seen=seen, fresh=b["skeleton"]["count"] > 0,
                     v=math.dist((float(a["x"]), float(a["y"])), (float(c["x"]), float(c["y"]))) / max(1e-3, float(c["time"]) - float(a["time"])) if c["time"] != a["time"] else 0))
def show(name, sel):
    n = len(sel)
    if not n: return
    ok = [r for r in sel if r["who"] and r["fresh"]]
    e = [math.dist(r["who"]["xyz"][:2], r["p"]) for r in ok]
    j = np.array([r["who"]["xyz"][:2] for r in ok]) if ok else np.zeros((0, 2))
    from collections import Counter
    jit = np.percentile(np.linalg.norm(j - np.median(j, 0), axis=1), 95) if len(j) else math.nan
    print("%-22s %5.1f-%5.1f s in view %3.0f%% seen %3.0f%% | error med %.2f p95 %.2f spread %.2f | %s | %s" % (name, sel[0]["t"], sel[-1]["t"], 100 * np.mean([r["seen"] for r in sel]), 100 * len(ok) / n,
        np.median(e) if e else math.nan, np.percentile(e, 95) if e else math.nan, jit,
        dict(Counter(r["who"]["human_posture"] for r in ok)), dict(Counter(r["who"]["human_motion"] for r in ok))))
for s in sorted({r["step"] for r in rows}):
    sel = [r for r in rows if r["step"] == s]; show("%d %s" % (s, sel[0]["do"]), sel)
gaps, start = [], None
for r in rows:
    lost = not (r["who"] and r["fresh"])
    if lost and start is None: start = r
    if not lost and start: gaps.append((start["t"], r["t"], start["seen"])); start = None
print("gaps over 0.3 s:", ["%.1f-%.1f%s" % (a, b, "" if s else " (out of view)") for a, b, s in gaps if b - a > .3])
w = [r for r in rows if r["do"] == "go_to" and r["who"] and r["fresh"] and r["v"] > .6 and r["who"]["human_speed_mps"] >= 0]
if w: print("walking speed error, mean abs: %.2f m/s (n=%d)" % (np.mean([abs(r["who"]["human_speed_mps"] - r["v"]) for r in w]), len(w)))

def longest(test):   # s, the longest unbroken stretch of rows where test holds
    best, since = 0.0, None
    for r in rows:
        if not test(r): since = None
        else:
            since = r["t"] if since is None else since
            best = max(best, r["t"] - since)
    return best
dt = [min(1.0, b["t"] - a["t"]) for a, b in zip(rows, rows[1:])]
print("out of view: %.1f s in all, longest %.1f s; longest beyond half way to the edge of the picture: %.1f s; bearing p95 %.0f deg" % (
    sum(d for d, r in zip(dt, rows) if not r["seen"]), longest(lambda r: not r["seen"]),
    longest(lambda r: r["bearing"] > math.degrees(HALF_FOV) / 2), np.percentile([r["bearing"] for r in rows], 95)))
# Error against the robot's turning speed, over 0.5 s of estimated heading.
ms = [r["ms"] for r in rows]; turning = []
for i, r in enumerate(rows):
    j = bisect.bisect_left(ms, r["ms"] - 250); k = min(len(rows) - 1, bisect.bisect_left(ms, r["ms"] + 250))
    if ms[k] - ms[j] < 200 or not (r["who"] and r["fresh"]): continue
    rate = abs(math.remainder(rows[k]["yaw"] - rows[j]["yaw"], math.tau)) / ((ms[k] - ms[j]) / 1000)
    turning.append((math.degrees(rate), math.dist(r["who"]["xyz"][:2], r["p"])))
for a, b in ((0, 2), (2, 10), (10, 25), (25, 1e9)):
    e = [x for w, x in turning if a <= w < b]
    if e: print("turning %2.0f-%s deg/s: error med %.2f p95 %.2f (n=%d)" % (a, "%2.0f" % b if b < 1e9 else "..", np.median(e), np.percentile(e, 95), len(e)))
R2 = [list(map(float, l.split()[:2])) for l in open(D + "/robot.txt")]
if len(R2) > 1: print("the robot's true position moved %.3f m" % math.dist(R2[0], R2[-1]))
for db in glob.glob(D + "/lthm.sqlite"):
    with sqlite3.connect("file:%s?mode=ro" % db, uri=True) as c:
        got = c.execute("select id, first_ms, last_ms from encounters where last_ms >= ? and first_ms <= ? order by first_ms", (ms[0], ms[-1])).fetchall()
    print("encounters: %d %s" % (len(got), ["%.1f-%.1f" % ((a - host[0]) / 1000, (b - host[0]) / 1000) for _, a, b in got]))
