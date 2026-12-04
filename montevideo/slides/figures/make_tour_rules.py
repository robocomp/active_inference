"""Day 4: the lab's tour under four absence rules, as four maps (frame "One tour").

Each panel: the living room and the next room, the robot's tour (grey), the five beliefs; the ones the rule
removes are crossed out in red. Same toy, code and seed as labs/src/day4.py section 2 and make_tour_video.py.
Writes figures/d4_tour_rules.pdf.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
src = (HERE / "make_tour_video.py").read_text().split("# ---- render")[0]
src = src.split("EV = run(True)")[0]
g = {"__file__": str(HERE / "make_tour_video.py"), "__name__": "tour"}
exec(src, g)
se2, draw, BELIEFS, TOUR, camera, world_b = g["se2"], g["draw"], g["BELIEFS"], g["TOUR"], g["camera"], g["world_b"]
p_beam, predicted_beams, LOCC, PER_BEAM, L0, LMAX, L_DEAD = (g[k] for k in ("p_beam", "predicted_beams", "LOCC", "PER_BEAM", "L0", "LMAX", "L_DEAD"))
ACCENT, COLS, MUTED = g["ACCENT"], g["COLS"], g["MUTED"]


def run_rule(rule, seed=0):
    r = np.random.default_rng(seed)
    L = {b.name: L0 for b in BELIEFS}
    silent = {b.name: 0 for b in BELIEFS}
    dead = {}
    for t, pose in enumerate(TOUR):
        scan = camera.scan(world_b, pose, r)
        h = scan.hit & (scan.labels != "wall")
        pts = se2.transform_points(pose, np.stack([scan.ranges[h] * np.cos(scan.angles[h]),
                                                   scan.ranges[h] * np.sin(scan.angles[h])], axis=1))
        pts = pts[r.random(len(pts)) < p_beam(scan.ranges[h])]
        alive = [b for b in BELIEFS if b.name not in dead]
        for b in alive:
            n_hit = int((np.linalg.norm(pts - b.centre, axis=1) < b.radius + 0.25).sum()) if len(pts) else 0
            on_b, d = predicted_beams(b, pose, alive, use_walls=rule != "no walls")
            if rule == "miss counter":
                silent[b.name] = 0 if n_hit else silent[b.name] + 1
                if silent[b.name] >= 15:
                    dead[b.name] = t
                continue
            n_pred = int(on_b.sum())
            if n_hit > 0:
                L[b.name] = min(L[b.name] + min(PER_BEAM * n_hit, LOCC), LMAX)
            elif n_pred > 0:
                p_det = 1.0 - np.prod(1.0 - p_beam(d[on_b]))
                drop = min(p_det * PER_BEAM * n_pred, LOCC) if rule == "weight the count" else p_det * min(PER_BEAM * n_pred, LOCC)
                L[b.name] = max(L[b.name] - drop, -LMAX)
            if L[b.name] <= L_DEAD:
                dead[b.name] = t
    return dead


RULES = [("evidence", "weigh each miss by visibility", "only the vase: right"),
         ("no walls", "the same, but ignore the walls", "also the chair next door"),
         ("weight the count", "count the beams, then weigh", "the vase, after one far glance"),
         ("miss counter", "every miss counts the same", "everything it stopped watching")]
tour = np.array(TOUR)
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
for ax, (rule, how, verdict) in zip(axes.ravel(), RULES):
    dead = run_rule(rule)
    print(rule, dead)
    draw.world(world_b, ax)
    ax.plot(tour[:, 0], tour[:, 1], color=MUTED, lw=1, ls=":")
    for b in BELIEFS:
        col = COLS[b.name]
        gone = b.name in dead
        ax.add_patch(Circle(b.centre, max(b.radius, 0.18), fc=(*col, 0.25 if gone else 0.7), ec=col, lw=1.5))
        if gone:
            r_ = max(b.radius, 0.18) + 0.15
            ax.plot([b.centre[0] - r_, b.centre[0] + r_], [b.centre[1] - r_, b.centre[1] + r_], color=ACCENT, lw=3)
            ax.plot([b.centre[0] - r_, b.centre[0] + r_], [b.centre[1] + r_, b.centre[1] - r_], color=ACCENT, lw=3)
    ax.set_xlim(-0.2, 10.2); ax.set_ylim(-0.3, 4.4); ax.set_aspect("equal"); ax.axis("off")
    ok = rule == "evidence"
    ax.set_title(how.replace("\n", " "), fontsize=11.5)
    ax.text(5.0, -0.45, verdict.replace("\n", " "), ha="center", va="top", fontsize=12, fontweight="bold", color=(0.1, 0.5, 0.25) if ok else ACCENT)
    for name, xy in (("table", (2.2, 3.35)), ("bottle", (4.6, 1.3)), ("plant", (0.9, 3.75)), ("chair", (8.4, 4.1)), ("vase", (5.0, 3.75))):
        ax.text(xy[0], xy[1], name, ha="center", fontsize=8.5, color=(0.25, 0.25, 0.25))
fig.subplots_adjust(wspace=0.04, hspace=0.32)
fig.savefig(HERE / "d4_tour_rules.pdf", bbox_inches="tight")
print("written")
