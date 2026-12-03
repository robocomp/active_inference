"""Day 4: one tour, five beliefs, and what a miss is worth (the lab's Exercise 3-4 toy, replayed).

The robot tours the living room with a 90-degree camera. It holds five beliefs: a table, a bottle and a plant
(really there), a chair (really there, but in the next room) and a vase (taken away before the tour). Each
frame says one of three things about each belief:
  confirm  a return inside the believed volume                  L += min(c n_hit, l)
  remove   predicted visible (walls block the line of sight)    L -= P(detect) * min(c n_pred, l)
  hold     occluded, out of view or too far                     L unchanged
Only the vase falls below the removal line. With walls ignored, the chair in the next room "should" be seen,
is not, and is removed at frame 174: shown as a dashed red trace.

The numbers are exactly the lab's (labs/src/day4.py, section 2, seed 0).
Writes media/absence_tour.mp4 and figures/absence_tour_start.png.  Usage: python3 figures/make_tour_video.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "labs"))
from toyworld import Lidar, draw, se2, two_room_apartment  # noqa: E402
from toyworld.lidar import raycast  # noqa: E402
from toyworld.world import Thing  # noqa: E402

PREVIEW = "--preview" in sys.argv
FPS = 30
SUB = 4                                    # video frames per tour frame
W_IN, H_IN, DPI = (12.8, 7.2, 50) if PREVIEW else (12.8, 7.2, 100)
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
DARK = (0.15, 0.15, 0.15)
COLS = {"table": WARM, "bottle": COOL, "plant": GOOD, "chair": np.array([0.55, 0.35, 0.7]), "vase": ACCENT}


# ---- the lab's toy, verbatim ----------------------------------------------------------------------------
class Believed:
    def __init__(self, name, centre, radius):
        self.name, self.centre, self.radius = name, np.array(centre, float), radius


world_b = two_room_apartment()
world_b.things.append(Thing("plant", "disc", [0.9, 3.3, 0.0], (0.15,)))
ALL_SEGS, SEG_LABELS = world_b.segments()
WALLS = ALL_SEGS[SEG_LABELS == "wall"]
BELIEFS = [Believed("table", [2.2, 2.6], 0.6), Believed("bottle", [4.6, 0.9], 0.08), Believed("plant", [0.9, 3.3], 0.2),
           Believed("chair", [8.4, 3.6], 0.3), Believed("vase", [5.0, 3.3], 0.15)]
camera = Lidar(n_beams=120, fov=np.deg2rad(90), sigma=0.02, max_range=8.0)
waypoints = np.array([[1.2, 0.8], [4.8, 0.8], [5.2, 2.0], [4.2, 3.4], [3.6, 1.4], [1.2, 1.2]])
TOUR = []
for i in range(240):
    s = i / 240 * (len(waypoints) - 1)
    k = int(s)
    p = waypoints[k] + (s - k) * (waypoints[k + 1] - waypoints[k])
    TOUR.append(np.array([p[0], p[1], 0.11 * i]))

LOCC, PER_BEAM, L0, LMAX, L_DEAD = 0.4, 1.0, 2.0, 4.0, -3.5
R_SEE = 3.0


def p_beam(r):
    return np.exp(-(r / R_SEE) ** 2)


def predicted_beams(b, pose, beliefs, use_walls=True):
    angles = pose[2] + camera.angles()
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    centres = np.array([x.centre for x in beliefs])
    radii = np.array([x.radius for x in beliefs])
    segs = WALLS if use_walls else np.zeros((0, 2, 2))
    d, idx = raycast(pose[:2], dirs, segs, centres, radii)
    return (idx == len(segs) + beliefs.index(b)) & (d <= camera.max_range), d


def existence_step(L, n_hit, on_b, ranges):
    n_pred = int(on_b.sum())
    if n_hit > 0:
        return min(L + min(PER_BEAM * n_hit, LOCC), LMAX), "confirm"
    if n_pred == 0:
        return L, "hold"
    p_detect = 1.0 - np.prod(1.0 - p_beam(ranges[on_b]))
    return max(L - p_detect * min(PER_BEAM * n_pred, LOCC), -LMAX), "remove"


def run(use_walls, seed=0):
    r = np.random.default_rng(seed)
    L = {b.name: L0 for b in BELIEFS}
    dead, out = {}, []
    for t, pose in enumerate(TOUR):
        scan = camera.scan(world_b, pose, r)
        h = scan.hit & (scan.labels != "wall")
        pts = se2.transform_points(pose, np.stack([scan.ranges[h] * np.cos(scan.angles[h]),
                                                   scan.ranges[h] * np.sin(scan.angles[h])], axis=1))
        pts = pts[r.random(len(pts)) < p_beam(scan.ranges[h])]
        alive = [b for b in BELIEFS if b.name not in dead]
        verdict = {}
        for b in alive:
            n_hit = int((np.linalg.norm(pts - b.centre, axis=1) < b.radius + 0.25).sum()) if len(pts) else 0
            on_b, d = predicted_beams(b, pose, alive, use_walls=use_walls)
            L[b.name], verdict[b.name] = existence_step(L[b.name], n_hit, on_b, d)
            if L[b.name] <= L_DEAD:
                dead[b.name] = t
        out.append(dict(L=dict(L), verdict=verdict, pts=pts, scan=scan, dead=dict(dead)))
    return out


EV = run(True)
NW = run(False)
print("evidence removes:", EV[-1]["dead"], "  no walls removes:", NW[-1]["dead"])
CHAIR_NW_DEAD = NW[-1]["dead"].get("chair")
VASE_DEAD = EV[-1]["dead"].get("vase")

# ---- render ---------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.01, 0.12, 0.56, 0.72])
axL = fig.add_axes([0.63, 0.16, 0.34, 0.6])
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(HERE / "media" / ("absence_tour_preview.mp4" if PREVIEW else "absence_tour.mp4"))],
                      stdin=subprocess.PIPE)
VCOL = {"confirm": GOOD, "remove": ACCENT, "hold": MUTED}
n_tour = len(TOUR)
HOLD_END = 3 * FPS                                    # freeze on the last frame
total = n_tour * SUB + HOLD_END
for k in range(total):
    t = min(k // SUB, n_tour - 1)
    F, pose = EV[t], TOUR[t]
    ax.cla(); axL.cla(); fig.texts.clear()
    draw.world(world_b, ax)
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.4, 4.6); ax.set_aspect("equal"); ax.axis("off")
    # camera wedge: the beams, cut by whatever they hit
    sc = F["scan"]
    ends = se2.transform_points(pose, np.stack([sc.ranges * np.cos(sc.angles), sc.ranges * np.sin(sc.angles)], 1))
    ax.add_patch(Polygon(np.vstack([pose[:2], ends]), closed=True, fc=(*WARM, 0.13), ec="none", zorder=2))
    if len(F["pts"]):
        ax.plot(F["pts"][:, 0], F["pts"][:, 1], ".", color=DARK, ms=3, zorder=6)
    # beliefs: a circle per belief, its opacity the existence probability, its ring the frame's verdict
    for b in BELIEFS:
        L = F["L"][b.name]
        p = 1 / (1 + np.exp(-L))
        dead = b.name in F["dead"]
        col = COLS[b.name]
        ax.add_patch(Circle(b.centre, b.radius, fc=(*col, 0.12 + 0.55 * p if not dead else 0.0),
                            ec=col if not dead else MUTED, lw=2.2, ls="-" if not dead else "--", zorder=4))
        v = F["verdict"].get(b.name)
        if v is not None and not dead:
            ax.add_patch(Circle(b.centre, b.radius + 0.16, fc="none", ec=VCOL[v], lw=2.4 if v != "hold" else 0.8,
                                alpha=1 if v != "hold" else 0.5, zorder=5))
        lab = b.name + ("  removed" if dead else "")
        ax.text(b.centre[0], b.centre[1] - b.radius - 0.22, lab, ha="center", va="top", fontsize=11,
                color=ACCENT if dead else DARK, zorder=7, fontweight="bold" if dead else "normal")
    h = pose[2]
    tri = np.array([[0.3, 0], [-0.2, 0.18], [-0.2, -0.18]]) @ np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]]) + pose[:2]
    ax.add_patch(Polygon(tri, closed=True, fc=(0.2, 0.2, 0.2), ec="black", zorder=8))
    ax.text(8.4, 4.35, "the next room", ha="center", fontsize=10, color=MUTED)
    # L traces
    ts = np.arange(t + 1)
    for b in BELIEFS:
        axL.plot(ts, [EV[i]["L"][b.name] for i in ts], color=COLS[b.name], lw=2.2, label=b.name)
    axL.plot(ts, [NW[i]["L"]["chair"] for i in ts], color=COLS["chair"], lw=1.6, ls="--", label="chair, walls ignored")
    axL.axhline(L_DEAD, color="k", lw=1, ls=":")
    axL.text(n_tour - 2, L_DEAD + 0.12, "removed below this line", ha="right", fontsize=10)
    axL.set_xlim(0, n_tour); axL.set_ylim(-4.2, 4.3)
    axL.set_xlabel("frame", fontsize=11); axL.set_ylabel("existence log-odds L", fontsize=11)
    axL.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5, frameon=False, ncol=3)
    for s_ in ("top", "right"):
        axL.spines[s_].set_visible(False)
    if CHAIR_NW_DEAD is not None and t >= CHAIR_NW_DEAD:
        axL.annotate("walls ignored: the chair in the\nnext room votes for its own removal",
                     (CHAIR_NW_DEAD, L_DEAD), (CHAIR_NW_DEAD - 125, -0.4), fontsize=10, color=ACCENT,
                     arrowprops=dict(arrowstyle="->", color=ACCENT))
    if VASE_DEAD is not None and t >= VASE_DEAD:
        axL.annotate("the vase: seen to be absent", (VASE_DEAD, L_DEAD), (VASE_DEAD + 20, -2.7), fontsize=10,
                     color=COLS["vase"], arrowprops=dict(arrowstyle="->", color=COLS["vase"]))
    fig.text(0.02, 0.93, "A miss counts only where the object would have been seen", fontsize=18, color="black")
    fig.text(0.02, 0.885, "ring:  green = confirmed (a return inside it),  red = removing (it should be seen, nothing there),"
             "  grey = holding (hidden, out of view, too far)", fontsize=11.5, color=(0.3, 0.3, 0.3))
    fig.text(0.02, 0.06, f"frame {t:3d}    removal step  ΔL = −P(detect) · min(c·n, 0.4);  walls block the line of sight",
             fontsize=12, color=DARK)
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if k == 30 * SUB and not PREVIEW:
        fig.savefig(HERE / "figures" / "absence_tour_start.png", dpi=100)
ff.stdin.close(); ff.wait()
print("done:", total, "frames,", total / FPS, "s")
