"""Day 4: how the pose covariance evolves as the robot drives through a Manhattan room.

An L-shaped room: a 6 x 5 m room that opens into a corridor 2 m wide and 8 m long. The robot carries a 360-degree
scanner that reaches 3.5 m. Every cycle:
  - the wheels predict: the spread grows (variance proportional to the distance driven, no constant noise);
  - every wall in range and in line of sight gives its distance (sigma 5 cm) and its direction (sigma 2 deg), once a second: one
    number each per wall, because the points of one wall share their error; in the second filter, every corner in
    range adds a 2-D point (sigma 5 cm).
A Kalman covariance does not depend on the values read, only on what is seen, so no readings are simulated:
the ellipse is drawn at the true pose. Inside the room four walls pin the pose; in the middle of the corridor
two parallel walls pin it across but not along, so the wheels' drift opens the ellipse along the corridor until
the end wall comes into range.

Writes media/cov_room.mp4 and figures/cov_room_start.png.  Usage: python3 figures/make_cov_video.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon

HERE = Path(__file__).resolve().parent.parent
PREVIEW = "--preview" in sys.argv
FPS = 30
W_IN, H_IN, DPI = (12.8, 7.2, 50) if PREVIEW else (12.8, 7.2, 100)
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255
DARK = (0.15, 0.15, 0.15)

ROOM = np.array([[0, 0], [6, 0], [6, 3], [14, 3], [14, 5], [0, 5]], float)
WALLS = [(ROOM[i], ROOM[(i + 1) % len(ROOM)]) for i in range(len(ROOM))]
R_MAX = 3.5                 # sensor range (m)
SIG_W = 0.05                # one wall in range: its distance (m); its points share their error, so one number per wall
SIG_TH = np.deg2rad(2.0)    # one wall in range: its direction (rad)
SIG_C = 0.05                # per corner coordinate (m)
STEP_PT = 0.25              # wall sampling (m)
K_TR = 0.08 ** 2            # wheel translation variance per metre (m^2/m)
K_ROT = 0.05 ** 2           # wheel heading variance per metre (rad^2/m)
SPEED = 0.5                 # m/s
DT = 1 / FPS
SCALE = 5                   # ellipses drawn x5

ROUTE = np.array([[1.5, 1.2], [4.5, 1.2], [4.5, 4.0], [13.2, 4.0]])


def seg_cross(p, q, a, b):
    """Do segments pq and ab properly intersect?"""
    def orient(u, v, w):
        return np.sign((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
    return orient(p, q, a) * orient(p, q, b) < 0 and orient(a, b, p) * orient(a, b, q) < 0


def clear(p, q, skip=None):
    return not any(seg_cross(p, q, a, b) for k, (a, b) in enumerate(WALLS) if k != skip)


def visible_wall_points(pos):
    """(points, normals, wall index) of wall samples in range and in line of sight."""
    out = []
    for k, (a, b) in enumerate(WALLS):
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        n = np.array([-t[1], t[0]])
        for s in np.arange(STEP_PT / 2, L, STEP_PT):
            q = a + s * t
            if np.linalg.norm(q - pos) <= R_MAX and clear(pos, q + 0.01 * (pos - q) / np.linalg.norm(pos - q), skip=k):
                out.append((q, n, k))
    return out


def visible_corners(pos):
    out = []
    for c in ROOM:
        d = np.linalg.norm(c - pos)
        if d <= R_MAX and clear(pos, c + 0.02 * (pos - c) / d):
            out.append(c)
    return out


def info(pose, use_corners):
    """Information matrix of one scan at pose (x, y, theta)."""
    I = np.zeros((3, 3))
    pos = pose[:2]
    seen = {}
    for q, n, w in visible_wall_points(pos):
        seen.setdefault(w, n)
    for w, n in seen.items():                         # one distance and one direction per wall in range
        H = np.array([n[0], n[1], 0.0])
        I += np.outer(H, H) / SIG_W ** 2
        I[2, 2] += 1 / SIG_TH ** 2
    if use_corners:
        for c in visible_corners(pos):
            r = c - pos
            th = pose[2]
            Rt = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])   # world -> robot
            H = np.hstack([-Rt, (Rt @ np.array([[0, 1], [-1, 0]]) @ r)[:, None]])
            I += H.T @ H / SIG_C ** 2
    return I


# ---- the route, sampled at the frame rate --------------------------------------------------------------
poses = []
for a, b in zip(ROUTE[:-1], ROUTE[1:]):
    L = np.linalg.norm(b - a)
    th = np.arctan2(*(b - a)[::-1])
    for s in np.arange(0, L, SPEED * DT):
        poses.append(np.array([*(a + (b - a) * s / L), th]))
poses.append(np.array([*ROUTE[-1], poses[-1][2]]))
poses = np.array(poses)

SCAN_EVERY = FPS                                     # a fix every second, like a GPS
P = {False: np.diag([1e-4, 1e-4, 1e-4]), True: np.diag([1e-4, 1e-4, 1e-4])}
hist = []
for k in range(len(poses)):
    if k > 0:
        ds = np.linalg.norm(poses[k, :2] - poses[k - 1, :2])
        th = poses[k - 1, 2]
        F = np.array([[1, 0, -ds * np.sin(th)], [0, 1, ds * np.cos(th)], [0, 0, 1]])
        G = np.array([[np.cos(th), 0], [np.sin(th), 0], [0, 1]])
        Q = np.diag([K_TR * ds + 1e-9, K_ROT * ds + 1e-9])
        for c in (False, True):
            P[c] = F @ P[c] @ F.T + G @ Q @ G.T
    if k % SCAN_EVERY == 0:
        for c in (False, True):
            P[c] = np.linalg.inv(np.linalg.inv(P[c]) + info(poses[k], c))
    hist.append({c: P[c].copy() for c in (False, True)})
print("frames:", len(poses))


def sd_axes(Pm):
    return np.sqrt(Pm[0, 0]), np.sqrt(Pm[1, 1])


# ---- render ---------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.02, 0.36, 0.96, 0.48])
axT = fig.add_axes([0.07, 0.07, 0.5, 0.22])
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(HERE / "media" / ("cov_room_preview.mp4" if PREVIEW else "cov_room.mp4"))],
                      stdin=subprocess.PIPE)
n = len(poses)
HOLD = 3 * FPS
sdx = {c: np.array([sd_axes(h[c])[0] for h in hist]) * 100 for c in (False, True)}
sdy = {c: np.array([sd_axes(h[c])[1] for h in hist]) * 100 for c in (False, True)}
tt = np.arange(n) * DT
for k in range(n + HOLD):
    i = min(k, n - 1)
    pose = poses[i]
    ax.cla(); axT.cla(); fig.texts.clear()
    ax.set_xlim(-0.4, 14.4); ax.set_ylim(-0.4, 5.4); ax.set_aspect("equal"); ax.axis("off")
    room_patch = Polygon(ROOM, closed=True, fc=(0.97, 0.97, 0.99), ec=DARK, lw=3, zorder=1)
    ax.add_patch(room_patch)
    disc = plt.Circle(pose[:2], R_MAX, fc=(0.88, 0.92, 0.98), ec=(0.7, 0.77, 0.9), lw=1, ls="--", zorder=1.5)
    ax.add_patch(disc); disc.set_clip_path(room_patch)
    pts = visible_wall_points(pose[:2])
    seen = sorted({w for _, _, w in pts})
    for w in seen:
        a, b = WALLS[w]
        ax.plot(*np.array([a, b]).T, color=COOL, lw=5, alpha=0.55, zorder=2, solid_capstyle="butt")
    if pts:
        qq = np.array([q for q, _, _ in pts])
        ax.plot(qq[:, 0], qq[:, 1], ".", color=COOL, ms=5, zorder=3)
    for c in visible_corners(pose[:2]):
        ax.plot(*c, "o", color=GOOD, ms=11, zorder=4)
    ax.plot(poses[:i + 1, 0], poses[:i + 1, 1], ":", color=MUTED, lw=1.2, zorder=2)
    for c, col, ls in ((False, COOL, "--"), (True, ACCENT, "-")):
        Pm = hist[i][c][:2, :2]
        w, V = np.linalg.eigh(Pm)
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        ax.add_patch(Ellipse(pose[:2], 2 * 2 * SCALE * np.sqrt(w[1]), 2 * 2 * SCALE * np.sqrt(w[0]), angle=ang,
                             fc=(*col, 0.12), ec=col, lw=2.4, ls=ls, zorder=8))
    h = pose[2]
    tri = np.array([[0.2, 0], [-0.13, 0.11], [-0.13, -0.11]]) @ np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]]) + pose[:2]
    ax.add_patch(Polygon(tri, closed=True, fc=(0.2, 0.2, 0.2), ec="black", zorder=7))
    # time series
    for c, col, ls, lab in ((False, COOL, "--", "walls only"), (True, ACCENT, "-", "walls + corners")):
        axT.semilogy(tt[:i + 1], sdx[c][:i + 1], color=col, ls=ls, lw=2, label=f"{lab}: along x")
        axT.semilogy(tt[:i + 1], sdy[c][:i + 1], color=col, ls=ls, lw=1, alpha=0.6, label=f"{lab}: along y")
    axT.set_xlim(0, tt[-1]); axT.set_ylim(0.5, 200)
    axT.set_xlabel("time (s)", fontsize=10); axT.set_ylabel("sd (cm)", fontsize=10)
    axT.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    for s_ in ("top", "right"):
        axT.spines[s_].set_visible(False)
    fig.text(0.02, 0.93, "The spread follows what the robot can see", fontsize=18)
    fig.text(0.02, 0.885, "dashed blue: walls only   ·   red: walls + corners   ·   ellipses: 2 sd, drawn ×5   ·   "
             "blue: walls in range (3.5 m)   ·   green: corners   ·   a fix every second", fontsize=11, color=(0.3, 0.3, 0.3))
    if pose[0] < 5.0 and pose[1] < 3.0:
        msg = "inside the room: walls on two sides or more pin the pose in both directions"
    elif pose[0] < 8.0:
        msg = "entering the corridor: the room's walls fall out of range"
    elif len(seen) <= 2:
        msg = "mid-corridor: two parallel walls pin it across, nothing pins it along; the wheels drift"
    else:
        msg = "the end wall comes into range: pinned along again"
    fig.text(0.61, 0.22, msg, fontsize=12.5, color=DARK, wrap=True)
    fig.text(0.61, 0.13, f"sd along x:  walls only {sdx[False][i]:.1f} cm,  + corners {sdx[True][i]:.1f} cm",
             fontsize=11.5, color=(0.3, 0.3, 0.3))
    fig.text(0.61, 0.08, "the spread depends on what is seen, not on what is read", fontsize=11.5, color=(0.3, 0.3, 0.3))
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if k == FPS and not PREVIEW:
        fig.savefig(HERE / "figures" / "cov_room_start.png", dpi=100)
ff.stdin.close(); ff.wait()
print("done:", n + HOLD, "frames,", (n + HOLD) / FPS, "s;  max sd along x:", sdx[False].max(), sdx[True].max())
