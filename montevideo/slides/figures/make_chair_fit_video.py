"""Day 2 resume: a chair model fits itself to a LiDAR point cloud by lowering F.

A parametric chair (position x, y, yaw; seat height, width, depth, backrest height) starts where a
detector would put it: off, turned and the wrong size. Its free energy is the misfit of the resume
frame, F(theta) = 1/2 pi_o sum_i d_i(theta)^2 + 1/2 sum_k pi_p,k (theta_k - m_k)^2 + const, with d_i the
distance of LiDAR point i to the chair's surface. A damped Gauss-Newton minimiser (Levenberg-Marquardt)
lowers it step by step; each step is animated. The points are coloured by their distance to the
model, and the right panel draws F falling.

Writes media/chair_fit.mp4 and figures/chair_fit_poster.png (run from slides/).
Usage: python3 figures/make_chair_fit_video.py [--preview]
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent.parent          # slides/
OUT = Path(os.environ.get("CHAIR_OUT", HERE))
PREVIEW = "--preview" in sys.argv
FPS = 30
W_IN, H_IN, DPI = (12.8, 7.2, 50) if PREVIEW else (12.8, 7.2, 100)   # 1280x720 in full
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
rng = np.random.default_rng(3)

ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255

# ---- the chair: 7 parameters ---------------------------------------------------------------------
NAMES = ["x", "y", "yaw", "seat height", "width", "depth", "back height"]
T_SEAT, LEG = 0.04, 0.035                              # fixed: seat thickness, leg half-size


def boxes(th):
    """The chair as boxes: list of (centre_world, half_sizes_local, yaw)."""
    x, y, yaw, sh, w, d, bh = th
    local = [((0.0, 0.0, sh - T_SEAT / 2), (d / 2, w / 2, T_SEAT / 2))]                  # seat
    leg_h = (sh - T_SEAT) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            local.append(((sx * (d / 2 - LEG), sy * (w / 2 - LEG), leg_h), (LEG / 2 + 0.005, LEG / 2 + 0.005, leg_h)))
    local.append(((-d / 2 + 0.02, 0.0, sh + bh / 2), (0.02, w / 2, bh / 2)))           # backrest
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return [(R @ np.array(cl) + np.array([x, y, 0.0]), np.array(h), R) for cl, h in local]


def sdf(points, th):
    """Signed distance of each point to the chair (union of boxes)."""
    best = np.full(len(points), np.inf)
    for cw, h, R in boxes(th):
        q = np.abs((points - cw) @ R) - h
        outside = np.linalg.norm(np.maximum(q, 0), axis=1)
        inside = np.minimum(q.max(axis=1), 0)
        best = np.minimum(best, outside + inside)
    return best


def sample_surface(th, n, noise):
    """LiDAR-like points on the chair's faces (no bottoms), with range noise."""
    pts = []
    bx = boxes(th)
    areas = []
    faces = []
    for cw, h, R in bx:
        for ax in range(3):
            for sgn in (-1, 1):
                if ax == 2 and sgn == -1:
                    continue                                   # nothing sees the underside
                other = [a for a in range(3) if a != ax]
                faces.append((cw, h, R, ax, sgn, other))
                areas.append(4 * h[other[0]] * h[other[1]])
    areas = np.array(areas); counts = rng.multinomial(n, areas / areas.sum())
    for (cw, h, R, ax, sgn, other), k in zip(faces, counts):
        q = np.zeros((k, 3))
        q[:, ax] = sgn * h[ax]
        for o in other:
            q[:, o] = rng.uniform(-h[o], h[o], k)
        pts.append(q @ R.T + cw)
    p = np.vstack(pts)
    return p + rng.normal(0, noise, p.shape)


# ---- the world, the prior and the start ------------------------------------------------------------
TRUE = np.array([0.10, -0.05, np.deg2rad(12), 0.47, 0.48, 0.50, 0.42])
SIGMA_O = 0.01                                          # 1 cm per point
cloud = sample_surface(TRUE, 900, SIGMA_O)
PRIOR_M = np.array([0.0, 0.0, 0.0, 0.45, 0.45, 0.45, 0.45])                # a typical chair, at the detection
PRIOR_SD = np.array([0.5, 0.5, np.deg2rad(60), 0.05, 0.05, 0.05, 0.06])
START = np.array([0.26, -0.18, np.deg2rad(36), 0.40, 0.41, 0.42, 0.36])    # where the detector put it
pi_o, pi_p = 1 / SIGMA_O ** 2, 1 / PRIOR_SD ** 2


LOGS = slice(3, 7)                                     # sizes are optimised as logs: they stay positive


def to_z(th):
    z = th.copy(); z[LOGS] = np.log(th[LOGS]); return z


def to_th(z):
    th = z.copy(); th[LOGS] = np.exp(z[LOGS]); return th


def residuals(th):
    return np.concatenate([np.sqrt(pi_o) * sdf(cloud, th), np.sqrt(pi_p) * (th - PRIOR_M)])


def F(th):
    r = residuals(th)
    return 0.5 * r @ r


def jac(z, eps=1e-5):
    r0 = residuals(to_th(z))
    J = np.empty((len(r0), len(z)))
    for k in range(len(z)):
        d = np.zeros_like(z); d[k] = eps
        J[:, k] = (residuals(to_th(z + d)) - r0) / eps
    return J


# ---- minimise: damped Gauss-Newton (Levenberg-Marquardt), keep every step --------------------------
path, Fs = [START.copy()], [F(START)]
z, lam = to_z(START), 1e-2
for it in range(60):
    th = to_th(z)
    r, J = residuals(th), jac(z)
    A = J.T @ J; g = J.T @ r
    while True:
        step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
        step[2] = np.clip(step[2], -0.2, 0.2)                      # small turns read better on screen
        step[:2] = np.clip(step[:2], -0.08, 0.08)
        if F(to_th(z + step)) < F(th):
            z, lam = z + step, max(lam / 3, 1e-6); break
        lam *= 4
        if lam > 1e8: break
    th = to_th(z)
    path.append(th.copy()); Fs.append(F(th))
    if abs(Fs[-2] - Fs[-1]) < 1e-3 * Fs[-1] and it > 8:
        break
path, Fs = np.array(path), np.array(Fs)
print(f"{len(path) - 1} steps; F {Fs[0]:.0f} -> {Fs[-1]:.1f};  fit - true:",
      np.round(path[-1] - TRUE, 3), " yaw err deg", round(np.degrees(path[-1][2] - TRUE[2]), 2))
if os.environ.get("CHAIR_DRYRUN"):
    sys.exit()

# ---- figure -----------------------------------------------------------------------------------------
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.0, 0.0, 0.64, 1.0], projection="3d")
axF = fig.add_axes([0.70, 0.30, 0.27, 0.45])
cmap = LinearSegmentedColormap.from_list("fit", [GOOD, (0.9, 0.75, 0.2), ACCENT])
norm = Normalize(0, 0.08)


def box_faces(cw, h, R):
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    P = corners @ R.T + cw
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[P[i] for i in f] for f in idx]


def ease(u):
    return 0.5 - 0.5 * np.cos(np.pi * u)


HOLD0, PER_STEP, HOLD1 = int(1.5 * FPS), 24, int(3.0 * FPS)
n_steps = len(path) - 1
n_frames = HOLD0 + n_steps * PER_STEP + HOLD1
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(OUT / "media" / ("chair_fit_preview.mp4" if PREVIEW else "chair_fit.mp4"))],
                      stdin=subprocess.PIPE)

for f in range(n_frames):
    # where are we along the path?
    if f < HOLD0:
        k, u = 0, 0.0
    elif f < HOLD0 + n_steps * PER_STEP:
        k, u = divmod(f - HOLD0, PER_STEP); u = ease(u / PER_STEP)
    else:
        k, u = n_steps - 1, 1.0
    th = path[k] + u * (path[min(k + 1, n_steps)] - path[k])
    F_now = F(th)

    ax.cla()
    ax.set_axis_off()
    ax.set_xlim(-0.55, 0.65); ax.set_ylim(-0.65, 0.55); ax.set_zlim(0.0, 1.0)
    ax.set_box_aspect((1.2, 1.2, 1.0))
    ax.view_init(elev=22, azim=-60 + 25 * f / n_frames)
    # floor grid
    for g in np.linspace(-0.5, 0.5, 6):
        ax.plot([g, g], [-0.6, 0.5], [0, 0], color=MUTED, lw=0.4, alpha=0.35)
        ax.plot([-0.5, 0.6], [g - 0.05, g - 0.05], [0, 0], color=MUTED, lw=0.4, alpha=0.35)
    # the model
    polys = [face for cw, h, R in boxes(th) for face in box_faces(cw, h, R)]
    ax.add_collection3d(Poly3DCollection(polys, facecolor=(*COOL, 0.16), edgecolor=(*COOL, 0.9), linewidths=1.0))
    # the cloud, coloured by distance to the model
    d = np.abs(sdf(cloud, th))
    ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=7, c=cmap(norm(d)), depthshade=False, linewidths=0)
    fig.texts.clear()
    fig.text(0.04, 0.92, "the model (blue) fits itself to the LiDAR points", fontsize=17, color="black")
    fig.text(0.04, 0.875, "each point coloured by its distance to the model:", fontsize=12, color=(0.35, 0.35, 0.35))
    fig.text(0.39, 0.875, "far", fontsize=12, color=ACCENT, fontweight="bold")
    fig.text(0.42, 0.875, "→", fontsize=12, color=(0.35, 0.35, 0.35))
    fig.text(0.445, 0.875, "fits", fontsize=12, color=GOOD, fontweight="bold")
    fig.text(0.04, 0.07, f"step {k + (1 if u >= 1 and f >= HOLD0 else 0) if f >= HOLD0 else 0} of {n_steps}"
                         f"     mean distance {1000 * d.mean():.0f} mm", fontsize=13, color=(0.3, 0.3, 0.3))

    # F, falling
    axF.cla()
    done = k + (1 if u > 0.999 else 0)
    axF.semilogy(np.arange(done + 1), Fs[:done + 1], color=ACCENT, lw=2.5, marker="o", ms=4)
    axF.semilogy([k + u], [F_now], "o", color=ACCENT, ms=10)
    axF.set_xlim(-0.5, n_steps + 0.5); axF.set_ylim(Fs[-1] * 0.5, Fs[0] * 2)
    axF.set_xlabel("step of the minimiser", fontsize=12); axF.set_ylabel("F  (nats, log scale)", fontsize=12)
    axF.set_title("F = misfit of the points + pull of the prior", fontsize=12)
    for sp in ("top", "right"):
        axF.spines[sp].set_visible(False)
    axF.tick_params(labelsize=10)
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if f == n_frames - 1 and not PREVIEW:
        fig.savefig(OUT / "figures" / "chair_fit_poster.png", dpi=100)
    if f == HOLD0 and not PREVIEW:
        fig.savefig(OUT / "figures" / "chair_fit_start.png", dpi=100)

ff.stdin.close(); ff.wait()
print("done:", n_frames, "frames,", n_frames / FPS, "s")
