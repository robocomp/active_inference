"""Day 2 resume: a door is first estimated from a LiDAR scan, then its leaf is tracked as it opens.

Phase 1 (estimate): a door model (opening centre c along the wall, wall distance d, wall yaw, width w,
height h, leaf angle phi) starts where a detector would put it, and a damped Gauss-Newton minimiser lowers
F = 1/2 pi_o sum_i d_i^2 + prior, as for the chair.
Phase 2 (track): the wall and frame are now known; the leaf opens. Each new scan is one step of the
recursion: predict (last belief over phi, widened by process noise, becomes the prior), update (a few
Gauss-Newton steps on F in phi; the curvature gives sigma_phi). The right panels show F (at the prediction
and after the update) and the leaf angle with its +-2 sigma band against the truth.

Writes media/door_track.mp4 and figures/door_track_start.png (run from slides/).
Usage: python3 figures/make_door_track_video.py [--preview]     (DOOR_DRYRUN=1: fit only, no video)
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
OUT = Path(os.environ.get("DOOR_OUT", HERE))
PREVIEW = "--preview" in sys.argv
FPS = 30
W_IN, H_IN, DPI = (12.8, 7.2, 50) if PREVIEW else (12.8, 7.2, 100)
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
rng = np.random.default_rng(5)

ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255

SENSOR = np.array([0.0, -2.6, 1.1])                    # the LiDAR, in front of the wall
WALL_T, LEAF_T, SIDE, TOP = 0.01, 0.02, 0.7, 2.4       # fixed sizes


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def boxes(th):
    """The door as boxes (centre_world, half_sizes_local, R). th = [c, d, yaw, w, h, phi]."""
    c, d, yaw, w, h, phi = th
    Rw, o = rz(yaw), np.array([c, d, 0.0])
    loc = [((-w / 2 - SIDE / 2, WALL_T / 2, TOP / 2), (SIDE / 2, WALL_T / 2, TOP / 2), np.eye(3)),    # wall, left
           ((w / 2 + SIDE / 2, WALL_T / 2, TOP / 2), (SIDE / 2, WALL_T / 2, TOP / 2), np.eye(3)),     # wall, right
           ((0.0, WALL_T / 2, (h + TOP) / 2), (w / 2, WALL_T / 2, (TOP - h) / 2), np.eye(3))]        # lintel
    Rl = rz(-phi)                                                                                   # the leaf opens towards the LiDAR
    hinge = np.array([-w / 2, 0.0, 0.0])
    loc.append((hinge + Rl @ np.array([w / 2 - 0.005, -LEAF_T / 2, h / 2]), (w / 2 - 0.005, LEAF_T / 2, h / 2), Rl))
    return [(Rw @ np.array(cl) + o, np.array(hh), Rw @ R) for cl, hh, R in loc]


def sdf(points, th):
    best = np.full(len(points), np.inf)
    for cw, h, R in boxes(th):
        q = np.abs((points - cw) @ R) - h
        best = np.minimum(best, np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0))
    return best


def scan(th, density, noise):
    """Points on the faces the LiDAR sees (facing it), with noise."""
    pts = []
    for cw, h, R in boxes(th):
        for ax in range(3):
            for sgn in (-1, 1):
                normal = R[:, ax] * sgn
                fc = cw + normal * h[ax]
                if normal @ (SENSOR - fc) <= 0 or (ax == 2 and sgn == -1):
                    continue
                other = [a for a in range(3) if a != ax]
                k = rng.poisson(density * 4 * h[other[0]] * h[other[1]])
                q = np.zeros((k, 3)); q[:, ax] = sgn * h[ax]
                for o_ in other:
                    q[:, o_] = rng.uniform(-h[o_], h[o_], k)
                pts.append(q @ R.T + cw)
    p = np.vstack(pts)
    return p + rng.normal(0, noise, p.shape)


SIGMA_O = 0.012
pi_o = 1 / SIGMA_O ** 2
DENS = 90                                               # points per square metre

# ---- phase 1: estimate the door ---------------------------------------------------------------------
TRUE0 = np.array([0.05, 0.30, np.deg2rad(8), 0.88, 2.02, np.deg2rad(12)])
cloud0 = scan(TRUE0, DENS, SIGMA_O)
PRIOR_M = np.array([0.0, 0.2, 0.0, 0.85, 2.00, 0.0])
PRIOR_SD = np.array([0.5, 0.5, np.deg2rad(30), 0.05, 0.05, np.deg2rad(45)])
START = np.array([0.24, 0.12, np.deg2rad(-8), 0.78, 1.90, np.deg2rad(0)])
pi_p = 1 / PRIOR_SD ** 2
LOGS = slice(3, 5)


def to_z(th):
    z = th.copy(); z[LOGS] = np.log(th[LOGS]); return z


def to_th(z):
    th = z.copy(); th[LOGS] = np.exp(z[LOGS]); return th


def residuals(th, cloud, mz, S):
    """Point misfits, then the prior as S (z - mz): S^T S is the prior precision, in z coordinates."""
    return np.concatenate([np.sqrt(pi_o) * sdf(cloud, th), S @ (to_z(th) - mz)])


def F_of(th, cloud, mz, S):
    r = residuals(th, cloud, mz, S); return 0.5 * r @ r


def lm(z, cloud, mz, S, iters, keep=None):
    """Damped Gauss-Newton on all parameters; returns the path of theta, of F, and the last J^T J."""
    path, Fs = [to_th(z)], [F_of(to_th(z), cloud, mz, S)]
    lam = 1e-2
    for it in range(iters):
        th = to_th(z); r = residuals(th, cloud, mz, S)
        J = np.zeros((len(r), len(z)))
        for k in range(len(z)):
            dz = np.zeros_like(z); dz[k] = 1e-6
            J[:, k] = (residuals(to_th(z + dz), cloud, mz, S) - r) / 1e-6
        A, g = J.T @ J, J.T @ r
        while True:
            st = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            if keep is not None: st = np.clip(st, -keep, keep)
            if F_of(to_th(z + st), cloud, mz, S) < F_of(th, cloud, mz, S):
                z, lam = z + st, max(lam / 3, 1e-7); break
            lam *= 4
            if lam > 1e8: break
        path.append(to_th(z)); Fs.append(F_of(to_th(z), cloud, mz, S))
        if abs(Fs[-2] - Fs[-1]) < 1e-4 * Fs[-1] and it > 3: break
    return path, Fs, A


PRIOR_SD_Z = PRIOR_SD.copy(); PRIOR_SD_Z[LOGS] = PRIOR_SD[LOGS] / PRIOR_M[LOGS]       # sizes: relative spread
path1, F1, A1 = lm(to_z(START), cloud0, to_z(PRIOR_M), np.diag(1 / PRIOR_SD_Z), 60,
                   keep=np.array([0.06, 0.06, 0.12, 0.05, 0.05, 0.12]))
est = path1[-1]
print(f"estimate: {len(path1) - 1} steps; F {F1[0]:.0f} -> {F1[-1]:.0f}; err", np.round(est - TRUE0, 3),
      "phi err deg", round(np.degrees(est[5] - TRUE0[5]), 2))

# ---- phase 2: track the leaf: the full recursion, all six parameters ------------------------------
SCAN_HZ = 10
T_TRACK = 11.0
n_scans = int(T_TRACK * SCAN_HZ)
t_s = np.arange(n_scans) / SCAN_HZ
phi_true = np.deg2rad(12 + 63 * (0.5 - 0.5 * np.cos(np.pi * np.clip(t_s / 6.5, 0, 1))))   # opens to 75 deg
phi_true -= np.deg2rad(20) * (0.5 - 0.5 * np.cos(np.pi * np.clip((t_s - 7.5) / 3.0, 0, 1)))  # then swings back a little
Q = np.zeros((6, 6)); Q[5, 5] = np.deg2rad(2.5) ** 2                                         # only the leaf moves
z_m, C = to_z(est), np.linalg.inv(A1)                    # the belief after phase 1
track = []                                               # (t, phi_true, mu, sd, F_pred, F_post, cloud, theta)
for i in range(n_scans):
    truth = TRUE0.copy(); truth[5] = phi_true[i]
    cl = scan(truth, DENS, SIGMA_O)
    C_pred = C + Q                                       # predict: the old belief, widened where things move
    S = np.linalg.cholesky(np.linalg.inv(C_pred)).T
    F_pred = F_of(to_th(z_m), cl, z_m, S)
    p2, F2, A = lm(z_m.copy(), cl, z_m, S, 6)            # update: lower F, the old belief as the prior
    z_m, C = to_z(p2[-1]), np.linalg.inv(A)
    th = to_th(z_m)
    track.append((t_s[i], phi_true[i], th[5], np.sqrt(C[5, 5]), F_pred, F2[-1], cl, th))
err = np.degrees([abs(r[2] - r[1]) for r in track])
print(f"track: {n_scans} scans; |phi err| mean {err.mean():.2f} deg, max {err.max():.2f}; sd mean {np.degrees(np.mean([r[3] for r in track])):.2f} deg")
if os.environ.get("DOOR_DRYRUN"):
    sys.exit()

# ---- figure -----------------------------------------------------------------------------------------
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.0, 0.0, 0.62, 0.92], projection="3d")
axF = fig.add_axes([0.70, 0.56, 0.27, 0.30])
axA = fig.add_axes([0.70, 0.12, 0.27, 0.30])
cmap = LinearSegmentedColormap.from_list("fit", [GOOD, (0.9, 0.75, 0.2), ACCENT])
norm = Normalize(0, 0.08)


def box_faces(cw, h, R):
    corners = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    P = corners @ R.T + cw
    idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return [[P[i] for i in f] for f in idx]


def ease(u):
    return 0.5 - 0.5 * np.cos(np.pi * u)


n1 = len(path1) - 1
HOLD0, PER_STEP, HOLD1, PER_SCAN, HOLD2 = int(1.5 * FPS), 18, int(1.5 * FPS), FPS // SCAN_HZ, int(2.0 * FPS)
frames = []
frames += [("est", 0, 0.0)] * HOLD0
frames += [("est", k, ease(j / PER_STEP)) for k in range(n1) for j in range(PER_STEP)]
frames += [("est", n1 - 1, 1.0)] * HOLD1
frames += [("trk", i, 0.0) for i in range(n_scans) for _ in range(PER_SCAN)]
frames += [("trk", n_scans - 1, 0.0)] * HOLD2
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(OUT / "media" / ("door_track_preview.mp4" if PREVIEW else "door_track.mp4"))],
                      stdin=subprocess.PIPE)
F_all_est = np.array(F1)
x_est = np.arange(len(F_all_est))
x_trk = n1 + 1 + np.arange(n_scans)

for f, (phase, k, u) in enumerate(frames):
    if phase == "est":
        th = path1[k] + u * (path1[min(k + 1, n1)] - path1[k]); cloud = cloud0
        title, sub = "1. estimate the door", "wall, opening, width, height and leaf angle: a damped Gauss-Newton step at a time"
    else:
        rec = track[k]; th, cloud = rec[7], rec[6]
        title, sub = "2. track the leaf as it opens", "each new scan: predict (last belief + process noise), then update on F"
    ax.cla(); ax.set_axis_off()
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.3, 1.1); ax.set_zlim(0, 2.4)
    ax.set_box_aspect((2.8, 2.4, 2.4))
    ax.view_init(elev=16, azim=-72 + 18 * f / len(frames))
    for g in np.linspace(-1.2, 1.2, 7):
        ax.plot([g, g], [-1.3, 1.0], [0, 0], color=MUTED, lw=0.4, alpha=0.3)
        ax.plot([-1.3, 1.3], [g * 0.9 - 0.1, g * 0.9 - 0.1], [0, 0], color=MUTED, lw=0.4, alpha=0.3)
    bx = boxes(th)
    wall_polys = [fc for b in bx[:3] for fc in box_faces(*b)]
    ax.add_collection3d(Poly3DCollection(wall_polys, facecolor=(*COOL, 0.10), edgecolor=(*COOL, 0.75), linewidths=0.8))
    ax.add_collection3d(Poly3DCollection(box_faces(*bx[3]), facecolor=(*ACCENT, 0.18), edgecolor=(*ACCENT, 0.9), linewidths=1.1))
    d = np.abs(sdf(cloud, th))
    ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=4, c=cmap(norm(d)), depthshade=False, linewidths=0)
    fig.texts.clear()
    fig.text(0.04, 0.93, title, fontsize=18, color="black")
    fig.text(0.04, 0.89, sub, fontsize=11.5, color=(0.35, 0.35, 0.35))
    fig.text(0.04, 0.05, f"points coloured by their distance to the model: green fits, red far.   mean distance {1000 * d.mean():.0f} mm",
             fontsize=11.5, color=(0.3, 0.3, 0.3))
    # F panel
    axF.cla()
    done = k + (1 if u > 0.999 else 0) if phase == "est" else n1
    axF.semilogy(x_est[:done + 1], F_all_est[:done + 1], color=COOL, lw=2.2, marker="o", ms=3, label="estimating")
    if phase == "trk":
        Fp = np.array([r[4] for r in track[:k + 1]]); Fu = np.array([r[5] for r in track[:k + 1]])
        axF.semilogy(x_trk[:k + 1], Fp, color=ACCENT, lw=1.0, alpha=0.55, label="at the prediction")
        axF.semilogy(x_trk[:k + 1], Fu, color=ACCENT, lw=2.2, label="after the update")
        axF.legend(fontsize=8.5, loc="center right", frameon=False)
    axF.axvline(n1 + 0.5, color=MUTED, lw=0.8, ls=":")
    axF.set_xlim(-0.5, x_trk[-1] + 1); axF.set_ylim(min(F1[-1], min(r[5] for r in track)) * 0.6, F1[0] * 2)
    axF.set_title("F", fontsize=13, loc="left"); axF.tick_params(labelsize=9)
    axF.set_xticks([0, n1, x_trk[-1]]); axF.set_xticklabels(["", "scan 1", f"scan {n_scans}"], fontsize=9)
    axF.text(n1 + 2, F1[0] * 0.6, "← estimate", fontsize=9, ha="left", color=COOL)
    axF.text(n1 + n_scans * 0.55, F1[0] * 0.6, "track →", fontsize=9, ha="center", color=ACCENT)
    # angle panel
    axA.cla()
    tt = np.arange(n_scans) / SCAN_HZ
    axA.plot(tt, np.degrees(phi_true), color=MUTED, lw=1.5, ls="--", label="true angle")
    if phase == "trk":
        mus = np.degrees([r[2] for r in track[:k + 1]]); sds = np.degrees([r[3] for r in track[:k + 1]])
        axA.fill_between(tt[:k + 1], mus - 2 * sds, mus + 2 * sds, color=ACCENT, alpha=0.25, lw=0)
        axA.plot(tt[:k + 1], mus, color=ACCENT, lw=2.0, label="belief  μ ± 2σ")
    axA.set_xlim(0, T_TRACK); axA.set_ylim(0, 85)
    axA.set_xlabel("time (s)", fontsize=10); axA.set_title("leaf angle (deg)", fontsize=13, loc="left")
    axA.legend(fontsize=8.5, loc="lower right", frameon=False); axA.tick_params(labelsize=9)
    for a_ in (axF, axA):
        for sp in ("top", "right"): a_.spines[sp].set_visible(False)
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if f == HOLD0 and not PREVIEW:
        fig.savefig(OUT / "figures" / "door_track_start.png", dpi=100)

ff.stdin.close(); ff.wait()
print("done:", len(frames), "frames,", len(frames) / FPS, "s")
