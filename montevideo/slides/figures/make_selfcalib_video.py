"""Day 5: the primal concept. The robot calibrates its own body while it works (illustrative).

The robot drives an ordinary tour; its wheels and gyro read with unknown scales k_v and k_w (exaggerated here:
the wheels under-read 6 %, the gyro over-reads 7 %, so the drift is visible). The left panel shows the true path
and the odometry path re-read with the robot's CURRENT estimate of (k_v, k_w): the same raw readings, integrated
again from the start with what it has learned. The right panels: each scale's estimate with its 2-sigma band,
and what one deliberate spin would teach now, in nats.
  - straight stretches teach the wheel scale, turns teach the gyro scale (each covariate loads its own parameter);
  - on a long straight corridor the gyro scale learns nothing, so the spin's offer stays high;
  - the robot spins two whole turns and stops on its start heading: the turn is exactly 4 pi, no map in it;
    the offer collapses and the odometry path snaps onto the truth.
Inference: a scalar Kalman update per parameter per step, y = k + noise / |covariate|.

Writes media/selfcalib.mp4 and figures/selfcalib_start.png.  Usage: python3 figures/make_selfcalib_video.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

HERE = Path(__file__).resolve().parent.parent
PREVIEW = "--preview" in sys.argv
DRY = "--dry" in sys.argv
C_V = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--cv=")), 4))
C_W = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--cw=")), 3))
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
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
DARK = (0.15, 0.15, 0.15)

KV_TRUE, KW_TRUE = 1.06, 0.93          # true = odometry reading x k
SIG0 = 0.06                            # prior sd of each scale
R_V, R_W = 0.04, 0.05                  # noise of one step's evidence, per metre / per radian
DT = 1 / FPS
rng = np.random.default_rng(4)

# ---- the tour: (v m/s, w rad/s, seconds) --------------------------------------------------------------
SEGS = [(0.6, 0.0, 4.0), (0.0, 0.8, np.pi / 2 / 0.8), (0.6, 0.0, 3.0), (0.0, 0.8, np.pi / 2 / 0.8),
        (0.6, 0.0, 2.0), (0.0, -0.8, np.pi / 2 / 0.8), (0.7, 0.0, 9.0),               # a long straight corridor
        (0.0, 0.0, 1.5),                                                              # it decides to spin
        (0.0, 1.2, 4 * np.pi / 1.2),                                                  # two whole turns, back to its heading
        (0.0, 0.0, 1.0), (0.6, 0.0, 3.0)]
EVENTS = {6: "a long straight corridor: the wheels keep learning, the gyro learns nothing",
          7: "a spin would teach the gyro a lot: the offer wins",
          8: "two whole turns, back to the start heading: exactly 4π, no map in that number",
          10: "the same raw readings, re-read with what it learned, now match the truth"}
steps = []
for si, (v, w, T) in enumerate(SEGS):
    for _ in range(int(round(T * FPS))):
        steps.append((v * DT, w * DT, si))

x = np.zeros(3); truth = [x.copy()]
raw = []                                      # what the encoders and gyro read
kv, kw, Pv, Pw = 1.0, 1.0, SIG0 ** 2, SIG0 ** 2
hist = []
for ds, dth, si in steps:
    x = x + np.array([ds * np.cos(x[2] + dth / 2), ds * np.sin(x[2] + dth / 2), dth])
    truth.append(x.copy())
    raw.append((ds / KV_TRUE, dth / KW_TRUE))
    # evidence from the localiser's corrections: a noisy look at k, as sharp as the covariate is large
    if ds > 0:
        r = R_V ** 2 * DT / ds ** 2 * C_V
        y = KV_TRUE + np.sqrt(r) * rng.standard_normal()
        K = Pv / (Pv + r); kv += K * (y - kv); Pv *= (1 - K)
    if abs(dth) > 0 and si != 8:
        r = R_W ** 2 * DT / dth ** 2 * C_W
        y = KW_TRUE + np.sqrt(r) * rng.standard_normal()
        K = Pw / (Pw + r); kw += K * (y - kw); Pw *= (1 - K)
    hist.append((kv, Pv, kw, Pw, si))
    # the spin: a closure, credited when it ends (the turn is known to be exactly 4 pi)
    if si == 8 and (len(hist) == len(steps) or steps[len(hist)][2] != 8):
        r = (0.02 / (4 * np.pi)) ** 2
        K = Pw / (Pw + r); kw += K * (KW_TRUE + np.sqrt(r) * rng.standard_normal() - kw); Pw *= (1 - K)
        hist[-1] = (kv, Pv, kw, Pw, si)
truth = np.array(truth); raw = np.array(raw)
SPIN_INFO = (4 * np.pi / 0.02) ** 2


def offer(Pw):
    """What one spin would teach about the gyro scale now (nats)."""
    return 0.5 * np.log(1 + SPIN_INFO * Pw)


def reread(n, kv, kw):
    p = np.zeros(3); out = [p.copy()]
    for ds, dth in raw[:n]:
        ds, dth = ds * kv, dth * kw
        p = p + np.array([ds * np.cos(p[2] + dth / 2), ds * np.sin(p[2] + dth / 2), dth])
        out.append(p.copy())
    return np.array(out)


N = len(steps)
HOLD = int(2.5 * FPS)
print("frames", N + HOLD, "s", (N + HOLD) / FPS, " final kv", round(hist[-1][0], 4), "kw", round(hist[-1][2], 4))
tt = np.arange(N) * DT
KV = np.array([h[0] for h in hist]); SV = np.sqrt([h[1] for h in hist])
KW = np.array([h[2] for h in hist]); SW = np.sqrt([h[3] for h in hist])
OF = np.array([offer(h[3]) for h in hist])
print("offer: start", round(offer(SIG0 ** 2), 2), " before spin", round(OF[[i for i, h in enumerate(hist) if h[4] == 7][-1]], 2), " end", round(OF[-1], 2))
i6 = [i for i, h in enumerate(hist) if h[4] == 6][0]
print("at corridor start: kv", round(KV[i6], 3), "+-", round(SV[i6], 3), " kw", round(KW[i6], 3), "+-", round(SW[i6], 3), "; before spin kw sd", round(SW[[i for i, h in enumerate(hist) if h[4] == 7][-1]], 3))
if DRY:
    sys.exit()

fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.02, 0.1, 0.5, 0.75])
a1 = fig.add_axes([0.6, 0.62, 0.36, 0.2]); a2 = fig.add_axes([0.6, 0.36, 0.36, 0.2]); a3 = fig.add_axes([0.6, 0.1, 0.36, 0.17])
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(HERE / "media" / ("selfcalib_preview.mp4" if PREVIEW else "selfcalib.mp4"))],
                      stdin=subprocess.PIPE)
lo, hi = truth[:, :2].min(0) - 1.2, truth[:, :2].max(0) + 1.2
for k in range(N + HOLD):
    i = min(k, N - 1)
    kv, Pv, kw, Pw, si = hist[i]
    for a_ in (ax, a1, a2, a3):
        a_.cla()
    fig.texts.clear()
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.plot(truth[:i + 2, 0], truth[:i + 2, 1], color="k", lw=2.4, label="where it really went")
    od = reread(i + 1, kv, kw)
    ax.plot(od[:, 0], od[:, 1], color=ACCENT, lw=2.2, ls="--", label="its odometry, read with what it knows now")
    p = truth[i + 1]
    tri = np.array([[0.3, 0], [-0.18, 0.16], [-0.18, -0.16]]) @ np.array([[np.cos(p[2]), np.sin(p[2])], [-np.sin(p[2]), np.cos(p[2])]]) + p[:2]
    ax.add_patch(Polygon(tri, closed=True, fc=(0.2, 0.2, 0.2), zorder=6))
    if si == 8:
        ax.text(p[0], p[1] + 0.45, "spinning", ha="center", fontsize=12, color=WARM, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11, frameon=False)
    for a_, est, sd, tr, ttl in ((a1, KV, SV, KV_TRUE, "wheel scale: learnt on straights"), (a2, KW, SW, KW_TRUE, "gyro scale: learnt on turns")):
        a_.fill_between(tt[:i + 1], est[:i + 1] - 2 * sd[:i + 1], est[:i + 1] + 2 * sd[:i + 1], color=(*COOL, 0.2))
        a_.plot(tt[:i + 1], est[:i + 1], color=COOL, lw=2)
        a_.axhline(tr, color="k", lw=1, ls=":")
        a_.set_xlim(0, tt[-1]); a_.set_ylim(0.84, 1.16)
        a_.set_title(ttl, fontsize=12, loc="left")
        a_.tick_params(labelsize=9)
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    a1.text(tt[-1], KV_TRUE + 0.012, "truth", ha="right", fontsize=9)
    a3.fill_between(tt[:i + 1], 0, OF[:i + 1], color=(*WARM, 0.5))
    a3.plot(tt[:i + 1], OF[:i + 1], color=WARM, lw=2)
    a3.set_xlim(0, tt[-1]); a3.set_ylim(0, OF.max() * 1.15)
    a3.set_title(f"what one spin would teach now: {OF[i]:.1f} nats", fontsize=12, loc="left")
    a3.set_xlabel("seconds of ordinary work", fontsize=10); a3.tick_params(labelsize=9)
    for s_ in ("top", "right"):
        a3.spines[s_].set_visible(False)
    fig.text(0.02, 0.93, "The primal concept: the robot learns its own body while it works", fontsize=18)
    fig.text(0.02, 0.885, EVENTS.get(si, "ordinary work: every metre and every turn is calibration data"), fontsize=13, color=(0.3, 0.3, 0.3))
    fig.text(0.02, 0.04, "illustrative: errors exaggerated (wheels −6 %, gyro +7 %) so the drift shows", fontsize=10.5, color=MUTED)
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if k == int(2.0 * FPS) and not PREVIEW:
        fig.savefig(HERE / "figures" / "selfcalib_start.png", dpi=100)
ff.stdin.close(); ff.wait()
print("done")
