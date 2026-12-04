"""Day 4: look ahead. Before acting, the robot imagines each candidate future and scores it with G.

A room from above: the robot on the left, a chair it knows only roughly (its 2-sigma circle), the door on the
right (the goal). One decision is slowed down:
  1. imagine: for each candidate a translucent ghost drives the path, casts its imagined rays at the chair (if
     the chair would be in view), the chair's circle shrinks in imagination (dashed), and a bar fills:
       green, below zero: -I, what the look would teach (nats);
       red, above zero:   lambda * d, how far the path's end leaves the door (nats);
       black dot:         G = -I + lambda * d.
  2. choose the lowest G and drive it for real; the look shrinks the chair's belief for real.
  3. imagine again: now the chair is known, every look teaches little, and the door wins.
The look's information about a 2-D position: I = ln(1 + s^2 / s_o^2), with s the belief's sd and
s_o = 0.1 * range the reading's noise. lambda = 0.3 nats per metre. Numbers are illustrative.

Writes media/lookahead.mp4 and figures/lookahead_start.png.  Usage: python3 figures/make_lookahead_video.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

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
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
DARK = (0.15, 0.15, 0.15)

CHAIR = np.array([4.2, 4.0])
DOOR = np.array([9.6, 2.5])
LAM = 0.3
FOV = np.deg2rad(50)                     # half-angle of the camera


def info(sd, pos, heading):
    """What one look from pos, facing heading, would teach about the chair (nats); 0 if out of view."""
    v = CHAIR - pos
    r = np.hypot(*v)
    if abs((np.arctan2(v[1], v[0]) - heading + np.pi) % (2 * np.pi) - np.pi) > FOV:
        return 0.0, sd
    so = 0.1 * r
    post = 1 / np.sqrt(1 / sd ** 2 + 1 / so ** 2)
    return float(np.log(1 + sd ** 2 / so ** 2)), post


def path(a, b, n):
    return np.linspace(a, b, n)


# the two decisions: candidates as (label, end point, heading at the end)
ROUND1 = [("look closely", np.array([3.0, 3.1]), None),
          ("look from here", np.array([1.0, 2.5]), None),
          ("head for the door", np.array([6.0, 2.5]), 0.0)]
ROUND2 = [("look again", None, None),
          ("look from the side", np.array([5.4, 3.0]), None),
          ("go to the door", np.array([9.0, 2.5]), 0.0)]


def score(cands, start, sd):
    out = []
    for lab, end, hd in cands:
        end = start if end is None else end
        if hd is None:
            hd = np.arctan2(*(CHAIR - end)[::-1])
        I, post = info(sd, end, hd)
        prag = LAM * np.hypot(*(DOOR - end))
        out.append(dict(label=lab, end=end, heading=hd, I=I, post=post, prag=prag, G=-I + prag))
    return out


SD0 = 0.6
START = np.array([1.0, 2.5])
R1 = score(ROUND1, START, SD0)
best1 = min(range(3), key=lambda k: R1[k]["G"])
P1 = R1[best1]["end"]; SD1 = R1[best1]["post"]
R2 = score(ROUND2, P1, SD1)
best2 = min(range(3), key=lambda k: R2[k]["G"])
for R, b in ((R1, best1), (R2, best2)):
    print([(c["label"], round(c["I"], 2), round(c["prag"], 2), round(c["G"], 2)) for c in R], "->", R[b]["label"])

# ---- the timeline: a list of frame states ---------------------------------------------------------------
T_GHOST, T_LOOK, T_CHOOSE, T_DRIVE = int(1.6 * FPS), int(1.4 * FPS), int(2.0 * FPS), int(2.6 * FPS)
frames = []


def add(n, **kw):
    for k in range(n):
        frames.append(dict(kw, u=(k + 1) / n))


def decision(R, best, start, sd, rnd):
    shown = []
    add(int(1.2 * FPS), phase="intro", R=R, shown=[], start=start, sd=sd, rnd=rnd, robot=start, cur=None)
    for k in range(3):
        add(T_GHOST, phase="ghost", R=R, shown=list(shown), start=start, sd=sd, rnd=rnd, robot=start, cur=k)
        add(T_LOOK, phase="look", R=R, shown=list(shown), start=start, sd=sd, rnd=rnd, robot=start, cur=k)
        shown.append(k)
    add(T_CHOOSE, phase="choose", R=R, shown=list(shown), start=start, sd=sd, rnd=rnd, robot=start, cur=best)
    add(T_DRIVE, phase="drive", R=R, shown=list(shown), start=start, sd=sd, rnd=rnd, robot=start, cur=best)


decision(R1, best1, START, SD0, 1)
decision(R2, best2, P1, SD1, 2)
add(int(2.5 * FPS), phase="end", R=R2, shown=[0, 1, 2], start=P1, sd=SD1, rnd=2, robot=R2[best2]["end"], cur=best2)
print("frames:", len(frames), "=", round(len(frames) / FPS, 1), "s")


def ease(u):
    return 0.5 - 0.5 * np.cos(np.pi * min(max(u, 0), 1))


def draw_robot(ax, p, h, alpha=1.0, col=(0.2, 0.2, 0.2)):
    tri = np.array([[0.32, 0], [-0.2, 0.2], [-0.2, -0.2]]) @ np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]]) + p
    ax.add_patch(Polygon(tri, closed=True, fc=(*col, alpha) if len(col) == 3 else col, ec=(0, 0, 0, alpha), lw=1, zorder=8))


fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.02, 0.14, 0.58, 0.68])
axB = fig.add_axes([0.67, 0.2, 0.3, 0.56])
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(HERE / "media" / ("lookahead_preview.mp4" if PREVIEW else "lookahead.mp4"))],
                      stdin=subprocess.PIPE)
for fi, F in enumerate(frames):
    ax.cla(); axB.cla(); fig.texts.clear()
    ax.set_xlim(-0.2, 10.2); ax.set_ylim(-0.2, 5.4); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 10, 5.2, fc=(0.97, 0.97, 0.99), ec=DARK, lw=2.5))
    ax.add_patch(Rectangle((9.92, 1.9), 0.16, 1.2, fc=GOOD, ec="none", zorder=3))
    ax.text(9.7, 1.6, "the door:\nthe goal", ha="right", va="top", fontsize=11, color=GOOD)
    ax.add_patch(Rectangle(CHAIR - 0.18, 0.36, 0.36, fc=(*WARM, 0.8), ec="k", lw=1, zorder=4))
    R, ph, u, cur = F["R"], F["phase"], F["u"], F["cur"]
    sd_now = F["sd"]
    # the real belief
    sd_real = sd_now
    if ph == "drive" and R[cur]["I"] > 0:
        sd_real = sd_now + (R[cur]["post"] - sd_now) * ease((u - 0.6) / 0.4)
    if ph == "end":
        sd_real = sd_now
    ax.add_patch(Circle(CHAIR, 2 * sd_real, fc=(*COOL, 0.12), ec=COOL, lw=2, zorder=3))
    ax.text(CHAIR[0], CHAIR[1] + 2 * sd_real + 0.12, f"the chair: ±{sd_real * 100:.0f} cm", ha="center", fontsize=11, color=COOL)
    # imagined futures
    for k, c in enumerate(R):
        if k not in F["shown"] and not (k == cur and ph in ("ghost", "look")):
            continue
        active = (k == cur and ph in ("ghost", "look"))
        col = ACCENT if (ph in ("choose", "drive", "end") and k == cur) else MUTED
        ax.plot([F["start"][0], c["end"][0]], [F["start"][1], c["end"][1]], ls="--", lw=2.2 if active or col is ACCENT else 1.2, color=col, zorder=2)
        ax.text(c["end"][0], c["end"][1] - 0.42, c["label"], ha="center", fontsize=10.5, color=col, zorder=6)
    if ph in ("ghost", "look"):
        c = R[cur]
        s = ease(u) if ph == "ghost" else 1.0
        gp = F["start"] + (c["end"] - F["start"]) * s
        hd = np.arctan2(*(c["end"] - F["start"])[::-1]) if np.hypot(*(c["end"] - F["start"])) > 1e-6 else c["heading"]
        if ph == "look":
            hd = c["heading"]
        draw_robot(ax, gp, hd, alpha=0.35, col=COOL)
        if ph == "look":
            if c["I"] > 0:
                for da in np.linspace(-0.12, 0.12, 5):
                    d = CHAIR - c["end"]
                    rot = np.array([[np.cos(da), -np.sin(da)], [np.sin(da), np.cos(da)]])
                    e = c["end"] + rot @ d
                    ax.plot([c["end"][0], e[0]], [c["end"][1], e[1]], color=(*COOL, 0.5), lw=1.2, zorder=2)
                sd_im = sd_now + (c["post"] - sd_now) * ease(u)
                ax.add_patch(Circle(CHAIR, 2 * sd_im, fc="none", ec=COOL, lw=2, ls="--", zorder=5))
            else:
                ax.text(c["end"][0] + 0.2, c["end"][1] + 0.5, "the chair is out of view:\nnothing to learn", fontsize=10, color=MUTED)
    # the real robot
    if ph == "drive":
        c = R[cur]
        s = ease(u / 0.6)
        rp = F["start"] + (c["end"] - F["start"]) * s
        hd = np.arctan2(*(c["end"] - F["start"])[::-1]) if np.hypot(*(c["end"] - F["start"])) > 1e-6 else c["heading"]
        if u > 0.6:
            hd = c["heading"]
            if c["I"] > 0:
                for da in np.linspace(-0.12, 0.12, 5):
                    d = CHAIR - c["end"]
                    rot = np.array([[np.cos(da), -np.sin(da)], [np.sin(da), np.cos(da)]])
                    e = c["end"] + rot @ d
                    ax.plot([c["end"][0], e[0]], [c["end"][1], e[1]], color=WARM, lw=1.5, zorder=2)
        draw_robot(ax, rp, hd)
    elif ph == "end":
        draw_robot(ax, R[cur]["end"], 0.0)
    else:
        h0 = np.arctan2(*(CHAIR - F["start"])[::-1])
        draw_robot(ax, F["start"], h0)
    # the bars
    for k, c in enumerate(R):
        if k in F["shown"] or (k == cur and ph == "look"):
            fill = ease(u) if (k == cur and ph == "look") else 1.0
            win = ph in ("choose", "drive", "end") and k == cur
            axB.bar(k, -c["I"] * fill, color=(*GOOD, 0.75), width=0.6)
            axB.bar(k, c["prag"] * fill, color=(*ACCENT, 0.6), width=0.6)
            if fill > 0.99:
                axB.plot(k, c["G"], "o", color="k", ms=11, zorder=5)
                axB.text(k + 0.42, c["G"], f"{c['G']:+.1f}", va="center", fontsize=10.5, fontweight="bold" if win else "normal",
                         color=ACCENT if win else "k")
            if win:
                axB.add_patch(Rectangle((k - 0.38, -3.9), 0.76, 7.0, fc="none", ec=ACCENT, lw=2.5))
    axB.axhline(0, color="k", lw=1)
    axB.set_xlim(-0.6, 3.1); axB.set_ylim(-3.9, 3.2)
    axB.set_xticks(range(3)); axB.set_xticklabels([c["label"].replace(" ", "\n", 1) for c in R], fontsize=10)
    axB.set_ylabel("nats", fontsize=11)
    axB.text(-0.55, 3.0, "how far from the door", fontsize=10, color=ACCENT, va="top")
    axB.text(-0.55, -3.75, "what the look would teach", fontsize=10, color=GOOD, va="bottom")
    for s_ in ("top", "right"):
        axB.spines[s_].set_visible(False)
    title = {1: "Look ahead: imagine each future, score it, then act", 2: "Then imagine again, from where it now stands"}[F["rnd"]]
    fig.text(0.02, 0.93, title, fontsize=18)
    msg = {"intro": "three things it could do next",
           "ghost": f"imagining: {R[cur]['label']}" if cur is not None else "",
           "look": f"imagining: {R[cur]['label']} — what would it see, how sure would it become?" if cur is not None else "",
           "choose": f"lowest G: {R[cur]['label']}" if cur is not None else "",
           "drive": f"now for real: {R[cur]['label']}" if cur is not None else "",
           "end": "the chair is known: every look teaches little, so the door wins"}[ph]
    fig.text(0.02, 0.875, msg, fontsize=13, color=(0.3, 0.3, 0.3))
    fig.text(0.64, 0.83, "G = − what it would teach + how far from the goal", fontsize=11.5, color=DARK)
    fig.text(0.02, 0.06, "dashed: imagined;  solid: real.  The robot never moves to find out: it predicts, then moves once.",
             fontsize=11.5, color=(0.35, 0.35, 0.35))
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if fi == int(1.0 * FPS) and not PREVIEW:
        fig.savefig(HERE / "figures" / "lookahead_start.png", dpi=100)
ff.stdin.close(); ff.wait()
print("done")
