"""Day 4: how the chair prices a look (the lab's section 9 model).

The chair's belief: a 2-D Gaussian on its position. A look from standpoint c measures the position with
R = s_r^2 u u^T + (s_b r)^2 n n^T (range well, bearing badly), and the detector fires with
P(detect) = sigm((f - f_min)/w) sigm((f_max - f)/w), f = size / (2 r). The look would teach
E[dH] = P(detect) * 1/2 ln(|Sigma| / |Sigma_after|), Sigma_after = (Sigma^-1 + R^-1)^-1.
Writes figures/d4_chair_nats.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

HERE = Path(__file__).resolve().parent
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
plt.rcParams.update({"font.size": 12})

F_MIN, F_MAX, F_W = 0.10, 0.60, 0.06
S_R, S_B = 0.08, 0.10                       # illustrative: a noisier sensor than the lab's, so the ellipses show
SIZE = 0.5
MU = np.array([0.0, 0.0])
SIG = np.diag([0.30 ** 2, 0.30 ** 2])


def sigm(x):
    return 1 / (1 + np.exp(-x))


def look(c):
    d = MU - c; r = np.hypot(*d); u = d / r; n = np.array([-u[1], u[0]])
    R = S_R ** 2 * np.outer(u, u) + (S_B * r) ** 2 * np.outer(n, n)
    f = SIZE / (2 * r)
    pd = sigm((f - F_MIN) / F_W) * sigm((F_MAX - f) / F_W)
    post = np.linalg.inv(np.linalg.inv(SIG) + np.linalg.inv(R))
    dH = 0.5 * np.log(np.linalg.det(SIG) / np.linalg.det(post))
    return R, post, pd, dH, r


def ell(ax, mu, S, **kw):
    w, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(mu, 2 * 2 * np.sqrt(w[1]), 2 * 2 * np.sqrt(w[0]), angle=ang, **kw))


views = [("close", np.array([0.0, -1.0])), ("far", np.array([-3.5, 0.0]))]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, (name, c) in zip(axes, views):
    R, post, pd, dH, r = look(c)
    ax.add_patch(Rectangle(MU - 0.06, 0.12, 0.12, fc="none", ec=WARM, lw=2, zorder=7))
    ell(ax, MU, SIG, fc=(*COOL, 0.10), ec=COOL, lw=2.2, ls="--", zorder=2)
    ell(ax, MU, R, fc="none", ec=(0.4, 0.4, 0.4), lw=1.6, ls=":", zorder=4)
    ell(ax, MU, post, fc=(*COOL, 0.35), ec=COOL, lw=2.4, zorder=5)
    u = (c - MU) / np.hypot(*(c - MU))
    edge = MU + 0.95 * u
    ax.annotate("", MU + 0.72 * u, edge, arrowprops=dict(arrowstyle="->", lw=2, color=(0.2, 0.2, 0.2)))
    ax.text(*(edge + 0.07 * u), f"the robot,\n{r:.1f} m away", ha="center", va="top" if u[1] < 0 else "center", fontsize=11)
    ax.set_xlim(-2.2, 1.0); ax.set_ylim(-1.25, 0.85); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"look from {name}", fontsize=13)
    ax.text(-2.15, 0.8, f"seen: {pd:.0%}\nwould teach: {dH:.1f} nats\noffer: {pd:.2f} × {dH:.1f} = {pd * dH:.1f}",
            fontsize=12, va="top", ha="left", color=ACCENT, fontweight="bold")
    print(name, "pd", round(pd, 2), "dH", round(dH, 2), "offer", round(pd * dH, 2))
fig.text(0.5, 0.9, "dashed: the chair's belief now     dotted: what one look would measure     solid: the belief after it",
         ha="center", fontsize=11, color=(0.3, 0.3, 0.3))
fig.subplots_adjust(wspace=0.05, top=0.8)
fig.savefig(HERE / "d4_chair_nats.pdf", bbox_inches="tight")
