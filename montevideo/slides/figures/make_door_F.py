"""Day 4: the door's F is a smooth function of the leaf's angle (frame after "The door as a model").

Left: the leaf at its true angle (35 deg), LiDAR points on it, and at a trial angle (55 deg) the residual of each
point: its distance to the leaf line, d_n(phi) = n(theta + phi) . (p_n - h).
Right: F(phi) = sum_n d_n(phi)^2 / (2 sigma^2) + (phi - phi_bar)^2 / (2 s_phi^2) for phi in 0..90 deg, smooth,
with its minimum at the true angle, and the slope that drives the fit; dashed, a door modelled only as "open or
closed": two values and nothing in between, so no slope to follow.
Writes figures/d4_door_F.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

W = 0.9                      # leaf width (m)
H = np.array([0.0, 0.0])     # hinge
TRUE = np.deg2rad(35)
SIG = 0.02
rng = np.random.default_rng(3)
s = np.linspace(0.08, W - 0.05, 14)
u_true = np.array([np.cos(TRUE), np.sin(TRUE)])
n_true = np.array([-u_true[1], u_true[0]])
P = H + s[:, None] * u_true + SIG * rng.standard_normal(len(s))[:, None] * n_true


def resid(phi):
    n = np.array([-np.sin(phi), np.cos(phi)])
    return (P - H) @ n


phis = np.deg2rad(np.linspace(0, 90, 361))
F = np.array([np.sum(resid(p) ** 2) / (2 * SIG ** 2) for p in phis])
F = F / 1000                                     # in thousands of nats, for the axis

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
# left: geometry
a.plot([-0.4, 0], [0, 0], color="k", lw=5); a.plot([W, W + 0.4], [0, 0], color="k", lw=5)
a.plot(*H, "o", color="k", ms=10, zorder=5); a.text(-0.05, -0.08, "hinge", ha="right", va="top", fontsize=11)
a.plot([0, W * u_true[0]], [0, W * u_true[1]], color=WARM, lw=4, alpha=0.9, label="the leaf at its true angle")
trial = np.deg2rad(55)
ut = np.array([np.cos(trial), np.sin(trial)]); nt = np.array([-ut[1], ut[0]])
a.plot([0, W * ut[0]], [0, W * ut[1]], color=COOL, lw=2.5, ls="--", label="a trial angle φ")
a.plot(P[:, 0], P[:, 1], "o", color="k", ms=4, zorder=6, label="LiDAR points")
for p in P[::2]:
    foot = H + ((p - H) @ ut) * ut
    a.plot([p[0], foot[0]], [p[1], foot[1]], color=ACCENT, lw=1.6)
a.text(0.86, 0.42, "red: each point's\ndistance to the leaf,\n$d_n(φ)$", color=ACCENT, fontsize=11)
th = np.linspace(0, TRUE, 30)
a.plot(0.25 * np.cos(th), 0.25 * np.sin(th), color=WARM, lw=1.5); a.text(0.3, 0.07, "φ", color=WARM, fontsize=13)
a.set_xlim(-0.45, 1.45); a.set_ylim(-0.2, 0.85); a.set_aspect("equal"); a.axis("off")
a.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=1)
# right: F(phi)
b.plot(np.degrees(phis), F, color=COOL, lw=2.8, label="hinge model: F is smooth in φ")
k = np.argmin(F)
b.plot(np.degrees(phis[k]), F[k], "o", color=WARM, ms=10, zorder=5)
b.annotate("minimum:\nthe leaf's angle", (np.degrees(phis[k]), F[k]), (8, 0.55), fontsize=11, arrowprops=dict(arrowstyle="->"))
k2 = np.argmin(abs(np.degrees(phis) - 55))
slope = (F[k2 + 1] - F[k2 - 1]) / (np.degrees(phis[k2 + 1]) - np.degrees(phis[k2 - 1]))
xx = np.array([48, 62]); b.plot(xx, F[k2] + slope * (xx - 55), color=ACCENT, lw=2.5)
b.text(64, 0.35, "the slope says\nwhich way to turn", fontsize=11, color=ACCENT, va="center")
Fopen = np.sum(resid(np.deg2rad(90)) ** 2) / (2 * SIG ** 2) / 1000
Fclosed = np.sum(resid(0.0) ** 2) / (2 * SIG ** 2) / 1000
b.plot([0, 45], [Fclosed, Fclosed], color=(0.5, 0.5, 0.5), lw=2, ls="--")
b.plot([45, 90], [Fopen, Fopen], color=(0.5, 0.5, 0.5), lw=2, ls="--", label="\"open or closed\": flat steps, no slope")
b.set_xlabel("leaf angle φ (degrees)"); b.set_ylabel("F (thousands of nats)")
b.set_xlim(0, 90)
b.legend(frameon=False, fontsize=10, loc="upper center")
fig.tight_layout()
fig.savefig(HERE / "d4_door_F.pdf", bbox_inches="tight")
print("min at", round(np.degrees(phis[k]), 1), "deg")
