"""Day 4: G as two prices, and the controller's ranking of offers (frames 21 and 22).

d4_g_two_looks.pdf  the wall example of frame 20: a look from 1 m and from 2 m. Green below zero: what the
                    look would teach, -I = -1/2 ln(1 + s^2/s_o^2); red above: how far the predicted reading
                    leaves the goal, E[-ln p(o)] up to a constant; dot: G.  s = 0.5 m, s_o = 0.2 / 0.6 m,
                    goal p(o) = N(1, 0.5^2).
d4_g_offers.pdf     four offers on the graph, each: what the look would teach (green, down), the trip
                    (grey, up, lambda = 0.2 nats/m), a goal's value (the door: -1 nat, green, down); dot: G.
                    The lowest G wins; illustrative numbers.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

# ---- two looks -------------------------------------------------------------------------------------------
s, goal_sd = 0.5, 0.5
rows = []
for name, d, so in (("look from 1 m", 1.0, 0.2), ("look from 2 m", 2.0, 0.6)):
    I = 0.5 * np.log(1 + s ** 2 / so ** 2)
    prag = 0.5 * ((d - 1.0) ** 2 + s ** 2 + so ** 2) / goal_sd ** 2
    rows.append((name, -I, prag))
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for k, (name, epi, prag) in enumerate(rows):
    ax.bar(k, epi, width=0.55, color=(*GOOD, 0.75))
    ax.bar(k, prag, width=0.55, color=(*ACCENT, 0.6))
    G = epi + prag
    ax.plot(k, G, "o", color="k", ms=12, zorder=5)
    ax.text(k + 0.33, G, f"G = {G:+.2f}", va="center", fontsize=12, fontweight="bold", color=GOOD if G < 0 else "k")
    print(name, round(epi, 2), round(prag, 2), round(G, 2))
ax.axhline(0, color="k", lw=1)
ax.set_xticks([0, 1]); ax.set_xticklabels([r[0] for r in rows])
ax.set_xlim(-0.5, 1.9); ax.set_ylim(-1.4, 3.6); ax.set_ylabel("nats")
ax.text(-0.45, 3.45, "how far its reading\nleaves the goal", ha="left", va="top", fontsize=11, color=ACCENT)
ax.text(1.88, -1.3, "what it would teach", ha="right", va="bottom", fontsize=11, color=GOOD)
fig.savefig(HERE / "d4_g_two_looks.pdf", bbox_inches="tight")

# ---- offers ----------------------------------------------------------------------------------------------
LAM = 0.2
offers = [("look at\nthe chair", 1.5, 2.5, 0.0), ("look at\nthe table", 0.8, 3.0, 0.0),
          ("look at\nthe wall", 0.3, 1.0, 0.0), ("go to\nthe door", 0.0, 6.0, -1.0)]
fig, ax = plt.subplots(figsize=(7.4, 3.7))
Gs = []
for k, (name, gain, dist, goal) in enumerate(offers):
    trip = LAM * dist
    ax.bar(k, -gain, width=0.55, color=(*GOOD, 0.75))
    if goal:
        ax.bar(k, goal, bottom=-gain, width=0.55, color=(*GOOD, 0.4), hatch="//", ec=(*GOOD, 0.9))
    ax.bar(k, trip, width=0.55, color=(*MUTED, 0.55))
    G = -gain + trip + goal
    Gs.append(G)
    ax.plot(k, G, "o", color="k", ms=12, zorder=5)
best = int(np.argmin(Gs))
for k, G in enumerate(Gs):
    ax.text(k + 0.32, G, f"{G:+.1f}", va="center", fontsize=12, fontweight="bold" if k == best else "normal", color=ACCENT if k == best else "k")
ax.add_patch(plt.Rectangle((best - 0.36, -1.75), 0.72, 3.0, fc="none", ec=ACCENT, lw=2.5))
ax.axhline(0, color="k", lw=1)
ax.set_xticks(range(len(offers))); ax.set_xticklabels([o[0] for o in offers])
ax.set_xlim(-0.5, 3.9); ax.set_ylim(-1.8, 2.0); ax.set_ylabel("nats")
ax.text(3.88, 1.85, "the trip (0.2 nats/m)", ha="right", va="top", fontsize=10.5, color=(0.35, 0.35, 0.35))
ax.text(3.88, -1.75, "what the look would teach;\nhatched: the goal's value", ha="right", va="bottom", fontsize=10.5, color=GOOD)
print("offers G", np.round(Gs, 2))
fig.savefig(HERE / "d4_g_offers.pdf", bbox_inches="tight")
