"""Day 4: how fast should a belief forget? (illustrative)

Two objects the robot stops seeing at t = 0, both known to 3 cm: a table it has watched for hours without a
surprise, and a cup that has moved twice. Left, a fixed process noise Q per frame: both spreads grow alike.
Right, a rate inferred from each object's own surprise: the table forgets slowly, the cup fast.
Writes figures/d4_forget.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

t = np.linspace(0, 300, 400)                 # seconds unseen
s0 = 0.03
def spread(q_per_s):
    return np.sqrt(s0 ** 2 + q_per_s * t) * 100   # cm

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
q = 0.005 ** 2 * 10                          # (5 mm)^2 per frame at 10 Hz
a.plot(t, spread(q), color=WARM, lw=3.2, label="the cup")
a.plot(t, spread(q), color=COOL, lw=1.6, ls="--", label="the table")
a.set_title("one fixed rate for everything", fontsize=13, loc="left")
a.text(150, spread(q)[200] - 9, "both forget alike", ha="center", fontsize=12)
b.plot(t, spread(q * 4), color=WARM, lw=3.2, label="the cup: it moved twice")
b.plot(t, spread(q / 400), color=COOL, lw=3.2, label="the table: never surprised")
b.set_title("each object infers its own rate", fontsize=13, loc="left")
b.text(190, 24, "the cup forgets fast", ha="left", fontsize=12, color=WARM)
b.text(300, spread(q / 400)[-1] + 3, "the table keeps what it knows", ha="right", fontsize=12, color=COOL)
for ax in (a, b):
    ax.set_xlabel("seconds without seeing it")
    ax.set_ylim(0, 60); ax.set_xlim(0, 300)
a.set_ylabel("spread of its position (cm)")
a.legend(frameon=False, loc="upper left", fontsize=11)
fig.tight_layout()
fig.savefig(HERE / "d4_forget.pdf", bbox_inches="tight")
print("written; fixed rate at 300 s:", round(spread(q)[-1], 1), "cm")
