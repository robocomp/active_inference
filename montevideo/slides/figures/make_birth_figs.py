"""Day 4: birth as a bill in nats (two figures, the lab's model and numbers, labs/src/day4.py Exercise 1).

d4_birth_bill.pdf   the chair's balance: what it explains (each point's saving, ln A + ln N, all positive) against
                    what it costs (existing, ln((1-p0)/p0), and placing it, the KL); the gap is -Delta F.
                    The same numbers as each world's F: Delta F = F_B - F_A = cost - explained.
d4_birth_trace.pdf  Delta F detection by detection for sharp views, distant views and reflections.
Usage: python3 figures/make_birth_figs.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "labs"))
from toyworld import Gaussian, laplace  # noqa: E402

ACCENT = np.array([0xC0, 0x39, 0x2B]) / 255
COOL = np.array([0x2E, 0x6D, 0xB4]) / 255
GOOD = np.array([0x2E, 0x8B, 0x57]) / 255
MUTED = np.array([0x7A, 0x7A, 0x7A]) / 255
WARM = np.array([0xE0, 0x8E, 0x0B]) / 255
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

AREA, P_EXIST = 24.0, 0.1
CLASS_PRIOR = Gaussian([3.0, 2.0], np.diag([3.0 ** 2, 2.0 ** 2]))
THETA = np.array([4.6, 0.9])
SOURCES = {
    "sharp views (5 cm)":   (lambda r, n: THETA + 0.05 * r.standard_normal((n, 2)), 0.05),
    "distant views (30 cm)": (lambda r, n: THETA + 0.30 * r.standard_normal((n, 2)), 0.30),
    "reflections":          (lambda r, n: THETA + r.uniform(-0.6, 0.6, (n, 2)), 0.10),
}


def bill(z, sd):
    s = np.full(2 * len(z), sd)
    fit = laplace(lambda th: (z - th).ravel(), z.mean(axis=0), s, prior=CLASS_PRIOR,
                  jacobian=lambda th: -np.tile(np.eye(2), (len(z), 1)))
    mu = fit.belief.mu
    per_point = [np.log(2 * np.pi * sd ** 2) + np.sum((p - mu) ** 2) / (2 * sd ** 2) for p in z]
    placing = fit.free_energy - sum(per_point)
    F_A = len(z) * np.log(AREA) - np.log(1 - P_EXIST)
    F_B = fit.free_energy - np.log(P_EXIST)
    return dict(mu=mu, Sigma=fit.belief.Sigma, per_point=per_point, placing=placing, exist=-np.log(P_EXIST),
                exist_A=-np.log(1 - P_EXIST), F_A=F_A, F_B=F_B)


r_a = np.random.default_rng(1)
Z = {name: gen(r_a, 10) for name, (gen, sd) in SOURCES.items()}     # the lab's draws, in the lab's order
N_SHOW = 4
z4 = Z["sharp views (5 cm)"][:N_SHOW]
b = bill(z4, 0.05)
print("per point (chair):", np.round(b["per_point"], 2), " ln A:", round(np.log(AREA), 2),
      " placing:", round(b["placing"], 2), " exist:", round(b["exist"], 2),
      " F_A:", round(b["F_A"], 2), " F_B:", round(b["F_B"], 2), " dF:", round(b["F_B"] - b["F_A"], 2))

# ---- figure 1: the chair's balance, positive amounts only ----------------------------------------------
save = [np.log(AREA) - c for c in b["per_point"]]          # each point: clutter's cost minus the chair's cost
cost_exist = np.log((1 - P_EXIST) / P_EXIST)
cost_place = b["placing"]
fig, ax = plt.subplots(figsize=(6.6, 3.5))
x_s, x_c, wbar = 0.0, 1.6, 0.8
y = 0.0
for k, v in enumerate(save):
    ax.add_patch(Rectangle((x_s - wbar / 2, y), wbar, v, fc=(*COOL, 0.6), ec="white", lw=1.5))
    ax.text(x_s, y + v / 2, f"point {k + 1}: {v:.1f}", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    y += v
S = y
ax.add_patch(Rectangle((x_c - wbar / 2, 0), wbar, cost_exist, fc=(*WARM, 0.8), ec="white", lw=1.5))
ax.text(x_c, cost_exist / 2, f"existing: {cost_exist:.1f}", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
ax.add_patch(Rectangle((x_c - wbar / 2, cost_exist), wbar, cost_place, fc=(*GOOD, 0.65), ec="white", lw=1.5))
ax.text(x_c, cost_exist + cost_place / 2, f"placing it:\n{cost_place:.1f}", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
C = cost_exist + cost_place
ax.text(x_s, S + 0.6, f"what it explains: {S:.1f}", ha="center", fontsize=11, color=COOL, fontweight="bold")
ax.text(x_c, C + 0.6, f"what it costs: {C:.1f}", ha="center", fontsize=11, color=ACCENT, fontweight="bold")
xg = x_c + wbar / 2 + 0.25
ax.plot([x_s + wbar / 2, xg], [S, S], ":", color="k", lw=1)
ax.plot([x_c + wbar / 2, xg], [C, C], ":", color="k", lw=1)
ax.annotate("", (xg, C), (xg, S), arrowprops=dict(arrowstyle="<->", lw=1.8, color="k"))
ax.text(xg + 0.08, (S + C) / 2, f"{S - C:.1f} nats\nto spare:\nborn", va="center", fontsize=11, fontweight="bold")
ax.set_xlim(-0.6, 3.0); ax.set_ylim(0, S + 3)
ax.set_xticks([x_s, x_c]); ax.set_xticklabels(["each point: clutter cost\nminus chair cost", "the price of\none more object"], fontsize=10)
ax.set_ylabel("nats")
print("savings", np.round(save, 2), "S", round(S, 2), "C", round(C, 2), "S-C", round(S - C, 2))
fig.savefig(HERE / "d4_birth_bill.pdf", bbox_inches="tight")

# ---- figure 0: the three ingredients ----------------------------------------------------------------------
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.25]))
# (1) one point: chair density against clutter density along a line through the chair (log scale)
sd = 0.05
xs = np.linspace(4.3, 4.9, 600)
mu = b["mu"]
z1 = z4[0]
dens_chair = np.exp(-((xs - mu[0]) ** 2 + (z1[1] - mu[1]) ** 2) / (2 * sd ** 2)) / (2 * np.pi * sd ** 2)
a1.semilogy(xs, dens_chair, color=COOL, lw=2.2, label="on the chair")
a1.axhline(1 / AREA, color=ACCENT, lw=2.2, label="clutter, $1/A$")
pc = np.exp(-b["per_point"][0]); pq = 1 / AREA
a1.plot([z1[0]], [pc], "o", color=COOL, ms=8, zorder=5); a1.plot([z1[0]], [pq], "o", color=ACCENT, ms=8, zorder=5)
a1.annotate("", (z1[0] + 0.03, pc), (z1[0] + 0.03, pq), arrowprops=dict(arrowstyle="<->", lw=1.6))
a1.text(z1[0] + 0.05, np.sqrt(pc * pq), f"{pc / pq:.0f} × likelier\nln {pc / pq:.0f} = {np.log(pc / pq):.1f} nats", va="center", fontsize=10.5, fontweight="bold")
a1.set_ylim(1e-2, 300); a1.set_xlim(4.3, 4.9)
a1.set_xlabel("position across the room (m)"); a1.set_ylabel("density (per m²)")
a1.legend(frameon=False, fontsize=9.5, loc="upper left")
a1.set_title("1. what one point saves", fontsize=12, loc="left", color=COOL)
# (2) existing: the prior odds against a new object
a2.bar([0, 1], [1 - P_EXIST, P_EXIST], color=[(*MUTED, 0.5), (*WARM, 0.85)], width=0.6)
a2.set_xticks([0, 1]); a2.set_xticklabels(["nothing new", "a new\nobject"])
a2.set_ylim(0, 1.05); a2.set_ylabel("before any point")
a2.text(0.5, 0.62, f"9 to 1 against\nln 9 = {np.log((1 - P_EXIST) / P_EXIST):.1f} nats", ha="center", fontsize=10.5, fontweight="bold", color=(0.6, 0.35, 0.0))
a2.set_title("2. the price of existing", fontsize=12, loc="left", color=(0.6, 0.35, 0.0))
# (3) placing it: the class prior narrowed to the belief
a3.add_patch(Rectangle((0, 0), 6, 4, fc=(0.97, 0.97, 0.99), ec="k", lw=1.5))
a3.add_patch(Ellipse(CLASS_PRIOR.mu, 2 * 3.0, 2 * 2.0, fc=(*GOOD, 0.15), ec=GOOD, lw=1.8, ls="--"))
a3.plot(*mu, "o", color=GOOD, ms=4)
a3.annotate(f"the belief: ±{np.sqrt(b['Sigma'][0, 0]) * 100:.1f} cm", mu, (3.0, 0.35), fontsize=10, color=(0.1, 0.4, 0.2),
            arrowprops=dict(arrowstyle="->", color=GOOD), ha="center")
a3.text(3.0, 2.0, "the class prior:\nsomewhere in this room", ha="center", va="center", fontsize=10, color=(0.1, 0.4, 0.2))
a3.set_xlim(-0.2, 6.2); a3.set_ylim(-0.2, 4.2); a3.set_aspect("equal"); a3.set_xticks([]); a3.set_yticks([])
for s_ in a3.spines.values():
    s_.set_visible(False)
a3.set_title(f"3. the price of placing it: {b['placing']:.1f} nats", fontsize=12, loc="left", color=(0.1, 0.4, 0.2))
fig.tight_layout()
fig.savefig(HERE / "d4_birth_parts.pdf", bbox_inches="tight")

# ---- figure 2: detection by detection -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 3.6))
cols = {"sharp views (5 cm)": COOL, "distant views (30 cm)": GOOD, "reflections": ACCENT}
ns = np.arange(1, 11)
for name, (gen, sd) in SOURCES.items():
    dF = [bill(Z[name][:k], sd)["F_B"] - bill(Z[name][:k], sd)["F_A"] for k in ns]
    ax.plot(ns, dF, "o-", color=cols[name], lw=2, label=name)
    born = next((k for k, d in zip(ns, dF) if d < 0), None)
    if born:
        ax.plot(born, dF[born - 1], "*", ms=17, color=cols[name], mec="k", zorder=5)
    print(name, np.round(dF, 1))
ax.axhline(0, color="k", lw=1)
ax.fill_between([0.5, 10.5], 0, -70, color=(*COOL, 0.06))
ax.text(10.4, -3, "ΔF < 0: born", ha="right", va="top", fontsize=10.5, color=COOL)
ax.text(10.4, 3, "ΔF > 0: clutter explains it better", ha="right", va="bottom", fontsize=10.5, color=ACCENT)
ax.set_xlim(0.5, 10.5); ax.set_ylim(-62, 62)
ax.set_xlabel("detections so far"); ax.set_ylabel("ΔF = $F_B - F_A$ (nats)")
ax.legend(frameon=False, loc="lower left", fontsize=10)
fig.savefig(HERE / "d4_birth_trace.pdf", bbox_inches="tight")
print("written")
