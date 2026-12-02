"""Day 3: an LTOM entry's views, drawn around the 12 viewing directions of the chair.

Reads ltom_agent/etc/ltom_repertory.json (the long-term object memory's store of record). Each chair keeps
the best thumbnail per direction bin (12 bins of 30 degrees, in the chair's own frame; bin i is centred at
-180 + (i + 0.5) * 30 degrees from the chair's front, as rc::thumbs::bin_centre_rad). A grey wedge: a direction
the memory has not seen yet.

Writes figures/d3_ltom_views.png.   Usage: python3 figures/make_ltom_views.py [chair names...]
"""
import base64, io, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Rectangle, Wedge

HERE = Path(__file__).resolve().parent.parent
REPERTORY = HERE.parent.parent / "ltom_agent" / "etc" / "ltom_repertory.json"
NAMES = sys.argv[1:] or ["chair_34", "chair_55"]
ACCENT, COOL, MUTED = "#C0392B", "#2E6DB4", "#7A7A7A"
N = 12

entries = {e["name"]: e for e in json.load(open(REPERTORY))["entries"]}
fig, axs = plt.subplots(1, len(NAMES), figsize=(6.4 * len(NAMES), 6.4))
axs = np.atleast_1d(axs)
for ax, name in zip(axs, NAMES):
    e = entries[name]
    thumbs = {t["bin"]: t for t in e["thumbs"]}
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.4, 3.75); ax.set_aspect("equal"); ax.axis("off")
    for b in range(N):
        c = -180 + (b + 0.5) * 30
        seen = b in thumbs
        ax.add_patch(Wedge((0, 0), 1.25, c - 15, c + 15, width=0.55,
                           facecolor=(COOL if seen else MUTED), alpha=0.35 if seen else 0.12, edgecolor="white", lw=2))
    # the chair, from above: seat, and the backrest at the back; its front points along +x
    ax.add_patch(Rectangle((-0.35, -0.35), 0.7, 0.7, facecolor="#dddddd", edgecolor="black", lw=1.5))
    ax.add_patch(Rectangle((-0.42, -0.35), 0.12, 0.7, facecolor="#999999", edgecolor="black", lw=1.5))
    ax.annotate("", xy=(0.62, 0), xytext=(0.2, 0), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2))
    ax.text(0.66, -0.12, "front", color=ACCENT, fontsize=11, va="top")
    for b, t in thumbs.items():
        a = np.deg2rad(-180 + (b + 0.5) * 30)
        img = mpimg.imread(io.BytesIO(base64.b64decode(t["jpeg"])), format="jpg")
        ab = AnnotationBbox(OffsetImage(img, zoom=0.55), (2.55 * np.cos(a), 2.55 * np.sin(a)), frameon=True,
                            bboxprops=dict(edgecolor=COOL, lw=1.5))
        ax.add_artist(ab)
        ax.plot([1.25 * np.cos(a), 2.0 * np.cos(a)], [1.25 * np.sin(a), 2.0 * np.sin(a)], color=COOL, lw=1)
    ax.text(0, 3.6, f"{name}: {len(thumbs)} of {N} directions seen", fontsize=16, ha="center", va="top")
fig.tight_layout()
out = HERE / "figures" / "d3_ltom_views.png"
fig.savefig(out, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.05)
print("wrote", out)
