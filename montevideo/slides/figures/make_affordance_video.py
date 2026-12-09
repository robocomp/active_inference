"""Day 3: objects offer affordances, the controller takes the best one, and each look uses up its offer.

Every known object offers a "look at me" affordance: a standpoint, and a value, the entropy a look would
remove, dH = 1/2 ln(sigma^2 / sigma_after^2) nats (sigma_after: the belief after one look with a 5 cm
sensor). The controller takes the offer with the lowest G = -dH + c * distance (Day 4's rule in one line),
drives to the standpoint and looks: the object's ellipse shrinks and its offer collapses, so the next one wins.
The dynamics sustain themselves without constant process noise (passive objects get none):
  - discovery: looking from new places reveals objects the robot had not seen; they are born vague, so they
    arrive with large offers;
  - change: someone moves a chair; the robot finds it where it was not expected, its sigma grows, and its
    offer comes back.

Writes media/affordances.mp4 and figures/affordances_start.png.  Usage: python3 figures/make_affordance_video.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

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

R_OBS = 0.05            # one look: a 5 cm reading
SIGMA_BORN = 0.45       # a new object is born vague
C_TRAVEL = 0.12         # nats per metre of travel
SPEED = 1.6             # m/s (sped up for the video)
LOOK_T = 1.0            # s spent looking
SEE_R = 3.0             # discovery range (m)
ROOM = (0.0, 0.0, 10.0, 6.0)


class Obj:
    def __init__(self, name, x, y, size, kind):
        self.name, self.p, self.size, self.kind = name, np.array([x, y], float), size, kind
        self.known, self.sigma = False, SIGMA_BORN
        self.flash = 0.0

    def dH(self):
        post = 1.0 / (1.0 / self.sigma ** 2 + 1.0 / R_OBS ** 2)
        return 0.5 * np.log(self.sigma ** 2 / post)

    def standpoint(self, robot):
        d = robot - self.p
        n = np.linalg.norm(d)
        u = d / n if n > 1e-6 else np.array([1.0, 0.0])
        sp = self.p + 1.0 * u
        return np.clip(sp, [0.4, 0.4], [9.6, 5.6])


objs = [Obj("chair_1", 2.0, 4.6, 0.45, "chair"), Obj("table_1", 3.6, 1.6, 0.9, "table"),
        Obj("chair_2", 6.0, 4.9, 0.45, "chair"), Obj("door_1", 9.75, 3.0, 0.9, "door"),
        Obj("bottle_1", 3.9, 1.95, 0.15, "bottle"), Obj("chair_3", 8.2, 1.1, 0.45, "chair")]
robot = np.array([1.0, 1.2])
heading = 0.0
MOVED_TO = np.array([4.8, 3.6])


def discover(t):
    born = []
    for o in objs:
        if not o.known and np.linalg.norm(o.p - robot) < SEE_R:
            o.known, o.sigma, o.flash = True, SIGMA_BORN, 1.0
            born.append(o.name)
    return born


# ---- simulate first, then render --------------------------------------------------------------------
LOOK_COST = 0.35         # nats: the time a look takes; doing nothing has G = 0, so an offer is taken only if G < 0
CELL = 0.5
gx, gy = np.meshgrid(np.arange(CELL / 2, 10, CELL), np.arange(CELL / 2, 6, CELL))
cells = np.column_stack([gx.ravel(), gy.ravel()])
seen = np.zeros(len(cells), bool)


def mark_seen():
    seen[np.linalg.norm(cells - robot, axis=1) < SEE_R] = True


def room_offer():
    """The room offers a look at the nearest unexplored area, worth the unseen area a look there would cover."""
    if seen.all():
        return 0.0, None
    un = cells[~seen]
    cover = (np.linalg.norm(un[:, None, :] - un[None, :, :], axis=2) < SEE_R).sum(axis=1)
    value = 4.0 * cover / (np.pi * SEE_R ** 2 / CELL ** 2)
    k = np.argmax(value - C_TRAVEL * np.linalg.norm(un - robot, axis=1))
    return float(value[k]), np.clip(un[k], [0.4, 0.4], [9.6, 5.6])


dt = 1.0 / FPS
T_END = 60.0
T_MOVE = None                                    # set when the robot first runs out of offers
events = []
state, target, sp, look_left = "choose", None, None, 0.0
moved = False
frames = []
mark_seen(); discover(0.0)
t = 0.0
while t < T_END:
    if T_MOVE is not None and t >= T_MOVE + 7.0:
        break
    if not moved and T_MOVE is not None and t >= T_MOVE:
        o = objs[0]; o.p = MOVED_TO.copy(); moved = True
        if o.known:
            o.sigma, o.flash = 0.40, 1.0
            events.append((t, "someone moved chair_1: it is not where it was expected, its belief opens again"))
        if target is o:
            state = "choose"
    mark_seen()
    for b in discover(t):
        events.append((t, f"{b} seen for the first time: born vague, so it offers a lot"))
    known = [o for o in objs if o.known]
    rv, rsp = room_offer()
    offers = {o.name: (o.dH(), o.standpoint(robot)) for o in known}
    if rsp is not None:
        offers["room_1"] = (rv, rsp)
    G = {n: -v + C_TRAVEL * np.linalg.norm(q - robot) + LOOK_COST for n, (v, q) in offers.items()}
    if state in ("choose", "idle"):
        best = min(G, key=G.get) if G else None
        if best is not None and G[best] < 0:
            target, sp = best, offers[best][1].copy()
            state = "drive"
        else:
            state = "idle"
            if T_MOVE is None and all(o.known for o in objs):
                T_MOVE = t + 1.5
    elif state == "drive":
        d = sp - robot; n = np.linalg.norm(d)
        if n < SPEED * dt:
            robot = sp.copy(); state, look_left = "look", LOOK_T
        else:
            robot = robot + d / n * SPEED * dt
            heading = np.arctan2(d[1], d[0])
    elif state == "look":
        ob = next((o for o in objs if o.name == target), None)
        if ob is not None:
            heading = np.arctan2(*(ob.p - robot)[::-1])
            post = 1.0 / np.sqrt(1.0 / ob.sigma ** 2 + 1.0 / R_OBS ** 2)
            ob.sigma = ob.sigma + (post - ob.sigma) * min(1.0, 4 * dt)
        else:
            heading += 2.5 * dt                       # the room: turn and take it in
        look_left -= dt
        if look_left <= 0:
            if ob is not None:
                ob.sigma = 1.0 / np.sqrt(1.0 / ob.sigma ** 2 + 1.0 / R_OBS ** 2) if ob.sigma > 0.06 else ob.sigma
            state = "choose"
    for o in objs:
        o.flash = max(0.0, o.flash - dt / 1.5)
    vals = {o.name: o.dH() for o in known}
    vals["room_1"] = rv
    frames.append(dict(t=t, robot=robot.copy(), heading=heading, state=state,
                       target=target if state in ("drive", "look") else None, seen=seen.copy(),
                       objs=[(o.name, o.p.copy(), o.size, o.kind, o.known, o.sigma, o.dH() if o.known else 0.0, o.flash) for o in objs],
                       G=dict(G), offers={k_: v[1].copy() for k_, v in offers.items()}, vals=vals, n_known=len(known)))
    t += dt
print("events:", [(round(a, 1), b) for a, b in events])

# ---- render -------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
ax = fig.add_axes([0.02, 0.1, 0.6, 0.78])
axB = fig.add_axes([0.70, 0.30, 0.27, 0.56])
ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                       "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                       str(HERE / "media" / ("affordances_preview.mp4" if PREVIEW else "affordances.mp4"))],
                      stdin=subprocess.PIPE)
ORDER = [o.name for o in objs]
trail = []
for k, F in enumerate(frames):
    ax.cla(); axB.cla(); fig.texts.clear()
    ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.3, 6.3); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 10, 6, fc=(0.97, 0.97, 0.99), ec=DARK, lw=2.5))
    for c in cells[~F["seen"]]:
        ax.add_patch(Rectangle(c - CELL / 2, CELL, CELL, fc=(0.86, 0.86, 0.86), ec="none", zorder=1))
    if "room_1" in F["offers"] and F["vals"]["room_1"] > 0:
        q = F["offers"]["room_1"]; sel = F["target"] == "room_1"
        ax.plot(*q, marker="v", ms=11 if sel else 7, color=GOOD, zorder=5, alpha=1 if sel else 0.7)
    trail.append(F["robot"])
    tr = np.array(trail[-400:])
    ax.plot(tr[:, 0], tr[:, 1], color=MUTED, lw=1, ls=":", zorder=1)
    for name, p, size, kind, known, sigma, dh, flash in F["objs"]:
        if not known:
            ax.add_patch(Rectangle(p - size / 2, size, size, fc=(0.9, 0.9, 0.9), ec=(0.8, 0.8, 0.8), lw=1, ls="--", zorder=2))
            continue
        col = WARM if kind != "door" else COOL
        ax.add_patch(Rectangle(p - size / 2, size, size, fc=(*col, 0.35), ec=col, lw=1.8, zorder=3))
        ax.add_patch(Circle(p, 2 * sigma, fc=(*COOL, 0.10), ec=COOL, lw=1.2, zorder=2))
        ax.text(p[0], p[1] - size / 2 - 0.12, name, ha="center", va="top", fontsize=10, color=DARK, zorder=6)
        if flash > 0:
            ax.add_patch(Circle(p, 2 * sigma + 0.2 * (1 - flash), fc="none", ec=ACCENT, lw=2.5 * flash, alpha=flash, zorder=6))
        sp = F["offers"].get(name)
        if sp is not None and dh > 0.05:
            sel = F["target"] == name
            ax.plot([p[0], sp[0]], [p[1], sp[1]], color=ACCENT if sel else MUTED, lw=1.8 if sel else 0.8, ls="--", zorder=4, alpha=1 if sel else 0.6)
            ax.plot(*sp, marker="v", ms=9 if sel else 6, color=ACCENT if sel else MUTED, zorder=5, alpha=1 if sel else 0.7)
    r, h = F["robot"], F["heading"]
    tri = np.array([[0.32, 0], [-0.22, 0.2], [-0.22, -0.2]]) @ np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]]) + r
    ax.add_patch(Polygon(tri, closed=True, fc=(0.2, 0.2, 0.2), ec="black", zorder=7))
    # offers panel
    names = ["room_1"] + [n for n in ORDER if any(o[0] == n and o[4] for o in F["objs"])]
    vals = [F["vals"].get(n, 0.0) for n in names]
    cols = [ACCENT if F["target"] == n else (GOOD if n == "room_1" else COOL) for n in names]
    y = np.arange(len(names))[::-1]
    axB.barh(y, vals, color=cols, height=0.6)
    axB.set_yticks(y); axB.set_yticklabels([n if n != "room_1" else "room_1 (unexplored)" for n in names], fontsize=11)
    axB.set_xlim(0, 2.4); axB.set_ylim(-0.6, len(ORDER) + 0.6)
    axB.set_xlabel("what a look would teach, ΔH (nats)", fontsize=11)
    axB.set_title("the offers", fontsize=14, loc="left")
    for sp_ in ("top", "right"): axB.spines[sp_].set_visible(False)
    if F["target"]:
        g = F["G"][F["target"]]
        axB.text(2.35, -0.55, f"taken: {F['target']}  (lowest G = {g:+.2f})", fontsize=10.5, ha="right", color=ACCENT)
    fig.text(0.03, 0.93, "Objects offer looks; the controller takes the best; each look uses up its offer", fontsize=17, color="black")
    status = {"drive": "driving to the standpoint", "look": "looking: the ellipse shrinks, the offer collapses",
              "choose": "choosing", "idle": "no offer beats doing nothing (G < 0): waiting for the world to change"}[F["state"]]
    fig.text(0.03, 0.885, status, fontsize=12.5, color=(0.3, 0.3, 0.3))
    ev = [e for e in events if 0 <= F["t"] - e[0] < 3.5]
    if ev:
        fig.text(0.03, 0.05, ev[-1][1], fontsize=13, color=ACCENT)
    fig.text(0.70, 0.17, f"objects known: {F['n_known']} of {len(objs)}", fontsize=11.5, color=DARK)
    fig.text(0.70, 0.12, "G = −ΔH + travel + look cost; taken if G < 0", fontsize=11.5, color=(0.35, 0.35, 0.35))
    fig.canvas.draw()
    ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if k == int(1.0 * FPS) and not PREVIEW:
        fig.savefig(HERE / "figures" / "affordances_start.png", dpi=100)
ff.stdin.close(); ff.wait()
print("done:", len(frames), "frames,", len(frames) / FPS, "s")
