"""Day 3: two short videos for the RT-tree frames.

rt_path.mp4 (after "The RT edges form a tree"): a point p seen by the zed is carried up Shadow<-zed, up
room<-Shadow and down into chair_1 (inverse). At each step the tree edge lights up, the frame's axes and
p's coordinates in it appear in the room, and the 2-sigma ellipse grows as each edge's covariance is
added: Sigma' = J_T Sigma_T J_T^T + J_p Sigma_p J_p^T, to first order.

rt_ring.mp4 (after "An RT edge keeps its last poses"): the robot drives; the room<-Shadow edge keeps a ring
of 5 time-stamped poses. A LiDAR sweep captured 0.35 s ago is placed with the newest pose (shifted by
age x speed) and with the pose interpolated at its capture time (on the walls). Then a query newer than
the newest block is extrapolated along the twist.

Writes media/rt_path.mp4, media/rt_ring.mp4 and figures/rt_path_start.png, figures/rt_ring_start.png.
Usage: python3 figures/make_rt_videos.py [--preview]
"""
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Wedge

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
DARK = (0.15, 0.15, 0.15)


# ---- SE(2) -----------------------------------------------------------------------------------------
def R(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def apply(T, p):                      # T = (x, y, a): a point in the child frame -> the parent frame
    return R(T[2]) @ p + T[:2]


def inv(T):
    Ri = R(-T[2])
    return np.array([*(-Ri @ T[:2]), -T[2]])


def compose(A, B):                    # A then B: parent<-A<-B
    return np.array([*apply(A, B[:2]), A[2] + B[2]])


def J_T(T, p):                        # d apply(T, p) / d(x, y, a)
    dR = np.array([[-np.sin(T[2]), -np.cos(T[2])], [np.cos(T[2]), -np.sin(T[2])]])
    return np.hstack([np.eye(2), (dR @ p)[:, None]])


def ellipse(ax, c, S, color, k=2.0, lw=2.0, alpha=0.18, z=5):
    w, V = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    e = Ellipse(c, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, facecolor=(*color, alpha),
                edgecolor=color, lw=lw, zorder=z)
    ax.add_patch(e)


def axes_at(ax, T, color, L=0.45, lw=2.5, label=None, z=6):
    o = T[:2]
    for d, ls in ((np.array([L, 0]), "-"), (np.array([0, L]), "-")):
        e = apply(T, d)
        ax.annotate("", xy=e, xytext=o, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=z)
    if label:
        ax.text(*(o + R(T[2]) @ np.array([L + 0.08, 0.0])), label, color=color, fontsize=12, ha="left", va="center", zorder=z)


def robot(ax, T, color=DARK, alpha=1.0, z=4):
    pts = np.array([[0.32, 0], [-0.22, 0.2], [-0.22, -0.2]])
    ax.add_patch(Polygon([apply(T, p) for p in pts], closed=True, facecolor=(*color, 0.15 * alpha) if not isinstance(color, tuple) else (*color[:3], 0.15 * alpha),
                         edgecolor=color, lw=2, alpha=alpha, zorder=z))


def box(ax, T, w, d, color, label=None):
    pts = np.array([[d / 2, w / 2], [-d / 2, w / 2], [-d / 2, -w / 2], [d / 2, -w / 2]])
    ax.add_patch(Polygon([apply(T, p) for p in pts], closed=True, facecolor=(*color, 0.12), edgecolor=color, lw=2, zorder=3))
    if label:
        ax.text(*(T[:2] + np.array([0, -w / 2 - 0.25])), label, color=color, fontsize=12, ha="center", va="top")


def writer(name):
    return subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                             "-s", f"{int(W_IN * DPI)}x{int(H_IN * DPI)}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                             str(HERE / "media" / (name.replace(".mp4", "_preview.mp4") if PREVIEW else name))],
                            stdin=subprocess.PIPE)


def ease(u):
    u = np.clip(u, 0, 1); return 0.5 - 0.5 * np.cos(np.pi * u)


# ---- the tree (left panel) -------------------------------------------------------------------------
TREE = {"room": (0.5, 0.9), "Shadow": (0.25, 0.62), "chair_1": (0.75, 0.62), "table_1": (0.88, 0.36),
        "zed": (0.38, 0.34), "lidar": (0.12, 0.34)}
EDGES = [("room", "Shadow"), ("room", "chair_1"), ("room", "table_1"), ("Shadow", "zed"), ("Shadow", "lidar")]


def draw_tree(ax, lit=(), arrows=(), node_colors=None):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for a, b in EDGES:
        on = (a, b) in lit or (b, a) in lit
        (x0, y0), (x1, y1) = TREE[a], TREE[b]
        ax.plot([x0, x1], [y0, y1], color=ACCENT if on else MUTED, lw=4 if on else 1.5, zorder=1, alpha=1 if on else 0.7)
    for (a, b, lab) in arrows:
        (x0, y0), (x1, y1) = TREE[a], TREE[b]
        ax.annotate("", xy=(x0 + 0.82 * (x1 - x0), y0 + 0.82 * (y1 - y0)), xytext=(x0 + 0.18 * (x1 - x0), y0 + 0.18 * (y1 - y0)),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3, mutation_scale=22), zorder=3)
        ax.text((x0 + x1) / 2 + (0.06 if x1 >= x0 else -0.06), (y0 + y1) / 2, lab, color=ACCENT, fontsize=12,
                ha="left" if x1 >= x0 else "right", zorder=4)
    for n, (x, y) in TREE.items():
        col = (node_colors or {}).get(n, DARK)
        ax.text(x, y, n, ha="center", va="center", fontsize=14, color=col, zorder=5,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=2))


# ---- the scene -------------------------------------------------------------------------------------
T_room_shadow = np.array([1.6, 1.2, np.deg2rad(25)])
T_shadow_zed = np.array([0.25, 0.0, 0.0])
T_shadow_lidar = np.array([-0.05, 0.0, 0.0])
T_room_chair = np.array([4.1, 2.6, np.deg2rad(-20)])
T_room_table = np.array([4.4, 0.9, 0.0])
S_shadow_zed = np.diag([0.01 ** 2, 0.01 ** 2, np.deg2rad(0.5) ** 2])
S_room_shadow = np.diag([0.10 ** 2, 0.06 ** 2, np.deg2rad(4) ** 2])
S_room_chair = np.diag([0.08 ** 2, 0.08 ** 2, np.deg2rad(3) ** 2])
p_world = apply(T_room_chair, np.array([0.18, 0.12]))                 # a point on the chair
T_room_zed = compose(T_room_shadow, T_shadow_zed)
p_zed = apply(inv(T_room_zed), p_world)
S_p = R(0) @ np.diag([0.04 ** 2, 0.008 ** 2]) @ R(0).T                 # depth noise: along the zed's x

# the chain, step by step: coordinates and covariance in each frame
p_sh = apply(T_shadow_zed, p_zed)
S_sh = J_T(T_shadow_zed, p_zed) @ S_shadow_zed @ J_T(T_shadow_zed, p_zed).T + R(T_shadow_zed[2]) @ S_p @ R(T_shadow_zed[2]).T
p_rm = apply(T_room_shadow, p_sh)
S_rm = J_T(T_room_shadow, p_sh) @ S_room_shadow @ J_T(T_room_shadow, p_sh).T + R(T_room_shadow[2]) @ S_sh @ R(T_room_shadow[2]).T
Ti = inv(T_room_chair)
p_ch = apply(Ti, p_rm)
# going down: p_ch = R(-a)(p_rm - t); its Jacobian in the chair's pose (x, y, a)
a = T_room_chair[2]
dRm = np.array([[-np.sin(-a), -np.cos(-a)], [np.cos(-a), -np.sin(-a)]]) * -1
J_ch = np.hstack([-R(-a), (dRm @ (p_rm - T_room_chair[:2]))[:, None]])
S_ch = J_ch @ S_room_chair @ J_ch.T + R(-a) @ S_rm @ R(-a).T
STEPS = [  # (frame pose in the room, p in that frame, its covariance in that frame, tree edge, label, formula)
    (T_room_zed, p_zed, S_p, None, "in the zed's frame", r"$p$"),
    (T_room_shadow, p_sh, S_sh, ("zed", "Shadow", "1. up"), "in Shadow's frame",
     r"$T_{\mathrm{Shadow}\leftarrow\mathrm{zed}}\;p$"),
    (np.array([0.0, 0.0, 0.0]), p_rm, S_rm, ("Shadow", "room", "2. up"), "in the room's frame",
     r"$T_{\mathrm{room}\leftarrow\mathrm{Shadow}}\;T_{\mathrm{Shadow}\leftarrow\mathrm{zed}}\;p$"),
    (T_room_chair, p_ch, S_ch, ("room", "chair_1", "3. down"), "in chair_1's frame",
     r"$T^{-1}_{\mathrm{room}\leftarrow\mathrm{chair\_1}}\;T_{\mathrm{room}\leftarrow\mathrm{Shadow}}\;T_{\mathrm{Shadow}\leftarrow\mathrm{zed}}\;p$"),
]
EDGE_COV = {1: "the zed's mount (1 cm)", 2: "the robot's pose (10 cm, 4°)", 3: "the chair's pose (8 cm, 3°)"}


def room_axes(ax):
    ax.set_xlim(-0.6, 5.6); ax.set_ylim(-0.4, 3.6); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(FancyBboxPatch((-0.3, -0.2), 5.6, 3.6, boxstyle="round,pad=0.02", fc=(0.96, 0.97, 0.99), ec=MUTED, lw=1.5, zorder=0))


def make_path_video():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
    axT = fig.add_axes([0.02, 0.18, 0.33, 0.66])
    axS = fig.add_axes([0.37, 0.12, 0.61, 0.74])
    ff = writer("rt_path.mp4")
    HOLD0, PER, HOLD1 = int(2.5 * FPS), int(3.4 * FPS), int(3.0 * FPS)
    n_frames = HOLD0 + 3 * PER + HOLD1
    for f in range(n_frames):
        if f < HOLD0:
            k, u = 0, 1.0
        elif f < HOLD0 + 3 * PER:
            k, j = divmod(f - HOLD0, PER); k += 1; u = ease(j / (0.55 * PER))
        else:
            k, u = 3, 1.0
        axT.cla(); axS.cla(); fig.texts.clear()
        lit = [STEPS[i][3][:2] for i in range(1, k + 1)] if k else []
        arrows = [STEPS[i][3] for i in range(1, k + 1)]
        draw_tree(axT, lit=lit, arrows=arrows, node_colors={"zed": COOL, "chair_1": GOOD if k == 3 else DARK})
        room_axes(axS)
        robot(axS, T_room_shadow)
        axS.add_patch(Polygon([apply(T_room_zed, q) for q in ([0.08, 0.1], [0.08, -0.1], [-0.02, -0.1], [-0.02, 0.1])],
                              closed=True, fc=(*COOL, 0.6), ec=COOL, zorder=5))
        box(axS, T_room_chair, 0.5, 0.5, GOOD, "chair_1"); box(axS, T_room_table, 0.9, 0.6, MUTED, "table_1")
        axS.text(*(T_room_shadow[:2] + [0, -0.45]), "Shadow", ha="center", fontsize=12, color=DARK)
        # current frame: interpolate the frame pose between steps for a smooth move
        Tf0, pf0, Sf0 = STEPS[max(k - 1, 0)][:3]
        Tf1, pf1, Sf1 = STEPS[k][:3]
        Tf = Tf0 + u * (Tf1 - Tf0)
        Sw0 = R(Tf0[2]) @ Sf0 @ R(Tf0[2]).T; Sw1 = R(Tf1[2]) @ Sf1 @ R(Tf1[2]).T
        Sw = Sw0 + u * (Sw1 - Sw0)                                    # the ellipse, drawn in the room
        axes_at(axS, Tf, ACCENT, label=STEPS[k][4] if u > 0.5 else STEPS[max(k - 1, 0)][4])
        axS.annotate("", xy=p_world, xytext=Tf[:2], arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.8, ls="--"), zorder=6)
        ellipse(axS, p_world, Sw, COOL, z=7)
        axS.plot(*p_world, "o", color=COOL, ms=7, zorder=8)
        axS.text(*(p_world + [0.12, 0.28]), "p", color=COOL, fontsize=15, fontweight="bold", zorder=8)
        pc = STEPS[k][1] if u > 0.5 else STEPS[max(k - 1, 0)][1]
        sd = np.sqrt(np.linalg.eigvalsh(Sw)[::-1])
        fig.text(0.03, 0.93, "Where is p in chair_1's frame? Walk the tree, one edge at a time.", fontsize=19, color="black")
        fig.text(0.38, 0.875, f"p {STEPS[k][4] if u > 0.5 else STEPS[max(k - 1, 0)][4]}:  ({pc[0]:+.2f}, {pc[1]:+.2f}) m"
                 f"      2σ ellipse: {200 * sd[0]:.0f} × {200 * sd[1]:.0f} cm", fontsize=14, color=DARK)
        fig.text(0.03, 0.10, "p′ =", fontsize=16, color=DARK)
        fig.text(0.085, 0.10, STEPS[k][5], fontsize=16, color=ACCENT)
        if k:
            fig.text(0.03, 0.045, f"step {k} adds the covariance of {EDGE_COV[k]}", fontsize=13, color=GOOD)
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        if f == 0 and not PREVIEW:
            fig.savefig(HERE / "figures" / "rt_path_start.png", dpi=100)
    ff.stdin.close(); ff.wait(); plt.close(fig)
    print("rt_path:", n_frames, "frames,", n_frames / FPS, "s")


# ---- video 2: the ring of poses ---------------------------------------------------------------------
WRITE_HZ, RING = 10, 5
def traj(t):                                  # the robot's true path: a smooth curve at about 0.9 m/s
    x = 0.8 + 0.9 * t
    y = 1.5 + 0.6 * np.sin(0.7 * t)
    a = np.arctan2(0.6 * 0.7 * np.cos(0.7 * t), 0.9)
    return np.array([x, y, a])


WALLS = [((-0.2, -0.1), (5.4, -0.1)), ((5.4, -0.1), (5.4, 3.3)), ((5.4, 3.3), (-0.2, 3.3)), ((-0.2, 3.3), (-0.2, -0.1))]


def sweep_points(T, n=120):
    """LiDAR hits on the walls from pose T, in the robot's frame."""
    pts = []
    for ang in np.linspace(-np.pi, np.pi, n, endpoint=False):
        d = R(T[2] + ang) @ np.array([1.0, 0.0]); o = T[:2]; best = None
        for (a, b) in WALLS:
            a, b = np.array(a), np.array(b); e = b - a
            M = np.array([d, -e]).T
            if abs(np.linalg.det(M)) < 1e-9: continue
            s, w = np.linalg.solve(M, a - o)
            if s > 0 and 0 <= w <= 1 and (best is None or s < best): best = s
        if best is not None:
            pts.append(apply(inv(T), o + best * d))
    return np.array(pts)


def interp(A, B, w):
    return np.array([A[0] + w * (B[0] - A[0]), A[1] + w * (B[1] - A[1]), A[2] + w * (B[2] - A[2])])


def make_ring_video():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
    axR = fig.add_axes([0.02, 0.14, 0.31, 0.7])
    axS = fig.add_axes([0.36, 0.12, 0.62, 0.74])
    ff = writer("rt_ring.mp4")
    T_DRIVE, T_FREEZE, T_EXTRA = 3.2, 6.0, 4.0
    n1, n2, n3 = int(T_DRIVE * FPS), int(T_FREEZE * FPS), int(T_EXTRA * FPS)
    t_now_freeze = T_DRIVE
    AGE = 0.35
    for f in range(n1 + n2 + n3):
        phase = "drive" if f < n1 else ("sweep" if f < n1 + n2 else "extra")
        t = min(f / FPS, t_now_freeze)
        writes = np.arange(0, t + 1e-9, 1 / WRITE_HZ)[-RING:]
        blocks = [traj(w) for w in writes]
        axR.cla(); axS.cla(); fig.texts.clear()
        # ring
        axR.set_xlim(-1.5, 1.5); axR.set_ylim(-1.7, 1.6); axR.set_aspect("equal"); axR.axis("off")
        n_written = int(np.floor(t * WRITE_HZ + 1e-9)) + 1
        head = (n_written) % RING
        for s in range(RING):
            a0 = 90 - 72 * s
            idx = (n_written - 1 - ((n_written - 1 - s) % RING))     # which write sits in slot s
            newest = idx == n_written - 1
            col = GOOD if newest else MUTED
            axR.add_patch(Wedge((0, 0), 1.25, a0 - 36, a0 + 36, width=0.75, fc=(*col, 0.25 if newest else 0.12), ec=col, lw=2))
            if idx >= 0:
                axR.text(*(0.88 * np.array([np.cos(np.deg2rad(a0)), np.sin(np.deg2rad(a0))])), f"{idx / WRITE_HZ:.1f} s",
                         ha="center", va="center", fontsize=12, color=DARK)
        ah = np.deg2rad(90 - 72 * head)
        axR.annotate("", xy=1.3 * np.array([np.cos(ah), np.sin(ah)]), xytext=1.75 * np.array([np.cos(ah), np.sin(ah)]),
                     arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2.5))
        axR.text(0, 0, "room ←\nShadow", ha="center", va="center", fontsize=12, color=DARK)
        axR.text(0, -1.6, "the edge's ring: 5 poses, one write every 0.1 s;\nthe arrow is the next write, which replaces the oldest",
                 ha="center", va="top", fontsize=11, color=(0.3, 0.3, 0.3))
        # scene
        axS.set_xlim(-0.7, 6.0); axS.set_ylim(-0.7, 3.9); axS.set_aspect("equal"); axS.axis("off")
        for (a, b) in WALLS:
            axS.plot([a[0], b[0]], [a[1], b[1]], color=DARK, lw=3, zorder=2)
        ts = np.linspace(0, t, 100)
        axS.plot([traj(x)[0] for x in ts], [traj(x)[1] for x in ts], color=MUTED, lw=1, ls=":", zorder=1)
        for wt, b in zip(writes, blocks):
            robot(axS, b, color=MUTED, alpha=0.5, z=3)
        robot(axS, traj(t), z=4)
        title = "An RT edge keeps its last poses, each with its time"
        if phase == "drive":
            sub = "the robot drives; every 0.1 s a new pose is written into the ring"
        elif phase == "sweep":
            tc = t - AGE
            T_new = blocks[-1]
            k = np.searchsorted(writes, tc) - 1
            w = (tc - writes[k]) / (writes[k + 1] - writes[k])
            T_int = interp(blocks[k], blocks[k + 1], w)
            scan = sweep_points(traj(tc))
            g = (f - n1) / n2
            if g > 0.15:
                pw = np.array([apply(T_new, q) for q in scan])
                axS.plot(pw[:, 0], pw[:, 1], ".", color=ACCENT, ms=5, zorder=6)
                robot(axS, T_new, color=tuple(ACCENT), z=5)
                shift = np.linalg.norm(T_new[:2] - traj(tc)[:2])
                axS.text(5.4, 3.65, f"newest pose: shifted by age × speed = {100 * shift:.0f} cm", color=ACCENT, fontsize=13, ha="right")
            if g > 0.5:
                pi_ = np.array([apply(T_int, q) for q in scan])
                axS.plot(pi_[:, 0], pi_[:, 1], ".", color=GOOD, ms=5, zorder=7)
                robot(axS, T_int, color=tuple(GOOD), z=6)
                axS.text(5.4, -0.55, f"pose interpolated at the capture time {tc:.2f} s: on the walls", color=GOOD, fontsize=13, ha="right")
            sub = f"a LiDAR sweep arrives, captured {AGE:.2f} s ago: which pose do we place it with?"
        else:
            T5, T4 = blocks[-1], blocks[-2]
            twist = (T5 - T4) * WRITE_HZ
            g = ease((f - n1 - n2) / (0.6 * n3))
            T_ext = T5 + twist * 0.25 * g
            robot(axS, T_ext, color=tuple(ACCENT), alpha=0.8, z=6)
            axS.annotate("", xy=T_ext[:2], xytext=T5[:2], arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2, ls="--"), zorder=6)
            axS.text(5.4, 3.65, "a time newer than the newest block: extrapolated along the twist", color=ACCENT, fontsize=13, ha="right")
            sub = "and a query newer than t₅?"
        fig.text(0.03, 0.93, title, fontsize=19, color="black")
        fig.text(0.03, 0.885, sub, fontsize=13, color=(0.3, 0.3, 0.3))
        fig.text(0.37, 0.065, f"time {t:.2f} s", fontsize=13, color=DARK)
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        if f == 0 and not PREVIEW:
            fig.savefig(HERE / "figures" / "rt_ring_start.png", dpi=100)
    ff.stdin.close(); ff.wait(); plt.close(fig)
    print("rt_ring:", n1 + n2 + n3, "frames,", (n1 + n2 + n3) / FPS, "s")


make_path_video()
make_ring_video()
