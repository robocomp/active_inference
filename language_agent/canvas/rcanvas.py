"""rcanvas — what a canvas script may read and how it draws (language_agent's side canvas).

A canvas script never touches the robot's graph. language_agent writes a SNAPSHOT into the run dir (the cwd) before
each run, and the script draws from it:

    snapshot.json   the room, the robot, the doors, the objects, the target, the mission (canvas_snapshot.cpp)
    zed.jpg         front camera (ZED), when the script mentions image()
    ricoh.jpg       360-degree camera (Ricoh), likewise

Frames and angles (all ROOM frame, metres, radians):
    robot.x, robot.y        position of the robot's base (`body`)
    robot.heading           direction the robot FACES, counter-clockwise from the room's +x axis
    door.a, door.b          the two ends of the door opening; door.p_open = P(open) or None
    obj.x, obj.y, obj.yaw   centre and orientation; obj.width runs along the object's yaw, obj.depth across it
    obj.z                   height of the object's BASE above the floor (0 for furniture), or None
    things                  every object with a size and a pose, doors included: name, type, w, d, h (None =
                            unknown), R, t (room <- node: x along w, y along d, origin at the base) and mesh (the
                            path of its unit 3-D model, or None)
    cameras.zed             w, h, fx, fy (pixels, principal point at the centre) and R, t: room <- zed, the zed
                            frame being x-right, y-DEPTH, z-up (ROBOT_GEOMETRY.md), or None when unresolved

The API:
    w = world()                     the snapshot (attribute access; a missing part is None, a missing list is [])
    img = image("zed" | "ricoh")    numpy uint8 RGB array, or None when that camera has no frame
    uv = project(points, "zed")     room-frame [x, y, z] points -> [u, v] pixels of the zed frame (None when behind
                                    the camera); needs w.cameras.zed (pose + intrinsics, written with the snapshot)
    img = draw_outline_on_image(name)  the zed frame with object `name` (or the nearest of that class) projected on
                                    it from its 3-D model: the pixels it covers tinted, its silhouette outlined
    m = object_mask(name)           just that mask: a PIL 'L' image of the zed frame's size, 255 where the model is
    fig = figure()                  a matplotlib figure sized to the canvas
    ax = layout_axes(fig)           an axis with equal aspect, metres, y up
    draw_room(ax, w); draw_doors(ax, w); draw_objects(ax, w); draw_robot(ax, w); draw_target(ax, w)
    draw_layout(ax, w)              all five, then the view fitted to the room
    save(fig)                       REQUIRED last call: writes out.png, which the canvas shows
    plt, np, math                   also exported by `from rcanvas import *` (matplotlib on Agg)
    save_image(img)                 the same for a numpy/PIL image (no matplotlib, faster)
    fig = draw_table(rows, header=None, title=None)
                                    a table of words filling the canvas (needs no world): rows = lists of cells;
                                    header = a list of column names, or True when it is the first row
    g = graph()                     the robot's working memory (its DSR graph), when the script mentions graph():
                                    g.nodes [n.id, n.name, n.type, n.agent], g.edges [e.src, e.dst, e.type] (node ids)
    img = draw_graph(focus=None)    that graph laid out by Graphviz as a PIL image (RT edges = the tree, others
                                    dashed); focus = a node name or id: it, its RT ancestors and subtree, its neighbours
"""
import json
import math
import os
from types import SimpleNamespace

OUT = "out.png"

__all__ = ["world", "image", "project", "object_mask", "draw_outline_on_image", "figure", "save", "save_image", "layout_axes", "draw_table", "draw_room", "draw_doors", "draw_objects",
           "draw_robot", "draw_target", "draw_layout", "fit_view", "graph", "draw_graph", "imagined", "draw_imagined_zed", "draw_imagined_lidar", "plt", "np", "math"]


def __getattr__(name):
    """`plt` and `np` come with `from rcanvas import *` (a model-written script often uses them unimported), but are
    imported only when asked for, so a PIL-only script (stock/camera.py) does not pay for matplotlib."""
    if name == "plt":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    if name == "np":
        import numpy as np
        return np
    raise AttributeError(name)


def _ns(v):
    if isinstance(v, dict):
        return SimpleNamespace(**{k: _ns(x) for k, x in v.items()})
    if isinstance(v, list):
        return [_ns(x) for x in v]
    return v


_EMPTY = {"things": [], "cameras": None, "room": None, "robot": None, "doors": [], "objects": [], "target": None, "mission": None,
          "motion": None, "canvas": {"w": 800, "h": 600}, "time": ""}


# Every documented field exists (None when unknown), so a script can test `is None` instead of catching errors.
_OBJECT = dict.fromkeys(["name", "type", "x", "y", "z", "yaw", "width", "depth", "height", "dist", "bearing_deg"])
_DOOR = dict.fromkeys(["name", "x", "y", "yaw", "width", "a", "b", "p_open"])


def world():
    try:
        with open("snapshot.json", encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        d = {}
    d = {**_EMPTY, **d}
    d["objects"] = [{**_OBJECT, **o} for o in d.get("objects") or []]
    d["doors"] = [{**_DOOR, **o} for o in d.get("doors") or []]
    return _ns(d)


def image(name="zed"):
    path = {"zed": "zed.jpg", "front": "zed.jpg", "ricoh": "ricoh.jpg", "360": "ricoh.jpg"}.get(name, name)
    if not os.path.exists(path):
        return None
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def _camera(cam):
    w = world()
    c = getattr(w.cameras, cam, None) if w.cameras is not None else None
    if c is None or c.R is None or c.t is None or not c.fx or not c.fy:
        raise ValueError(f"I do not know where the {cam} is or how it sees (no pose or intrinsics in the snapshot)")
    return c


# Points closer than this in front of the lens are not projected: a pinhole has no image at depth 0. Not a tuning: a
# box edge that crosses it is CLIPPED there (draw_outline_on_image), so nothing visible is lost.
_NEAR_M = 0.05


def project(points, cam="zed", size=None):
    """Room-frame points -> pixels of the camera frame; None for a point not in front of the lens. `size` = the
    (width, height) of the frame actually drawn on, when it differs from the intrinsics' (the focal scales with it)."""
    c = _camera(cam)
    return [None if _in_cam(c, p)[1] < _NEAR_M else _pixel(c, p, size) for p in points]


def _in_cam(c, p):
    """R^T (p - t): the point in the camera frame (x-right, y-depth, z-up)."""
    d = [p[i] - c.t[i] for i in range(3)]
    return [sum(c.R[r][k] * d[r] for r in range(3)) for k in range(3)]


def _pixel(c, p, size=None):
    sx, sy = (1.0, 1.0) if size is None else (size[0] / c.w, size[1] / c.h)
    x, y, z = _in_cam(c, p)
    return [sx * (c.w / 2 + c.fx * x / y), sy * (c.h / 2 - c.fy * z / y)]


def _things(w):
    keys = ["name", "type", "w", "d", "h", "R", "t", "mesh"]
    return [SimpleNamespace(**{k: getattr(t, k, None) for k in keys}) for t in (getattr(w, "things", None) or [])]


def _find_thing(w, name, cam_t):
    things = _things(w)
    named = [t for t in things if t.name == name]
    if named:
        return named[0]
    same = [t for t in things if t.type == name]
    if same:   # a class: the nearest of it to the camera
        return min(same, key=lambda t: sum((t.t[i] - cam_t[i]) ** 2 for i in range(3)))
    known = ", ".join(t.name for t in things) or "none"
    raise ValueError(f"there is no object named '{name}' in this room (objects here: {known})")


_OBJ_CACHE = {}


def _load_obj(path):
    """Vertices and triangles (polygons fanned) of a Wavefront OBJ; negative indices count from the end."""
    if path not in _OBJ_CACHE:
        vs, tris = [], []
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    vs.append([float(x) for x in line.split()[1:4]])
                elif line.startswith("f "):
                    idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                    idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
                    tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
        _OBJ_CACHE[path] = (vs, tris)
    return _OBJ_CACHE[path]


_UNIT_BOX = ([[x, y, z] for z in (0, 1) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))],
             [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
              (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])


def _model_triangles(t):
    """The thing's 3-D model as room-frame triangles, and a note saying which model it is. The cortex mesh_path
    contract: a UNIT model (x, y in [-0.5, 0.5] along width and depth, z in [0, 1]) scaled by width/depth/height, then
    placed by the node's pose (R, t: room <- node). No mesh: the unit box. No height: only the footprint, flat on the
    base, since a height nobody measured is not invented. A bottle's origin is its centre (can_see.h), not its base."""
    if not t.w or not t.d or t.R is None or t.t is None:
        raise ValueError(f"I do not know the size or the pose of {t.name}")
    if t.h:
        note = None
        if t.mesh and os.path.exists(t.mesh):
            vs, tris = _load_obj(t.mesh)
            note = f"{t.name}: its 3-D model {os.path.basename(t.mesh)}, {t.w:.2f} x {t.d:.2f} x {t.h:.2f} m"
        if note is None or not tris:
            vs, tris = _UNIT_BOX
            note = f"{t.name}: no 3-D model, drawn as its box, {t.w:.2f} x {t.d:.2f} x {t.h:.2f} m"
        size, z_off = (t.w, t.d, t.h), (-t.h / 2 if t.type == "bottle" else 0.0)
    else:
        vs, tris = _UNIT_BOX[0][:4], [(0, 1, 2), (0, 2, 3)]
        size, z_off = (t.w, t.d, 0.0), 0.0
        note = f"{t.name}: height unknown, only its footprint drawn, {t.w:.2f} x {t.d:.2f} m"
    R, p0 = t.R, t.t
    room = []
    for v in vs:
        l = [v[0] * size[0], v[1] * size[1], v[2] * size[2] + z_off]
        room.append([p0[r] + sum(R[r][k] * l[k] for k in range(3)) for r in range(3)])
    return [[room[a], room[b], room[c]] for a, b, c in tris], note


def _clip_near(poly):
    """Sutherland-Hodgman against the near plane, on camera-frame points (y = depth)."""
    out = []
    for i, cur in enumerate(poly):
        prev = poly[i - 1]
        cin, pin = cur[1] >= _NEAR_M, prev[1] >= _NEAR_M
        if cin != pin:
            s = (_NEAR_M - prev[1]) / (cur[1] - prev[1])
            out.append([prev[k] + s * (cur[k] - prev[k]) for k in range(3)])
        if cin:
            out.append(cur)
    return out


def _mask(c, tris, size):
    from PIL import Image, ImageDraw
    sx, sy = size[0] / c.w, size[1] / c.h
    m = Image.new("L", size, 0)
    dr = ImageDraw.Draw(m)
    for tri in tris:
        poly = _clip_near([_in_cam(c, p) for p in tri])
        if len(poly) >= 3:
            dr.polygon([(sx * (c.w / 2 + c.fx * x / y), sy * (c.h / 2 - c.fy * z / y)) for x, y, z in poly], fill=255)
    return m


def object_mask(name, cam="zed", size=None):
    """The pixels the object's 3-D model covers in the camera frame: a PIL 'L' image, 255 inside, 0 outside."""
    c = _camera(cam)
    tris, _ = _model_triangles(_find_thing(world(), name, c.t))
    return _mask(c, tris, size or (int(c.w), int(c.h)))


def draw_outline_on_image(name, cam="zed", color=(255, 40, 40), with_note=False):
    """The camera frame with the object's 3-D model projected on it: the mask it covers tinted, and its silhouette
    drawn as a line. `name` = an object name or a class (the nearest of it). Raises ValueError with words a person can
    read. with_note=True also returns which model was drawn ("its 3-D model chair.obj", "drawn as its box", ...)."""
    from PIL import Image, ImageDraw, ImageFilter
    c = _camera(cam)
    t = _find_thing(world(), name, c.t)
    frame = image(cam)
    if frame is None:
        raise ValueError(f"the {cam} has no frame right now")
    img = Image.fromarray(frame)
    tris, note = _model_triangles(t)
    m = _mask(c, tris, img.size)
    box = m.getbbox()
    if box is None:
        raise ValueError(f"{t.name} is not in front of the {cam}: it is outside the picture (turn towards it first)")
    solid = Image.new("RGB", img.size, color)
    img = Image.composite(Image.blend(img, solid, 0.45), img, m)
    edge = m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3))
    img.paste(solid, (0, 0), edge)
    ImageDraw.Draw(img).text((box[0], max(0, box[1] - 14)), t.name, fill=color)
    return (img, note) if with_note else img


def _canvas_px():
    c = world().canvas
    return max(200, int(c.w)), max(150, int(c.h))


def figure(dpi=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w, h = _canvas_px()
    return plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)


def save(fig=None):
    import matplotlib.pyplot as plt
    (fig or plt.gcf()).savefig(OUT)


def save_image(img):
    from PIL import Image
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img.save(OUT)


def layout_axes(fig):
    ax = fig.add_subplot(1, 1, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return ax


def draw_table(rows, header=None, title=None):
    """A figure holding a table of words (a list as rows). Each cell wraps to its column's width and each row is as
    tall as its longest cell; the font is the largest (9 pt down to 5) at which the whole table fits the canvas."""
    import textwrap
    fig = figure()
    W, H = fig.get_figwidth() * 72, fig.get_figheight() * 72   # points
    top = 0.9 if title else 0.98
    ax = fig.add_axes([0.02, 0.02, 0.96, top - 0.02])
    ax.axis("off")
    if title:
        fig.suptitle(str(title), fontsize=13, fontweight="bold")
    rows = [[str(c) for c in r] for r in rows] or [[""]]
    if header is True:   # "the first row is the header"
        header, rows = rows[0], rows[1:] or [[""]]
    head = [str(h) for h in header] if header else None
    ncol = max(len(r) for r in rows + ([head] if head else []))
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    if head:
        head += [""] * (ncol - len(head))
    body = ([head] if head else []) + rows
    # each column gets its longest word, then the rest of the width goes by how much text the column holds
    word = [max(1, max((len(x) for r in body for x in r[j].split()), default=1)) for j in range(ncol)]
    text = [max(1, sum(len(r[j]) for r in body)) for j in range(ncol)]
    aw, ah = 0.96 * W, (top - 0.02) * H
    for size in range(9, 4, -1):
        em = 0.6 * size                                     # points per character, generously
        total = aw / em - 2 * ncol                          # characters across, less each cell's padding
        spare = max(0.0, total - sum(word))
        chars = [int(word[j] + spare * text[j] / sum(text)) for j in range(ncol)]
        widths = [(c + 2) * em / aw for c in chars]
        cells = [["\n".join(textwrap.wrap(c, chars[j], break_long_words=False)) for j, c in enumerate(r)] for r in body]
        lines = [max(c.count("\n") + 1 for c in r) for r in cells]
        if sum(n * size * 1.25 + size * 0.6 for n in lines) <= ah:
            break
    t = ax.table(cellText=cells, loc="upper left", cellLoc="left", colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(size)
    for i, n in enumerate(lines):
        for j in range(ncol):
            c = t[i, j]
            c.set_height((n * size * 1.25 + size * 0.6) / ah)
            c.PAD = 0.8 * em / (widths[j] * aw)   # the same inset in every column (PAD is a fraction of the width)
            if head and i == 0:
                c.set_text_props(fontweight="bold")
                c.set_facecolor("#e3eaf3")
    return fig


def draw_room(ax, w):
    if w.room is None or not w.room.polygon:
        return
    xs = [p[0] for p in w.room.polygon] + [w.room.polygon[0][0]]
    ys = [p[1] for p in w.room.polygon] + [w.room.polygon[0][1]]
    ax.fill(xs, ys, color="#eceff1", zorder=0)
    ax.plot(xs, ys, color="#37474f", linewidth=2.5, zorder=1)


def draw_doors(ax, w):
    for d in w.doors:
        if d.a is None or d.b is None:
            continue
        p = d.p_open
        color = "#9e9e9e" if p is None else ("#2e7d32" if p >= 0.5 else "#c62828")
        ax.plot([d.a[0], d.b[0]], [d.a[1], d.b[1]], color=color, linewidth=6, solid_capstyle="butt", zorder=3)
        label = d.name if p is None else f"{d.name}  P(open) {p:.2f}"
        ax.annotate(label, ((d.a[0] + d.b[0]) / 2, (d.a[1] + d.b[1]) / 2), fontsize=8, color=color,
                    xytext=(4, 4), textcoords="offset points", zorder=6)


def _box(cx, cy, yaw, w, d):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2), (-w / 2, -d / 2)]
    return [cx + c * x - s * y for x, y in pts], [cy + s * x + c * y for x, y in pts]


def draw_objects(ax, w):
    for o in w.objects:
        if o.x is None or o.y is None:
            continue
        ow, od = o.width or 0.3, o.depth or 0.3
        xs, ys = _box(o.x, o.y, o.yaw or 0.0, ow, od)
        ax.fill(xs, ys, color="#ffcc80", alpha=0.8, zorder=2)
        ax.plot(xs, ys, color="#e65100", linewidth=1, zorder=2)
        ax.annotate(o.name, (o.x, o.y), fontsize=8, ha="center", va="center", zorder=6)


def draw_robot(ax, w):
    r = w.robot
    if r is None:
        return
    import matplotlib.patches as mp
    ax.add_patch(mp.Circle((r.x, r.y), r.radius, color="#1565c0", alpha=0.25, zorder=4))
    L = r.radius * 1.4
    h = r.heading
    tip = (r.x + L * math.cos(h), r.y + L * math.sin(h))
    left = (r.x + 0.5 * r.radius * math.cos(h + 2.4), r.y + 0.5 * r.radius * math.sin(h + 2.4))
    right = (r.x + 0.5 * r.radius * math.cos(h - 2.4), r.y + 0.5 * r.radius * math.sin(h - 2.4))
    ax.add_patch(mp.Polygon([tip, left, right], color="#1565c0", zorder=5))


def draw_target(ax, w):
    t = w.target
    if t is None:
        return
    ax.plot([t.x], [t.y], marker="x", markersize=12, markeredgewidth=3, color="#6a1b9a", zorder=6)
    if w.robot is not None:
        ax.plot([w.robot.x, t.x], [w.robot.y, t.y], color="#6a1b9a", linestyle="--", linewidth=1, zorder=4)


def fit_view(ax, w, margin=0.5):
    xs, ys = [], []
    if w.room is not None and w.room.polygon:
        xs += [p[0] for p in w.room.polygon]
        ys += [p[1] for p in w.room.polygon]
    if w.robot is not None:
        xs.append(w.robot.x)
        ys.append(w.robot.y)
    if not xs:
        return
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(min(ys) - margin, max(ys) + margin)


def draw_layout(ax, w):
    draw_room(ax, w)
    draw_doors(ax, w)
    draw_objects(ax, w)
    draw_target(ax, w)
    draw_robot(ax, w)
    fit_view(ax, w)


# ─── the working-memory graph ────────────────────────────────────────────────────────────────────────────────────

def graph():
    try:
        with open("graph.json", encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        d = {"nodes": [], "edges": []}
    nodes = [SimpleNamespace(id=n["id"], name=n["name"], type=n["type"], agent=n.get("agent")) for n in d["nodes"]]
    ids = {n.id for n in nodes}   # an edge to a node gone from the graph is left out, not drawn as a nameless node
    edges = [SimpleNamespace(src=e["from"], dst=e["to"], type=e["type"]) for e in d["edges"]
             if e["from"] in ids and e["to"] in ids]
    return SimpleNamespace(nodes=nodes, edges=edges)


_TYPE_COLOUR = {"world": "#cfd8dc", "root": "#cfd8dc", "room": "#c8e6c9", "robot": "#bbdefb", "object": "#ffe0b2",
                "person": "#f8bbd0", "affordance": "#e1bee7", "metaconcept": "#d1c4e9", "agent": "#fff9c4",
                "obstacle": "#ffccbc", "rgbd": "#b2ebf2", "lidar": "#b2ebf2", "imu": "#b2ebf2", "camera": "#b2ebf2"}


def _subgraph(g, focus):
    by_id = {n.id: n for n in g.nodes}
    root = next((n for n in g.nodes if n.name == focus or n.id == str(focus)), None)
    if root is None:
        raise ValueError(f"no node named '{focus}' in the graph")
    rt_children, rt_parent = {}, {}
    for e in g.edges:
        if e.type == "RT":
            rt_children.setdefault(e.src, []).append(e.dst)
            rt_parent[e.dst] = e.src
    keep = {root.id}
    up = root.id
    while up in rt_parent:                       # the RT chain to the top
        up = rt_parent[up]
        keep.add(up)
    stack = [root.id]
    while stack:                                 # the RT subtree
        for c in rt_children.get(stack.pop(), []):
            if c not in keep:
                keep.add(c)
                stack.append(c)
    for e in g.edges:                            # direct neighbours of the focus, any edge
        if root.id in (e.src, e.dst):
            keep.update((e.src, e.dst))
    return SimpleNamespace(nodes=[by_id[i] for i in keep if i in by_id],
                           edges=[e for e in g.edges if e.src in keep and e.dst in keep])


def _dot_esc(s):
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def _dot_quote(s):
    return '"' + _dot_esc(s) + '"'


def draw_graph(focus=None, g=None):
    """The graph as a PIL image, fitted to the canvas: Graphviz `dot`, RT edges as the tree (solid), every other edge
    dashed and labelled. Falls back to a networkx spring layout when `dot` is not installed."""
    import shutil
    import subprocess
    from io import BytesIO
    from PIL import Image
    g = g or graph()
    if focus:
        g = _subgraph(g, focus)
    w, h = _canvas_px()
    if not g.nodes:
        img = Image.new("RGB", (w, h), (255, 255, 255))
        from PIL import ImageDraw
        ImageDraw.Draw(img).text((20, h // 2), "the graph is empty (or not available)", fill=(90, 90, 90))
        return img
    if shutil.which("dot") is None:
        return _draw_graph_networkx(g, w, h)
    lines = ["digraph G {", "rankdir=TB; nodesep=0.15; ranksep=0.35; bgcolor=white;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, margin="0.06,0.03"];',
             'edge [fontname="Helvetica", fontsize=8, arrowsize=0.6];']
    for n in g.nodes:
        colour = _TYPE_COLOUR.get(n.type, "#eeeeee")
        label = '"' + _dot_esc(n.name) + "\\n" + _dot_esc(n.type) + '"'   # \\n = a line break inside a DOT label
        lines.append(f"{_dot_quote(n.id)} [label={label}, fillcolor={_dot_quote(colour)}"
                     + (", penwidth=2.5" if focus and (n.name == focus or n.id == str(focus)) else "") + "];")
    for e in g.edges:
        if e.type == "RT":
            lines.append(f"{_dot_quote(e.src)} -> {_dot_quote(e.dst)} [color=\"#455a64\"];")
        else:
            lines.append(f"{_dot_quote(e.src)} -> {_dot_quote(e.dst)} [style=dashed, color=\"#9e9e9e\", "
                         f"fontcolor=\"#757575\", label={_dot_quote(e.type)}, constraint=false];")
    lines.append("}")
    p = subprocess.run(["dot", "-Tpng", "-Gdpi=96", f"-Gsize={w / 96:.2f},{h / 96:.2f}"],
                       input="\n".join(lines).encode(), capture_output=True, timeout=20)
    if p.returncode != 0:
        raise RuntimeError("graphviz failed: " + p.stderr.decode(errors="replace")[-500:])
    return Image.open(BytesIO(p.stdout)).convert("RGB")


def _draw_graph_networkx(g, w, h):
    import networkx as nx
    from io import BytesIO
    from PIL import Image
    G = nx.DiGraph()
    for n in g.nodes:
        G.add_node(n.id)
    for e in g.edges:
        G.add_edge(e.src, e.dst)
    pos = nx.spring_layout(G, seed=1)
    fig = figure()
    ax = fig.add_subplot(111)
    ax.axis("off")
    names = {n.id: n.name for n in g.nodes}
    nx.draw_networkx(G, pos, ax=ax, labels=names, node_size=300, font_size=7,
                     node_color=[_TYPE_COLOUR.get(n.type, "#eeeeee") for n in g.nodes])
    buf = BytesIO()
    fig.savefig(buf, format="png")
    return Image.open(buf).convert("RGB")


# ---- imagined observations (written by language_agent's imagined_io.h: imagined.json + imagined_zed.png) ----
def imagined():
    """The imagined-observation set as a namespace (samples, lidar, mc, caption, image, ...), or None if there is none."""
    try:
        with open("imagined.json", encoding="utf-8") as f:
            return _ns(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _wrap_title(text, width=44):
    """A two-column figure gives each panel half the width: a long caption is wrapped onto lines instead of running into
    the neighbouring panel's title (live 2026-11-02: the ZED and top-view titles overlapped and were cut off)."""
    import textwrap
    return textwrap.fill(str(text), width=width)


def draw_imagined_zed(ax, im=None):
    """Per-pixel visible frequency (red) and occluded frequency (green) of the imagined ZED view over the samples; the
    pixels occluded in any sample are hatched, and the frame border is drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib.patches import Rectangle
    from PIL import Image
    im = im or imagined()
    ax.set_xticks([])
    ax.set_yticks([])
    if im is None or int(getattr(getattr(im, "image", None), "w", 0) or 0) <= 0 or not os.path.exists("imagined_zed.png"):
        ax.text(0.5, 0.5, "no imagined view", ha="center", va="center", transform=ax.transAxes)
        return ax
    a = np.asarray(Image.open("imagined_zed.png").convert("RGB")).astype(float) / 255.0
    h, w = a.shape[:2]
    vis, occ = a[..., 0], a[..., 1]
    ax.imshow(np.stack([vis, 0.35 * occ, 0.35 * occ], axis=-1), extent=(0, w, h, 0), interpolation="nearest")
    if (occ > 0).any():
        ax.contourf(np.arange(w) + 0.5, np.arange(h) + 0.5, (occ > 0).astype(float), levels=[0.5, 1.5],
                    hatches=["///"], colors="none")
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, edgecolor="black", linewidth=1.5))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(_wrap_title(getattr(im, "caption", "") or "imagined view"), fontsize=8)
    return ax


def draw_imagined_lidar(ax_top, ax_sides, im=None):
    """The imagined LiDAR returns, one faint colour per sample. Top view: (x, y) of every LiDAR. Then ONE side-view panel
    per LiDAR (`ax_sides`: a list of axes, one per LiDAR in the file's order; a single axis is taken as a list of one):
    height z against the distance along that LiDAR's own bearing from its own mount, its ring elevation lines drawn
    from that mount to the panel's right edge. Target points are coloured, wall/obstacle points grey. A LiDAR that is
    not modelled gets an annotated empty panel."""
    if ax_sides is not None and not isinstance(ax_sides, (list, tuple)):
        ax_sides = [ax_sides]
    ax_sides = list(ax_sides or [])
    im = im or imagined()
    if im is None:
        for ax in [ax_top] + ax_sides:
            ax.text(0.5, 0.5, "no imagined scan", ha="center", va="center", transform=ax.transAxes)
        return ax_top, ax_sides
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10")
    ring_colors = ["tab:red", "tab:blue", "tab:green"]
    names = list(getattr(im, "lidar_names", None) or [])
    for k, sensor in enumerate(im.lidar):
        rc_col = ring_colors[k % len(ring_colors)]
        lname = names[k] if k < len(names) else f"lidar {k}"
        ax_side = ax_sides[k] if k < len(ax_sides) else None
        modelled = [sc for sc in sensor if sc.modelled]
        if not modelled:
            notes = "; ".join(sorted({n for sc in sensor for n in sc.notes}))
            msg = f"{lname}: not modelled" + (f" ({notes})" if notes else "")
            ax_top.text(0.02, 0.98 - 0.07 * k, msg, transform=ax_top.transAxes, va="top", fontsize=7, color=rc_col)
            if ax_side is not None:
                ax_side.text(0.5, 0.5, msg, ha="center", va="center", transform=ax_side.transAxes, fontsize=8, color=rc_col)
                ax_side.set_xticks([])
                ax_side.set_yticks([])
                ax_side.set_title(lname, fontsize=8)
            continue
        reach = 3.0
        for i, sc in enumerate(sensor):
            ox, oy, oz = sc.mount_xyz
            ux, uy = math.cos(sc.bearing_rad), math.sin(sc.bearing_rad)
            for pts, col, alpha in ((sc.on_other, "0.6", 0.15), (sc.on_target, cmap(i % 10), 0.35)):
                if pts:
                    xs, ys, zs = zip(*pts)
                    ax_top.scatter(xs, ys, s=3, color=col, alpha=alpha, linewidths=0)
                    ds = [(x - ox) * ux + (y - oy) * uy for x, y in zip(xs, ys)]
                    if ax_side is not None:
                        ax_side.scatter(ds, zs, s=3, color=col, alpha=alpha, linewidths=0)
                    reach = max(reach, max(ds))
        if ax_side is None:
            continue
        # this LiDAR's ring lines, from its first modelled scan's mount along its own bearing, to the final x-limit
        sc = modelled[0]
        oz = sc.mount_xyz[2]
        for e in sc.ring_elev_room_deg:
            ax_side.plot([0, reach], [oz, oz + reach * math.tan(math.radians(e))], color=rc_col, linewidth=0.5, alpha=0.5)
        ax_side.set_xlim(0, reach)
        ax_side.set_ylim(-0.5, 3.0)
        ax_side.set_title(f"{lname}: side view", fontsize=8)
        ax_side.set_xlabel("distance along bearing (m)")
        ax_side.set_ylabel("z (m)")
        ax_side.grid(True, linewidth=0.3, alpha=0.5)
    for s in im.samples:
        for b in s.parts:
            ax_top.plot([b.cx], [b.cy], marker="+", color="black", markersize=4, alpha=0.4)
    mc = im.mc
    ax_top.set_title(_wrap_title(f"{im.caption}: P(notice) {mc.p_notice_mean:.2f}, P(recognise) {mc.p_recognise_mean:.2f}"), fontsize=8)
    ax_top.set_aspect("equal", adjustable="datalim")
    ax_top.set_xlabel("x (m)")
    ax_top.set_ylabel("y (m)")
    ax_top.grid(True, linewidth=0.3, alpha=0.5)
    return ax_top, ax_sides
