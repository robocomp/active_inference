"""Ground truth for the object replay bench: poses from gt_objects.tsv, sizes read from the living .wbt as found.

DEPENDS ON THE LOCAL WEBOTS ASSET CACHE (~/.cache/Cyberbotics/Webots/assets, files named by the sha1 of the URL): the sizes
of Chair, Bed, Toilet and their meshes come from there. If a cache file or mesh is missing or unsupported, that object's
size is None and `size_note` says why; a partial bounding box is never reported.

Frames. Sizes and the footprint centre are measured in the node's own local frame, and the node rotation is applied only
through yaw. The engine frame (countable_belief.h:12; nees_agents.py:22-28) is: w along local x, d (the state's h) along
local y, and R(yaw)*y_hat points from the FRONT into the BACK (+y = a bed's headboard, a toilet's tank, a chair's backrest).
So the engine yaw = the node yaw + YAW_OFFSET[cls], and w, d are the node's extents along the engine's x, y: AXES[cls].
  class        back (node frame)  yaw_offset  w from      evidence
  chair        -x                 +pi/2       node y       Chair.proto: every point above z=0.6 has x in [-0.284,-0.224]
  bed          -x                 +pi/2       node y       Bed.proto children (the geometry the size uses): pillows at x in [-1.00,-0.38] (head end), blanket reaching x=+1.00
  toilet       -x                 +pi/2       node y       Toilet.proto: the tank (z>0.6) lies at x in [-0.435,-0.212]
  hood         -x (wall side)     +pi/2       node y       HOOD_0 x=-8.15 +-0.25 against the wall face x=-8.39; chimney box offset -x
  refrigerator +x                 -pi/2       node y       FRIDGE_0 (rot pi) mesh x in [0,0.539] fills world x [-8.33,-7.79]
                                                           against the wall face -8.39, so node +x is the back. NOTE: the
                                                           coordinator's brief said the handle is at +x; the placement
                                                           contradicts that, and the placement is what is used.
  nightstand   +y                 0           node x       NIGHTSTAND_L/R y=13.216, y extent 0.509, wall face y=13.48
  table        none (c2v)         0           node x       no front; period pi (see gt_symmetry.toml)
The hood, fridge and nightstand fronts rest on one placed instance against a wall (c3a_objects.py's world), not on a labelled
mesh; the yaw is graded, but the note is in the report. H is the node's vertical extent (the track log's h).
The footprint CENTRE is the bbox centre rotated by the node yaw (c3a_objects.py:80-90 REF_OFFSET: fridge 0.2695 along +x,
toilet ~0.06; the other origins are within a few cm of the centre and are corrected anyway).
"""
from __future__ import annotations

import math
import re
import tomllib
import hashlib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE.parents[1] / "common" / "concept_manifest"
PREFIX = {"CHAIR": "chair", "TABLE": "table", "FRIDGE": "refrigerator", "BED": "bed",
          "NIGHTSTAND": "nightstand", "TOILET": "toilet", "HOOD": "hood"}  # calib_report.py PREF + the class prefixes


@dataclass(frozen=True)
class GtObject:
    name: str
    cls: str | None
    x: float
    y: float
    yaw: float
    w: float | None
    d: float | None
    h: float | None
    size_source: str
    pose_note: str | None = None  # why the pose is ungraded, else None
    size_note: str | None = None  # why the size is None, else None
    yaw_note: str | None = None  # why the yaw is ungraded, else None


def class_of(name: str) -> str | None:
    return PREFIX.get(re.split(r"[_\d]", name, maxsplit=1)[0].upper())


def _symmetry_file() -> dict:
    with open(HERE / "gt_symmetry.toml", "rb") as f:
        return tomllib.load(f)


def _manifest_shape_symmetry(cls: str) -> str | None:
    p = MANIFEST_DIR / f"{cls}.concept.toml"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        t = tomllib.load(f)
    return t.get("shape", {}).get("symmetry")


def yaw_period(cls: str, name: str | None = None) -> float:
    """2*pi, pi or 0 (any yaw). Order: [prior.symmetry].yaw_period in the manifest, per-object override, class table,
    manifest [shape] symmetry c2v (pi), else 2*pi."""
    p = MANIFEST_DIR / f"{cls}.concept.toml"
    if p.exists():
        with open(p, "rb") as f:
            v = tomllib.load(f).get("prior", {}).get("symmetry", {}).get("yaw_period")
        if v is not None:
            return float(v)
    s = _symmetry_file()
    if name is not None and name in s.get("object", {}):
        return float(s["object"][name])
    if cls in s.get("class", {}):
        return float(s["class"][cls])
    return math.pi if _manifest_shape_symmetry(cls) == "c2v" else 2 * math.pi


def yaw_error(a: float, b: float, period: float) -> float:
    if period == 0:
        return 0.0
    d = (a - b) % period
    return min(d, period - d)


# ---- minimal VRML field reader -------------------------------------------------------------------------------------
_TOK = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\],]|[^\s{}\[\],"]+')


def _tokens(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        # a '#' outside a string starts a comment
        buf, in_s = [], False
        for ch in line:
            if ch == '"':
                in_s = not in_s
            if ch == "#" and not in_s:
                break
            buf.append(ch)
        out += _TOK.findall("".join(buf))
    return [t for t in out if t != ","]


@dataclass
class Node:
    type: str
    fields: dict
    def_name: str | None = None


def _is_num(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


class _Parser:
    def __init__(self, toks: list[str]):
        self.t, self.i = toks, 0
        self.defs: dict[str, Node] = {}

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def node(self, def_name=None) -> Node:
        typ = self.next()
        assert self.next() == "{", typ
        fields = {}
        while self.peek() != "}":
            name = self.next()
            fields[name] = self.value()
        self.next()
        nd = Node(typ, fields, def_name)
        if def_name:
            self.defs[def_name] = nd
        return nd

    def value(self):
        t = self.peek()
        if t == "DEF":
            self.next()
            d = self.next()
            return self.node(d)
        if t == "IS":
            self.next()
            return ("IS", self.next())
        if t == "USE":
            self.next()
            u = self.next()
            return self.defs.get(u, ("USE", u))
        if t == "[":
            self.next()
            items = []
            while self.peek() != "]":
                items.append(self.value_in_list())
            self.next()
            return items
        if t.startswith('"'):
            self.next()
            return t[1:-1]
        if _is_num(t):
            nums = []
            while self.peek() is not None and _is_num(self.peek()):
                nums.append(float(self.next()))
            return nums
        if self.i + 1 < len(self.t) and self.t[self.i + 1] == "{":
            return self.node()
        return self.next()  # TRUE / FALSE / NULL / enum word

    def value_in_list(self):
        t = self.peek()
        if _is_num(t):  # numbers in a list are flat
            return float(self.next())
        return self.value()


def parse_wbt(path: str | Path) -> dict[str, Node]:
    """Every DEF-named node of the world, by DEF name (also nested ones)."""
    p = _Parser(_tokens(Path(path).read_text()))
    defs: dict[str, Node] = {}
    while p.peek() is not None:
        t = p.peek()
        if t == "EXTERNPROTO":
            p.next(); p.next(); continue
        if t == "PROTO":
            raise ValueError("PROTO definitions in a world are not supported")
        if t == "DEF":
            p.next(); d = p.next(); n = p.node(d)
        else:
            n = p.node()
        _collect(n, defs)
    return defs


def _collect(n: Node, defs: dict):
    if n.def_name:
        defs[n.def_name] = n
    for v in n.fields.values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, Node):
                _collect(x, defs)


# ---- size from geometry ---------------------------------------------------------------------------------------------
def _rot(axis_angle):
    x, y, z, a = axis_angle
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    c, s, C = math.cos(a), math.sin(a), 1 - math.cos(a)
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def _apply(pts, node: Node):
    t = node.fields.get("translation", [0, 0, 0])
    sc = node.fields.get("scale", [1, 1, 1])
    R = _rot(node.fields["rotation"]) if "rotation" in node.fields else None
    out = []
    for p in pts:
        p = [p[k] * sc[k] for k in range(3)]
        if R:
            p = [sum(R[r][k] * p[k] for k in range(3)) for r in range(3)]
        out.append([p[k] + t[k] for k in range(3)])
    return out


CACHE = Path.home() / ".cache/Cyberbotics/Webots/assets"


class SizeError(Exception):
    """The size of an object cannot be found completely; the message is the reason."""


def _cache_file(url: str) -> Path:
    """Webots names its asset cache by the sha1 of the full URL (verified: sha1 of the Chair.proto URL is the Chair file)."""
    return CACHE / hashlib.sha1(url.encode()).hexdigest()


def _obj_points(f: Path):
    v = [[float(x) for x in ln.split()[1:4]] for ln in f.read_text().splitlines() if ln.startswith("v ")]
    if not v:
        raise SizeError(f"mesh {f.name} has no vertices")
    return v


def _mesh_points(url: str, world_dir, base_url: str | None = None):
    if base_url is not None:  # a proto's relative mesh: lives in the asset cache under the sha1 of its absolute URL
        if not url.endswith(".obj"):
            raise SizeError(f"proto mesh {url}: only .obj is supported in the cache path")
        f = _cache_file(base_url.rsplit("/", 1)[0] + "/" + url)
        if not f.exists():
            raise SizeError(f"proto mesh {url}: cache file {f.name} missing")
        return _obj_points(f)
    f = world_dir / url
    if not f.exists():
        raise SizeError(f"mesh {url} not found next to the world")
    if f.suffix == ".obj":
        return _obj_points(f)
    if f.suffix == ".dae":
        txt = f.read_text()
        if "<up_axis>Z_UP" not in txt:
            raise SizeError(f"{url}: not Z_UP, axis conversion not modelled")
        if re.search(r"<node[^>]*>\s*<matrix[^>]*>\s*(?!1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1)", txt):
            raise SizeError(f"{url}: non-identity node matrix, not modelled")
        m = re.search(r'<source id="[^"]*positions"[^>]*>\s*<float_array[^>]*>([^<]*)<', txt)
        if not m:
            raise SizeError(f"{url}: no positions array")
        v = [float(x) for x in m.group(1).split()]
        return [v[i:i + 3] for i in range(0, len(v) - 2, 3)]
    raise SizeError(f"mesh {url}: unsupported extension {f.suffix}")


def _geom_points(g, world_dir: Path, base_url: str | None = None):
    """(points, source) of one geometry node; raises SizeError if it cannot be taken completely."""
    if not isinstance(g, Node):
        raise SizeError(f"unresolved geometry {g!r}")
    if g.type == "Box":
        sx, sy, sz = g.fields["size"]
        return [[a * sx / 2, b * sy / 2, c * sz / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], "Box.size"
    if g.type == "Cylinder":
        r, h = g.fields["radius"][0], g.fields["height"][0]
        return [[a * r, b * r, c * h / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], "Cylinder.radius/height"
    if g.type == "IndexedFaceSet":
        coord = g.fields.get("coord")
        if not isinstance(coord, Node):
            raise SizeError("IndexedFaceSet.coord unresolved (USE of an unknown DEF)")
        pts = coord.fields["point"]
        return [pts[i:i + 3] for i in range(0, len(pts), 3)], "IndexedFaceSet.coord"
    if g.type == "Mesh":
        urls = g.fields.get("url", [])
        u0 = urls[0] if isinstance(urls, list) and urls else urls
        if not u0 or not isinstance(u0, str):
            raise SizeError("Mesh without url")
        return _mesh_points(u0, world_dir, base_url), f"Mesh:{u0}"
    raise SizeError(f"unsupported geometry {g.type}")


_CONTAINERS = ("Pose", "Transform", "Group", "Solid")


def _walk(n: Node, world_dir: Path, acc: list, srcs: set, base_url: str | None = None):
    if n.type == "Shape":
        pts, src = _geom_points(n.fields.get("geometry"), world_dir, base_url)
        acc.extend(pts); srcs.add(src)
        return
    for c in n.fields.get("children", []):
        if not isinstance(c, Node):
            raise SizeError(f"unresolved child {c!r}")
        if c.type not in _CONTAINERS and c.type != "Shape":
            raise SizeError(f"unsupported child node {c.type}")
        sub, ss = [], set()
        _walk(c, world_dir, sub, ss, base_url)
        if c.type in ("Pose", "Transform"):
            sub = _apply(sub, c)
        acc.extend(sub); srcs |= ss


# Engine axes: w from the node's local "x" or "y" extent, d from the other (module docstring has the evidence).
AXES = {"chair": "yx", "table": "xy", "refrigerator": "yx", "nightstand": "xy", "bed": "yx", "hood": "yx", "toilet": "yx"}
# engine yaw = node yaw + YAW_OFFSET[cls] (module docstring has the evidence). A class absent here has its yaw ungraded.
YAW_OFFSET = {"chair": math.pi / 2, "bed": math.pi / 2, "toilet": math.pi / 2, "hood": math.pi / 2,
              "refrigerator": -math.pi / 2, "nightstand": 0.0, "table": 0.0}


def externprotos(world_wbt: str | Path) -> dict[str, str]:
    """PROTO name -> URL, from the world's EXTERNPROTO lines."""
    return {re.search(r"/(\w+)\.proto", u).group(1): u
            for u in re.findall(r'^EXTERNPROTO\s+"([^"]+)"', Path(world_wbt).read_text(), re.M) if u.startswith("http")}


def parse_proto(path: Path):
    """(field defaults, body root node). Raises on a proto that cannot be parsed (the caller turns it into a size_note)."""
    p = _Parser(_tokens(path.read_text()))
    while p.peek() != "PROTO":
        p.next()
    p.next(); p.next()
    assert p.next() == "["
    defaults = {}
    while p.peek() != "]":
        p.next(); p.next()
        name = p.next()
        defaults[name] = p.value()
    p.next()
    body = None
    try:
        assert p.next() == "{"
        body = p.node()
    except Exception as e:
        defaults["__body_error__"] = f"{type(e).__name__}: {e}"
    return defaults, body


@dataclass
class Size:
    ex: float | None = None
    ey: float | None = None
    ez: float | None = None
    source: str = "none"
    centre: tuple[float, float] = (0.0, 0.0)  # bbox centre in the node's local frame
    note: str | None = None


def _bbox(acc):
    lo = [min(p[k] for p in acc) for k in range(3)]
    hi = [max(p[k] for p in acc) for k in range(3)]
    return [hi[k] - lo[k] for k in range(3)], ((hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2)


def node_size(n: Node, world_dir: Path, protos: dict[str, str] | None = None) -> Size:
    try:
        sz = n.fields.get("size")
        if isinstance(sz, list) and len(sz) == 3 and n.type != "Solid":
            return Size(sz[0], sz[1], sz[2], f"{n.type}.size", (0.0, 0.0))  # Table-like protos: origin = centre
        url = (protos or {}).get(n.type)
        acc, srcs, field, tag = [], set(), "children", ""
        if url is not None:
            f = _cache_file(url)
            if not f.exists():
                raise SizeError(f"proto {n.type}: cache file {f} missing")
            defaults, body = parse_proto(f)
            sz = defaults.get("size")
            if isinstance(sz, list) and len(sz) == 3:
                return Size(sz[0], sz[1], sz[2], f"{f.name}:size(default)", (0.0, 0.0))
            if body is None:
                raise SizeError(f"proto {n.type}: body not parsed ({defaults.get('__body_error__')})")
            _walk(body, world_dir, acc, srcs, url)
            tag = f.name + ":"
        else:
            _walk(n, world_dir, acc, srcs)
        if not acc:
            raise SizeError(f"{n.type}: no geometry found")
        e, c = _bbox(acc)
        return Size(e[0], e[1], e[2], tag + field + ":" + "+".join(sorted(srcs)), c)
    except SizeError as ex:
        return Size(note=str(ex))


def quat_yaw(qx, qy, qz, qw) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def period_of(o: GtObject):
    """The yaw period for this object, or the string "unknown pose" when its pose or yaw is ungraded."""
    if o.pose_note is not None or o.yaw_note is not None or o.cls is None:
        return "unknown pose"
    return yaw_period(o.cls, o.name)


def load(gt_tsv: str, world_wbt: str) -> list[GtObject]:
    defs = parse_wbt(world_wbt)
    protos = externprotos(world_wbt)
    wdir = Path(world_wbt).parent
    out = []
    for ln in Path(gt_tsv).read_text().splitlines():
        f = ln.split()
        if len(f) < 8:
            continue
        name = f[0]
        x, y, _z, qx, qy, qz, qw = (float(v) for v in f[1:8])
        cls = class_of(name)
        n = defs.get(name)
        if cls is None:
            sz = Size(note="not a bench class")
        elif n is None:
            sz = Size(note=f"{name} is not a DEF in the world file")
        else:
            sz = node_size(n, wdir, protos)
        w, d = (sz.ex, sz.ey) if AXES.get(cls, "xy") == "xy" else (sz.ey, sz.ex)
        if qx == qy == qz == qw == 0:  # not a unit quaternion: the pose is not known
            out.append(GtObject(name, cls, math.nan, math.nan, math.nan, w, d, sz.ez, sz.source,
                                "invalid quaternion 0 0 0 0 in gt_objects.tsv: pose ungraded", sz.note,
                                "pose unknown"))
            continue
        th = quat_yaw(qx, qy, qz, qw)
        cx, cy = sz.centre
        x, y = x + math.cos(th) * cx - math.sin(th) * cy, y + math.sin(th) * cx + math.cos(th) * cy
        if cls in YAW_OFFSET:
            yaw, ynote = math.remainder(th + YAW_OFFSET[cls], 2 * math.pi), None
        else:
            yaw, ynote = math.nan, "no engine front/back convention for this class"
        out.append(GtObject(name, cls, x, y, yaw, w, d, sz.ez, sz.source, None, sz.note, ynote))
    return out


# ---- room polygons (phantom / miss density) -------------------------------------------------------------------------
_SCRIPTS = HERE.parents[1] / "room_concept" / "estimation_scripts" / "scripts"
_ROOMS_CACHE: dict[str, dict] = {}


def room_polygons(world_wbt: str) -> dict:
    """{room_name: (N, 2) world polygon} of a world with the SAME walls, wall meshes and doors as the base three-room world.

    The reader is wbt_rooms (room_concept/estimation_scripts/scripts): walls rasterised on a 1 cm grid, door openings closed,
    a flood fill from a seed per room. Its seeds and door lines are constants of the base world (threerooms-piso.wbt), so a
    world is accepted only when its Wall / Door / wall-mesh set parses EQUAL to the base world's (the living world's does:
    it only adds furniture); any other world raises ValueError and the caller falls back. Cached per world path (the
    rasterisation takes a few seconds)."""
    key = str(Path(world_wbt).resolve())
    if key in _ROOMS_CACHE:
        return _ROOMS_CACHE[key]
    import sys
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    import os
    import wbt_rooms as W
    base = W.parse_wbt(W.WBT)
    mine = W.parse_wbt(key)
    if (base[0], base[1], [os.path.basename(m) for m in base[2]]) != (mine[0], mine[1],
                                                                        [os.path.basename(m) for m in mine[2]]):
        raise ValueError(f"{world_wbt}: its walls/doors differ from {W.WBT}, whose constants wbt_rooms' seeds describe")
    import numpy as np
    out, _, _ = W.rooms()  # the base world: same walls, so the same rooms
    _ROOMS_CACHE[key] = {k: np.asarray(v["poly"], float) for k, v in sorted(out.items())}
    return _ROOMS_CACHE[key]


def polygon_area(poly) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2.0


def _inside(poly, x: float, y: float) -> bool:
    res = False
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            res = not res
    return res


def room_of(polys: dict, x: float, y: float) -> str | None:
    """The (first, by name) room polygon containing (x, y), or None (a doorway, a wall, outside)."""
    return next((k for k in sorted(polys) if _inside(polys[k], x, y)), None)
