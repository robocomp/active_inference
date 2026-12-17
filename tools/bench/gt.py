"""Ground truth for the object replay bench: poses from gt_objects.tsv, sizes read from the living .wbt as found.

Axes. The engine state is theta = (cx, cy, H, w, h, yaw) with w = width along local X and h = depth along local Y of the
yaw-rotated box (countable_belief.h:12); the bench's `d` is that h. The node's rotation is applied ONLY through yaw: extents
are measured in the node's own local frame, never rotated into the room frame. Local X/Y are Webots' for every class
except where a manifest says otherwise (AXES below, evidence in the comments):
  chair, nightstand, refrigerator, table: w = Webots local X, d = Webots local Y (square or unlabelled in the manifests).
  bed:    w = Webots local Y (1.75), d = Webots local X (2.10): bed.concept.toml says w is the 1.75 width and the
          Bed.proto bounding boxes are 2.1 long along x.
  hood:   w = Webots local Y (along the wall), d = Webots local X (out from the wall): hood.concept.toml.
  toilet: w = Webots local Y (0.59, tank width), d = Webots local X (0.74, front-to-back): toilet.concept.toml has w 0.496
          (tank) and depth 0.713, and the proto is longer in x.
H is the node's vertical extent (h in the track log). The YAW is the GT yaw of the node, NOT shifted into the engine's
local frame: for a class whose axes are swapped (bed, hood, toilet) the engine yaw differs from it by a quarter turn; that is
not applied here (unverified)."""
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


def _cache_file(url: str) -> Path:
    """Webots names its asset cache by the sha1 of the full URL (verified: sha1 of the Chair.proto URL is the Chair file)."""
    return CACHE / hashlib.sha1(url.encode()).hexdigest()


def _mesh_points(url: str, world_dir, base_url: str | None = None):
    if base_url is not None:
        f = _cache_file(base_url.rsplit("/", 1)[0] + "/" + url)
        if not f.exists():
            return None
        if "<COLLADA" in f.read_text(errors="ignore")[:200]:
            return None
        return [[float(v) for v in ln.split()[1:4]] for ln in f.read_text().splitlines() if ln.startswith("v ")]
    f = world_dir / url
    if not f.exists():
        return None
    if f.suffix == ".obj":
        return [[float(v) for v in ln.split()[1:4]] for ln in f.read_text().splitlines() if ln.startswith("v ")]
    if f.suffix == ".dae":
        txt = f.read_text()
        if "<up_axis>Z_UP" not in txt or re.search(r"<node[^>]*>\s*<matrix[^>]*>\s*(?!1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1)", txt):
            return None  # axis conversion / node transform we do not model: size not found
        m = re.search(r'<source id="[^"]*positions"[^>]*>\s*<float_array[^>]*>([^<]*)<', txt)
        if not m:
            return None
        v = [float(x) for x in m.group(1).split()]
        return [v[i:i + 3] for i in range(0, len(v) - 2, 3)]
    return None


def _geom_points(g, world_dir: Path, base_url: str | None = None):
    """(points, source) of one geometry node, or (None, None)."""
    if g.type == "Box":
        sx, sy, sz = g.fields["size"]
        return [[a * sx / 2, b * sy / 2, c * sz / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], "Box.size"
    if g.type == "Cylinder":
        r, h = g.fields["radius"][0], g.fields["height"][0]
        return [[a * r, b * r, c * h / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], "Cylinder.radius/height"
    if g.type == "IndexedFaceSet":
        pts = g.fields["coord"].fields["point"]
        return [pts[i:i + 3] for i in range(0, len(pts), 3)], "IndexedFaceSet.coord"
    if g.type == "Mesh":
        urls = g.fields.get("url", [])
        pts = _mesh_points(urls[0] if isinstance(urls, list) else urls, world_dir, base_url) if urls else None
        u0 = urls[0] if isinstance(urls, list) else urls
        return (pts, f"Mesh:{u0}") if pts else (None, None)
    return None, None


def _walk(n: Node, world_dir: Path, acc: list, srcs: set, base_url: str | None = None):
    if n.type == "Shape":
        g = n.fields.get("geometry")
        if isinstance(g, Node):
            pts, src = _geom_points(g, world_dir, base_url)
            if pts:
                acc.extend(pts); srcs.add(src)
        return
    for c in n.fields.get("children", []):
        if isinstance(c, Node):
            sub, ss = [], set()
            _walk(c, world_dir, sub, ss, base_url)
            if c.type in ("Pose", "Transform"):
                sub = _apply(sub, c)
            acc.extend(sub); srcs |= ss


# per-class mapping (engine w, d) <- Webots local extents; "xy" = (X, Y), "yx" = (Y, X). Evidence in the module docstring.
AXES = {"chair": "xy", "table": "xy", "refrigerator": "xy", "nightstand": "xy", "bed": "yx", "hood": "yx", "toilet": "yx"}


def externprotos(world_wbt: str | Path) -> dict[str, str]:
    """PROTO name -> URL, from the world's EXTERNPROTO lines."""
    return {re.search(r"/(\w+)\.proto", u).group(1): u
            for u in re.findall(r'^EXTERNPROTO\s+"([^"]+)"', Path(world_wbt).read_text(), re.M) if u.startswith("http")}


def parse_proto(path: Path):
    """(field defaults, body root node or None) of a cached .proto file. The body is None if it cannot be parsed
    (e.g. a template body)."""
    p = _Parser(_tokens(path.read_text()))
    while p.peek() != "PROTO":
        p.next()
    p.next(); p.next()
    assert p.next() == "["
    defaults = {}
    while p.peek() != "]":
        p.next()  # field / hiddenField
        p.next()  # type
        name = p.next()
        defaults[name] = p.value()
    p.next()
    try:
        assert p.next() == "{"
        return defaults, p.node()
    except Exception:
        return defaults, None


def node_size(n: Node, world_dir: Path, protos: dict[str, str] | None = None):
    """(ex, ey, ez, source): extents along the node's local x, y, z as found, else (None, None, None, 'none')."""
    sz = n.fields.get("size")
    if isinstance(sz, list) and len(sz) == 3 and n.type != "Solid":
        return sz[0], sz[1], sz[2], f"{n.type}.size"
    url = (protos or {}).get(n.type)
    if url is not None:
        f = _cache_file(url)
        if not f.exists():
            return None, None, None, "none"
        defaults, body = parse_proto(f)
        sz = defaults.get("size")
        if isinstance(sz, list) and len(sz) == 3:  # a size field: the node's own value was handled above, else the default
            return sz[0], sz[1], sz[2], f"{f.name}:size(default)"
        if body is None:
            return None, None, None, "none"
        acc, srcs = [], set()
        _walk(body, world_dir, acc, srcs, url)
        field = "children"
        if not acc:
            bo = body.fields.get("boundingObject")
            if isinstance(bo, Node):
                tmp = Node("Solid", {"children": [bo]})
                _walk(tmp, world_dir, acc, srcs, url); field = "boundingObject"
        if acc:
            e = [max(p[k] for p in acc) - min(p[k] for p in acc) for k in range(3)]
            return e[0], e[1], e[2], f"{f.name}:{field}:" + "+".join(sorted(srcs))
        return None, None, None, "none"
    acc, srcs = [], set()
    _walk(n, world_dir, acc, srcs)
    if acc:
        e = [max(p[k] for p in acc) - min(p[k] for p in acc) for k in range(3)]
        return e[0], e[1], e[2], "children:" + "+".join(sorted(srcs))
    return None, None, None, "none"


def quat_yaw(qx, qy, qz, qw) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def period_of(o: GtObject):
    """The yaw period for this object, or the string "unknown pose" when its pose is ungraded."""
    if o.pose_note is not None or o.cls is None:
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
        ex, ey, ez, src = node_size(n, wdir, protos) if (n and cls) else (None, None, None, "none")
        w, d = (ex, ey) if AXES.get(cls, "xy") == "xy" else (ey, ex)
        if qx == qy == qz == qw == 0:  # not a unit quaternion: the pose is not known
            out.append(GtObject(name, cls, math.nan, math.nan, math.nan, w, d, ez, src,
                                "invalid quaternion 0 0 0 0 in gt_objects.tsv: pose ungraded"))
            continue
        out.append(GtObject(name, cls, x, y, quat_yaw(qx, qy, qz, qw), w, d, ez, src))
    return out
