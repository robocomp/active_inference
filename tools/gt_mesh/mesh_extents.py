#!/usr/bin/env python3
"""Graded-quantity ground truth read from the VISUAL meshes (what the sensors see), not from boundingObject.

    mesh_extents.py <wbt> <DEF-or-name>      e.g.  mesh_extents.py threerooms-piso.wbt BED_1

The spec (docs/superpowers/specs/2026-11-23-shared-engine-design.md, "Graded quantities") names ONE layer per class:

  class        graded layer (this file)                                 source of the vertices
  bed          mattress (w 1.571, length 1.971) and its box centre      Webots asset cache, Bed/meshes/mattress.obj, object 'mattress'
  nightstand   body box                                                 the world's own painted_wooden_nightstand.obj (whole mesh)
  toilet       footprint of bowl + tank                                 Toilet.proto IndexedFaceSets x the proto's Transform scale 0.2
  chair        seat centre + yaw                                        Chair.proto, DEF SEAT, the vertices BELOW the largest gap in z
  table        top centre, extent, yaw                                  the world's table1.dae, the vertices ABOVE the largest gap in z
  refrigerator body footprint centre                                    the world's fridge.dae (whole mesh)
  hood         canopy box                                               the world node's first IndexedFaceSet (frustum), NOT the chimney Box

"Largest gap in z" separates a slab from the legs / backrest by the mesh's own vertex heights, with no cut-off chosen.
A layer is a centred box (lx, ly, z0, z1, ox, oy) in the OBJECT frame: size along the object x and y, z range, and the
box centre (ox, oy) from the object's origin. Those six numbers are what measure_mask_error.py calls an extent.
The Webots protos come from the asset cache (~/.cache/Cyberbotics/Webots/assets, file name = sha1 of the raw URL), the
meshes of the world from the world's own folder. Assumptions inherited from furniture.py: a node's pose is (x, y, yaw) only (F.T reads a rotation about +-z and ignores tilt), and a node
inside a Group is placed with its own translation, with NO offset from the Group (world_nodes does not compose Group transforms; every Group
in threerooms-piso.wbt is an identity grouping).
A class with no mesh layer here (Desk, WoodenTable, RoundTable) has
no entry: callers keep their boundingObject number for it and say so.

SCALE (SC2, 2026-12-04: the scorers must not assume a unit-scale world). Every layer box is in the OBJECT frame AFTER scale, which comes
from three routes, multiplied: (1) the node's own `scale` field (an SFVec3f, or the SFFloat of a PROTO that exposes one; a PROTO that
declares `field SFFloat scale <d>` and is not given one uses <d>); (2) every Transform `scale` between the node and the mesh it draws
(world meshes: nightstand, refrigerator, table, hood), composed down the tree; (3) the Transform scale inside the PROTO's own file
(toilet). A non-positive scale component is refused (a mirrored object has no graded box here). A world with no scale anywhere gets 1.0
exactly, so every number it produced before is unchanged bit for bit.
PROTO sources are read per node: the node's type is looked up in the world's EXTERNPROTO lines (a URL under projects/objects/ -> the
asset cache, a local path -> that file); only a call with no node (known_extents, the unit tests) uses the Webots default proto.
"""
import hashlib, math, os, posixpath, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, '..', '..', 'room_concept', 'estimation_scripts', 'scripts')
CACHE = os.path.expanduser('~/.cache/Cyberbotics/Webots/assets')
RAW = 'https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/'   # the URLs the world's EXTERNPROTOs use


def asset(rel):
    """Local path of a Webots asset (proto or mesh) under projects/objects/, from the asset cache."""
    p = os.path.join(CACHE, hashlib.sha1((RAW + rel).encode()).hexdigest())
    if not os.path.exists(p):
        raise FileNotFoundError(f'Webots asset not in the cache ({p}); open the world once in Webots to cache {RAW + rel}')
    return p


# ---------------------------------------------------------------- vertices of the sources
def obj_vertices(path, obj_name=None):
    """Vertices of a Wavefront .obj; with obj_name only those under `o <obj_name>`."""
    out, cur = [], None
    for l in open(path):
        if l.startswith('o '): cur = l[2:].strip()
        elif l.startswith('v ') and (obj_name is None or cur == obj_name): out.append([float(t) for t in l.split()[1:4]])
    return np.array(out)


def dae_vertices(path):
    import xml.etree.ElementTree as ET
    v = [np.array(e.text.split(), float).reshape(-1, 3) for e in ET.parse(path).getroot().iter()
         if e.tag.endswith('float_array') and e.get('id', '').endswith('positions-array')]
    return np.vstack(v)


def file_vertices(path):
    return dae_vertices(path) if path.endswith('.dae') else obj_vertices(path)


def obj_extents(path):
    """Bounding box (lo, hi) of every vertex of a .obj or Collada .dae mesh, in the mesh's own frame."""
    v = file_vertices(path)
    return v.min(0), v.max(0)


def points_of(text):
    """Every `point [ ... ]` of a VRML text, as one (N, 3) array."""
    return np.vstack([np.array(m.split(), float).reshape(-1, 3) for m in re.findall(r'point \[([^\]]*)\]', text)])


# A "layer gap" is a gap between consecutive vertex heights that is at least GAP_RATIO times the next-largest gap. This is the
# definition of two separate layers (slab vs legs / backrest), not a tuned number: with a ratio below 2 the largest gap is not
# distinguishable from the ordinary spacing of the mesh. Measured: chair seat 2.5, table top 3.4.
GAP_RATIO = 2.0


def z_gaps(v):
    """(z0, z1, gap) of the largest and second-largest gaps between consecutive vertex heights (rounded to 0.1 mm)."""
    z = np.unique(np.round(v[:, 2], 4)); d = np.diff(z); o = np.argsort(d)[::-1]
    return [(float(z[k]), float(z[k + 1]), float(d[k])) for k in o[:2]]


def split_at_largest_z_gap(v, keep):
    """The vertices below ('low') or above ('high') the largest gap between consecutive vertex heights. Raises unless that gap is a
    layer gap (>= GAP_RATIO x the second largest). Returns (vertices, (largest gap, second gap))."""
    g = z_gaps(v)
    if len(g) < 2 or g[0][2] < GAP_RATIO * g[1][2]:
        raise ValueError(f'no layer gap in the vertex heights: largest {g[0] if g else None}, second {g[1] if len(g) > 1 else None} '
                         f'(need largest >= {GAP_RATIO} x second)')
    z0 = g[0][0]
    return (v[v[:, 2] <= z0] if keep == 'low' else v[v[:, 2] > z0]), (g[0], g[1])


def box_of(v):
    """(lx, ly, z0, z1, ox, oy): the axis-aligned box of the vertices, centre (ox, oy) in the object frame."""
    lo, hi = v.min(0), v.max(0)
    return (float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(lo[2]), float(hi[2]), float((hi[0] + lo[0]) / 2), float((hi[1] + lo[1]) / 2))


class LayerError(Exception):
    """A graded layer could not be built for a node: the node is named in the message. Never swallowed into None (SC3): a node form
    this module does not handle is an error the caller must see, not a missing number."""


def _who(node, cls):
    if not isinstance(node, dict): return f'class {cls}, no node (the Webots default PROTO)'
    return f"{node.get('_type', '?')} '{_name(node)}' (class {cls})"


def _scale_of(n):
    """The `scale` field of a parsed node as a 3-vector: absent -> ones; one number -> uniform; three -> per axis."""
    v = n.get('scale') if isinstance(n, dict) else None
    if not (isinstance(v, list) and v and not isinstance(v[0], dict)): return np.ones(3)
    f = [float(x) for x in v]
    if len(f) == 1: f = f * 3
    if len(f) != 3: raise ValueError(f'scale with {len(f)} numbers')
    s = np.array(f)
    if (s <= 0).any(): raise ValueError(f'scale {f}: a non-positive component (mirrored or collapsed) has no graded box')
    return s


def _rot(n):
    """3x3 rotation of a parsed node's `rotation` (axis-angle; absent -> identity)."""
    v = n.get('rotation') if isinstance(n, dict) else None
    if not (isinstance(v, list) and len(v) == 4 and not isinstance(v[0], dict)): return np.eye(3)
    ax, an = np.array([float(x) for x in v[:3]]), float(v[3])
    nrm = np.linalg.norm(ax)
    if nrm == 0.0 or an == 0.0: return np.eye(3)
    k = ax / nrm; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(an) * K + (1 - math.cos(an)) * (K @ K)


def _place(n, v):
    """Vertices (N, 3) of the children of a nested Transform / Pose node `n`, into n's parent frame: scale, then rotate, then translate."""
    if n.get('_type') == 'Transform': v = v * _scale_of(n)
    if n.get('_type') in ('Transform', 'Pose'):
        t = n.get('translation')
        if isinstance(t, list) and len(t) == 3 and not isinstance(t[0], dict): v = v @ _rot(n).T + np.array([float(x) for x in t])
        elif isinstance(n.get('rotation'), list): v = v @ _rot(n).T
    return v


def _find_geometry(node, root=True):
    """The first graded geometry under a node, in the node's own frame: ('ifs', (N,3) points) for an IndexedFaceSet, ('mesh', (url, lift))
    for a Mesh with an .obj/.dae url, where lift maps the mesh's vertices through every Transform / Pose between the Mesh and the
    node (the root's own pose and scale are the caller's). None if there is none. Depth first in field order."""
    if isinstance(node, dict):
        t = node.get('_type')
        if t == 'IndexedFaceSet':
            return 'ifs', np.array(node['coord']['point'], float).reshape(-1, 3), (lambda v: v)
        if t == 'Mesh':
            for u in _flat(node.get('url', [])):
                if u.endswith(('.obj', '.dae')): return 'mesh', u, (lambda v: v)
        for k, v in node.items():
            r = _find_geometry(v, False)
            if r is not None:
                kind, payload, lift = r
                if not root and t in ('Transform', 'Pose'): inner = lift; lift = (lambda v, inner=inner, n=node: _place(n, inner(v)))
                return kind, payload, lift
    elif isinstance(node, list):
        for v in node:
            r = _find_geometry(v, False)
            if r is not None: return r
    return None


def _first_ifs(node):
    """Points of the first IndexedFaceSet under a parsed node, lifted through the Transforms between them (None if there is none)."""
    r = _find_geometry(node)
    return None if r is None or r[0] != 'ifs' else r[2](r[1])


def _urls(n):
    if isinstance(n, dict):
        for k, v in n.items():
            if k == 'url': yield from _flat(v)
            else: yield from _urls(v)
    elif isinstance(n, list):
        for v in n: yield from _urls(v)


def _flat(v):
    if isinstance(v, str): yield v.strip('"')
    elif isinstance(v, list):
        for e in v: yield from _flat(e)


def _mesh_of(node, wbt):
    """Vertices of the world mesh (.obj / .dae) a node draws, in the object frame (every Transform below the node applied)."""
    r = _find_geometry(node)
    if r is None or r[0] != 'mesh': raise LayerError('the node draws no .obj/.dae Mesh')
    return r[2](file_vertices(os.path.join(os.path.dirname(wbt), r[1])))


# ---------------------------------------------------------------- the PROTO behind a node, and the node's own scale
class Proto:
    """A PROTO file: its text, and where its relative resources (meshes) live. A stock PROTO sits in the Webots asset cache under its
    URL (its meshes are cache entries of the sibling URLs); a local copy sits on disk next to its meshes."""
    def __init__(self, path, rel=None):
        self.path, self.rel = path, rel
        self.text = open(path).read()

    def res(self, url):
        if self.rel is not None: return asset(posixpath.normpath(posixpath.join(posixpath.dirname(self.rel), url)))
        return os.path.join(os.path.dirname(self.path), url)


def proto_of(node, wbt, default_rel):
    """The Proto that defines `node`: its type's EXTERNPROTO line in the world (a URL under projects/objects/ -> the asset cache, a local
    path -> that file). With no node / no world, or a type the world does not declare, the Webots default `default_rel` (R2025a)."""
    if node is not None and wbt is not None:
        for u in re.findall(r'EXTERNPROTO\s+"([^"]+)"', open(wbt).read()):
            if os.path.basename(u) == node['_type'] + '.proto':
                if '/projects/objects/' in u:
                    rel = u.split('/projects/objects/', 1)[1]; return Proto(asset(rel), rel)
                return Proto(u if os.path.isabs(u) else os.path.join(os.path.dirname(wbt), u))
    return Proto(asset(default_rel), default_rel)


def obj_named(path, name):
    """The vertices of `o <name>` in a .obj; if the file has no such object (a local copy renamed it), every vertex of the file."""
    v = obj_vertices(path, name)
    return v if len(v) else obj_vertices(path)


def proto_path(node, wbt, default_rel):
    return proto_of(node, wbt, default_rel).path


def instance_scale(node, wbt=None, proto=None):
    """The node's own scale (route 1): its `scale` field, else the default of the `scale` field its PROTO declares (`proto` = the
    PROTO text, when the caller has read it), else 1."""
    if node is None: return np.ones(3)
    if isinstance(node, dict) and node.get('scale') is not None: return _scale_of(node)
    if proto is not None:
        m = re.search(r'field\s+(?:SFFloat|SFVec3f)\s+scale\s+([-+0-9.eE ]+)', proto)
        if m: return _scale_of({'scale': m.group(1).split()})
    return np.ones(3)


def _field(node, proto, name, n):
    """A vector field of a node (n numbers): the instance's value, else the PROTO's declared default."""
    v = node.get(name) if isinstance(node, dict) else None
    if isinstance(v, list) and len(v) == n and not isinstance(v[0], dict): return np.array([float(x) for x in v])
    m = re.search(r'field\s+SF\w+\s+' + name + r'\s+([-+0-9.eE ]+?)\s*(?:#|\n)', proto)
    if not m or len(m.group(1).split()) != n: raise LayerError(f'no {name} in the node and no declared default in its PROTO')
    return np.array([float(x) for x in m.group(1).split()])


# ---------------------------------------------------------------- the graded layers
def layer_vertices(cls, node=None, wbt=None):
    """Vertices (N, 3), object frame, scaled, of the graded layer of a class. Raises LayerError when the node's form is not handled."""
    return layer(cls, node, wbt)[0]


PROTO_OF = {'bed': 'bedroom/protos/Bed.proto', 'toilet': 'bathroom/protos/Toilet.proto', 'chair': 'chairs/protos/Chair.proto',
            'Table': 'tables/protos/Table.proto', 'Desk': 'tables/protos/Desk.proto', 'WoodenTable': 'tables/protos/WoodenTable.proto',
            'RoundTable': 'tables/protos/RoundTable.proto'}
TABLE_PROTOS = ('Table', 'Desk', 'WoodenTable', 'RoundTable')       # Webots-library PROTOs a `table` may be


def layer(cls, node=None, wbt=None):
    """(vertices, gaps) in the object frame AFTER scale: gaps = (largest, second) z gaps (scaled) when the layer was cut by a z split,
    else None. Never returns None vertices: a form that is not handled raises LayerError naming the node."""
    try:
        v, gaps, proto = _layer_unscaled(cls, node, wbt)
        if v is None: raise LayerError('no graded layer')
        s = instance_scale(node, wbt, proto)
    except LayerError as e: raise LayerError(f'{_who(node, cls)}: {e}') from e
    except (ValueError, KeyError, IndexError, AttributeError, TypeError, OSError) as e:
        raise LayerError(f'{_who(node, cls)}: {type(e).__name__}: {e}') from e
    if gaps: gaps = tuple((g0 * s[2], g1 * s[2], dg * s[2]) for g0, g1, dg in gaps)
    return v * s, gaps


def _proto_points(proto):
    return np.vstack([np.array(m.split(), float).reshape(-1, 3) for m in re.findall(r'coord Coordinate \{\s*point \[([^\]]*)\]', proto.text)])


def _layer_unscaled(cls, node, wbt):
    """(vertices, gaps, PROTO text or None). The forms: a PROTO node (stock or a local copy, found per node), a world Solid whose Mesh /
    IndexedFaceSet sits anywhere under nested Shape / Transform / Pose nodes."""
    if cls == 'bed':
        P = proto_of(node, wbt, PROTO_OF['bed'])
        return obj_named(P.res(_proto_mesh(P, 'MATTRESS')), 'mattress'), None, P.text
    if cls == 'toilet':
        P = proto_of(node, wbt, PROTO_OF['toilet']); t = P.text
        i = t.index('Transform {'); s = float(re.match(r'Transform \{\s*scale ([-0-9.e]+)', t[i:]).group(1))
        return points_of(t[i:]) * s, None, t
    if cls == 'chair':
        P = proto_of(node, wbt, PROTO_OF['chair']); t = P.text
        i = t.index('DEF SEAT')
        seat = np.array(re.search(r'coord Coordinate \{\s*point \[([^\]]*)\]', t[i:]).group(1).split(), float).reshape(-1, 3)
        v, g = split_at_largest_z_gap(seat, 'low'); return v, g, t
    if cls in ('nightstand', 'refrigerator'): return _mesh_of(node, wbt), None, None
    if cls == 'hood':
        v = _first_ifs(node)
        if v is None: raise LayerError('no IndexedFaceSet under the node (the hood layer is its canopy frustum)')
        return v, None, None
    if cls == 'table':
        ty = node['_type'] if isinstance(node, dict) else None
        if ty == 'Table':           # the Webots Table PROTO is parametric: its tray is a box of `size` x frameThickness at the top
            P = proto_of(node, wbt, PROTO_OF['Table'])
            size, ft = _field(node, P.text, 'size', 3), float(_field(node, P.text, 'frameThickness', 1)[0])
            return np.array([[sx * size[0] / 2, sy * size[1] / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (size[2] - ft, size[2])]), None, P.text
        if ty in TABLE_PROTOS:      # Desk, RoundTable, WoodenTable: the PROTO's own IndexedFaceSets, the top slab above the largest z gap
            P = proto_of(node, wbt, PROTO_OF[ty])
            v, g = split_at_largest_z_gap(_proto_points(P), 'high'); return v, g, P.text
        if list(_urls(node)):       # a world Solid whose mesh sits under nested Shape / Transform
            v, g = split_at_largest_z_gap(_mesh_of(node, wbt), 'high'); return v, g, None
        raise LayerError('a table form with no Mesh url and not one of ' + ', '.join(TABLE_PROTOS))
    raise LayerError(f'class {cls} has no graded layer here')


def _proto_mesh(P, defname):
    """The .obj url of `DEF <defname> Shape` in a PROTO's text (the chunk up to the next DEF)."""
    m = re.search(r'DEF\s+' + defname + r'\b', P.text)
    if not m: raise LayerError(f'its PROTO has no DEF {defname}')
    chunk = P.text[m.end():]; n = re.search(r'\bDEF\s', chunk)
    u = re.search(r'url\s+\[?\s*"([^"]+\.obj)"', chunk[:n.start()] if n else chunk)
    if not u: raise LayerError(f'its PROTO\'s DEF {defname} draws no .obj Mesh')
    return u.group(1)


def bed_a3(node=None, wbt=None):
    """The registered A3 bed rule (AuRo 2026-12-04), per node, from the node's own PROTO meshes with its scale applied:
        w  = the OUTER WIDTH of the union of the frame and the blanket,
        h  = the frame's DEPTH including the headboard, as an interval (frame mesh extent, the PROTO's collision envelope of the frame),
        H  = the blanket's top.
    Returns dict(union=(x, y), frame=(x, y), env=(x, y), top): extents along the node's local x and y (the caller picks the depth axis
    from the back face), `top` the blanket's top above the node's origin. No number in this function: all of it is read."""
    P = proto_of(node, wbt, PROTO_OF['bed'])
    try:
        frame = obj_named(P.res(_proto_mesh(P, 'FRAME')), 'frame'); blanket = obj_named(P.res(_proto_mesh(P, 'BLANKET')), 'blanket')
        boxes = re.findall(r'translation\s+(\S+)\s+(\S+)\s+(\S+)\s+children\s*\[\s*Box\s*\{\s*size\s+(\S+)\s+(\S+)\s+(\S+)', P.text[P.text.index('boundingObject'):])
        if not boxes: raise LayerError('its PROTO has no boundingObject boxes (the frame envelope)')
    except LayerError as e: raise LayerError(f'{_who(node, "bed")}: {e}') from e
    s = instance_scale(node, wbt, P.text)
    f, b = frame * s, blanket * s
    u = np.vstack([f, b]); box = np.array([[float(x) for x in q] for q in boxes])
    env = [(float((box[:, k] - box[:, 3 + k] / 2).min() * s[k]), float((box[:, k] + box[:, 3 + k] / 2).max() * s[k])) for k in (0, 1)]
    ext = lambda v, k: float(v[:, k].max() - v[:, k].min())
    return dict(union=(ext(u, 0), ext(u, 1)), frame=(ext(f, 0), ext(f, 1)), env=(env[0][1] - env[0][0], env[1][1] - env[1][0]), top=float(b[:, 2].max()))


def layer_box(cls, node=None, wbt=None):
    v = layer_vertices(cls, node, wbt)
    return None if v is None else box_of(v)


# Extents of the layers whose meshes are not in the world folder, for measure_mask_error.py and nees_persistent.py: one source.
# Toilet: the footprint of bowl + tank (+ lid), Toilet.proto x 0.2.  Bed: the mattress.
_KNOWN = None


def known_extents():
    """{'toilet': box, 'bed': box}, computed on first call (needs the Webots asset cache, so importing this module does not)."""
    global _KNOWN
    if _KNOWN is None: _KNOWN = {'toilet': layer_box('toilet'), 'bed': layer_box('bed')}
    return _KNOWN


# ---------------------------------------------------------------- the world
CLASS_OF_NAME = (('Fridge', 'refrigerator'), ('KitchenHood', 'hood'), ('Table1', 'table'), ('Table1(1)', 'table'))


def classify(node):
    ty, nm = node['_type'], _name(node)
    if ty == 'Chair': return 'chair'
    if ty == 'Bed': return 'bed'
    if ty == 'Toilet': return 'toilet'
    if nm.startswith('nightstand'): return 'nightstand'
    for k, c in CLASS_OF_NAME:
        if nm == k: return c
    return None


def _name(n):
    v = n.get('name')
    while isinstance(v, list) and v: v = v[0]
    return v.strip('"') if isinstance(v, str) else ''


def world_nodes(wbt):
    """[(def_name or '', name, class, node)] for every graded-class node (top level and inside Groups)."""
    sys.path.insert(0, SC)
    import furniture as F
    t = F.tokens(open(wbt).read()); out = []

    def visit(n, d):
        if n['_type'] == 'Group':
            for c in n.get('children', []):
                if isinstance(c, dict): visit(c, '')
            return
        c = classify(n)
        if c: out.append((d, _name(n) or n['_type'], c, n))
    i = 0
    while i < len(t):
        if t[i] == 'EXTERNPROTO': i += 2; continue
        if t[i] == 'DEF' and i + 3 < len(t) and t[i + 3] == '{': d = t[i + 1]; i += 2
        else: d = ''
        if i + 1 < len(t) and t[i + 1] == '{': n, i = F.parse_node(t, i); visit(n, d)
        else: i += 1
    return out


def def_node(wbt, d):
    """Parse the node written `DEF <d> <Type> {` (at any depth)."""
    sys.path.insert(0, SC)
    import furniture as F
    txt = open(wbt).read()
    m = re.search(r'DEF ' + re.escape(d) + r' (\w+) \{', txt)
    if not m: return None
    t = F.tokens(txt[m.start():])
    return F.parse_node(t, 2)[0]


def graded(wbt, key):
    """(name, class, x, y, z, yaw, node) of the object `key` (a DEF name or a Webots name)."""
    sys.path.insert(0, SC)
    import furniture as F
    n = def_node(wbt, key)
    if n is not None:
        c = classify(n) or ('table' if n['_type'] in TABLE_PROTOS else None)
        nm = _name(n) or n['_type']
    else:
        hit = [(nm, c, n) for _, nm, c, n in world_nodes(wbt) if nm == key]
        if not hit: raise KeyError(f'{key}: no DEF or graded-class node of that name in {wbt}')
        nm, c, n = hit[0]
    x, y, z, yaw = F.T(n)
    return nm, c, x, y, z, yaw, n


def to_world(x, y, yaw, ox, oy):
    return x + math.cos(yaw) * ox - math.sin(yaw) * oy, y + math.sin(yaw) * ox + math.cos(yaw) * oy


def world_layers(wbt):
    """{name: dict(cls, x, y, yaw, box, cx, cy)} for every graded-class object of the world with a mesh layer; x, y is the Webots
    origin, (cx, cy) the layer box centre in the world."""
    sys.path.insert(0, SC)
    import furniture as F
    out = {}
    for d, nm, c, n in world_nodes(wbt):
        b = layer_box(c, n, wbt)                      # a form the layers do not handle raises LayerError, naming the node
        x, y, _, yaw = F.T(n)
        cx, cy = to_world(x, y, yaw, b[4], b[5])
        out[nm] = dict(cls=c, x=x, y=y, yaw=yaw, box=b, cx=cx, cy=cy)
    return out


def main(argv):
    wbt, key = argv[0], argv[1]
    nm, c, x, y, z, yaw, n = graded(wbt, key)
    v, gaps = layer(c, n, wbt)
    if v is None: print(f'{nm}: class {c} has no mesh layer here (kept as boundingObject)'); return 1
    b = box_of(v); cx, cy = to_world(x, y, yaw, b[4], b[5])
    print(f'{nm} class {c}: Webots origin ({x:.4f}, {y:.4f}) yaw {yaw:.4f} rad')
    print(f'  graded layer, object frame: size {b[0]:.4f} x {b[1]:.4f}, z {b[2]:.4f} .. {b[3]:.4f}, box centre ({b[4]:+.4f}, {b[5]:+.4f})')
    print(f'  graded layer, world: centre ({cx:.4f}, {cy:.4f}) yaw {yaw:.4f} rad')
    if gaps:
        (a0, a1, ag), (b0, b1, bg) = gaps
        print(f'  z split: largest gap {ag:.4f} m ({a0:.4f} to {a1:.4f}), second {bg:.4f} m ({b0:.4f} to {b1:.4f}), ratio {ag / bg:.2f} (>= {GAP_RATIO} required)')
    print(f'  origin vs layer: bbox centre offset ({b[4]:+.4f}, {b[5]:+.4f}) = {math.hypot(b[4], b[5]):.4f} m; '
          f'vertex mean offset ({v[:, 0].mean():+.4f}, {v[:, 1].mean():+.4f}) = {math.hypot(v[:, 0].mean(), v[:, 1].mean()):.4f} m ({len(v)} vertices)')
    if c == 'hood':
        print('  hood: the origin is the canopy centre iff the offset above is ~0 (the Webots node origin is the frustum base centre, z = 0 of the canopy)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
