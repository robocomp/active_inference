#!/usr/bin/env python3
"""3-D visibility of a Webots world's objects from the robot's ZED, for the C3(a) object grader (2026-12-05).

WHY. c3a_objects.py decided "in view" in 2-D: object CENTRE within range, within the horizontal field of view, no wall on
the floor-plan line. Height and furniture were invisible to it, so a chair sunk 0.30 m into the floor under a table
(threerooms-piso.wbt CHAIR_1, CHAIR_2) counted as seen, and a phantom within the match radius could be credited to it.

MODEL. Every object is its Webots bounding geometry (the .wbt boundingObject: Box / Cylinder under Poses, or the
Collada mesh; for PROTOs the stock R2025a boundingObject, PROTO_PARTS) cut into VOX voxels. At one robot pose the
object's VISIBLE FRACTION is the share of its voxels (all of them, the part under the floor included) that are
  - above the floor (z >= 0),
  - inside the ZED's field of view (HFOV x VFOV from Shadow.proto, no tilt) and within the grader's range,
  - on a clear line from the ZED: no wall (wbt_rooms' 1 cm grid, doors open, the same test the 2-D grader used) and no
    voxel of ANOTHER object on the way. An object does not occlude itself (a voxel stands for its surface patch).
The grader integrates the fraction over time: "seen for 3 s" becomes "3 s of full view".

Not occluders (no geometry here): the Cabinet PROTO (procedural), Monitor, FloorLight, PhotoFrame, PortraitPainting,
Bathtube PROTOs, door leaves, the robot. Each is listed by Scene.unmodelled. Missing occluders can only make an object
MORE visible, never less. The chair back's 0.07 rad tilt is ignored (under 4 cm at the top, below one voxel).
"""
import math, os, xml.etree.ElementTree as ET
import numpy as np
import furniture as F
import wbt_rooms as W

VOX = 0.05                       # voxel edge (m)
Z_TOP = 2.6                      # grid top (m); the rooms are 3 m high, nothing graded or occluding sits above
CAM = (0.0, -0.075, 0.945)       # zed in the robot frame (x right, y forward, z up): ROBOT_GEOMETRY.md
HFOV = 1.9198                    # Shadow.proto zed fieldOfView (rad), 1280 x 720, upright
VFOV = 2.0 * math.atan(math.tan(HFOV / 2) * 720 / 1280)
CAP = 300                        # voxels sampled per object per pose (deterministic); fraction s.e. <= 0.03

# Stock R2025a boundingObjects, node frame: ('box', centre, size) | ('cyl', centre, radius, height).
_LEG = (0.06, 0.06, 0.4)
PROTO_PARTS = {
    'Chair': [('box', (0, 0, 0.45), (0.5, 0.5, 0.1)), ('box', (0.22, 0.22, 0.2), _LEG), ('box', (-0.22, 0.22, 0.2), _LEG),
              ('box', (0.22, -0.22, 0.2), _LEG), ('box', (-0.22, -0.22, 0.2), _LEG), ('box', (-0.237, 0, 0.75), (0.06, 0.5, 0.5))],
    'Desk': [('box', (0, 0, 0.7), (0.7, 1.2, 0.02))] + [('cyl', (sx * 0.269, sy * 0.535, 0.35), 0.023, 0.66) for sx in (-1, 1) for sy in (-1, 1)],
    'Bed': [('box', (0, 0, 0.45), (2.1, 1.75, 0.4)), ('box', (1.01, 0, 0.42), (0.1, 1.75, 0.83)),
            ('box', (-1.01, 0, 0.63), (0.1, 1.75, 1.25)), ('box', (-0.71, 0, 0.79), (0.54, 1.33, 0.3))],
    'Toilet': [('box', (0.048, 0, 0.35), (0.51, 0.48, 0.22)), ('box', (-0.04, 0, 0.12), (0.5, 0.36, 0.24)),
               ('box', (-0.32, -0.01, 0.628), (0.22, 0.58, 0.78))],
    'BeerBottle': [('cyl', (0, 0, 0.18), 0.022, 0.1), ('cyl', (0, 0, 0.071), 0.031, 0.143)],
}
SKIP_TYPES = {'Wall', 'Door', 'Shadow', 'PointLight', 'WorldInfo', 'Viewpoint', 'TexturedBackground', 'TexturedBackgroundLight'}


def _name(n):
    v = n.get('name')
    while isinstance(v, list) and v: v = v[0]
    return v.strip('"') if isinstance(v, str) else ''


def mesh_triangles(path):
    """(N, 3, 3) triangles of a Collada file (metres, Z up, identity node matrix), as furniture.dae_footprint reads them,
    or of a Wavefront .obj (the nightstands: metres, Z up, checked by extent 0.50 x 0.51 x 0.62)."""
    if path.lower().endswith('.obj'):
        V, T = [], []
        for l in open(path, errors='replace'):
            w = l.split()
            if not w: continue
            if w[0] == 'v': V.append([float(a) for a in w[1:4]])
            elif w[0] == 'f':
                f = [int(a.split('/')[0]) for a in w[1:]]
                f = [k - 1 if k > 0 else len(V) + k for k in f]
                T += [(f[0], f[j], f[j + 1]) for j in range(1, len(f) - 1)]
        return np.asarray(V)[np.asarray(T)] if T else np.zeros((0, 3, 3))
    root = ET.parse(path).getroot(); ns = {'c': root.tag.split('}')[0][1:]}
    tris = []
    for mesh in root.iterfind('.//c:mesh', ns):
        src = {s.get('id'): np.array(s.find('c:float_array', ns).text.split(), float) for s in mesh.iterfind('c:source', ns)}
        vin = mesh.find('c:vertices', ns); pos = src[vin.find("c:input[@semantic='POSITION']", ns).get('source')[1:]].reshape(-1, 3)
        for prim in list(mesh.iterfind('c:triangles', ns)) + list(mesh.iterfind('c:polylist', ns)):
            ins = prim.findall('c:input', ns); stride = max(int(x.get('offset')) for x in ins) + 1
            vo = int([x for x in ins if x.get('semantic') == 'VERTEX'][0].get('offset'))
            p = np.array(prim.find('c:p', ns).text.split(), int).reshape(-1, stride)[:, vo]
            vc = np.array([int(v) for v in prim.find('c:vcount', ns).text.split()]) if prim.tag.endswith('polylist') else np.full(len(p) // 3, 3)
            starts = np.r_[0, np.cumsum(vc)[:-1]]
            for k in np.unique(vc):
                st = starts[vc == k]
                for j in range(1, k - 1): tris.append(pos[p[np.c_[st, st + j, st + j + 1]]])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def _bo_parts(node, base, x0=0.0, y0=0.0, z0=0.0, yaw0=0.0):
    """Parts of a boundingObject in the node frame: ('box', c, size, yaw) | ('cyl', c, r, h) | ('tri', (N,3,3))."""
    out = []
    if not isinstance(node, dict): return out
    typ = node['_type']
    if typ in ('Pose', 'Transform'):
        x, y, z, yaw = F.T(node); c, s = math.cos(yaw0), math.sin(yaw0)
        ch = node.get('children', [])
        for k in (ch if isinstance(ch, list) else [ch]): out += _bo_parts(k, base, x0 + c * x - s * y, y0 + s * x + c * y, z0 + z, yaw0 + yaw)
    elif typ == 'Group':
        for k in node.get('children', []): out += _bo_parts(k, base, x0, y0, z0, yaw0)
    elif typ == 'Shape': out += _bo_parts(node.get('geometry'), base, x0, y0, z0, yaw0)
    elif typ == 'Box': out.append(('box', (x0, y0, z0), tuple(F.num(node, 'size', [0, 0, 0])), yaw0))
    elif typ == 'Cylinder': out.append(('cyl', (x0, y0, z0), F.num(node, 'radius', [0.5])[0], F.num(node, 'height', [0.1])[0]))
    elif typ == 'Mesh':
        u = node['url'][0]; u = (u[0] if isinstance(u, list) else u).strip('"')
        t = mesh_triangles(os.path.join(base, u))
        if len(t):
            c, s = math.cos(yaw0), math.sin(yaw0); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            out.append(('tri', t @ R.T + np.array([x0, y0, z0])))
    return out


def _points(part):
    """Points filling a part densely enough (<= VOX/2 apart) to mark every voxel it touches, in the part's frame."""
    h = VOX / 2
    if part[0] == 'box':
        _, c, (sx, sy, sz), yaw = part
        g = [np.linspace(-a / 2, a / 2, max(2, int(math.ceil(a / h)) + 1)) for a in (sx, sy, sz)]
        P = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
        cy, sy_ = math.cos(yaw), math.sin(yaw)
        return np.c_[c[0] + cy * P[:, 0] - sy_ * P[:, 1], c[1] + sy_ * P[:, 0] + cy * P[:, 1], c[2] + P[:, 2]]
    if part[0] == 'cyl':
        _, c, r, hh = part
        g = np.linspace(-r, r, max(2, int(math.ceil(2 * r / h)) + 1)); X, Y = np.meshgrid(g, g); m = X ** 2 + Y ** 2 <= r * r
        if not m.any(): X, Y, m = np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1), bool)
        zs = np.linspace(-hh / 2, hh / 2, max(2, int(math.ceil(hh / h)) + 1))
        return np.array([(c[0] + x, c[1] + y, c[2] + z) for x, y in zip(X[m], Y[m]) for z in zs])
    T = part[1]                                                     # triangles: barycentric grid, by subdivision count
    L = np.max(np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2), axis=1)
    n = np.maximum(1, np.ceil(L / h)).astype(int); out = []
    for k in np.unique(n):
        Tk = T[n == k]; ij = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
        w = np.c_[1 - ij.sum(1), ij]                                # (B, 3)
        out.append(np.einsum('bv,tvd->tbd', w, Tk).reshape(-1, 3))
    return np.concatenate(out)


class Scene:
    """Voxelised objects of a .wbt plus the 2-D wall grid; visible_fraction(j, pose) is the C3(a) in-view measure."""

    def __init__(self, wbt=W.WBT):
        base = os.path.dirname(wbt)
        t = F.tokens(open(wbt).read()); i = 0; top = []
        while i < len(t):
            if t[i] == 'EXTERNPROTO': i += 2; continue
            if t[i] == 'DEF': i += 2; continue
            if i + 1 < len(t) and t[i + 1] == '{': n, i = F.parse_node(t, i); top.append(n)
            else: i += 1
        _, _, wall_meshes = W.parse_wbt(wbt)
        wall_meshes = {os.path.normpath(m) for m in wall_meshes}
        self.names, self.types, self.vox, self.pose, self.unmodelled = [], [], [], [], []
        self.x0, _, self.y0, _ = W.BOX
        def visit(n):
            if n['_type'] == 'Group':
                for c in n.get('children', []):
                    if isinstance(c, dict): visit(c)
                return
            nm = _name(n) or n['_type']
            if n['_type'] in SKIP_TYPES or nm in F.SKIP or nm in ('Ground', 'Room2Ceiling'): return
            x, y, z, yaw = F.T(n)
            if n['_type'] in PROTO_PARTS:
                local = [(p[0], p[1], p[2], 0.0) if p[0] == 'box' else p for p in PROTO_PARTS[n['_type']]]
            else:
                bo = n.get('boundingObject')
                if isinstance(bo, dict) and bo['_type'] == 'Mesh':
                    u = bo['url'][0]; u = (u[0] if isinstance(u, list) else u).strip('"')
                    if os.path.normpath(os.path.join(base, u)) in wall_meshes: return   # the partition walls: 2-D grid
                local = _bo_parts(bo, base) if isinstance(bo, dict) else []
            if not local:
                if n['_type'] not in ('Solid',): self.unmodelled.append(nm)
                return
            P = np.concatenate([_points(p) for p in local])
            c, s = math.cos(yaw), math.sin(yaw)
            P = np.c_[x + c * P[:, 0] - s * P[:, 1], y + s * P[:, 0] + c * P[:, 1], z + P[:, 2]]
            v = np.unique(np.floor(np.round((P - [self.x0, self.y0, 0.0]) / VOX, 6)).astype(int), axis=0)   # round: z = -1e-13 is the floor
            self.names.append(nm); self.types.append(n['_type']); self.vox.append(v); self.pose.append((x, y))
        for n in top: visit(n)
        assert len(self.names) <= 64, 'occupancy bitmask holds 64 objects'
        self.NX = int(math.ceil((W.BOX[1] - W.BOX[0]) / VOX)); self.NY = int(math.ceil((W.BOX[3] - W.BOX[2]) / VOX))
        self.NZ = int(math.ceil(Z_TOP / VOX))
        self.mask = np.zeros((self.NX, self.NY, self.NZ), np.uint64)
        for j, v in enumerate(self.vox):
            k = (v[:, 0] >= 0) & (v[:, 0] < self.NX) & (v[:, 1] >= 0) & (v[:, 1] < self.NY) & (v[:, 2] >= 0) & (v[:, 2] < self.NZ)
            self.mask[v[k, 0], v[k, 1], v[k, 2]] |= np.uint64(1 << j)
        walls, doors, meshes = W.parse_wbt(wbt)
        self.occ = W.rasterise(walls, {k: dict(d, width=0.0) for k, d in doors.items()}, meshes)
        rng = np.random.default_rng(0)
        self.pts, self.shift = [], [np.zeros(2) for _ in self.names]
        for v in self.vox:
            v = v[rng.choice(len(v), CAP, replace=False)] if len(v) > CAP else v
            self.pts.append((v + 0.5) * VOX + [self.x0, self.y0, 0.0])

    def index(self, name):
        return self.names.index(name) if name in self.names else None

    def move(self, j, x, y):
        """The run's live pose of object j (C3A_POSE_OVERRIDE): its SAMPLE points move; the occluder grid keeps the file's."""
        self.shift[j] = np.array([x, y]) - self.pose[j]

    def visible_fraction(self, j, x, y, yaw, range_m):
        """Share of object j's voxels the ZED sees with the robot at (x, y, yaw) (Webots yaw: 0 faces +y)."""
        P = self.pts[j].copy(); P[:, :2] += self.shift[j]
        c_, s_ = math.cos(yaw), math.sin(yaw)
        cam = np.array([x + c_ * CAM[0] - s_ * CAM[1], y + s_ * CAM[0] + c_ * CAM[1], CAM[2]])
        D = P - cam; hd = np.hypot(D[:, 0], D[:, 1])
        fwd = yaw + math.pi / 2
        bear = np.abs(np.remainder(np.arctan2(D[:, 1], D[:, 0]) - fwd + math.pi, 2 * math.pi) - math.pi)
        ok = (P[:, 2] >= 0) & (hd <= range_m) & (bear <= HFOV / 2) & (np.abs(np.arctan2(D[:, 2], hd)) <= VFOV / 2)
        if not ok.any(): return 0.0
        Q, hq, Dq = P[ok], hd[ok], D[ok]
        # walls, 2-D at the grid's 1 cm, the end 4 cm excluded (the 2-D grader's blocked())
        K = int(math.ceil(hq.max() / 0.02)) + 1; s = np.linspace(0.0, 1.0, K)[:, None]
        X = cam[0] + s * Dq[:, 0]; Y = cam[1] + s * Dq[:, 1]; along = s * hq
        ix = ((X - self.x0) / W.RES).astype(int); iy = ((Y - self.y0) / W.RES).astype(int)
        inb = (ix >= 0) & (ix < self.occ.shape[1]) & (iy >= 0) & (iy < self.occ.shape[0])
        hit = np.zeros_like(inb); hit[inb] = self.occ[iy[inb], ix[inb]]
        wall = (hit & (along > 0.04) & (along < hq - 0.04)).any(0)
        # other objects, 3-D at half a voxel; the last voxel before the point is its own surface patch
        d3 = np.linalg.norm(Dq, axis=1)
        K3 = int(math.ceil(d3.max() / (VOX / 2))) + 1; s3 = np.linspace(0.0, 1.0, K3)[:, None]
        X3 = ((cam[0] + s3 * Dq[:, 0] - self.x0) / VOX).astype(int); Y3 = ((cam[1] + s3 * Dq[:, 1] - self.y0) / VOX).astype(int)
        Z3 = np.floor((cam[2] + s3 * Dq[:, 2]) / VOX).astype(int); a3 = s3 * d3
        inb3 = (X3 >= 0) & (X3 < self.NX) & (Y3 >= 0) & (Y3 < self.NY) & (Z3 >= 0) & (Z3 < self.NZ) & (a3 < d3 - VOX)
        m = np.zeros(X3.shape, np.uint64); m[inb3] = self.mask[X3[inb3], Y3[inb3], Z3[inb3]]
        other = (m & np.uint64(0xFFFFFFFFFFFFFFFF ^ (1 << j))) != 0
        vis = ~wall & ~other.any(0)
        return float(vis.sum()) / len(P)


if __name__ == '__main__':
    import sys
    S = Scene(sys.argv[1] if len(sys.argv) > 1 else W.WBT)
    print(f'VFOV {math.degrees(VFOV):.1f} deg; {len(S.names)} objects; not modelled as occluders: {", ".join(S.unmodelled) or "-"}')
    for j, n in enumerate(S.names):
        v = S.vox[j]; print(f'  {n:24s} {S.types[j]:10s} voxels {len(v):6d}  z {v[:, 2].min() * VOX:+.2f}..{(v[:, 2].max() + 1) * VOX:.2f}  below floor {np.mean(v[:, 2] < 0):.2f}')
