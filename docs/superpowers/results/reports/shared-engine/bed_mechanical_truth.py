#!/usr/bin/env python3
"""A3M: the bed's graded H, w, h as the ESTIMATOR'S OWN FUNCTIONAL applied to the mesh (task A3M, 2026-12-04).

    python3 -I bed_mechanical_truth.py --wbt WORLD.wbt --node BED_1 [--views generic|FILE.json] [--json OUT]
    python3 -I bed_mechanical_truth.py --obj a.obj b.obj ... --pose X Y YAW [...]

Nothing here is fitted to an estimate. The rule is: render noise-free sensor data of the mesh from the standpoints the robot takes,
hand it to a replica of the countable likelihood (the camera channel and the LiDAR beam channel, with the bed's own manifest and
config constants), and report where that likelihood's optimum lies. That optimum is what the estimator converges to on perfect
data; it is the graded reference A3 asks for ("the extent of the mesh surfaces the likelihood fits").

The functional (countable_concept, read 2026-12-04; see docs/superpowers/results/2026-12-04-bed-mechanical-truth.md):

  model solid     box over z in [0, H], width w (local x), depth h (local y, +y = the back), yaw; UNION a back panel (manifest
                  [prior.headboard]: thickness 0.10, height 1.25 from the floor, full width) — parts_geometry.h sdf(), solid "box".
  camera channel  per mask point p (frame R = sigma_base^2 + (lat*range)^2, one R per frame, countable_fitter.cpp:1416):
                    -log[(1-eps) exp(-d^2/2R) + eps exp(-cs^2/2R)]          d = SDF of the solid (point_energy; wall term off)
                  plus the (2d) top anchor 1/2 lam_top (z_top + margin - H)^2 per frame, where z_top = the UNWEIGHTED p97 of z of
                  the frame's points that the box explains at least as well as the panel (sdf_box <= sdf_panel) at the belief's
                  current state, and those points ABOVE z_top get R += (overseg * (z - z_top))^2 (countable_fitter.cpp:1671-1702).
                  (The "weighted p95" of seed_height is the BIRTH seed only, countable_belief.cpp:825; it does not act after birth.)
  LiDAR channel   Helios rays staged through the select cylinder, each with its camera label m = eps_px + (1 - 2 eps_px) q,
                  q = 1 when the camera pixel toward the return shows the bed. Smooth beam likelihood (beam_ray.h ray_likelihood):
                    E = -log1p(pi (m S + a G - a)/a),   pi = Phi(-d/sigma_s),  a = (1-m)/rho_max,
                  S, G = Student-t pdf / cdf of (t(delta) - rho) averaged over delta | delta > d (Gauss-Legendre on the tail),
                  t(delta) = first crossing of the solid dilated by delta, d = the ray's closest approach to the solid.
                  Simplifications (stated in the results file): p_f = p_pass for every ray (the floor's known-surface density is
                  not modelled), no wall planes, one quadrature panel.
  pooling         the engine carries one shape latent per channel, uniform over the class's layer spread Delta (marginal
                  Delta^2/12, rho = 1, persistent_engine.h:644-655): the camera fits theta + s_cam, the LiDAR theta + s_L. On
                  noise-free data each channel's own optimum theta_c is reached and theta solves
                     min_theta  sum_c 1/2 (theta_c - theta)^T (I_c^-1 + D)^-1 (theta_c - theta),   D = diag(Delta^2/12),
                  I_c = the channel's information at theta_c (numerical Hessian of its energy). The class prior is NOT part of the
                  reference (a reference that moves with the prior would grade the prior against itself); it is reported apart.

Viewpoints. --views FILE.json: a list of {"x":..,"y":..} robot positions (world) — e.g. the tours' camera-update standpoints
(--tour-views writes such a file from g1x tour folders). --views generic (default): a family defined in the BED'S OWN frame
so it applies to any bed without looking at its room: the robot on the foot side, standpoint distances 1.7, 2.2 and 2.7 m from the
bed centre, bearings 0, +-20, +-40 deg off the bed's long axis. The camera (ZED, 0.9775 m) is aimed at the bed centre, pitch 0,
110 x 77.5 deg FOV; the Helios at 1.1075 m, fan -15.5..+54.5 deg (inverted H32F70), 0.4 deg azimuth step.

Self-contained: numpy + scipy (+ tomllib for the manifest/config). Numbers in files are read with float() (locale-free).
"""
import argparse, hashlib, json, math, os, re, sys, tomllib
import numpy as np
from scipy import optimize, special

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
MANIFEST = os.path.join(ROOT, 'common', 'concept_manifest', 'bed.concept.toml')
CONFIG = os.path.join(ROOT, 'bed_concept', 'etc', 'config.toml')
CACHE = os.path.expanduser('~/.cache/Cyberbotics/Webots/assets')

# Robot geometry (ROBOT_GEOMETRY.md): body = Shadow + 0.0325 z; ZED at body (0, -0.075, 0.945), looking along body +y;
# Helios at body (0, -0.155, 1.075), inverted H32F70: elevation span -15.5 .. +54.5 deg, 32 channels (2.2 deg).
ZED_Z, ZED_BACK = 0.0325 + 0.945, 0.075
ZED_HFOV, ZED_W, ZED_H = 1.9198, 1280, 720
HEL_Z, HEL_BACK = 0.0325 + 1.075, 0.155
HEL_ELEV = np.radians(-15.5 + 70.0 / 31.0 * np.arange(32))
HEL_AZ_STEP = 2 * math.pi / 900

DOFS = ('cx', 'cy', 'H', 'w', 'h', 'yaw')


# ------------------------------------------------------------------------------------------------ constants from the agent's files
def load_params(manifest=MANIFEST, config=CONFIG):
    with open(manifest, 'rb') as f: m = tomllib.load(f)
    with open(config, 'rb') as f: c = tomllib.load(f)['Model']
    hb = m.get('prior', {}).get('headboard', {})
    p0 = 1.0 / (1.0 / c['LidarPrecision'] + 0.02 ** 2)          # countable_beam_config.h: sigma_sensor = Helios 0.02 m
    return dict(
        panel_h=float(hb.get('height_m', -1.0)), panel_t=float(hb.get('thickness_m', 0.10)),
        layer=np.array(m['shape']['layer_spread_m'], float),
        prior_mean=np.array([np.nan, np.nan, m['prior']['height']['mean_m'], m['prior']['footprint']['mean_m'],
                             m['prior']['footprint']['depth_mean_m'], np.nan]),
        prior_std=np.array([np.nan, np.nan, m['prior']['height']['std_m'], m['prior']['footprint']['std_m'],
                            m['prior']['footprint']['std_m'], np.nan]),
        sigma_base=c['AI2SigmaBaseM'], lat=c['AI2RangeNoiseLatPerM'], eps=c['AI2ClutterFrac'], cs=c['AI2ClutterScaleM'],
        lam_top=c['AI2TopNoFloatPrecision'], top_margin=c['AI2TopNoFloatMarginM'], overseg=c['AI2TopOversegSigmaPerM'],
        sigma_s=c['ModelSigmaM'], eps_px=c['MaskPixelErrorRate'], st_p0=p0, st_c=c['LidarRobustCM'], rho_max=6.0,
        npts=34000, select_margin=0.30)


# ------------------------------------------------------------------------------------------------ meshes
def load_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith('v '): V.append([float(t) for t in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(t.split('/')[0]) for t in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            for k in range(1, len(idx) - 1): F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, float), np.array(F, int)


def tris_of(V, F):
    return V[F]


def box_tris(x0, x1, y0, y1, z0, z1):
    """12 triangles of an axis-aligned box (for the tests and for synthetic objects)."""
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[c[i], c[j], c[k]] for a, b, cc, d in q for (i, j, k) in ((a, b, cc), (a, cc, d))], float)


def webots_node(wbt, node):
    """(type, translation, yaw) of `DEF node Type {` with a rotation about +-z only (the furniture convention)."""
    txt = open(wbt).read()
    m = re.search(r'DEF ' + re.escape(node) + r' (\w+) \{', txt)
    if not m: raise SystemExit(f'node {node} not in {wbt}')
    body = txt[m.end():m.end() + 2000]
    tr = [float(v) for v in re.search(r'translation\s+(\S+)\s+(\S+)\s+(\S+)', body).groups()]
    r = re.search(r'rotation\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)', body)
    yaw = 0.0
    if r:
        ax = [float(v) for v in r.groups()]
        if abs(ax[0]) > 1e-6 or abs(ax[1]) > 1e-6: raise SystemExit('node rotation is not about z')
        yaw = ax[3] * (1 if ax[2] > 0 else -1)
    proto = re.search(r'EXTERNPROTO\s+"([^"]*/' + re.escape(m.group(1)) + r'\.proto)"', txt)
    if not proto: raise SystemExit(f'no EXTERNPROTO for {m.group(1)}')
    return m.group(1), np.array(tr), yaw, proto.group(1)


def _fetch(url, base_dir):
    if url.startswith('http'):
        p = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest())
        if not os.path.exists(p): raise SystemExit(f'asset not in the Webots cache: {url}')
        return p
    return url if os.path.isabs(url) else os.path.join(base_dir, url)


def proto_mesh_tris(proto_url, wbt_dir):
    """Every `Mesh { url "...obj" }` of a proto whose meshes are direct children of its Solid (Bed.proto's layout)."""
    ppath = _fetch(proto_url, wbt_dir)
    txt = open(ppath).read()
    base_url = proto_url.rsplit('/', 1)[0]
    tris = []
    for rel in re.findall(r'url\s+"([^"]+\.obj)"', txt):
        u = base_url + '/' + rel if proto_url.startswith('http') else os.path.join(os.path.dirname(ppath), rel)
        V, F = load_obj(_fetch(u, wbt_dir))
        tris.append(tris_of(V, F))
    if re.search(r'\b(Transform|Pose)\s*\{[^}]*\bchildren[^}]*Mesh', txt.split('boundingObject')[0]):
        raise SystemExit('proto nests its meshes in a Pose/Transform: not supported (add the transform here)')
    return np.vstack(tris)


def place(tris, t, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return tris @ Rz.T + np.asarray(t, float)


def bed_axes(tris_local):
    """The model frame of a bed mesh in its OWN coordinates: (long axis 0|1, sign of the head end along it). Head = the end whose
    vertices reach higher (the headboard), decided on the end 15 % of the length; the model's +y points to the head."""
    V = tris_local.reshape(-1, 3)
    ext = V.max(0) - V.min(0)
    ax = 0 if ext[0] >= ext[1] else 1
    lo, hi = V[:, ax].min(), V[:, ax].max(); L = hi - lo
    z_lo = V[V[:, ax] < lo + 0.15 * L, 2].max(); z_hi = V[V[:, ax] > hi - 0.15 * L, 2].max()
    return ax, (1.0 if z_hi > z_lo else -1.0)


def model_yaw(mesh_yaw, ax, sign):
    """World yaw of the model frame (local +y = head) given the mesh's world yaw and its head direction in mesh coordinates."""
    head = np.zeros(2); head[ax] = sign                       # head direction in mesh coords
    a = math.atan2(head[1], head[0]) + mesh_yaw               # world angle of the head direction
    return a - math.pi / 2                                    # model +y = (cos(yaw+90), sin(yaw+90))


# ------------------------------------------------------------------------------------------------ ray casting (Moller-Trumbore)
def raycast(orig, dirs, tris, chunk=192):
    """Nearest hit distance per ray (inf = no hit). orig (N,3) or (3,), dirs (N,3) unit."""
    dirs = np.asarray(dirs, float); N = len(dirs)
    orig = np.broadcast_to(np.asarray(orig, float), (N, 3))
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    lo, hi = tris.reshape(-1, 3).min(0) - 1e-6, tris.reshape(-1, 3).max(0) + 1e-6
    out = np.full(N, np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):                  # ray vs the mesh's AABB first
        t1, t2 = (lo - orig) / dirs, (hi - orig) / dirs
        tn, tf = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
    cand = np.nonzero((tf >= np.maximum(tn, 0)))[0]
    for s in range(0, len(cand), chunk):
        ix = cand[s:s + chunk]; o, d = orig[ix][:, None, :], dirs[ix][:, None, :]
        p = np.cross(d, e2[None]); det = np.einsum('ijk,jk->ij', p, e1)
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = 1.0 / det; tv = o - v0[None]
            u = np.einsum('ijk,ijk->ij', tv, p) * inv
            q = np.cross(tv, e1[None]); v = np.einsum('ijk,ijk->ij', d, q) * inv
            t = np.einsum('ijk,jk->ij', q, e2) * inv
        ok = (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
        t = np.where(ok, t, np.inf)
        out[ix] = t.min(1)
    return out


# ------------------------------------------------------------------------------------------------ sensors
def camera_frame(tris, robot_xy, aim_xy, stride=8, fov=True):
    """Noise-free ZED mask cloud of the mesh: (points (n,3), camera origin). Pinhole 1280x720 at `stride`, aimed at aim_xy, pitch 0."""
    rx, ry = robot_xy; a = math.atan2(aim_xy[1] - ry, aim_xy[0] - rx)
    fwd = np.array([math.cos(a), math.sin(a), 0.0]); right = np.array([math.sin(a), -math.cos(a), 0.0]); up = np.array([0, 0, 1.0])
    cam = np.array([rx, ry, ZED_Z]) - ZED_BACK * fwd
    f = (ZED_W / 2) / math.tan(ZED_HFOV / 2)
    if fov:
        us = np.arange(stride / 2, ZED_W, stride) - ZED_W / 2; vs = np.arange(stride / 2, ZED_H, stride) - ZED_H / 2
    else:   # no FOV limit: a wide virtual image (sensitivity only)
        us = np.arange(-4 * ZED_W, 4 * ZED_W, stride) / 2; vs = np.arange(-4 * ZED_H, 4 * ZED_H, stride) / 2
    U, Vv = np.meshgrid(us, vs)
    d = fwd[None] * f + right[None] * U.reshape(-1, 1) - up[None] * Vv.reshape(-1, 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t = raycast(cam, d, tris)
    hit = np.isfinite(t)
    return cam + d[hit] * t[hit, None], cam, fwd


def in_camera(p, cam, fwd):
    """Is world point p inside the ZED's FOV (aimed along fwd, pitch 0)?"""
    v = p - cam; z = v @ fwd
    if z <= 0: return False
    right = np.array([fwd[1], -fwd[0], 0.0])
    f = (ZED_W / 2) / math.tan(ZED_HFOV / 2)
    return abs(v @ right / z * f) <= ZED_W / 2 and abs(v[2] / z * f) <= ZED_H / 2


def helios_frame(tris, robot_xy, heading, cam, fwd, centre_xy, radius, top, P):
    """Staged Helios rays: (origin (3,), dirs (n,3), rho (n,), m (n,)). A ray is staged when it crosses the select cylinder
    (radius about the mask centroid, z in [-margin, top + margin]) and returns within rho_max (bed or floor); its label
    q = 1 when the camera pixel toward the return shows the bed (the camera's own first hit along that pixel is the bed)."""
    o = np.array([robot_xy[0], robot_xy[1], HEL_Z]) - HEL_BACK * np.array([math.cos(heading), math.sin(heading), 0])
    az = np.arange(0, 2 * math.pi, HEL_AZ_STEP)
    A, E = np.meshgrid(az, HEL_ELEV[HEL_ELEV < 0])
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    # crosses the select cylinder (2-D: closest approach of the horizontal ray to the centre < radius) within the z band
    c2 = np.asarray(centre_xy) - o[:2]
    dh = d[:, :2] / np.linalg.norm(d[:, :2], axis=1, keepdims=True)
    tc = c2 @ dh.T; perp = np.abs(c2[0] * dh[:, 1] - c2[1] * dh[:, 0])
    m_sel = (perp < radius) & (tc > 0)
    d = d[m_sel]
    t_bed = raycast(o, d, tris)
    t_floor = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)
    rho = np.minimum(t_bed, t_floor)
    zpass = o[2] + d[:, 2] * np.clip(tc[m_sel], 0, None)
    keep = (rho < P['rho_max']) & (zpass > -P['select_margin']) & (zpass < top + P['select_margin'] + 0.5)
    d, rho, on_bed = d[keep], rho[keep], (t_bed <= t_floor)[keep]
    m, kept = [], []
    for i in range(len(d)):
        p = o + d[i] * rho[i]
        if not in_camera(p, cam, fwd): continue            # no camera information: left out (beam_nolabel)
        v = p - cam; L = np.linalg.norm(v)
        tc_bed = raycast(cam, (v / L)[None], tris)[0]
        q = 1.0 if (on_bed[i] or tc_bed < L - 1e-3) else 0.0
        m.append(P['eps_px'] + (1 - 2 * P['eps_px']) * q); kept.append(i)
    kept = np.array(kept, int)
    return o, d[kept], rho[kept], np.array(m)


# ------------------------------------------------------------------------------------------------ the model solid
def to_local(p, th):
    cx, cy, _, _, _, yaw = th
    c, s = math.cos(-yaw), math.sin(-yaw)
    x, y = p[..., 0] - cx, p[..., 1] - cy
    return x * c - y * s, x * s + y * c, p[..., 2]


def _box_sdf(dx, dy, dz):
    o = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2 + np.maximum(dz, 0) ** 2)
    return o + np.minimum(np.maximum(dx, np.maximum(dy, dz)), 0)


def sdf_parts(p, th, P):
    """(sdf_box, sdf_panel) of points p (..., 3) at state th (parts_geometry.h envelope_sdf / panel_sdf, floor-anchored)."""
    H, w, h = th[2], th[3], th[4]
    lx, ly, z = to_local(p, th)
    db = _box_sdf(np.abs(lx) - w / 2, np.abs(ly) - h / 2, np.abs(z - H / 2) - H / 2)
    if P['panel_h'] <= 0: return db, np.full_like(db, np.inf)
    t = min(P['panel_t'], h); yc = h / 2 - t / 2; hz = P['panel_h'] / 2
    dp = _box_sdf(np.abs(lx) - w / 2, np.abs(ly - yc) - t / 2, np.abs(z - hz) - hz)
    return db, dp


def sdf_solid(p, th, P):
    db, dp = sdf_parts(p, th, P)
    return np.minimum(db, dp)


# ------------------------------------------------------------------------------------------------ the camera channel
class CamFrame:
    def __init__(self, pts, cam, P):
        self.pts = pts
        rng = float(np.median(np.linalg.norm(pts - cam, axis=1)))
        self.R = P['sigma_base'] ** 2 + (P['lat'] * rng) ** 2       # one R per frame (countable_fitter.cpp:1416), no motion
        self.wt = P['npts'] / max(1, len(pts))                        # the live frame's point count, whatever the render stride
        self.z_top = None; self.Rp = None

    def stage(self, th, P):
        """The fitter's per-frame staging at the belief's current state: z_top (p97 of the box-explained points) and the
        above-top R inflation (countable_fitter.cpp:1671-1702)."""
        db, dp = sdf_parts(self.pts, th, P)
        boxp = db <= dp
        zt = self.pts[boxp, 2] if boxp.any() else self.pts[:, 2]
        zs = np.sort(zt); self.z_top = float(zs[int(0.97 * (len(zs) - 1))])
        above = self.pts[:, 2] - self.z_top
        self.Rp = self.R + np.where((above > 0) & boxp, (P['overseg'] * np.maximum(above, 0)) ** 2, 0.0)

    def energy(self, th, P):
        d = sdf_solid(self.pts, th, P); R = self.Rp
        lb = np.log(1 - P['eps']) - 0.5 * d * d / R
        lc = np.log(P['eps']) - 0.5 * P['cs'] ** 2 / R
        e = -np.logaddexp(lb, lc).sum() * self.wt
        tgt = self.z_top + P['top_margin']
        return e + 0.5 * P['lam_top'] * (tgt - th[2]) ** 2


# ------------------------------------------------------------------------------------------------ the LiDAR beam channel
GL_U, GL_W = np.polynomial.legendre.leggauss(8)
GL_U, GL_W = 0.5 * (GL_U + 1), 0.5 * GL_W


class BeamFrame:
    """One cycle's staged Helios rays. The SDF along each ray is sampled on a per-ray window around the solid (set by prune at the
    starting state, wide enough for the centimetre moves of the fit); t(delta) is the first sample with sdf <= delta, linearly
    interpolated."""
    NS = 220

    def __init__(self, o, d, rho, m, P):
        self.o, self.d, self.rho, self.m = o, d, rho, m
        self.nu = P['st_p0'] * P['st_c'] ** 2 - 1.0
        self.c = P['st_c']; self.scale = math.sqrt(P['st_c'] ** 2 / self.nu)
        self.log_norm = special.gammaln(0.5 * (self.nu + 1)) - special.gammaln(0.5 * self.nu) - 0.5 * math.log(math.pi) - math.log(self.c)
        self.ts = None

    def prune(self, th, P, reach=0.4):
        """Keep the rays that pass within `reach` of the solid at th (a farther ray has pi ~ 0, E ~ 0, and the fit moves the solid
        by centimetres) and give each its sampling window. Speed only."""
        if len(self.rho) == 0: return
        tg = np.arange(0.09, self.rho.max() + 0.6, 0.01)
        f = sdf_solid(self.o[None, None, :] + self.d[:, None, :] * tg[None, :, None], th, P)
        near = f < reach
        keep = near.any(1)
        self.d, self.rho, self.m, near = self.d[keep], self.rho[keep], self.m[keep], near[keep]
        lo = tg[near.argmax(1)] - 0.05
        hi = np.minimum(tg[len(tg) - 1 - near[:, ::-1].argmax(1)] + 0.05, self.rho + 0.6)
        lo = np.maximum(lo, 0.09); hi = np.maximum(hi, lo + 0.05)
        self.ts = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, self.NS)[None, :]
        self.pts = self.o[None, None, :] + self.d[:, None, :] * self.ts[:, :, None]

    def energy(self, th, P):
        if len(self.rho) == 0: return 0.0
        f = sdf_solid(self.pts, th, P)                                                    # SDF along each ray (rays, NS)
        ss = P['sigma_s']; dmin = f.min(1)
        pi = special.ndtr(-dmin / ss)
        # conditional nodes of delta | delta > d (upper tail), then the first crossing of {sdf <= delta}
        lo = special.ndtr(dmin / ss)
        lev = lo[:, None] + (1 - lo[:, None]) * GL_U[None, :]
        delta = ss * special.ndtri(np.clip(lev, 1e-300, 1 - 1e-16))
        below = f[:, None, :] <= delta[:, :, None]                                        # (rays, K, NS)
        first = np.where(below.any(2), below.argmax(2), -1)
        k = np.clip(first, 1, self.NS - 1)
        r_ix = np.arange(len(self.rho))[:, None]
        f0, f1 = f[r_ix, k - 1], f[r_ix, k]
        frac = np.clip((f0 - delta) / np.where(f0 - f1 == 0, 1, f0 - f1), 0, 1)
        t0, t1 = self.ts[r_ix, k - 1], self.ts[r_ix, k]
        t = t0 + frac * (t1 - t0)
        t = np.where(first == 0, self.ts[:, :1], t)
        fin = first >= 0
        e = np.where(fin, t - self.rho[:, None], 0.0)
        pdf = np.exp(self.log_norm - 0.5 * (self.nu + 1) * np.log1p(e * e / (self.c * self.c)))
        S = np.where(fin, pdf, 0.0) @ GL_W
        G = np.where(fin, special.stdtr(self.nu, e / self.scale), 1.0) @ GL_W
        a = (1 - self.m) / P['rho_max']
        Hm = self.m * S + a * G
        return float(-np.log1p(pi * (Hm - a) / a).sum())


# ------------------------------------------------------------------------------------------------ the joint fit
SCALE = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.005])     # optimiser units: cm, cm, cm, cm, cm, 0.005 rad


def joint_fit(cam_frames, beam_frames, th0, P, prior=False, outer=2):
    """argmin over (theta, s_cam, s_L) of  sum E_cam(theta + s_cam) + sum E_L(theta + s_L) + 1/2 s^T D^-1 s (each channel),
    D = diag(Delta^2/12) on (cx, cy, H, w, h) (yaw: Delta = 0, no latent). This is the engine's joint at its fixed point on
    noise-free, static data (the per-view common modes b_c, u_c are zero-mean and drop out of the mean).
    Solved in the CHANNEL states u_c = theta + s_c (what each sensor fits; sharp) with theta eliminated in closed form: for fixed
    u_c the latent prior is minimised by theta = the mean of the u_c (equal D), leaving 1/4 (u_cam - u_L)^T D^-1 (u_cam - u_L).
    (Optimising theta and the s directly is ill-conditioned: the weak latent prior against data energies of ~1e5 left theta short
    of the mean of the channels.) The camera's per-frame staging (z_top, the above-top R) is redone at u_cam between outer passes,
    as the fitter stages each frame from the belief it already has. prior=True adds the class prior on H, w, h at theta (REPORTED,
    not the reference). Returns (theta, s_cam, s_L)."""
    var = P['layer'][:5] ** 2 / 12.0
    lat = var > 0
    two = bool(beam_frames)
    n = 6 + (5 if two else 0)            # u_cam (6, yaw shared) [+ u_L on cx..h]

    def unpack(x):
        uc = th0 + x[:6] * SCALE
        if not two: return uc, uc, uc
        uL = uc.copy(); uL[:5] = th0[:5] + x[6:11] * SCALE[:5]
        th = 0.5 * (uc + uL)
        for k in range(5):
            if not lat[k]: uc[k] = uL[k] = th[k]         # no latent on this DOF: one state for both channels
        return th, uc, uL

    def J(x):
        th, uc, uL = unpack(x)
        e = sum(f.energy(uc, P) for f in cam_frames)
        if two:
            e += sum(b.energy(uL, P) for b in beam_frames)
            dd = (uc[:5] - uL[:5])[lat]
            e += 0.25 * float((dd * dd / var[lat]).sum())
        if prior:
            for k in (2, 3, 4): e += 0.5 * (th[k] - P['prior_mean'][k]) ** 2 / P['prior_std'][k] ** 2
        return e

    x = np.zeros(n); prev = None
    for _ in range(outer):
        th, uc, _ = unpack(x)
        for f in cam_frames: f.stage(uc, P)
        r = optimize.minimize(J, x, method='L-BFGS-B', options=dict(eps=1e-3, ftol=1e-14, gtol=1e-8, maxiter=1000))
        r = optimize.minimize(J, r.x, method='Powell', options=dict(xtol=1e-3, ftol=1e-14, maxfev=2000))   # polish (kinks)
        x = r.x
        th, uc, uL = unpack(x)
        if prev is not None and np.abs(th - prev).max() < 3e-4: break
        prev = th
    th, uc, uL = unpack(x)
    return th, uc - th, uL - th


def mechanical_truth(tris, views, P, lidar=True, fov=True, stride=8, prior=True):
    """{'theta','theta_cam','theta_L','theta_prior', 'cam_only', counts...} for the mesh `tris` (world) from robot positions `views`.
    theta = the reference (likelihood only). theta + s_cam / theta + s_L = what each channel fits. cam_only = the camera's own
    optimum with no LiDAR (some directions are flat: the camera never penalises EMPTY box volume, only the LiDAR's pass-through
    rays and the priors do). theta_prior = the same joint with the class prior (what the estimator converges to; not a reference)."""
    V = tris.reshape(-1, 3)
    centre = 0.5 * (V[:, :2].min(0) + V[:, :2].max(0))
    cam_frames, beam_frames = [], []
    for v in views:
        pts, cam, fwd = camera_frame(tris, (v['x'], v['y']), centre, stride=stride, fov=fov)
        if len(pts) < 50: continue
        cam_frames.append(CamFrame(pts, cam, P))
        if lidar:
            heading = math.atan2(fwd[1], fwd[0])
            cen = pts[:, :2].mean(0)
            rad = 0.5 * math.hypot(P['prior_mean'][3], P['prior_mean'][4]) + P['select_margin']
            o, d, rho, m = helios_frame(tris, (v['x'], v['y']), heading, cam, fwd, cen, rad, P['prior_mean'][2], P)
            if len(rho): beam_frames.append(BeamFrame(o, d, rho, m, P))
    if not cam_frames: raise SystemExit('no view sees the mesh')
    # start: the class prior's size at the footprint centre, yaw = the mesh's head direction (the estimator's seed is the class
    # prior at the cloud's centre, its yaw the room-axis multiple nearest the seed)
    th0 = np.array([centre[0], centre[1], P['prior_mean'][2], P['prior_mean'][3], P['prior_mean'][4], P['yaw0']])
    for b in beam_frames: b.prune(th0, P)
    th, sc, sl = joint_fit(cam_frames, beam_frames, th0, P)
    out = dict(theta=th, theta_cam=th + sc, theta_L=th + sl if beam_frames else None, n_views=len(cam_frames),
               n_pts=int(sum(len(f.pts) for f in cam_frames)), z_top=[f.z_top for f in cam_frames],
               n_rays=int(sum(len(b.rho) for b in beam_frames)), n_member=int(sum((b.m > 0.5).sum() for b in beam_frames)))
    if prior:
        out['theta_prior'] = joint_fit(cam_frames, beam_frames, th, P, prior=True)[0]
    return out

# ------------------------------------------------------------------------------------------------ viewpoints and the whole rule
def generic_views(centre, yaw, h_seed=2.1):
    """Standpoints in the bed's own frame: foot side (local -y), distances 1.7/2.2/2.7 m from the centre, bearings 0, +-20, +-40 deg."""
    out = []
    for dist in (1.7, 2.2, 2.7):
        for b in (-40, -20, 0, 20, 40):
            a = math.radians(b); lx, ly = dist * math.sin(a), -dist * math.cos(a)
            c, s = math.cos(yaw), math.sin(yaw)
            out.append(dict(x=centre[0] + c * lx - s * ly, y=centre[1] + s * lx + c * ly, group=f'd{dist}_b{b:+d}'))
    return out


def tour_views(runs, wbt, bed_xy, per_tour=4):
    """{tour: [{"x","y"}]}: the robot's Webots position at the matched bed node's camera updates inside the first stay in the bed's
    room (first_visit_nees' own definitions), thinned to `per_tour` positions spread over the stay."""
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'tools', 'gt_mesh'))
    import bisect
    import first_visit_nees as F, aba_runlog as R, aba_geometry as G
    polys = F.polygons(wbt)
    room = next(k for k, p in polys.items() if G._point_in(p, bed_xy))
    out = {}
    for run in runs:
        run = R.run_path(run)
        gt = []
        for r in R.read_tsv(run / 'gt_pose.tsv'):
            try: gt.append((int(r['t_ms']), float(r['x']), float(r['y'])))
            except (KeyError, ValueError, TypeError): continue
        gt.sort(); ts = [g[0] for g in gt]
        st = F.first_stay(F.room_series(gt, polys), room)
        if st is None: continue
        rows = R.ai2_rows(run, 'bed')
        node, _ = R.match_node(rows, st[0], st[1])
        cam = [d for d in rows if d['node'] == node and d['cam'] and st[0] <= d['t'] <= st[1]]
        if not cam: continue
        pick = [cam[int(i)] for i in np.linspace(0, len(cam) - 1, min(per_tour, len(cam)))]
        vs = []
        for d in pick:
            g = gt[min(bisect.bisect_left(ts, d['t']), len(ts) - 1)]
            if all(math.hypot(g[1] - u['x'], g[2] - u['y']) > 0.10 for u in vs): vs.append(dict(x=g[1], y=g[2]))   # distinct standpoints
        out[run.name] = vs
    return out


def summarise(th, ref=None):
    s = dict(zip(DOFS, [float(v) for v in th]))
    if ref is not None: s.update(dcx=float(th[0] - ref[0]), dcy=float(th[1] - ref[1]))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--wbt'); ap.add_argument('--node')
    ap.add_argument('--obj', nargs='*'); ap.add_argument('--pose', nargs=3, type=float)
    ap.add_argument('--views', default='generic', help="'generic' or a JSON file: list of {x,y} or {group: [{x,y}..]}")
    ap.add_argument('--tour-views', nargs='*', help='write the tours\' standpoints to --views-out and exit')
    ap.add_argument('--views-out')
    ap.add_argument('--no-lidar', action='store_true'); ap.add_argument('--no-fov', action='store_true')
    ap.add_argument('--stride', type=int, default=8)
    ap.add_argument('--json')
    ap.add_argument('--groups', nargs='*', help='only these viewpoint groups')
    ap.add_argument('--no-prior', action='store_true', help='skip the with-prior fit (reported only)')
    a = ap.parse_args(argv)
    P = load_params()
    if a.wbt:
        _, tr, myaw, proto = webots_node(a.wbt, a.node)
        local = proto_mesh_tris(proto, os.path.dirname(a.wbt))
    else:
        local = np.vstack([tris_of(*load_obj(p)) for p in a.obj]); tr = np.array([a.pose[0], a.pose[1], 0.0]); myaw = a.pose[2]
    if a.tour_views is not None:
        tv = tour_views(a.tour_views, a.wbt, tuple(tr[:2]))
        json.dump(tv, open(a.views_out, 'w'), indent=1); print(f'{sum(len(v) for v in tv.values())} standpoints -> {a.views_out}'); return 0
    ax, sign = bed_axes(local)
    tris = place(local, tr, myaw)
    P['yaw0'] = model_yaw(myaw, ax, sign)
    V = tris.reshape(-1, 3); centre = 0.5 * (V[:, :2].min(0) + V[:, :2].max(0))
    if a.views == 'generic': groups = {g['group']: [g] for g in generic_views(centre, P['yaw0'])}
    else:
        js = json.load(open(a.views))
        groups = js if isinstance(js, dict) else {'all': js}
    if a.groups: groups = {k: v for k, v in groups.items() if k in a.groups}
    res = {}
    for name, vs in groups.items():
        r = mechanical_truth(tris, vs, P, lidar=not a.no_lidar, fov=not a.no_fov, stride=a.stride, prior=not a.no_prior)
        res[name] = {k: summarise(r[k], centre) for k in ('theta', 'theta_cam', 'theta_L', 'theta_prior') if r.get(k) is not None}
        res[name].update(n_views=r['n_views'], n_pts=r['n_pts'], n_rays=r['n_rays'], n_member=r['n_member'], z_top=r['z_top'])
        line = f"{name:14s}"
        for k in ('theta', 'theta_cam', 'theta_L', 'theta_prior'):
            if k in res[name]: line += f" | {k} H {res[name][k]['H']:.3f} w {res[name][k]['w']:.3f} h {res[name][k]['h']:.3f}"
        print(line, flush=True)
        if a.json: json.dump(res, open(a.json, 'w'), indent=1)
    for ch in ('theta', 'theta_cam', 'theta_L', 'theta_prior'):
        if not all(ch in r for r in res.values()): continue
        M = np.array([[r[ch][k] for k in ('H', 'w', 'h')] for r in res.values()])
        sd = M.std(0, ddof=1) if len(M) > 1 else np.zeros(3)
        print(f"{ch:11s} over {len(M)} viewpoint groups: " + "  ".join(
            f"{n} {M[:, i].mean():.3f} sd {sd[i]:.3f} [{M[:, i].min():.3f}, {M[:, i].max():.3f}]" for i, n in enumerate('Hwh')))
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
