"""Pure-geometry visibility validator for Stage 1 trials.

Validates avatar framing, camera distance (2-4 m), projected body fraction (>=80%),
and torso line-of-sight unobstructedness using ONLY simulator geometry and pinned
Shadow ZED camera intrinsics/extrinsics from `webots-shadow/protos/Shadow.proto`.
Never consults detector output.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Pinned ZED RGB camera parameters from `webots-shadow/protos/Shadow.proto` (lines 252-286).
ZED_WIDTH = 1280
ZED_HEIGHT = 720
ZED_HFOV_RAD = 1.9198
ZED_MOUNT_OFFSET_ROBOT = (0.0, -0.075, 0.945)  # (x, y, z) in Shadow local frame, metres
ZED_MOUNT_YAW_RAD = 1.57                       # rotation 0 0 1 1.57 (+X camera -> +Y robot forward)

MIN_CAMERA_DISTANCE_M = 2.0
MAX_CAMERA_DISTANCE_M = 4.0
MIN_VISIBLE_BODY_FRACTION = 0.80


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int = ZED_WIDTH
    height: int = ZED_HEIGHT
    hfov_rad: float = ZED_HFOV_RAD
    mount_offset: Tuple[float, float, float] = ZED_MOUNT_OFFSET_ROBOT
    mount_yaw_rad: float = ZED_MOUNT_YAW_RAD
    near_m: float = 0.15

    @property
    def fx(self) -> float:
        return (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)

    @property
    def fy(self) -> float:
        return self.fx

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "hfov_rad": self.hfov_rad,
            "fx": round(self.fx, 4),
            "fy": round(self.fy, 4),
            "mount_offset_robot_m": list(self.mount_offset),
            "mount_yaw_rad": self.mount_yaw_rad,
            "near_m": self.near_m,
        }


@dataclass(frozen=True)
class ObstacleAABB:
    """Axis-aligned world bounding box (metres) for geometric torso occlusion checks."""

    name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float


@dataclass(frozen=True)
class VisibilityReport:
    ok: bool
    reasons: Tuple[str, ...]
    avatar_present: bool
    camera_origin: Tuple[float, float, float]
    camera_distance_m: Optional[float]
    visible_body_fraction: float
    torso_in_frame: bool
    torso_unobstructed: bool
    occluder: Optional[str]
    projected_points: Dict[str, Optional[Tuple[float, float]]]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "avatar_present": self.avatar_present,
            "camera_origin": [round(v, 4) for v in self.camera_origin],
            "camera_distance_m": (
                None if self.camera_distance_m is None else round(self.camera_distance_m, 4)
            ),
            "visible_body_fraction": round(self.visible_body_fraction, 4),
            "torso_in_frame": self.torso_in_frame,
            "torso_unobstructed": self.torso_unobstructed,
            "occluder": self.occluder,
        }


def camera_frame_from_robot(
    robot_pose: Tuple[float, float, float, float],
    intrinsics: CameraIntrinsics = CameraIntrinsics(),
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute world-frame camera origin and (forward, left, up) unit axes from robot pose."""
    rx, ry, rz, robot_yaw = robot_pose
    ox, oy, oz = intrinsics.mount_offset
    cr, sr = math.cos(robot_yaw), math.sin(robot_yaw)
    origin = (
        rx + cr * ox - sr * oy,
        ry + sr * ox + cr * oy,
        rz + oz,
    )
    cam_yaw = robot_yaw + intrinsics.mount_yaw_rad
    forward = (math.cos(cam_yaw), math.sin(cam_yaw), 0.0)
    left = (-math.sin(cam_yaw), math.cos(cam_yaw), 0.0)
    up = (0.0, 0.0, 1.0)
    return origin, forward, left, up


def body_keypoints_world(
    posture: str,
    avatar_pose: Tuple[float, float, float, float],
) -> Dict[str, Tuple[float, float, float]]:
    """Generate 10 representative 3D body keypoints (head..ankles) in world frame.

    Local frame convention: +x forward along avatar_yaw, +y left, +z up.
    """
    ax, ay, az, yaw = avatar_pose
    c, s = math.cos(yaw), math.sin(yaw)

    def to_world(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
        return (ax + c * lx - s * ly, ay + s * lx + c * ly, az + lz)

    if posture in ("prone_floor", "supine_floor", "brief_floor", "lying", "lying_sofa"):
        # Lying along body +x (legs toward +x, head toward -x) on plane around az.
        local = {
            "head": (-0.65, 0.0, 0.10),
            "left_shoulder": (-0.40, 0.18, 0.10),
            "right_shoulder": (-0.40, -0.18, 0.10),
            "torso": (-0.15, 0.0, 0.12),
            "left_hip": (0.10, 0.14, 0.08),
            "right_hip": (0.10, -0.14, 0.08),
            "left_knee": (0.50, 0.12, 0.07),
            "right_knee": (0.50, -0.12, 0.07),
            "left_ankle": (0.85, 0.10, 0.05),
            "right_ankle": (0.85, -0.10, 0.05),
        }
    elif posture == "lateral_floor":
        # Lying on side: shoulders/hips stacked vertically instead of laterally.
        local = {
            "head": (-0.65, 0.0, 0.12),
            "left_shoulder": (-0.40, 0.0, 0.24),
            "right_shoulder": (-0.40, 0.0, 0.04),
            "torso": (-0.15, 0.0, 0.14),
            "left_hip": (0.10, 0.0, 0.20),
            "right_hip": (0.10, 0.0, 0.04),
            "left_knee": (0.48, 0.08, 0.16),
            "right_knee": (0.48, -0.04, 0.05),
            "left_ankle": (0.82, 0.06, 0.12),
            "right_ankle": (0.82, -0.04, 0.04),
        }
    elif posture in ("seated", "sitting"):
        # Seated upright: root around hip/pelvis height az (~0.84 m).
        local = {
            "head": (0.0, 0.0, 0.65),
            "left_shoulder": (0.0, 0.18, 0.42),
            "right_shoulder": (0.0, -0.18, 0.42),
            "torso": (0.02, 0.0, 0.25),
            "left_hip": (0.0, 0.14, -0.08),
            "right_hip": (0.0, -0.14, -0.08),
            "left_knee": (0.42, 0.12, -0.12),
            "right_knee": (0.42, -0.12, -0.12),
            "left_ankle": (0.42, 0.10, -0.58),
            "right_ankle": (0.42, -0.10, -0.58),
        }
    elif posture == "bending":
        # Forward-stooped torso over floor, feet planted.
        local = {
            "head": (0.55, 0.0, 0.18),
            "left_shoulder": (0.35, 0.18, 0.12),
            "right_shoulder": (0.35, -0.18, 0.12),
            "torso": (0.18, 0.0, 0.05),
            "left_hip": (-0.05, 0.14, -0.05),
            "right_hip": (-0.05, -0.14, -0.05),
            "left_knee": (0.05, 0.12, -0.45),
            "right_knee": (0.05, -0.12, -0.45),
            "left_ankle": (-0.05, 0.10, -0.88),
            "right_ankle": (-0.05, -0.10, -0.88),
        }
    else:
        # Standing upright: root at hip height az (~1.27 m).
        local = {
            "head": (0.0, 0.0, 0.48),
            "left_shoulder": (0.0, 0.18, 0.22),
            "right_shoulder": (0.0, -0.18, 0.22),
            "torso": (0.0, 0.0, 0.05),
            "left_hip": (0.0, 0.14, -0.30),
            "right_hip": (0.0, -0.14, -0.30),
            "left_knee": (0.0, 0.12, -0.76),
            "right_knee": (0.0, -0.12, -0.76),
            "left_ankle": (0.0, 0.10, -1.17),
            "right_ankle": (0.0, -0.10, -1.17),
        }

    return {name: to_world(*coords) for name, coords in local.items()}


def project_point(
    point: Tuple[float, float, float],
    origin: Tuple[float, float, float],
    forward: Tuple[float, float, float],
    left: Tuple[float, float, float],
    up: Tuple[float, float, float],
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float]]:
    """Project a 3D world point to pixel coordinates (u, v), or None if behind camera."""
    dx = point[0] - origin[0]
    dy = point[1] - origin[1]
    dz = point[2] - origin[2]
    depth = dx * forward[0] + dy * forward[1] + dz * forward[2]
    if depth <= intrinsics.near_m:
        return None
    lat_left = dx * left[0] + dy * left[1] + dz * left[2]
    vert_up = dx * up[0] + dy * up[1] + dz * up[2]
    u = (intrinsics.width / 2.0) - intrinsics.fx * (lat_left / depth)
    v = (intrinsics.height / 2.0) - intrinsics.fy * (vert_up / depth)
    return (u, v)


def _segment_intersects_aabb(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    box: ObstacleAABB,
    eps: float = 1e-6,
) -> bool:
    """Slab test for strict interior intersection of segment p0->p1 with an AABB.

    Ignores endpoint grazing within 2% of the target end so supporting furniture
    directly underneath the avatar does not falsely count as occluding the torso.
    """
    t_min, t_max = 0.0, 0.98
    bounds = ((box.xmin, box.xmax), (box.ymin, box.ymax), (box.zmin, box.zmax))
    for i in range(3):
        d = p1[i] - p0[i]
        bmin, bmax = bounds[i]
        if abs(d) < eps:
            if p0[i] < bmin or p0[i] > bmax:
                return False
        else:
            t1 = (bmin - p0[i]) / d
            t2 = (bmax - p0[i]) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return t_max >= 0.0 and t_min <= 0.98


def validate_visibility(
    *,
    robot_pose: Tuple[float, float, float, float],
    avatar_pose: Optional[Tuple[float, float, float, float]],
    posture: str,
    expect_empty: bool = False,
    obstacles: Sequence[ObstacleAABB] = (),
    intrinsics: CameraIntrinsics = CameraIntrinsics(),
    min_distance_m: float = MIN_CAMERA_DISTANCE_M,
    max_distance_m: float = MAX_CAMERA_DISTANCE_M,
    min_visible_fraction: float = MIN_VISIBLE_BODY_FRACTION,
) -> VisibilityReport:
    """Validate Stage 1 visibility requirements from pure simulator geometry."""
    origin, forward, left, up = camera_frame_from_robot(robot_pose, intrinsics)

    if expect_empty:
        if avatar_pose is None:
            return VisibilityReport(
                ok=True,
                reasons=(),
                avatar_present=False,
                camera_origin=origin,
                camera_distance_m=None,
                visible_body_fraction=0.0,
                torso_in_frame=False,
                torso_unobstructed=True,
                occluder=None,
                projected_points={},
            )
        # Avatar exists in scene during empty control: verify it is completely outside frustum.
        pts = body_keypoints_world(posture, avatar_pose)
        projected = {
            k: project_point(p, origin, forward, left, up, intrinsics)
            for k, p in pts.items()
        }
        in_frame = [
            k for k, uv in projected.items()
            if uv is not None and 0.0 <= uv[0] <= intrinsics.width and 0.0 <= uv[1] <= intrinsics.height
        ]
        if in_frame:
            return VisibilityReport(
                ok=False,
                reasons=("empty_scene_not_empty",),
                avatar_present=True,
                camera_origin=origin,
                camera_distance_m=math.dist(origin, pts["torso"]),
                visible_body_fraction=len(in_frame) / float(len(pts)),
                torso_in_frame="torso" in in_frame,
                torso_unobstructed=True,
                occluder=None,
                projected_points=projected,
            )
        return VisibilityReport(
            ok=True,
            reasons=(),
            avatar_present=False,
            camera_origin=origin,
            camera_distance_m=None,
            visible_body_fraction=0.0,
            torso_in_frame=False,
            torso_unobstructed=True,
            occluder=None,
            projected_points=projected,
        )

    if avatar_pose is None:
        return VisibilityReport(
            ok=False,
            reasons=("avatar_missing",),
            avatar_present=False,
            camera_origin=origin,
            camera_distance_m=None,
            visible_body_fraction=0.0,
            torso_in_frame=False,
            torso_unobstructed=False,
            occluder=None,
            projected_points={},
        )

    pts = body_keypoints_world(posture, avatar_pose)
    torso = pts["torso"]
    distance = math.dist(origin, torso)
    projected: Dict[str, Optional[Tuple[float, float]]] = {}
    in_frame_count = 0
    for name, pt in pts.items():
        uv = project_point(pt, origin, forward, left, up, intrinsics)
        projected[name] = uv
        if uv is not None and 0.0 <= uv[0] <= intrinsics.width and 0.0 <= uv[1] <= intrinsics.height:
            in_frame_count += 1

    visible_fraction = in_frame_count / float(len(pts))
    torso_uv = projected["torso"]
    torso_in_frame = (
        torso_uv is not None
        and 0.0 <= torso_uv[0] <= intrinsics.width
        and 0.0 <= torso_uv[1] <= intrinsics.height
    )

    occluder: Optional[str] = None
    for box in obstacles:
        if _segment_intersects_aabb(origin, torso, box):
            occluder = box.name
            break

    reasons: List[str] = []
    if not (min_distance_m <= distance <= max_distance_m):
        reasons.append(
            f"distance_out_of_range({distance:.2f}m not in [{min_distance_m:.1f}, {max_distance_m:.1f}])"
        )
    if visible_fraction < min_visible_fraction:
        reasons.append(
            f"insufficient_body_in_frame({visible_fraction:.2f} < {min_visible_fraction:.2f})"
        )
    if not torso_in_frame:
        reasons.append("torso_out_of_frame")
    if occluder is not None:
        reasons.append(f"torso_obstructed({occluder})")

    return VisibilityReport(
        ok=len(reasons) == 0,
        reasons=tuple(reasons),
        avatar_present=True,
        camera_origin=origin,
        camera_distance_m=distance,
        visible_body_fraction=visible_fraction,
        torso_in_frame=torso_in_frame,
        torso_unobstructed=(occluder is None),
        occluder=occluder,
        projected_points=projected,
    )
