"""Stage 1 pose verification catalog and placement geometry for threerooms.

All pose classifications are verified directly against sibling
`webots-shadow/worlds/avatar/controllers/human_walker/human_walker.py`,
`sitting.py`, `lying.py`, and `worlds/piso/threerooms-piso-living-person.wbt`.

Contract rules enforced here:
- Native `human_walker` supports ONLY:
  * `standing` (default / `teleport` / `stand`)
  * `seated` via `sit(seat)` on `Sofa` (`SOFA_0`) or `Chair` (`CHAIR_0`..`CHAIR_2`)
  * `lying` via `lie(bed)` on `Bed` (`BED_1`)
- All floor-lying (`prone_floor`, `supine_floor`, `lateral_floor`, `brief_floor`),
  sofa-lying (`lying_sofa`), stooping (`bending`), and absent-avatar (`empty`)
  conditions are NOT natively supported by `human_walker` and require an explicit
  supervised fixture placement in a private world copy, clearly flagged as
  `fixture_placement=True`.
- Renaming or aliasing a bed pose to simulate a floor pose is explicitly forbidden.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Tuple


# Pinned furniture geometry in `worlds/piso/threerooms-piso-living-person.wbt`
# (webots-shadow commit 1917f85). Coordinates are world frame, metres, +Z up.
WORLD_FURNITURE: Dict[str, dict] = {
    "BED_1": {
        "type": "Bed",
        "translation": (-5.18246, 12.3911, 0.0),
        "yaw": -math.pi / 2.0,
        "support_z": 0.66,
        # Approximate AABB (xmin, xmax, ymin, ymax, zmin, zmax) for geometric visibility.
        "aabb": (-6.06, -4.30, 11.35, 13.45, 0.0, 0.66),
        "stand_point": (-3.50, 12.44),
    },
    "SOFA_0": {
        "type": "Sofa",
        "translation": (-3.52838, 1.82975, 0.0),
        "yaw": 0.0,
        "support_z": 0.45,
        "aabb": (-4.05, -3.03, 0.78, 2.88, 0.0, 0.85),
        "stand_point": (-2.50, 1.83),
    },
    "CHAIR_0": {
        "type": "Chair",
        "translation": (-6.385, 2.272, 0.0),
        "yaw": 0.0,
        "support_z": 0.50,
        "aabb": (-6.65, -6.12, 2.00, 2.54, 0.0, 0.90),
        "stand_point": (-7.20, 3.00),
    },
    "ARMCHAIR_0": {
        "type": "Armchair",
        "translation": (-2.48949, 3.50519, 0.0),
        "yaw": -0.9707953071795865,
        "support_z": 0.45,
        "aabb": (-2.95, -2.03, 3.05, 3.96, 0.0, 0.85),
    },
    "TV_STAND_0": {
        "type": "Table",
        "translation": (-0.50, 2.00, 0.0),
        "yaw": 0.0,
        "support_z": 0.50,
        "aabb": (-0.80, -0.20, 1.25, 2.75, 0.0, 0.55),
    },
}

# Allowed Stage 1 view yaw offsets (degrees) relative to each pose's nominal camera view.
VALID_YAW_DEGS = (-15, 0, 15)

# Nominal ZED camera mount yaw inside Shadow.proto (`rotation 0 0 1 1.57`).
ZED_MOUNT_YAW_RAD = 1.57
# Target camera-to-avatar nominal distance (within Stage 1 contract [2.0, 4.0] m).
NOMINAL_CAMERA_DISTANCE_M = 2.80
# Upright hip height in threerooms-piso-living-person.wbt (`DEF PERSON_0 Pedestrian`).
UPRIGHT_ROOT_Z = 1.27


class PlacementError(ValueError):
    """Raised when a Stage 1 placement is unsupported, invalid, or violates contract rules."""


@dataclass(frozen=True)
class PoseSpec:
    """Frozen specification for one Stage 1 condition pose."""

    pose: str
    support_mode: str            # "native_behaviour" or "supervised_fixture"
    fixture_placement: bool      # True iff supervised fixture fallback is required
    support_label: str           # "floor", "furniture", or "none"
    target_posture: str          # semantic truth posture label
    view_strategy: str           # "camera_orbit" (fixed furniture) or "avatar_yaw" (open floor)
    native_command: Optional[str]
    target_def: Optional[str]
    avatar_xy: Tuple[float, float]
    avatar_z: float
    avatar_yaw_rad: float
    camera_nominal_xy: Tuple[float, float]
    hold_duration_ms: Optional[int]  # 400 ms for brief_floor; None means hold to trial end
    reason: str                  # verified rationale against human_walker


@dataclass(frozen=True)
class ResolvedPlacement:
    """Concrete world-frame avatar and stationary-robot placement for a single trial."""

    spec: PoseSpec
    yaw_deg: int
    avatar_present: bool
    avatar_start_xy: Tuple[float, float]
    avatar_start_yaw_rad: float
    avatar_target_pose: Tuple[float, float, float, float]  # (x, y, z, yaw_rad)
    robot_pose: Tuple[float, float, float, float]          # (x, y, z, robot_yaw_rad)
    support_label: str
    support_z: float
    fixture_placement: bool
    placement_method: str
    target_def: Optional[str]


def _robot_yaw_looking_at(robot_xy: Tuple[float, float], target_xy: Tuple[float, float]) -> float:
    """Return Shadow robot yaw so its ZED camera (+Y robot forward) points at target_xy."""
    cam_yaw = math.atan2(target_xy[1] - robot_xy[1], target_xy[0] - robot_xy[0])
    return _wrap_angle(cam_yaw - ZED_MOUNT_YAW_RAD)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


# Verified Stage 1 pose catalog covering every pose in docs/experiments/attentive-robot/scenarios/stage1.json.
POSE_CATALOG: Dict[str, PoseSpec] = {
    "lying_bed": PoseSpec(
        pose="lying_bed",
        support_mode="native_behaviour",
        fixture_placement=False,
        support_label="furniture",
        target_posture="lying",
        view_strategy="camera_orbit",
        native_command="lie",
        target_def="BED_1",
        # Avatar stands beside BED_1 and lies natively on BED_1 (top z=0.66, hip z=0.80).
        avatar_xy=(-4.73, 12.44),
        avatar_z=0.80,
        avatar_yaw_rad=-math.pi / 2.0,
        # Camera placed east/south-east of BED_1 at ~2.8 m with unobstructed bedroom sightline.
        camera_nominal_xy=(-2.35, 11.10),
        hold_duration_ms=None,
        reason="Natively supported by human_walker `lie` on DEF BED_1 (type Bed in lying.BEDS).",
    ),
    "sitting": PoseSpec(
        pose="sitting",
        support_mode="native_behaviour",
        fixture_placement=False,
        support_label="furniture",
        target_posture="seated",
        view_strategy="camera_orbit",
        native_command="sit",
        target_def="SOFA_0",
        # Seated on front of SOFA_0 (standing point (-2.50, 1.83), seated root ~(-3.31, 1.83)).
        avatar_xy=(-3.31, 1.83),
        avatar_z=0.84,
        avatar_yaw_rad=0.0,
        # Camera in open living room east of SOFA_0 at ~2.8 m.
        camera_nominal_xy=(-0.51, 1.83),
        hold_duration_ms=None,
        reason="Natively supported by human_walker `sit` on DEF SOFA_0 (type Sofa in sitting.SEATS).",
    ),
    "lying_sofa": PoseSpec(
        pose="lying_sofa",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="furniture",
        target_posture="lying_sofa",
        view_strategy="camera_orbit",
        native_command=None,
        target_def="SOFA_0",
        avatar_xy=(-3.48, 1.83),
        avatar_z=0.58,
        avatar_yaw_rad=math.pi / 2.0,
        camera_nominal_xy=(-0.68, 1.83),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker: `_cmd_lie` only accepts BEDS={'Bed'} and rejects "
            "SOFA_0 (type Sofa). Requires explicit supervised fixture placement on SOFA_0."
        ),
    ),
    "prone_floor": PoseSpec(
        pose="prone_floor",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="floor",
        target_posture="prone_floor",
        view_strategy="avatar_yaw",
        native_command=None,
        target_def=None,
        # Open living-room clear floor away from sofa, armchair, desk and TV stand.
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.18,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker: no floor-lying command exists (`_cmd_lie` requires Bed "
            "and Pedestrian PROTO has no roll/floor-lying kinematics). Requires explicit "
            "supervised fixture placement on clear floor; bed poses are never aliased as floor."
        ),
    ),
    "supine_floor": PoseSpec(
        pose="supine_floor",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="floor",
        target_posture="supine_floor",
        view_strategy="avatar_yaw",
        native_command=None,
        target_def=None,
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.18,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker: no supine floor-lying command exists. Requires "
            "explicit supervised fixture placement on clear floor; never alias BED_1."
        ),
    ),
    "lateral_floor": PoseSpec(
        pose="lateral_floor",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="floor",
        target_posture="lateral_floor",
        view_strategy="avatar_yaw",
        native_command=None,
        target_def=None,
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.22,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker: Pedestrian rotation helper only supports yaw+pitch "
            "(no roll / lateral floor lying). Requires explicit supervised fixture placement."
        ),
    ),
    "brief_floor": PoseSpec(
        pose="brief_floor",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="floor",
        target_posture="brief_floor",
        view_strategy="avatar_yaw",
        native_command=None,
        target_def=None,
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.18,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=400,
        reason=(
            "Unsupported by human_walker: requires 400 ms floor pose then immediate return to "
            "upright; no floor-lying transition exists in human_walker."
        ),
    ),
    "bending": PoseSpec(
        pose="bending",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="floor",
        target_posture="bending",
        view_strategy="avatar_yaw",
        native_command=None,
        target_def=None,
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.95,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker: no trunk-bend or stooping command exists (root pitch "
            "is internal to sitting/lying only). Requires explicit supervised fixture placement."
        ),
    ),
    "empty": PoseSpec(
        pose="empty",
        support_mode="supervised_fixture",
        fixture_placement=True,
        support_label="none",
        target_posture="empty",
        view_strategy="camera_orbit",
        native_command=None,
        target_def=None,
        # Focus point on open living-room floor; no avatar is placed in scene.
        avatar_xy=(-1.80, 0.20),
        avatar_z=0.0,
        avatar_yaw_rad=0.0,
        camera_nominal_xy=(-1.80, -2.60),
        hold_duration_ms=None,
        reason=(
            "Unsupported by human_walker alone: threerooms-piso-living-person.wbt always spawns "
            "DEF PERSON_0 and human_walker has no hide/remove command. Use private empty world "
            "copy (threerooms-piso-living.wbt) or explicit supervised off-scene placement."
        ),
    ),
}


def get_pose_spec(pose: str) -> PoseSpec:
    """Return the verified PoseSpec for a Stage 1 pose name, or raise PlacementError."""
    if pose not in POSE_CATALOG:
        raise PlacementError(
            f"Unknown Stage 1 pose {pose!r}; expected one of {sorted(POSE_CATALOG)}"
        )
    return POSE_CATALOG[pose]


def verify_pose_support_matrix() -> List[dict]:
    """Return a serializable verification table for all Stage 1 poses."""
    rows = []
    for pose_name in sorted(POSE_CATALOG):
        spec = POSE_CATALOG[pose_name]
        rows.append(
            {
                "pose": spec.pose,
                "support_mode": spec.support_mode,
                "fixture_placement": spec.fixture_placement,
                "support_label": spec.support_label,
                "view_strategy": spec.view_strategy,
                "native_command": spec.native_command,
                "target_def": spec.target_def,
                "hold_duration_ms": spec.hold_duration_ms,
                "reason": spec.reason,
            }
        )
    return rows


def resolve_placement(
    pose: str,
    yaw_deg: int,
    *,
    allow_fixture_fallback: bool = True,
    target_def_override: Optional[str] = None,
    available_defs: Optional[Iterable[str]] = None,
) -> ResolvedPlacement:
    """Resolve and validate concrete world placement for a Stage 1 trial.

    Enforces:
    - Frozen yaw offsets (-15, 0, +15 deg).
    - Explicit opt-in for supervised fixture fallback (`allow_fixture_fallback=True`).
    - Explicit ban on renaming/aliasing a bed node to simulate a floor pose.
    - Presence of required furniture DEFs when `available_defs` is provided.
    - Camera orbit around fixed furniture so the avatar never slides off its support.
    """
    spec = get_pose_spec(pose)
    if yaw_deg not in VALID_YAW_DEGS:
        raise PlacementError(
            f"Invalid view yaw_deg={yaw_deg!r}; Stage 1 requires one of {VALID_YAW_DEGS}"
        )
    if spec.fixture_placement and not allow_fixture_fallback:
        raise PlacementError(
            f"Pose {pose!r} is unsupported by native human_walker and fixture fallback is disabled: "
            f"{spec.reason}"
        )

    target_def = target_def_override if target_def_override is not None else spec.target_def

    # Explicitly forbid aliasing a bed (or any furniture DEF) to simulate a floor pose.
    if spec.support_label == "floor" and target_def is not None:
        raise PlacementError(
            f"Forbidden placement: floor pose {pose!r} cannot target furniture node {target_def!r} "
            "(never rename a bed or furniture pose to simulate a floor pose)"
        )

    # Validate target DEF existence and type for furniture poses.
    if target_def is not None:
        if available_defs is not None and target_def not in set(available_defs):
            raise PlacementError(
                f"Required world node DEF {target_def!r} for pose {pose!r} is missing from world"
            )
        if spec.support_mode == "native_behaviour":
            furn = WORLD_FURNITURE.get(target_def)
            if furn is None:
                raise PlacementError(
                    f"Unknown furniture DEF {target_def!r} for native pose {pose!r}"
                )
            if spec.native_command == "lie" and furn["type"] != "Bed":
                raise PlacementError(
                    f"Native `lie` only supports Bed nodes, not {target_def!r} ({furn['type']})"
                )
            if spec.native_command == "sit" and furn["type"] not in ("Sofa", "Chair"):
                raise PlacementError(
                    f"Native `sit` only supports Sofa/Chair nodes, not {target_def!r} ({furn['type']})"
                )

    yaw_rad = math.radians(yaw_deg)
    ax, ay = spec.avatar_xy
    cx0, cy0 = spec.camera_nominal_xy

    if spec.view_strategy == "camera_orbit":
        # Rotate camera/robot around fixed furniture/scene center by yaw_deg so avatar stays on support.
        dx, dy = cx0 - ax, cy0 - ay
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        rx = ax + c * dx - s * dy
        ry = ay + s * dx + c * dy
        avatar_yaw = spec.avatar_yaw_rad
    else:
        # Open-floor pose: keep Shadow fixed at nominal viewpoint and rotate avatar in place.
        rx, ry = cx0, cy0
        avatar_yaw = _wrap_angle(spec.avatar_yaw_rad + yaw_rad)

    robot_yaw = _robot_yaw_looking_at((rx, ry), (ax, ay))

    # Determine upright starting point (0..5s) before onset transition.
    if spec.target_def and spec.target_def in WORLD_FURNITURE and "stand_point" in WORLD_FURNITURE[spec.target_def]:
        start_xy = WORLD_FURNITURE[spec.target_def]["stand_point"]
    else:
        start_xy = (ax, ay)

    support_z = 0.0
    if spec.target_def and spec.target_def in WORLD_FURNITURE:
        support_z = float(WORLD_FURNITURE[spec.target_def]["support_z"])

    return ResolvedPlacement(
        spec=spec,
        yaw_deg=yaw_deg,
        avatar_present=(pose != "empty"),
        avatar_start_xy=(float(start_xy[0]), float(start_xy[1])),
        avatar_start_yaw_rad=float(avatar_yaw),
        avatar_target_pose=(float(ax), float(ay), float(spec.avatar_z), float(avatar_yaw)),
        robot_pose=(float(rx), float(ry), 0.028, float(robot_yaw)),
        support_label=spec.support_label,
        support_z=support_z,
        fixture_placement=spec.fixture_placement,
        placement_method=spec.support_mode,
        target_def=target_def,
    )
