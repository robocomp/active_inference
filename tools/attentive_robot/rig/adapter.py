"""Isolated Webots Stage 1 trial adapter, preflight checker, and cleanup manager.

Strictly isolated:
- Never launches Webots, never invokes robot commands, never starts external services.
- Never exposes scenario names, expected intents, or truth poses to Shadow.
- Uses fresh private directories (0700), opaque session/trial tokens, exclusive lease
  locks, and owned-process-only cleanup.
- Emits private `truth.jsonl`, `metadata.json`, placeholder `observations.jsonl` /
  `actions.jsonl` / `rejects.jsonl`, and session `manifest.json` with SHA-256 hashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .poses import (
    PlacementError,
    ResolvedPlacement,
    UPRIGHT_ROOT_Z,
    WORLD_FURNITURE,
    resolve_placement,
)
from .protocol import (
    ClockDiscontinuityError,
    ClockPairer,
    HEARTBEAT_INTERVAL_MS,
    HeartbeatError,
    InterruptedMissionError,
    MAX_CLOCK_DISCONTINUITY_MS,
    MAX_HEARTBEAT_GAP_MS,
    SupervisorError,
    SupervisorProtocolError,
    SupervisorTransport,
)
from .visibility import CameraIntrinsics, ObstacleAABB, VisibilityReport, validate_visibility


DEFAULT_WEBOTS_SHADOW_ROOT = Path("/home/pbustos/robocomp/components/webots-shadow")
REPO_ROOT = Path(__file__).resolve().parents[3]

# Transition durations mirrored from webots-shadow `sitting.py` & `lying.py`.
NATIVE_TRANSITION_MS = {
    "sit": 1500,
    "lie": 5500,
}

# Stage 1 acceptance / validity thresholds.
MAX_ROBOT_DRIFT_M = 0.02
MAX_ROBOT_HEADING_DRIFT_DEG = 2.0
MAX_ONSET_ALIGNMENT_MS = 100
MIN_FREE_DISK_BYTES = 100 * 1024 * 1024  # 100 MiB


class RigError(RuntimeError):
    """Raised on session lease, configuration, or preflight failure."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_revision(repo_dir: Path) -> Optional[str]:
    if not repo_dir.exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class WorldPrerequisitesReport:
    ok: bool
    webots_shadow_root: str
    webots_shadow_revision: Optional[str]
    world_file: str
    world_sha256: Optional[str]
    empty_world_file: str
    empty_world_sha256: Optional[str]
    checks: Dict[str, bool]
    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "webots_shadow_root": self.webots_shadow_root,
            "webots_shadow_revision": self.webots_shadow_revision,
            "world_file": self.world_file,
            "world_sha256": self.world_sha256,
            "empty_world_file": self.empty_world_file,
            "empty_world_sha256": self.empty_world_sha256,
            "checks": dict(self.checks),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def check_world_prerequisites(
    webots_shadow_root: Path = DEFAULT_WEBOTS_SHADOW_ROOT,
    *,
    session_root: Optional[Path] = None,
) -> WorldPrerequisitesReport:
    """Inspect sibling read-only `webots-shadow` prerequisites without launching Webots."""
    root = Path(webots_shadow_root)
    world = root / "worlds/piso/threerooms-piso-living-person.wbt"
    empty_world = root / "worlds/piso/threerooms-piso-living.wbt"
    controller_link = root / "worlds/controllers/human_walker"
    controller_py = controller_link / "human_walker.py"
    runner_py = root / "worlds/avatar/behaviours/run_behaviour.py"
    places_toml = root / "worlds/avatar/behaviours/threerooms_living_places.toml"
    obstacles_npz = root / "worlds/avatar/behaviours/threerooms_living_obstacles.npz"
    shadow_proto = root / "protos/Shadow.proto"

    checks: Dict[str, bool] = {}
    errors: List[str] = []
    warnings: List[str] = []

    def check(name: str, condition: bool, err_msg: str) -> None:
        checks[name] = bool(condition)
        if not condition:
            errors.append(err_msg)

    check("webots_shadow_exists", root.is_dir(), f"Missing webots-shadow directory: {root}")
    check("world_file_exists", world.is_file(), f"Missing world file: {world}")
    check("empty_world_exists", empty_world.is_file(), f"Missing empty control world: {empty_world}")
    check("human_walker_controller_link", controller_py.is_file(), f"Missing controller entry: {controller_py}")
    check("run_behaviour_exists", runner_py.is_file(), f"Missing behaviour runner: {runner_py}")
    check("places_toml_exists", places_toml.is_file(), f"Missing places file: {places_toml}")
    check("obstacles_npz_exists", obstacles_npz.is_file(), f"Missing obstacles map: {obstacles_npz}")
    check("shadow_proto_exists", shadow_proto.is_file(), f"Missing Shadow.proto: {shadow_proto}")

    world_sha = _sha256_file(world) if world.is_file() else None
    empty_world_sha = _sha256_file(empty_world) if empty_world.is_file() else None

    if world.is_file():
        text = world.read_text(encoding="utf-8", errors="replace")
        has_person = "DEF PERSON_0 Pedestrian" in text
        has_controller = 'controller "human_walker"' in text
        # Verify non-empty controllerArgs (empty controllerArgs builds a rigid statue!).
        args_match = re.search(r"controllerArgs\s*\[\s*([^\]]+)\]", text)
        has_nonempty_args = bool(args_match and args_match.group(1).strip())
        has_shadow = "DEF shadow Shadow" in text
        missing_defs = [
            d for d in ("BED_1", "SOFA_0", "CHAIR_0", "DOOR_0", "DOOR_1", "DOOR_2")
            if f"DEF {d} " not in text
        ]
        check("person_node_present", has_person, "World missing `DEF PERSON_0 Pedestrian`")
        check("person_uses_human_walker", has_controller, 'World missing `controller "human_walker"`')
        check(
            "person_nonempty_controller_args",
            has_nonempty_args,
            "Pedestrian `controllerArgs` is empty (PROTO builds a rigid statue)",
        )
        check("shadow_node_present", has_shadow, "World missing `DEF shadow Shadow`")
        check(
            "required_furniture_defs_present",
            not missing_defs,
            f"World missing required DEFs: {', '.join(missing_defs)}",
        )
        if "synchronization FALSE" not in text:
            warnings.append(
                "DEF shadow uses default `synchronization TRUE`: Webots simulation time will not "
                "advance until shadow-bridge-multi-dds connects (or a private world copy sets "
                "`synchronization FALSE` for avatar-only dry checks)."
            )

    if shadow_proto.is_file():
        proto_text = shadow_proto.read_text(encoding="utf-8", errors="replace")
        has_zed = 'name "zed"' in proto_text and "fieldOfView 1.9198" in proto_text
        check("shadow_zed_camera_pinned", has_zed, "Shadow.proto missing pinned ZED camera parameters")

    if session_root is not None:
        probe = session_root if session_root.exists() else session_root.parent
        if probe.exists():
            free_bytes = shutil.disk_usage(probe).free
            check(
                "disk_headroom_ok",
                free_bytes >= MIN_FREE_DISK_BYTES,
                f"Insufficient free disk space at {probe}: {free_bytes} bytes < {MIN_FREE_DISK_BYTES}",
            )

    return WorldPrerequisitesReport(
        ok=len(errors) == 0,
        webots_shadow_root=str(root),
        webots_shadow_revision=_git_revision(root),
        world_file=str(world),
        world_sha256=world_sha,
        empty_world_file=str(empty_world),
        empty_world_sha256=empty_world_sha,
        checks=checks,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


class OwnedProcessTracker:
    """Tracks ONLY subprocesses explicitly owned by this rig and cleans them up safely."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: Dict[int, Optional[subprocess.Popen]] = {}
        self.cleaned_pids: List[int] = []

    def register(self, proc_or_pid: subprocess.Popen | int) -> int:
        with self._lock:
            if isinstance(proc_or_pid, subprocess.Popen):
                pid = int(proc_or_pid.pid)
                self._procs[pid] = proc_or_pid
            else:
                pid = int(proc_or_pid)
                self._procs[pid] = None
            return pid

    def owned_pids(self) -> List[int]:
        with self._lock:
            return sorted(self._procs.keys())

    def cleanup(self, grace_s: float = 1.0) -> Tuple[bool, List[int], List[str]]:
        """Terminate ONLY tracked owned PIDs; never signal external processes."""
        cleaned: List[int] = []
        errors: List[str] = []
        with self._lock:
            items = list(self._procs.items())
            self._procs.clear()

        for pid, proc in items:
            try:
                if proc is not None:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=grace_s)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=grace_s)
                    cleaned.append(pid)
                else:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        cleaned.append(pid)
                        continue
                    deadline = time.monotonic() + grace_s
                    while time.monotonic() < deadline:
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            break
                        time.sleep(0.02)
                    else:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    cleaned.append(pid)
            except OSError as exc:
                errors.append(f"pid {pid}: {exc}")

        self.cleaned_pids.extend(cleaned)
        return (len(errors) == 0), cleaned, errors


class IsolatedSession:
    """Private 0700 session directory with opaque tokens, lease lock, and manifest ledger."""

    def __init__(
        self,
        root_dir: Path,
        *,
        session_token: Optional[str] = None,
        dds_domain_id: int = 177,
        plan_sha256: Optional[str] = None,
    ) -> None:
        self.token = session_token or secrets.token_hex(8)
        self.root_dir = Path(root_dir).resolve()
        self.session_dir = self.root_dir / f"s1_{self.token}"
        self.trials_dir = self.session_dir / "trials"
        self.temp_db_path = self.session_dir / "private_memory.sqlite3"
        self.dds_domain_id = int(dds_domain_id)
        self.media_domain = f"stage1_media_{self.token}"
        self.plan_sha256 = plan_sha256

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.session_dir, 0o700)
        self.trials_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.trials_dir, 0o700)

        # Acquire exclusive non-blocking lease lock for this session directory.
        self._lease_path = self.session_dir / "session.lock"
        self._lease_file = self._lease_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lease_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._lease_file.close()
            raise RigError(f"Session lease already held at {self._lease_path}") from exc
        self._lease_file.seek(0)
        self._lease_file.truncate()
        self._lease_file.write(json.dumps({"session_token": self.token, "pid": os.getpid()}) + "\n")
        self._lease_file.flush()
        self.lease_released = False

        self.manifest_path = self.session_dir / "manifest.json"
        self._manifest = {
            "session_token": self.token,
            "plan_sha256": self.plan_sha256,
            "isolation": {
                "dds_domain_id": self.dds_domain_id,
                "media_domain": self.media_domain,
                "temp_db_path": str(self.temp_db_path),
                "perception_profile": {
                    "retina_humanpose": True,
                    "orientation_hz": 10,
                    "existing_recognition_authoritative": True,
                    "experimental_posture_shadow_only": True,
                    "experimental_identity_shadow_only": True,
                    "missing_dino_blocks_question": False,
                },
            },
            "attempts": [],
            "invalid_attempts": [],
        }
        self._flush_manifest()

    def record_attempt(self, entry: dict, *, valid: bool) -> None:
        self._manifest["attempts"].append(entry)
        if not valid:
            self._manifest["invalid_attempts"].append(entry)
        self._flush_manifest()

    def _flush_manifest(self) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.manifest_path)

    def release_lease(self) -> None:
        if self.lease_released:
            return
        try:
            fcntl.flock(self._lease_file.fileno(), fcntl.LOCK_UN)
        finally:
            self._lease_file.close()
            self.lease_released = True

    def __enter__(self) -> "IsolatedSession":
        return self

    def __exit__(self, *exc) -> None:
        self.release_lease()


@dataclass(frozen=True)
class RigConfig:
    warmup_ms: int = 6000
    onset_ms: int = 5000
    end_ms: int = 30000
    heartbeat_interval_ms: int = HEARTBEAT_INTERVAL_MS
    poll_step_ms: int = 200
    max_heartbeat_gap_ms: int = MAX_HEARTBEAT_GAP_MS
    max_robot_drift_m: float = MAX_ROBOT_DRIFT_M
    max_robot_heading_drift_deg: float = MAX_ROBOT_HEADING_DRIFT_DEG
    max_onset_alignment_ms: int = MAX_ONSET_ALIGNMENT_MS
    max_clock_discontinuity_ms: int = MAX_CLOCK_DISCONTINUITY_MS
    allow_fixture_fallback: bool = True
    restore_after_trial: bool = True
    webots_shadow_root: Path = DEFAULT_WEBOTS_SHADOW_ROOT
    camera_intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics)


@dataclass(frozen=True)
class TrialResult:
    plan_id: str
    trial_token: str
    trial_dir: Path
    mode: str
    valid: bool
    dry_run: bool
    cancelled: bool
    restored: bool
    cleanup_ok: bool
    fixture_placement: bool
    placement_method: str
    invalidation_reasons: Tuple[str, ...]
    onset_alignment_ms: Optional[int]
    max_heartbeat_gap_ms: int
    max_clock_discontinuity_ms: int
    robot_drift_m: float
    robot_heading_drift_deg: float
    visibility: Optional[VisibilityReport]
    metadata_path: Path
    truth_path: Path


class TrialRigAdapter:
    """Runs isolated Stage 1 trials against a supervisor transport or in dry-run mode."""

    def __init__(self, session: IsolatedSession, config: RigConfig = RigConfig()) -> None:
        self.session = session
        self.config = config
        self.processes = OwnedProcessTracker()

    def run_trial(
        self,
        trial: dict,
        *,
        supervisor: Optional[SupervisorTransport] = None,
        dry_run: bool = False,
        target_def_override: Optional[str] = None,
        obstacles: Optional[Sequence[ObstacleAABB]] = None,
        cancel_event: Optional[threading.Event] = None,
        mode: Optional[str] = None,
    ) -> TrialResult:
        """Execute one isolated Stage 1 trial (or dry-run) and write private artifacts."""
        plan_id = str(trial["id"])
        pose = str(trial["pose"])
        yaw_deg = int(trial["yaw_deg"])
        language = str(trial.get("language", "en"))

        trial_token = secrets.token_hex(8)
        trial_dir = self.session.trials_dir / trial_token
        trial_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(trial_dir, 0o700)

        truth_path = trial_dir / "truth.jsonl"
        observations_path = trial_dir / "observations.jsonl"
        actions_path = trial_dir / "actions.jsonl"
        rejects_path = trial_dir / "rejects.jsonl"
        metadata_path = trial_dir / "metadata.json"

        for empty_file in (truth_path, observations_path, actions_path, rejects_path):
            empty_file.write_text("", encoding="utf-8")
            os.chmod(empty_file, 0o600)

        truth_records: List[dict] = []

        def emit_truth(record: dict) -> None:
            truth_records.append(record)
            with truth_path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, sort_keys=True) + "\n")

        invalidation_reasons: List[str] = []
        cancelled = False
        restored = False
        restore_errors: List[str] = []
        visibility: Optional[VisibilityReport] = None
        placement: Optional[ResolvedPlacement] = None
        onset_alignment_ms: Optional[int] = None
        max_hb_gap_ms = 0
        max_clock_disc_ms = 0
        robot_start_pose: Optional[List[float]] = None
        robot_end_pose: Optional[List[float]] = None
        robot_drift_m = 0.0
        robot_heading_drift_deg = 0.0
        fixture_applied = False
        initial_avatar_for_restore: Optional[Tuple[float, float, float]] = None

        world_prereqs = check_world_prerequisites(
            self.config.webots_shadow_root, session_root=self.session.session_dir
        )

        # 1. Inspect available world DEFs when connected to a supervisor.
        available_defs: Optional[Iterable[str]] = None
        if not dry_run:
            if supervisor is None:
                raise RigError("Non-dry-run trial requires a supervisor transport")
            probe_defs = sorted(set(WORLD_FURNITURE.keys()) | {"shadow"})
            if target_def_override:
                probe_defs = sorted(set(probe_defs) | {target_def_override})
            try:
                where_reply = supervisor.where(*probe_defs)
                if not where_reply.get("ok"):
                    err = str(where_reply.get("error", "supervisor unavailable"))
                    if "simulation did not step" in err or "heartbeat" in err:
                        invalidation_reasons.append(f"absent_heartbeat: {err}")
                    else:
                        invalidation_reasons.append(f"supervisor_error: {err}")
                else:
                    nodes = where_reply.get("nodes", {})
                    available_defs = [k for k, v in nodes.items() if v is not None]
            except SupervisorError as exc:
                invalidation_reasons.append(f"absent_heartbeat: {exc}")

        # 2. Resolve and validate placement against frozen Stage 1 pose catalog.
        if not invalidation_reasons:
            try:
                placement = resolve_placement(
                    pose,
                    yaw_deg,
                    allow_fixture_fallback=self.config.allow_fixture_fallback,
                    target_def_override=target_def_override,
                    available_defs=available_defs,
                )
            except PlacementError as exc:
                invalidation_reasons.append(f"invalid_placement: {exc}")
                emit_truth({"kind": "placement_rejected", "error": str(exc)})

        # 3. Validate geometric visibility BEFORE touching perception.
        if placement is not None and not invalidation_reasons:
            scene_obstacles = (
                list(obstacles)
                if obstacles is not None
                else list(getattr(supervisor, "obstacles", ()))
            )
            avatar_pose_for_vis = (
                None if not placement.avatar_present else placement.avatar_target_pose
            )
            visibility = validate_visibility(
                robot_pose=placement.robot_pose,
                avatar_pose=avatar_pose_for_vis,
                posture=placement.spec.target_posture,
                expect_empty=(not placement.avatar_present),
                obstacles=scene_obstacles,
                intrinsics=self.config.camera_intrinsics,
            )
            emit_truth(
                {
                    "kind": "visibility",
                    "placement_method": placement.placement_method,
                    "fixture_placement": placement.fixture_placement,
                    "visibility": visibility.to_dict(),
                }
            )
            if not visibility.ok:
                invalidation_reasons.append(
                    "visibility_failed: " + "; ".join(visibility.reasons)
                )

        resolved_mode = mode or (
            "dry_run"
            if dry_run
            else ("fixture" if (placement and placement.fixture_placement) else "live")
        )

        # 4. Dry-run short-circuit (zero simulator commands, zero processes launched).
        if dry_run:
            emit_truth(
                {
                    "kind": "dry_run_plan",
                    "pose_method": placement.placement_method if placement else None,
                    "fixture_placement": placement.fixture_placement if placement else False,
                    "robot_pose": list(placement.robot_pose) if placement else None,
                    "avatar_target_pose": list(placement.avatar_target_pose) if placement else None,
                    "support": placement.support_label if placement else None,
                    "warmup_ms": self.config.warmup_ms,
                    "onset_ms": self.config.onset_ms,
                    "end_ms": self.config.end_ms,
                }
            )
            cleanup_ok, cleaned_pids, cleanup_errs = self.processes.cleanup()
            return self._finalize_trial(
                plan_id=plan_id,
                trial_token=trial_token,
                trial_dir=trial_dir,
                mode=resolved_mode,
                pose=pose,
                yaw_deg=yaw_deg,
                language=language,
                placement=placement,
                visibility=visibility,
                world_prereqs=world_prereqs,
                dry_run=True,
                cancelled=False,
                restored=False,
                cleanup_info={
                    "dry_run": True,
                    "cleanup_ok": cleanup_ok and not cleanup_errs,
                    "owned_pids_cleaned": cleaned_pids,
                    "errors": cleanup_errs,
                },
                invalidation_reasons=invalidation_reasons,
                onset_alignment_ms=None,
                max_hb_gap_ms=0,
                max_clock_disc_ms=0,
                robot_start_pose=list(placement.robot_pose) if placement else None,
                robot_end_pose=list(placement.robot_pose) if placement else None,
                robot_drift_m=0.0,
                robot_heading_drift_deg=0.0,
                metadata_path=metadata_path,
                truth_path=truth_path,
                observations_path=observations_path,
                actions_path=actions_path,
                rejects_path=rejects_path,
            )

        # 5. Live / FakeSupervisor execution with guaranteed restore & cleanup.
        assert supervisor is not None
        pairer = ClockPairer(
            epoch_ms_fn=supervisor.host_epoch_ms,
            mono_ms_fn=supervisor.host_mono_ms,
            max_discontinuity_ms=self.config.max_clock_discontinuity_ms,
        )

        if placement is not None and not invalidation_reasons:
            try:
                expected_command: Optional[int] = None
                last_hb_mono_ms: Optional[int] = None
                hb_seq = 0

                def check_cancel() -> None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise KeyboardInterrupt("trial cancelled via cancel_event")

                def read_robot_pose() -> List[float]:
                    rp = supervisor.robot_pose()
                    if rp.get("ok") and "pose" in rp:
                        return [float(v) for v in rp["pose"]]
                    wh = supervisor.where("shadow")
                    if wh.get("ok") and wh.get("nodes", {}).get("shadow"):
                        p = wh["nodes"]["shadow"]["pose"]
                        return [float(p[0]), float(p[1]), 0.028, float(p[2])]
                    return list(placement.robot_pose)

                def heartbeat(reason: str, *, verify_command: bool = True) -> Tuple[dict, dict]:
                    nonlocal last_hb_mono_ms, max_hb_gap_ms, hb_seq
                    check_cancel()
                    ping_rep = supervisor.ping()
                    if not ping_rep.get("ok"):
                        raise HeartbeatError(
                            f"absent_heartbeat: ping failed ({ping_rep.get('error', 'unknown')})"
                        )
                    st = supervisor.state()
                    if not st.get("ok"):
                        raise HeartbeatError(
                            f"absent_heartbeat: state failed ({st.get('error', 'unknown')})"
                        )
                    if verify_command and expected_command is not None:
                        if st.get("command") != expected_command:
                            raise InterruptedMissionError(
                                f"interrupted_mission: expected command={expected_command}, "
                                f"observed command={st.get('command')}"
                            )
                    pair = pairer.record(float(st["time"]), reason)
                    if last_hb_mono_ms is not None:
                        gap = pair.host_mono_ms - last_hb_mono_ms
                        if gap > max_hb_gap_ms:
                            max_hb_gap_ms = gap
                        if gap > self.config.max_heartbeat_gap_ms:
                            raise HeartbeatError(
                                f"absent_heartbeat: supervisor heartbeat gap {gap} ms > "
                                f"{self.config.max_heartbeat_gap_ms} ms"
                            )
                    last_hb_mono_ms = pair.host_mono_ms
                    hb_seq += 1
                    record = {
                        "kind": "heartbeat" if reason == "heartbeat" else "transition",
                        "reason": reason,
                        "heartbeat_seq": hb_seq,
                        "trial_ms": pair.trial_ms,
                        "clock_pair": pair.to_dict(),
                        "avatar_pose": list(st["pose"]),
                        "root_z": float(st.get("root_z", UPRIGHT_ROOT_Z)),
                        "posture": str(st["posture"]),
                        "support": str(st.get("support", placement.support_label)),
                        "visible": bool(st.get("visible", placement.avatar_present)),
                        "command_seq": st.get("command"),
                        "fixture_placement": bool(
                            fixture_applied or st.get("fixture_active", False)
                        ),
                    }
                    emit_truth(record)
                    if pair.discontinuity_ms > self.config.max_clock_discontinuity_ms:
                        raise ClockDiscontinuityError(
                            f"clock_discontinuity: {pair.discontinuity_ms} ms > "
                            f"{self.config.max_clock_discontinuity_ms} ms"
                        )
                    return st, record

                # Initial liveness check & stationary robot placement.
                initial_state = supervisor.state()
                if not initial_state.get("ok"):
                    raise HeartbeatError(
                        f"absent_heartbeat: initial state failed ({initial_state.get('error')})"
                    )
                initial_avatar_for_restore = tuple(float(v) for v in initial_state["pose"])

                # Position robot at planned stationary viewpoint if supervisor supports it.
                srp = supervisor.set_robot_pose(*placement.robot_pose)
                if not srp.get("ok") and "unknown command" not in str(srp.get("error", "")):
                    raise PlacementError(f"failed to place robot: {srp.get('error')}")
                robot_start_pose = read_robot_pose()

                # Put avatar into clean baseline state BEFORE warm-up.
                if not placement.avatar_present:
                    fp = supervisor.fixture_pose(
                        pose="empty",
                        x=placement.avatar_target_pose[0],
                        y=placement.avatar_target_pose[1],
                        z=placement.avatar_target_pose[2],
                        yaw=placement.avatar_target_pose[3],
                        support="none",
                        visible=False,
                    )
                    if not fp.get("ok"):
                        raise PlacementError(
                            f"empty fixture setup refused by supervisor: {fp.get('error')}"
                        )
                    fixture_applied = True
                    expected_command = int(supervisor.state().get("command", 0))
                else:
                    # Teleport first (so seated/lying avatar returns upright), then restore chairs.
                    tp = supervisor.teleport(
                        placement.avatar_start_xy[0],
                        placement.avatar_start_xy[1],
                        theta=placement.avatar_start_yaw_rad,
                    )
                    if not tp.get("ok"):
                        raise PlacementError(f"baseline teleport refused: {tp.get('error')}")
                    rs = supervisor.restore()
                    if not rs.get("ok"):
                        raise PlacementError(f"baseline restore refused: {rs.get('error')}")
                    expected_command = int(rs["command"])

                # Establish monotonic time zero AFTER warm-up so warm-up timestamps are negative.
                warmup_start_mono = supervisor.host_mono_ms()
                pairer.set_time_zero(warmup_start_mono + self.config.warmup_ms)
                heartbeat("warmup_start")

                # Prepare native transition lead-time if needed.
                native_cmd = placement.spec.native_command
                native_started = False
                onset_verified = False
                brief_returned = False
                native_trigger_trial_ms: Optional[int] = None
                if native_cmd is not None:
                    lead_ms = NATIVE_TRANSITION_MS[native_cmd]
                    native_trigger_trial_ms = max(
                        -self.config.warmup_ms, self.config.onset_ms - lead_ms
                    )

                def maybe_start_native(current_trial_ms: int) -> None:
                    nonlocal native_started, expected_command
                    if native_cmd is None or native_started:
                        return
                    if native_trigger_trial_ms is not None and current_trial_ms >= native_trigger_trial_ms:
                        if native_cmd == "lie":
                            rep = supervisor.lie(placement.target_def or "")
                        elif native_cmd == "sit":
                            rep = supervisor.sit(placement.target_def or "")
                        else:
                            raise PlacementError(f"unsupported native command {native_cmd!r}")
                        if not rep.get("ok"):
                            raise PlacementError(
                                f"native {native_cmd}({placement.target_def!r}) rejected: "
                                f"{rep.get('error')}"
                            )
                        expected_command = int(rep["command"])
                        native_started = True
                        heartbeat(f"native_{native_cmd}_started")

                # Main deterministic polling loop from -warmup_ms to end_ms.
                last_scheduled_hb_trial_ms = -self.config.warmup_ms
                started_t0_logged = False
                while True:
                    check_cancel()
                    current_trial_ms = supervisor.host_mono_ms() - int(pairer.t0_mono_ms)

                    if not started_t0_logged and current_trial_ms >= 0:
                        started_t0_logged = True
                        heartbeat("trial_start")
                        last_scheduled_hb_trial_ms = current_trial_ms

                    maybe_start_native(current_trial_ms)

                    # Trigger supervised fixture onset at onset_ms (5000 ms).
                    if (
                        not onset_verified
                        and placement.fixture_placement
                        and placement.avatar_present
                        and current_trial_ms >= self.config.onset_ms
                    ):
                        ax, ay, az, ayaw = placement.avatar_target_pose
                        fp = supervisor.fixture_pose(
                            pose=placement.spec.target_posture,
                            x=ax,
                            y=ay,
                            z=az,
                            yaw=ayaw,
                            support=placement.support_label,
                            visible=True,
                        )
                        if not fp.get("ok"):
                            raise PlacementError(
                                f"supervised fixture placement rejected: {fp.get('error')}"
                            )
                        fixture_applied = True
                        onset_verified = True
                        st, rec = heartbeat("onset")
                        onset_alignment_ms = abs(int(rec["trial_ms"]) - self.config.onset_ms)
                        last_scheduled_hb_trial_ms = int(rec["trial_ms"])

                    # Brief floor pose: return upright after 400 ms hold.
                    if (
                        onset_verified
                        and not brief_returned
                        and placement.spec.hold_duration_ms is not None
                        and current_trial_ms >= self.config.onset_ms + placement.spec.hold_duration_ms
                    ):
                        tp = supervisor.teleport(
                            placement.avatar_start_xy[0],
                            placement.avatar_start_xy[1],
                            theta=placement.avatar_start_yaw_rad,
                        )
                        if not tp.get("ok"):
                            raise PlacementError(f"brief_floor return upright failed: {tp.get('error')}")
                        expected_command = int(tp["command"])
                        brief_returned = True
                        st, rec = heartbeat("brief_floor_return_upright")
                        last_scheduled_hb_trial_ms = int(rec["trial_ms"])

                    # Native posture onset verification.
                    if native_cmd is not None and native_started and not onset_verified:
                        st = supervisor.state()
                        if not st.get("ok"):
                            raise HeartbeatError(
                                f"absent_heartbeat: state failed ({st.get('error')})"
                            )
                        if st.get("command") != expected_command:
                            raise InterruptedMissionError(
                                f"interrupted_mission: expected command={expected_command}, "
                                f"observed command={st.get('command')}"
                            )
                        if st.get("posture") == placement.spec.target_posture:
                            onset_verified = True
                            _, rec = heartbeat("onset")
                            onset_alignment_ms = abs(int(rec["trial_ms"]) - self.config.onset_ms)
                            last_scheduled_hb_trial_ms = int(rec["trial_ms"])

                    # Periodic >=1 Hz supervisor heartbeat.
                    if current_trial_ms - last_scheduled_hb_trial_ms >= self.config.heartbeat_interval_ms:
                        _, rec = heartbeat("heartbeat")
                        last_scheduled_hb_trial_ms = int(rec["trial_ms"])

                    if current_trial_ms >= self.config.end_ms:
                        break

                    # Compute next wakeup so transitions and heartbeats hit exact boundaries.
                    next_targets = [
                        self.config.end_ms,
                        last_scheduled_hb_trial_ms + self.config.heartbeat_interval_ms,
                    ]
                    if not started_t0_logged:
                        next_targets.append(0)
                    if native_trigger_trial_ms is not None and not native_started:
                        next_targets.append(native_trigger_trial_ms)
                    if not onset_verified and placement.avatar_present:
                        next_targets.append(self.config.onset_ms)
                    if (
                        onset_verified
                        and not brief_returned
                        and placement.spec.hold_duration_ms is not None
                    ):
                        next_targets.append(
                            self.config.onset_ms + placement.spec.hold_duration_ms
                        )
                    future_targets = [t for t in next_targets if t > current_trial_ms]
                    step_ms = min(
                        self.config.poll_step_ms,
                        min(future_targets) - current_trial_ms if future_targets else self.config.poll_step_ms,
                    )
                    supervisor.advance_time(max(1, step_ms))

                # End of trial verification.
                _, final_rec = heartbeat("trial_end")
                robot_end_pose = read_robot_pose()
                robot_drift_m = math.hypot(
                    robot_end_pose[0] - robot_start_pose[0],
                    robot_end_pose[1] - robot_start_pose[1],
                )
                robot_heading_drift_deg = abs(
                    math.degrees(_wrap_angle(robot_end_pose[3] - robot_start_pose[3]))
                )

                if placement.avatar_present and not onset_verified:
                    invalidation_reasons.append("onset_not_reached")
                if (
                    onset_alignment_ms is not None
                    and onset_alignment_ms > self.config.max_onset_alignment_ms
                ):
                    invalidation_reasons.append(
                        f"onset_alignment_exceeded({onset_alignment_ms}ms > {self.config.max_onset_alignment_ms}ms)"
                    )
                if robot_drift_m > self.config.max_robot_drift_m:
                    invalidation_reasons.append(
                        f"robot_displacement_exceeded({robot_drift_m:.4f}m > {self.config.max_robot_drift_m:.2f}m)"
                    )
                if robot_heading_drift_deg > self.config.max_robot_heading_drift_deg:
                    invalidation_reasons.append(
                        f"robot_heading_exceeded({robot_heading_drift_deg:.2f}deg > {self.config.max_robot_heading_drift_deg:.1f}deg)"
                    )
                if max_hb_gap_ms > self.config.max_heartbeat_gap_ms:
                    invalidation_reasons.append(
                        f"absent_heartbeat: max_gap={max_hb_gap_ms}ms"
                    )
                if pairer.discontinuities:
                    invalidation_reasons.append(
                        f"clock_discontinuity: max={pairer.max_observed_discontinuity_ms}ms"
                    )
                emit_truth(
                    {
                        "kind": "final",
                        "trial_ms": final_rec["trial_ms"],
                        "valid": len(invalidation_reasons) == 0,
                        "invalidation_reasons": list(invalidation_reasons),
                        "robot_drift_m": round(robot_drift_m, 5),
                        "robot_heading_drift_deg": round(robot_heading_drift_deg, 4),
                        "onset_alignment_ms": onset_alignment_ms,
                    }
                )

            except KeyboardInterrupt:
                cancelled = True
                invalidation_reasons.append("cancelled")
                emit_truth({"kind": "cancelled", "reason": "cancelled"})
            except InterruptedMissionError as exc:
                invalidation_reasons.append(str(exc))
                emit_truth({"kind": "aborted", "reason": str(exc)})
            except HeartbeatError as exc:
                invalidation_reasons.append(str(exc))
                emit_truth({"kind": "aborted", "reason": str(exc)})
            except ClockDiscontinuityError as exc:
                invalidation_reasons.append(str(exc))
                emit_truth({"kind": "aborted", "reason": str(exc)})
            except PlacementError as exc:
                invalidation_reasons.append(f"invalid_placement: {exc}")
                emit_truth({"kind": "aborted", "reason": f"invalid_placement: {exc}"})
            except SupervisorError as exc:
                invalidation_reasons.append(f"supervisor_error: {exc}")
                emit_truth({"kind": "aborted", "reason": f"supervisor_error: {exc}"})
            finally:
                max_clock_disc_ms = pairer.max_observed_discontinuity_ms
                if cancelled or self.config.restore_after_trial or invalidation_reasons:
                    restored, restore_errors = self._restore_supervisor(
                        supervisor,
                        initial_avatar=initial_avatar_for_restore,
                        fixture_applied=fixture_applied,
                    )

        # Always clean up owned subprocesses ONLY (never external processes).
        procs_ok, cleaned_pids, proc_errors = self.processes.cleanup()
        cleanup_ok = procs_ok and not restore_errors

        return self._finalize_trial(
            plan_id=plan_id,
            trial_token=trial_token,
            trial_dir=trial_dir,
            mode=resolved_mode,
            pose=pose,
            yaw_deg=yaw_deg,
            language=language,
            placement=placement,
            visibility=visibility,
            world_prereqs=world_prereqs,
            dry_run=False,
            cancelled=cancelled,
            restored=restored,
            cleanup_info={
                "dry_run": False,
                "cleanup_ok": cleanup_ok,
                "restored": restored,
                "restore_errors": restore_errors,
                "owned_pids_cleaned": cleaned_pids,
                "process_errors": proc_errors,
            },
            invalidation_reasons=invalidation_reasons,
            onset_alignment_ms=onset_alignment_ms,
            max_hb_gap_ms=max_hb_gap_ms,
            max_clock_disc_ms=max_clock_disc_ms,
            robot_start_pose=robot_start_pose,
            robot_end_pose=robot_end_pose,
            robot_drift_m=robot_drift_m,
            robot_heading_drift_deg=robot_heading_drift_deg,
            metadata_path=metadata_path,
            truth_path=truth_path,
            observations_path=observations_path,
            actions_path=actions_path,
            rejects_path=rejects_path,
        )

    def _restore_supervisor(
        self,
        supervisor: SupervisorTransport,
        *,
        initial_avatar: Optional[Tuple[float, float, float]],
        fixture_applied: bool,
    ) -> Tuple[bool, List[str]]:
        """Stop avatar, restore fixture state, teleport upright, and restore chairs."""
        errors: List[str] = []
        client = supervisor
        reconnected: Optional[SupervisorTransport] = None
        try:
            rep = client.stop()
            if not rep.get("ok"):
                # Try fresh reconnect (matching run_behaviour.py Ctrl-C recovery).
                reconnected = supervisor.fresh_reconnect()
                if reconnected is not supervisor:
                    client = reconnected
                    rep = client.stop()
                if not rep.get("ok"):
                    errors.append(f"stop: {rep.get('error')}")
        except SupervisorError as exc:
            try:
                reconnected = supervisor.fresh_reconnect()
                if reconnected is not supervisor:
                    client = reconnected
                    rep = client.stop()
                    if not rep.get("ok"):
                        errors.append(f"stop_after_reconnect: {rep.get('error')}")
                else:
                    errors.append(f"stop: {exc}")
            except SupervisorError as exc2:
                errors.append(f"stop_reconnect: {exc2}")

        if fixture_applied:
            try:
                fr = client.fixture_restore()
                if not fr.get("ok") and "unknown command" not in str(fr.get("error", "")):
                    errors.append(f"fixture_restore: {fr.get('error')}")
            except SupervisorError as exc:
                errors.append(f"fixture_restore: {exc}")

        if initial_avatar is not None:
            try:
                tp = client.teleport(initial_avatar[0], initial_avatar[1], theta=initial_avatar[2])
                if not tp.get("ok"):
                    errors.append(f"teleport_restore: {tp.get('error')}")
            except SupervisorError as exc:
                errors.append(f"teleport_restore: {exc}")

        try:
            rs = client.restore()
            if not rs.get("ok"):
                errors.append(f"restore: {rs.get('error')}")
        except SupervisorError as exc:
            errors.append(f"restore: {exc}")

        if reconnected is not None and reconnected is not supervisor:
            reconnected.close()
        return (len(errors) == 0), errors

    def _finalize_trial(
        self,
        *,
        plan_id: str,
        trial_token: str,
        trial_dir: Path,
        mode: str,
        pose: str,
        yaw_deg: int,
        language: str,
        placement: Optional[ResolvedPlacement],
        visibility: Optional[VisibilityReport],
        world_prereqs: WorldPrerequisitesReport,
        dry_run: bool,
        cancelled: bool,
        restored: bool,
        cleanup_info: dict,
        invalidation_reasons: List[str],
        onset_alignment_ms: Optional[int],
        max_hb_gap_ms: int,
        max_clock_disc_ms: int,
        robot_start_pose: Optional[List[float]],
        robot_end_pose: Optional[List[float]],
        robot_drift_m: float,
        robot_heading_drift_deg: float,
        metadata_path: Path,
        truth_path: Path,
        observations_path: Path,
        actions_path: Path,
        rejects_path: Path,
    ) -> TrialResult:
        valid = len(invalidation_reasons) == 0
        artifact_hashes = {
            "truth.jsonl": _sha256_file(truth_path),
            "observations.jsonl": _sha256_file(observations_path),
            "actions.jsonl": _sha256_file(actions_path),
            "rejects.jsonl": _sha256_file(rejects_path),
        }
        metadata = {
            "session_token": self.session.token,
            "trial_token": trial_token,
            "plan_id": plan_id,
            "mode": mode,
            "dry_run": dry_run,
            "pose": pose,
            "yaw_deg": yaw_deg,
            "language": language,
            "placement_method": placement.placement_method if placement else "rejected",
            "fixture_placement": placement.fixture_placement if placement else False,
            "support_label": placement.support_label if placement else None,
            "target_def": placement.target_def if placement else None,
            "view_strategy": placement.spec.view_strategy if placement else None,
            "camera_intrinsics": self.config.camera_intrinsics.to_dict(),
            "robot_start_pose": robot_start_pose,
            "robot_end_pose": robot_end_pose,
            "robot_drift_m": round(robot_drift_m, 5),
            "robot_heading_drift_deg": round(robot_heading_drift_deg, 4),
            "onset_alignment_ms": onset_alignment_ms,
            "max_heartbeat_gap_ms": max_hb_gap_ms,
            "max_clock_discontinuity_ms": max_clock_disc_ms,
            "visibility": visibility.to_dict() if visibility else None,
            "world_prereqs": world_prereqs.to_dict(),
            "valid": valid,
            "invalidation_reasons": list(invalidation_reasons),
            "cancelled": cancelled,
            "restored": restored,
            "cleanup": cleanup_info,
            "versions": {
                "repo_revision": _git_revision(REPO_ROOT),
                "webots_shadow_revision": world_prereqs.webots_shadow_revision,
            },
            "artifact_sha256": artifact_hashes,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(metadata_path, 0o600)

        manifest_entry = {
            "plan_id": plan_id,
            "trial_token": trial_token,
            "trial_dir": str(trial_dir),
            "mode": mode,
            "valid": valid,
            "fixture_placement": placement.fixture_placement if placement else False,
            "invalidation_reasons": list(invalidation_reasons),
            "metadata_sha256": _sha256_file(metadata_path),
            "truth_sha256": artifact_hashes["truth.jsonl"],
        }
        self.session.record_attempt(manifest_entry, valid=valid)

        return TrialResult(
            plan_id=plan_id,
            trial_token=trial_token,
            trial_dir=trial_dir,
            mode=mode,
            valid=valid,
            dry_run=dry_run,
            cancelled=cancelled,
            restored=restored,
            cleanup_ok=bool(cleanup_info.get("cleanup_ok", False)),
            fixture_placement=placement.fixture_placement if placement else False,
            placement_method=placement.placement_method if placement else "rejected",
            invalidation_reasons=tuple(invalidation_reasons),
            onset_alignment_ms=onset_alignment_ms,
            max_heartbeat_gap_ms=max_hb_gap_ms,
            max_clock_discontinuity_ms=max_clock_disc_ms,
            robot_drift_m=robot_drift_m,
            robot_heading_drift_deg=robot_heading_drift_deg,
            visibility=visibility,
            metadata_path=metadata_path,
            truth_path=truth_path,
        )
