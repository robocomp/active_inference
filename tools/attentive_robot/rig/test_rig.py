"""Fake-supervisor test suite for the isolated Stage 1 Webots trial rig.

Covers:
- Interrupted mission (external command takeover)
- Invalid placement (unsupported native furniture, bed-as-floor ban, disabled fixture fallback,
  missing world DEF, out-of-range standing point, bad yaw)
- Absent heartbeat (paused sim, disabled heartbeat, >2 s heartbeat stall, >100 ms clock jump)
- Geometric visibility (2-4 m distance, >=80% body in ZED frame, torso obstruction, empty control,
  camera orbit around fixed furniture)
- Dry run (single trial and full 36-trial frozen plan, CLI subcommands, read-only prereqs)
- Cleanup and restore on cancellation (stop, fixture_restore, chair restore, owned-PID-only cleanup,
  session lease lock release)
- Happy-path native + supervised fixture trials, private truth & clock pairs, brief_floor 400 ms,
  stationary robot drift gate, and loopback TCP wire compatibility.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.attentive_robot import stage1  # noqa: E402
from tools.attentive_robot.rig import (  # noqa: E402
    ClockDiscontinuityError,
    ClockPairer,
    DEFAULT_WEBOTS_SHADOW_ROOT,
    FakeSupervisor,
    FakeSupervisorTcpServer,
    IsolatedSession,
    ObstacleAABB,
    POSE_CATALOG,
    PlacementError,
    RigConfig,
    RigError,
    TcpSupervisorClient,
    TrialRigAdapter,
    check_world_prerequisites,
    resolve_placement,
    validate_visibility,
    verify_pose_support_matrix,
)
from tools.attentive_robot.rig import cli as rig_cli  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class PoseCatalogTests(unittest.TestCase):
    def test_all_stage1_matrix_poses_verified(self):
        plan_poses = {t["pose"] for t in stage1.plan()}
        self.assertEqual(plan_poses, set(POSE_CATALOG.keys()))
        matrix = {row["pose"]: row for row in verify_pose_support_matrix()}
        self.assertEqual(matrix["lying_bed"]["support_mode"], "native_behaviour")
        self.assertFalse(matrix["lying_bed"]["fixture_placement"])
        self.assertEqual(matrix["sitting"]["support_mode"], "native_behaviour")
        self.assertFalse(matrix["sitting"]["fixture_placement"])
        for fixture_pose in (
            "prone_floor",
            "supine_floor",
            "lateral_floor",
            "brief_floor",
            "lying_sofa",
            "bending",
            "empty",
        ):
            self.assertEqual(matrix[fixture_pose]["support_mode"], "supervised_fixture")
            self.assertTrue(matrix[fixture_pose]["fixture_placement"])

    def test_camera_orbit_keeps_furniture_avatar_fixed(self):
        placements = [resolve_placement("lying_bed", y) for y in (-15, 0, 15)]
        # Avatar remains fixed on BED_1; camera/robot moves around BED_1.
        self.assertEqual(len({p.avatar_target_pose for p in placements}), 1)
        self.assertEqual(len({p.robot_pose[:2] for p in placements}), 3)

    def test_floor_pose_rotates_avatar_with_fixed_camera(self):
        placements = [resolve_placement("prone_floor", y) for y in (-15, 0, 15)]
        self.assertEqual(len({p.robot_pose for p in placements}), 1)
        self.assertEqual(len({p.avatar_target_pose[3] for p in placements}), 3)


class InvalidPlacementTests(unittest.TestCase):
    def test_bed_as_floor_aliasing_forbidden(self):
        with self.assertRaises(PlacementError):
            resolve_placement("prone_floor", 0, target_def_override="BED_1")
        with self.assertRaises(PlacementError):
            resolve_placement("supine_floor", 0, target_def_override="SOFA_0")

    def test_invalid_yaw_rejected(self):
        with self.assertRaises(PlacementError):
            resolve_placement("prone_floor", 45)

    def test_fake_supervisor_matches_human_walker_lie_and_sit_checks(self):
        sup = FakeSupervisor()
        # Lying on SOFA_0 must be rejected just like human_walker._cmd_lie.
        sup.teleport(-2.5, 1.83, 0.0)
        rep = sup.lie("SOFA_0")
        self.assertFalse(rep["ok"])
        self.assertIn("not a known bed", rep["error"])

        # Sitting on SOFA_0 when too far away (>1.0 m) must be rejected.
        sup.teleport(-7.2, 5.4, 0.0)
        rep_far = sup.sit("SOFA_0")
        self.assertFalse(rep_far["ok"])
        self.assertIn("not in front of SOFA_0", rep_far["error"])

        # Unknown DEF rejected.
        rep_missing = sup.sit("NONEXISTENT_SEAT")
        self.assertFalse(rep_missing["ok"])
        self.assertIn("no node with DEF", rep_missing["error"])

    def test_adapter_rejects_fixture_when_fallback_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RigConfig(allow_fixture_fallback=False)
            sup = FakeSupervisor()
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session, cfg)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("invalid_placement" in r for r in res.invalidation_reasons))
                manifest = json.loads(session.manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(len(manifest["invalid_attempts"]), 1)

    def test_adapter_rejects_missing_world_def(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.remove_def("BED_1")
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "bed-0", "pose": "lying_bed", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("BED_1" in r for r in res.invalidation_reasons))

    def test_adapter_rejects_fixture_when_supervisor_lacks_fixture_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor(supports_fixture_commands=False)
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("invalid_placement" in r for r in res.invalidation_reasons))
                self.assertTrue(res.restored)


class InterruptedMissionTests(unittest.TestCase):
    def test_external_command_mid_trial_invalidates_and_restores(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            # Trigger external client takeover during native sitting hold window.
            sup.schedule_external_interrupt(at_sim_ms=12000)
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "seated-0", "pose": "sitting", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("interrupted_mission" in r for r in res.invalidation_reasons))
                self.assertTrue(res.restored)
                self.assertGreaterEqual(sup.stop_calls, 1)
                self.assertGreaterEqual(sup.restore_calls, 1)
                truth = _read_jsonl(res.truth_path)
                self.assertTrue(any(row.get("kind") == "aborted" for row in truth))

    def test_external_command_during_native_bed_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            # Interrupt right in the middle of the 5.5 s lie("BED_1") transition.
            sup.schedule_external_interrupt(at_sim_ms=8000)
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "bed-0", "pose": "lying_bed", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("interrupted_mission" in r for r in res.invalidation_reasons))
                self.assertTrue(res.restored)


class HeartbeatAndClockTests(unittest.TestCase):
    def test_paused_simulator_reports_absent_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.paused = True
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "seated-0", "pose": "sitting", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("absent_heartbeat" in r for r in res.invalidation_reasons))

    def test_disabled_heartbeat_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.heartbeat_enabled = False
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "seated-0", "pose": "sitting", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertTrue(any("absent_heartbeat" in r for r in res.invalidation_reasons))

    def test_heartbeat_gap_over_2s_invalidates_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.schedule_heartbeat_stall(at_sim_ms=11000, duration_ms=2500)
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertGreater(res.max_heartbeat_gap_ms, 2000)
                self.assertTrue(any("absent_heartbeat" in r for r in res.invalidation_reasons))
                self.assertTrue(res.restored)

    def test_clock_discontinuity_over_100ms_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.schedule_clock_jump(at_sim_ms=10000, jump_ms=250)
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertGreater(res.max_clock_discontinuity_ms, 100)
                self.assertTrue(any("clock_discontinuity" in r for r in res.invalidation_reasons))

    def test_clock_pairer_interpolation_and_discontinuity_rejection(self):
        t_mono = [1000]
        t_epoch = [1_700_000_001_000]
        pairer = ClockPairer(epoch_ms_fn=lambda: t_epoch[0], mono_ms_fn=lambda: t_mono[0])
        pairer.set_time_zero(1000)
        pairer.record(0.0, "start")
        t_mono[0] += 1000
        t_epoch[0] += 1000
        pairer.record(1.0, "hb1")
        self.assertEqual(pairer.epoch_to_trial_ms(1_700_000_001_500), 500)

        # Inject a 200 ms epoch jump -> interpolation across that interval must fail.
        t_mono[0] += 1000
        t_epoch[0] += 1200
        pairer.record(2.0, "hb2")
        with self.assertRaises(ClockDiscontinuityError):
            pairer.epoch_to_trial_ms(1_700_000_002_600)


class VisibilityTests(unittest.TestCase):
    def test_all_36_frozen_trials_pass_geometric_visibility(self):
        for trial in stage1.plan():
            p = resolve_placement(trial["pose"], trial["yaw_deg"])
            vis = validate_visibility(
                robot_pose=p.robot_pose,
                avatar_pose=p.avatar_target_pose if p.avatar_present else None,
                posture=p.spec.target_posture,
                expect_empty=(not p.avatar_present),
            )
            self.assertTrue(vis.ok, f"{trial['id']} failed visibility: {vis.reasons}")
            if p.avatar_present:
                self.assertGreaterEqual(vis.visible_body_fraction, 0.80)
                self.assertTrue(2.0 <= vis.camera_distance_m <= 4.0)
                self.assertTrue(vis.torso_unobstructed)

    def test_distance_too_close_and_too_far_fail(self):
        p = resolve_placement("prone_floor", 0)
        ax, ay, az, ayaw = p.avatar_target_pose
        # Too close (0.9 m)
        near_vis = validate_visibility(
            robot_pose=(ax, ay - 0.9, 0.028, p.robot_pose[3]),
            avatar_pose=(ax, ay, az, ayaw),
            posture="prone_floor",
        )
        self.assertFalse(near_vis.ok)
        self.assertTrue(any("distance_out_of_range" in r for r in near_vis.reasons))

        # Too far (6.0 m)
        far_vis = validate_visibility(
            robot_pose=(ax, ay - 6.0, 0.028, p.robot_pose[3]),
            avatar_pose=(ax, ay, az, ayaw),
            posture="prone_floor",
        )
        self.assertFalse(far_vis.ok)
        self.assertTrue(any("distance_out_of_range" in r for r in far_vis.reasons))

    def test_out_of_frame_fails_body_fraction(self):
        p = resolve_placement("prone_floor", 0)
        # Rotate camera 180 deg away from avatar.
        rx, ry, rz, ryaw = p.robot_pose
        vis = validate_visibility(
            robot_pose=(rx, ry, rz, ryaw + math.pi),
            avatar_pose=p.avatar_target_pose,
            posture="prone_floor",
        )
        self.assertFalse(vis.ok)
        self.assertLess(vis.visible_body_fraction, 0.80)
        self.assertTrue(any("insufficient_body_in_frame" in r for r in vis.reasons))

    def test_torso_obstruction_fails_adapter_before_supervisor_moves(self):
        p = resolve_placement("prone_floor", 0)
        ax, ay, _, _ = p.avatar_target_pose
        rx, ry, _, _ = p.robot_pose
        mid_x, mid_y = (ax + rx) / 2.0, (ay + ry) / 2.0
        wall = ObstacleAABB(
            name="PARTITION_WALL",
            xmin=mid_x - 0.5,
            xmax=mid_x + 0.5,
            ymin=mid_y - 0.1,
            ymax=mid_y + 0.1,
            zmin=0.0,
            zmax=2.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor(obstacles=[wall])
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertIsNotNone(res.visibility)
                self.assertFalse(res.visibility.torso_unobstructed)
                self.assertEqual(res.visibility.occluder, "PARTITION_WALL")
                self.assertTrue(any("torso_obstructed" in r for r in res.invalidation_reasons))
                # Ensure avatar was never moved after visibility failed.
                cmds = [c["cmd"] for c in sup.command_log]
                self.assertNotIn("fixture_pose", cmds)
                self.assertNotIn("teleport", cmds)

    def test_empty_control_rejects_visible_avatar(self):
        p = resolve_placement("empty", 0)
        vis = validate_visibility(
            robot_pose=p.robot_pose,
            avatar_pose=(p.avatar_target_pose[0], p.avatar_target_pose[1], 1.27, 0.0),
            posture="standing",
            expect_empty=True,
        )
        self.assertFalse(vis.ok)
        self.assertIn("empty_scene_not_empty", vis.reasons)


class DryRunAndPrereqsTests(unittest.TestCase):
    def test_world_prerequisites_pass_on_sibling_webots_shadow(self):
        if not DEFAULT_WEBOTS_SHADOW_ROOT.is_dir():
            self.skipTest("Sibling webots-shadow not present")
        rep = check_world_prerequisites(DEFAULT_WEBOTS_SHADOW_ROOT)
        self.assertTrue(rep.ok, f"Prerequisites failed: {rep.errors}")
        self.assertIsNotNone(rep.world_sha256)
        self.assertIsNotNone(rep.empty_world_sha256)
        self.assertTrue(rep.checks["person_nonempty_controller_args"])
        self.assertTrue(rep.checks["shadow_zed_camera_pinned"])

    def test_full_36_trial_dry_run_sends_zero_commands(self):
        trials = stage1.plan()
        self.assertEqual(len(trials), 36)
        with tempfile.TemporaryDirectory() as tmp:
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                results = [adapter.run_trial(t, dry_run=True) for t in trials]
                self.assertEqual(len(results), 36)
                self.assertTrue(all(r.valid and r.dry_run and r.cleanup_ok for r in results))
                # Check private directory permissions (0700) and opaque token naming.
                mode = stat.S_IMODE(os.stat(session.session_dir).st_mode)
                self.assertEqual(mode, 0o700)
                for r in results:
                    self.assertNotIn(r.plan_id, r.trial_token)
                    self.assertNotIn("prone", r.trial_token)
                    self.assertNotIn("help", r.trial_token)
                manifest = json.loads(session.manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["plan_sha256"], stage1.digest())
                self.assertEqual(len(manifest["attempts"]), 36)
                self.assertEqual(len(manifest["invalid_attempts"]), 0)

    def test_cli_subcommands_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (
                ["verify-poses"],
                ["preflight"],
                ["dry-run", "--session-root", tmp, "--trial-id", "bed-0"],
                ["run-trial", "prone_ok-0", "--session-root", tmp, "--fake-supervisor"],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = rig_cli.main(argv)
                self.assertEqual(rc, 0, f"CLI {argv} returned {rc}: {buf.getvalue()}")
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed)


class CleanupAndCancellationTests(unittest.TestCase):
    def test_cancellation_restores_avatar_chairs_and_cleans_only_owned_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.pull_chair_for_test("CHAIR_0", dx=0.45)
            orig_chair_pose = list(sup._moved_chairs["CHAIR_0"])
            cancel_event = threading.Event()

            # Trigger cancellation mid-trial once floor fixture has been applied (sim_ms >= 13000).
            def cancel_hook(s: FakeSupervisor) -> None:
                if s.sim_ms >= 13000:
                    cancel_event.set()

            sup.step_hooks.append(cancel_hook)

            # Spawn one benign owned subprocess and one unrelated unowned subprocess to prove
            # cleanup terminates ONLY owned PIDs.
            owned_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            unowned_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                    adapter = TrialRigAdapter(session)
                    adapter.processes.register(owned_proc)
                    res = adapter.run_trial(
                        {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                        supervisor=sup,
                        cancel_event=cancel_event,
                    )
                    self.assertFalse(res.valid)
                    self.assertTrue(res.cancelled)
                    self.assertTrue(res.restored)
                    self.assertTrue(res.cleanup_ok)
                    self.assertIn("cancelled", res.invalidation_reasons)

                    # Verify supervisor restore sequence ran completely.
                    self.assertGreaterEqual(sup.stop_calls, 1)
                    self.assertGreaterEqual(sup.fixture_restore_calls, 1)
                    self.assertGreaterEqual(sup.restore_calls, 1)
                    self.assertEqual(sup.posture, "standing")
                    self.assertFalse(sup.fixture_active)
                    self.assertEqual(sup.nodes["CHAIR_0"]["pose"], orig_chair_pose)

                    # Owned subprocess terminated; unowned subprocess still alive!
                    self.assertIsNotNone(owned_proc.poll())
                    self.assertIsNone(unowned_proc.poll())
                    meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
                    self.assertEqual(meta["cleanup"]["owned_pids_cleaned"], [owned_proc.pid])
            finally:
                if unowned_proc.poll() is None:
                    unowned_proc.terminate()
                    unowned_proc.wait(timeout=2.0)

    def test_session_lease_blocks_concurrent_holder_and_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = IsolatedSession(Path(tmp), session_token="deadbeef")
            try:
                with self.assertRaises(RigError):
                    IsolatedSession(Path(tmp), session_token="deadbeef")
            finally:
                session.release_lease()
            # Re-acquiring after release succeeds.
            with IsolatedSession(Path(tmp), session_token="deadbeef") as s2:
                self.assertEqual(s2.token, "deadbeef")


class HappyPathAndProtocolTests(unittest.TestCase):
    def test_native_lying_bed_and_sitting_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                for trial_id, pose, expected_posture in (
                    ("bed-0", "lying_bed", "lying"),
                    ("seated-0", "sitting", "seated"),
                ):
                    sup = FakeSupervisor()
                    res = adapter.run_trial(
                        {"id": trial_id, "pose": pose, "yaw_deg": 0, "language": "en"},
                        supervisor=sup,
                    )
                    self.assertTrue(res.valid, f"{trial_id} invalid: {res.invalidation_reasons}")
                    self.assertFalse(res.fixture_placement)
                    self.assertEqual(res.placement_method, "native_behaviour")
                    self.assertIsNotNone(res.onset_alignment_ms)
                    self.assertLessEqual(res.onset_alignment_ms, 100)
                    self.assertLessEqual(res.max_heartbeat_gap_ms, 2000)
                    truth = _read_jsonl(res.truth_path)
                    # Negative warm-up timestamps preserved, onset verified with target posture.
                    clock_rows = [r for r in truth if "clock_pair" in r]
                    self.assertTrue(any(r["trial_ms"] < 0 for r in clock_rows))
                    onset_rows = [r for r in truth if r.get("reason") == "onset"]
                    self.assertEqual(len(onset_rows), 1)
                    self.assertEqual(onset_rows[0]["posture"], expected_posture)

    def test_supervised_fixture_floor_brief_and_empty_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                for trial_id, pose in (
                    ("prone_ok-0", "prone_floor"),
                    ("supine_help-1", "supine_floor"),
                    ("side_silent-2", "lateral_floor"),
                    ("sofa-0", "lying_sofa"),
                    ("bend-0", "bending"),
                    ("brief-0", "brief_floor"),
                    ("empty-0", "empty"),
                ):
                    sup = FakeSupervisor()
                    res = adapter.run_trial(
                        {"id": trial_id, "pose": pose, "yaw_deg": 0, "language": "es"},
                        supervisor=sup,
                    )
                    self.assertTrue(res.valid, f"{trial_id} invalid: {res.invalidation_reasons}")
                    self.assertTrue(res.fixture_placement)
                    self.assertEqual(res.placement_method, "supervised_fixture")
                    meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
                    self.assertTrue(meta["fixture_placement"])
                    self.assertEqual(meta["mode"], "fixture")
                    truth = _read_jsonl(res.truth_path)
                    if pose == "brief_floor":
                        ret_rows = [r for r in truth if r.get("reason") == "brief_floor_return_upright"]
                        self.assertEqual(len(ret_rows), 1)
                        self.assertEqual(ret_rows[0]["posture"], "standing")
                        self.assertGreaterEqual(ret_rows[0]["trial_ms"], 5400)
                    if pose == "empty":
                        hb_rows = [r for r in truth if r.get("kind") == "heartbeat"]
                        self.assertTrue(hb_rows and all(not r["visible"] for r in hb_rows))

    def test_robot_drift_over_threshold_invalidates_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.schedule_robot_drift(at_sim_ms=15000, dx=0.05)  # 5 cm > 2 cm limit
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertGreater(res.robot_drift_m, 0.02)
                self.assertTrue(any("robot_displacement_exceeded" in r for r in res.invalidation_reasons))

    def test_robot_heading_drift_over_2deg_invalidates_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = FakeSupervisor()
            sup.schedule_robot_drift(at_sim_ms=15000, dyaw=math.radians(3.5))  # 3.5 deg > 2 deg
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                res = adapter.run_trial(
                    {"id": "prone_ok-0", "pose": "prone_floor", "yaw_deg": 0, "language": "en"},
                    supervisor=sup,
                )
                self.assertFalse(res.valid)
                self.assertGreater(res.robot_heading_drift_deg, 2.0)
                self.assertTrue(any("robot_heading_exceeded" in r for r in res.invalidation_reasons))

    def test_tcp_loopback_protocol_round_trip(self):
        sup = FakeSupervisor()
        with FakeSupervisorTcpServer(sup) as server:
            with TcpSupervisorClient("127.0.0.1", server.port) as client:
                self.assertTrue(client.ping()["ok"])
                st = client.state()
                self.assertTrue(st["ok"])
                self.assertEqual(st["posture"], "standing")
                tp = client.teleport(-2.5, 1.83, theta=0.0)
                self.assertTrue(tp["ok"])
                sit = client.sit("SOFA_0")
                self.assertTrue(sit["ok"])
                self.assertIn("command", sit)
                bad_lie = client.lie("SOFA_0")
                self.assertFalse(bad_lie["ok"])
                with client.fresh_reconnect() as fresh:
                    self.assertTrue(fresh.stop()["ok"])


if __name__ == "__main__":
    unittest.main()
