#!/usr/bin/env python3
"""Command-line entry point for the Stage 1 Webots trial rig.

Never launches Webots, never sends robot commands, and never starts external services.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

# Support running both as `python3 -m tools.attentive_robot.rig.cli` and directly by path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.attentive_robot import stage1  # noqa: E402
from tools.attentive_robot.rig.adapter import (  # noqa: E402
    DEFAULT_WEBOTS_SHADOW_ROOT,
    IsolatedSession,
    RigConfig,
    TrialRigAdapter,
    check_world_prerequisites,
)
from tools.attentive_robot.rig.fake_supervisor import FakeSupervisor  # noqa: E402
from tools.attentive_robot.rig.poses import verify_pose_support_matrix  # noqa: E402
from tools.attentive_robot.rig.protocol import TcpSupervisorClient  # noqa: E402


def _select_trials(trial_id: str | None) -> list[dict]:
    trials = stage1.plan()
    if trial_id is None:
        return trials
    matches = [t for t in trials if t["id"] == trial_id]
    if not matches:
        raise ValueError(f"Unknown Stage 1 trial id {trial_id!r}")
    return matches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stage1_rig",
        description="Isolated Stage 1 Webots trial adapter (no simulator launch).",
    )
    parser.add_argument(
        "--webots-shadow",
        type=Path,
        default=DEFAULT_WEBOTS_SHADOW_ROOT,
        help="Read-only path to sibling webots-shadow repository",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("verify-poses", help="Print verified Stage 1 native vs fixture pose matrix")
    sub.add_parser("preflight", help="Validate read-only Webots world prerequisites")

    p_dry = sub.add_parser("dry-run", help="Validate and plan trials without launching Webots")
    p_dry.add_argument("--session-root", type=Path, default=None)
    p_dry.add_argument("--trial-id", default=None, help="Run dry-run for one plan ID (default: all 36)")
    p_dry.add_argument("--no-fixture-fallback", action="store_true")

    p_run = sub.add_parser("run-trial", help="Run one trial against a running supervisor or fake")
    p_run.add_argument("trial_id", help="Frozen Stage 1 plan trial ID, e.g. bed-0 or prone_ok-0")
    p_run.add_argument("--session-root", type=Path, default=None)
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=4321)
    p_run.add_argument("--fake-supervisor", action="store_true", help="Use in-process FakeSupervisor")
    p_run.add_argument("--no-fixture-fallback", action="store_true")

    args = parser.parse_args(argv)

    if args.action == "verify-poses":
        print(json.dumps(verify_pose_support_matrix(), indent=2))
        return 0

    if args.action == "preflight":
        report = check_world_prerequisites(args.webots_shadow)
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1

    if args.action == "dry-run":
        trials = _select_trials(args.trial_id)
        root = args.session_root or Path(tempfile.mkdtemp(prefix="stage1_dryrun_"))
        cfg = RigConfig(
            allow_fixture_fallback=not args.no_fixture_fallback,
            webots_shadow_root=args.webots_shadow,
        )
        with IsolatedSession(root, plan_sha256=stage1.digest()) as session:
            adapter = TrialRigAdapter(session, cfg)
            results = [adapter.run_trial(t, dry_run=True) for t in trials]
            summary = {
                "session_dir": str(session.session_dir),
                "manifest_path": str(session.manifest_path),
                "plan_sha256": stage1.digest(),
                "total": len(results),
                "valid": sum(r.valid for r in results),
                "native_behaviour": sum(r.placement_method == "native_behaviour" for r in results),
                "supervised_fixture": sum(r.fixture_placement for r in results),
                "invalid_ids": [r.plan_id for r in results if not r.valid],
            }
        print(json.dumps(summary, indent=2))
        return 0 if summary["valid"] == summary["total"] else 1

    if args.action == "run-trial":
        trial = _select_trials(args.trial_id)[0]
        root = args.session_root or Path(tempfile.mkdtemp(prefix="stage1_trial_"))
        cfg = RigConfig(
            allow_fixture_fallback=not args.no_fixture_fallback,
            webots_shadow_root=args.webots_shadow,
        )
        with IsolatedSession(root, plan_sha256=stage1.digest()) as session:
            adapter = TrialRigAdapter(session, cfg)
            if args.fake_supervisor:
                sup = FakeSupervisor()
                res = adapter.run_trial(trial, supervisor=sup, dry_run=False)
            else:
                with TcpSupervisorClient(args.host, args.port) as sup:
                    res = adapter.run_trial(trial, supervisor=sup, dry_run=False)
        out = {
            "plan_id": res.plan_id,
            "trial_token": res.trial_token,
            "trial_dir": str(res.trial_dir),
            "mode": res.mode,
            "valid": res.valid,
            "fixture_placement": res.fixture_placement,
            "placement_method": res.placement_method,
            "invalidation_reasons": list(res.invalidation_reasons),
            "onset_alignment_ms": res.onset_alignment_ms,
            "max_heartbeat_gap_ms": res.max_heartbeat_gap_ms,
            "robot_drift_m": res.robot_drift_m,
            "robot_heading_drift_deg": res.robot_heading_drift_deg,
            "cleanup_ok": res.cleanup_ok,
        }
        print(json.dumps(out, indent=2))
        return 0 if res.valid else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
