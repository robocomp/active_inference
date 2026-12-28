#!/usr/bin/env python3
"""Offline CLI for Stage 1 isolated dialogue verification and scripted bundle simulation.

No simulator, external service, or cloud calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.attentive_robot import stage1  # noqa: E402
from tools.attentive_robot.dialogue.classifier import classify_reply_text  # noqa: E402
from tools.attentive_robot.dialogue.scripts import (  # noqa: E402
    APPROVED_GEMMA_PHRASES,
    INTENT_TO_OUTCOME,
    PRIMARY_SCRIPTS,
)
from tools.attentive_robot.dialogue.transport import AvatarResponder, run_dialogue_episode  # noqa: E402
from tools.attentive_robot.rig.adapter import IsolatedSession  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stage1_dialogue",
        description="Isolated Stage 1 dialogue adapter CLI (offline; no cloud or simulator).",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("verify-phrases", help="Verify classifier on all primary scripts and 16 approved phrases")

    p_cls = sub.add_parser("classify", help="Deterministically classify a single utterance")
    p_cls.add_argument("text")

    p_sim = sub.add_parser("simulate-plan", help="Simulate all 36 frozen Stage 1 scripted dialogues and score")
    p_sim.add_argument("--session-root", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.action == "verify-phrases":
        failures = []
        checked = 0
        for row in APPROVED_GEMMA_PHRASES:
            checked += 1
            res = classify_reply_text(row["text"])
            expected = INTENT_TO_OUTCOME[row["intent"]]
            if res.outcome != expected:
                failures.append({"source": "approved_gemma", "row": row, "got": res.outcome, "expected": expected})
        for cond, by_lang in PRIMARY_SCRIPTS.items():
            for lang, script in by_lang.items():
                if script.text is None:
                    continue
                checked += 1
                res = classify_reply_text(script.text)
                if res.outcome != script.expected_outcome:
                    failures.append(
                        {"source": "primary_script", "condition": cond, "language": lang, "got": res.outcome}
                    )
        out = {"checked": checked, "passed": checked - len(failures), "failures": failures}
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0 if not failures else 1

    if args.action == "classify":
        res = classify_reply_text(args.text)
        print(
            json.dumps(
                {"outcome": res.outcome, "reason": res.reason, "signals": list(res.detected_signals)},
                indent=2,
            )
        )
        return 0

    if args.action == "simulate-plan":
        trials = stage1.plan()
        root = args.session_root or Path(tempfile.mkdtemp(prefix="stage1_dialogue_"))
        responder = AvatarResponder(mode="scripted")
        rows = []
        with IsolatedSession(root, plan_sha256=stage1.digest()) as session:
            for trial in trials:
                trial_token = secrets.token_hex(8)
                trial_dir = session.trials_dir / trial_token
                ask_ms = 6500 if trial["reply"] else None
                _, row = run_dialogue_episode(
                    plan_id=trial["id"],
                    language=trial["language"],
                    ask_ms=ask_ms,
                    session_token=session.token,
                    trial_token=trial_token,
                    trial_dir=trial_dir,
                    responder=responder,
                )
                rows.append(row)
            bundle = {"mode": "fixture", "plan_sha256": stage1.digest(), "trials": rows}
            score = stage1.score(bundle)
            out = {
                "session_dir": str(session.session_dir),
                "plan_sha256": stage1.digest(),
                "score": score,
            }
        print(json.dumps(out, indent=2))
        return 0 if score["checks_pass"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
