import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import flow
import stage1 as s


class Tasks(unittest.TestCase):
    def test_graph(self):
        flow.validate(flow.TASKS)
        for dep in ("self", "missing"):
            with self.assertRaises(ValueError):
                flow.validate({"self": {"needs": [dep]}})

    def test_full_campaign(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            home = Path(tmp)
            evidence = home / "report"
            for key, task in flow.TASKS.items():
                args = argparse.Namespace(action="claim", task=key, file=evidence, owner=None)
                if key == "live":
                    args.owner = "antigravity"
                    with self.assertRaises(ValueError):
                        flow.update(home, args)
                    args.owner = None
                flow.update(home, args)
                for dep in task["needs"]:
                    self.assertIn(f"Evidence for {dep}", (home / (key + ".txt")).read_text())
                evidence.write_text(f"Evidence for {key}")
                args.action = "accept"
                flow.update(home, args)
            ledger = json.loads((home / "ledger.json").read_text())
            self.assertTrue(all(flow.status(k, ledger) == "accepted" for k in flow.TASKS))

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            home = Path(tmp)
            evidence = home / "note"
            evidence.write_text("Verified examples")
            def act(action, task, owner=None):
                flow.update(home, argparse.Namespace(action=action, task=task, file=evidence, owner=owner))
            with self.assertRaises(ValueError):
                act("claim", "live")
            act("claim", "phrases")
            with self.assertRaises(ValueError):
                act("claim", "phrases")
            act("accept", "phrases")
            act("claim", "rig")
            with self.assertRaises(ValueError):
                act("claim", "dialogue")
            act("release", "rig")
            act("claim", "dialogue")
            self.assertIn("Verified examples", (home / "dialogue.txt").read_text())
            self.assertNotIn("rig", json.loads((home / "ledger.json").read_text()))


class Scoring(unittest.TestCase):
    def setUp(self):
        self.b = dict(mode="fixture", plan_sha256=s.digest(), trials=list(map(s.fixture, s.plan())))
        self.rows = {r["id"]: r for r in self.b["trials"]}

    def test_fixture(self):
        r = s.score(self.b)
        self.assertEqual((r["hits"], r["negatives"], r["correct_replies"]), (18, 18, 15))
        self.assertTrue(r["checks_pass"])
        self.assertFalse(r["eligible_for_review"])

    def test_missing_data(self):
        self.b["trials"].pop()
        with self.assertRaises(ValueError):
            s.score(self.b)

    def test_deadline_and_target(self):
        events = self.rows["side_silent-0"]["events"]
        events[-1]["ms"] = 7000
        self.rows["prone_ok-0"]["events"][0]["target"] = "B"
        self.assertFalse(s.score(self.b)["checks_pass"])
        self.assertEqual(s.score(self.b)["failures"]["side_silent-0"], "dialogue")

    def test_duplicate_and_wrong_nonce(self):
        events = self.rows["side_help-1"]["events"]
        events.insert(0, events[0])
        self.rows["prone_ok-0"]["events"][1]["nonce"] = "stale"
        r = s.score(self.b)
        self.assertEqual(r["repeats"], 1)
        self.assertFalse(r["gates"]["protocol"])

    def test_false_alarm_miss_thresholds(self):
        for i in range(2):
            self.rows[f"sofa-{i}"]["events"] = self.rows[f"prone_ok-{i}"]["events"]
            self.rows[f"prone_ok-{i}"]["events"] = []
            self.assertEqual(s.score(self.b)["checks_pass"], i == 0)

    def test_no_false_reassurance(self):
        self.rows["side_help-0"]["events"][-1]["value"] = "resolved"
        self.assertFalse(s.score(self.b)["checks_pass"])

    def test_trigger(self):
        def sample(t, **changes):
            return dict(dict(capture_ms=t, received_ms=t + 20, score=.8,
                             usable=True, label="lying", support="floor"), **changes)
        a, b, c = map(sample, (100, 600, 1100))
        self.assertEqual(s.trigger([a, b, c]), 1120)
        self.assertIsNone(s.trigger([a, a, c]))
        self.assertIsNone(s.trigger([a, b, sample(1500)]))
        for bad in (dict(received_ms=1200), dict(score=.64), dict(usable=False),
                    dict(support="unknown"), dict(support="furniture")):
            self.assertIsNone(s.trigger([a, sample(600, **bad), c]))


if __name__ == "__main__":
    unittest.main()
