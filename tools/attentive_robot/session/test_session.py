"""Offline integration. The rig validates placements. Detector inputs are synthetic."""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import unittest

from tools.attentive_robot import stage1
from tools.attentive_robot.dialogue.transport import AvatarResponder
from tools.attentive_robot.geometry import test_geometry as scene
from tools.attentive_robot.rig.adapter import IsolatedSession, TrialRigAdapter
from tools.attentive_robot.rig.fake_supervisor import FakeSupervisor
from tools.attentive_robot.session.checkin import consider, transport


@lru_cache(maxsize=3)
def snapshots(support):
    if support == "floor":
        return scene.produce([scene.objects(4100), scene.depth(4200, scene.UPRIGHT),
                              scene.objects(4900), scene.depth(5000, scene.OCCUPIED)])[0]
    item = dict(scene.BED_ITEM, kind=support, name=support + "_1")
    return scene.produce([scene.objects(4500, [item]), scene.depth(4500, scene.Furniture.scene),
                          scene.mask(4550, support, (2.6, -1.7, .45)),
                          scene.depth(5000, scene.Furniture.scene)])[0]


def detector_fixture(pose):
    if pose == "empty":
        return [], []
    if pose in ("lying_sofa", "lying_bed"):
        support = pose.split("_")[1]
        return snapshots(support), [scene.Furniture().rows(t) for t in range(5000, 6600, 200)]
    rows = []
    for t in range(5000, 6600, 200):
        label = "lying"
        if pose in ("sitting", "bending"):
            label = pose
        elif pose == "brief_floor" and t >= 5400:
            label = "standing"
        rows.append(scene.row(t, x=scene.X, label=label))
    return snapshots("floor"), rows


def exercise(root):
    bundle = dict(mode="fixture", plan_sha256=stage1.digest(), trials=[])
    with IsolatedSession(root, plan_sha256=stage1.digest()) as session:
        rig = TrialRigAdapter(session)
        for trial in stage1.plan():
            result = rig.run_trial(trial, supervisor=FakeSupervisor())
            if not (result.valid and result.cleanup_ok and result.restored):
                raise RuntimeError((trial["id"], result.invalidation_reasons))
            # Separate artifacts so the rig's hashed files remain unchanged.
            folder = result.trial_dir / "observer"
            folder.mkdir(mode=0o700)
            observations, hits = scene.observe(*detector_fixture(trial["pose"]))
            (folder / "observations.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in observations + hits))
            dialogue = transport(folder)
            avatar = AvatarResponder()
            for hit in hits:
                ask = consider(dialogue, hit, hit["decided_ms"], trial["language"])
                if ask:
                    reply = avatar.respond(plan_id_or_condition=trial["id"], ask=ask)
                    dialogue.finalize_deadline([reply] if reply else [])
            bundle["trials"].append(dialogue.to_stage1_row(trial["id"]))
        (session.session_dir / "fixture.json").write_text(json.dumps(bundle))
    return bundle


class Integration(unittest.TestCase):
    def test_matrix_and_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = exercise(Path(tmp))
        score = stage1.score(bundle)
        self.assertFalse(score["eligible_for_review"])
        self.assertEqual(score["failures"], {})
        self.assertEqual(score["hits"], 18)
        wrong = deepcopy(bundle)
        wrong["trials"][0]["events"][0]["target"] = "B"
        self.assertFalse(stage1.score(wrong)["checks_pass"])
        # One missed positive is allowed by the statistical gate. Two must fail.
        hits = [r for r in bundle["trials"] if r["events"]]
        hits[0]["events"] = []
        self.assertEqual(stage1.score(bundle)["failures"][hits[0]["id"]], "miss")
        hits[1]["events"] = []
        self.assertFalse(stage1.score(bundle)["checks_pass"])

    def test_delayed_or_duplicate_surprise(self):
        d = transport()
        hit = dict(kind="surprise", capture_ms=1000)
        self.assertIsNone(consider(d, hit, 1501, "en"))
        self.assertIsNotNone(consider(d, hit, 1450, "en"))
        self.assertIsNone(consider(d, hit, 1451, "en"))

    def test_support_controls(self):
        for pose in ("lying_sofa", "lying_bed"):
            events, hits = scene.observe(*detector_fixture(pose))
            self.assertTrue(events)
            self.assertEqual({e["support"] for e in events}, {"furniture"})
            self.assertFalse(hits)


if __name__ == "__main__":
    unittest.main()
