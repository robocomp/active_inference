"""Run native validation on labelled episodes and optional Webots turn replays."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
rules = root / "etc/postures.json"
validator = root / "bin/posture_validate"
metrics = root / "tools/posture_metrics.py"


def validate(folder, source, target, intervals, repertoire=rules):
    report = folder / "observations.jsonl"
    labels = folder / "labels.json"
    labels.write_text(json.dumps(dict(target=target, intervals=intervals)))
    with report.open("w") as out:
        subprocess.run([validator, repertoire, target, source], stdout=out, check=True)
    stats = json.loads(subprocess.check_output([sys.executable, metrics, report, labels]))
    print(target, {k: v for k, v in stats.items() if k != "intervals"})
    return stats, list(map(json.loads, report.read_text().splitlines()))


def sample(stamp, side=1, height=.15, visible=True):
    joints = [[0, 0, height] for _ in range(18)]
    joints[1] = [-.5, 0, height]
    for h, sign in ((8, side), (11, -side)):
        joints[h-6] = [-.5, .2*sign, height]
        for k in range(3):
            joints[h+k] = [.5*k, .12*sign, height]
    confidence = [95]*18
    if not visible:
        confidence[2] = 0
    return dict(schema=1, node="42", tracker=3, stamp=stamp, seconds=stamp/1000, frame=stamp//100,
                threshold=15, room_coordinates=True, confidence=confidence,
                pose=[v for xyz in joints for v in xyz])


with tempfile.TemporaryDirectory() as work:
    folder = Path(work)
    inputs = folder / "inputs.jsonl"
    intervals, samples = [], []
    for i, (name, positive, options) in enumerate([
        ("prone", True, {}),
        ("supine", False, {"side": -1}),
        ("raised", False, {"height": .70}),
        ("hidden_shoulder", True, {"visible": False}),
        ("prone_swapped", True, {"side": -1}),
        ("supine_swapped", False, {}),
    ]):
        start = 1000 + 3000*i
        intervals.append(dict(name=name, node="42", tracker=3, start_ms=start,
                              end_ms=start+2000, positive=positive))
        samples.extend(sample(start+j*100, **options) for j in range(20))
    inputs.write_text("".join(json.dumps(s)+"\n" for s in samples))
    result, reports = validate(folder, inputs, "prone_near_floor", intervals)
    assert [s["matches"] for s in result["intervals"]] == [15, 0, 0, 0, 0, 15]
    assert result["orientation_sensitive_matches"] == 30
    assert reports[5]["orientation_sensitive"] and reports[5]["reversed_tag_score"] < .01
    assert result["median_first_match_ms"] == 500 and result["undetermined"] == 20
    assert reports[60]["reason"] == "missing_feature"
    assert reports[60]["terms"]["prone_near_floor"]["left"]["chest_z"]["observed"] is None
    assert reports[20]["terms"]["prone_near_floor"]["right"]["chest_z"]["energy"] == 32
    assert reports[40]["terms"]["prone_near_floor"]["right"]["pelvis_z_m"]["energy"] > 10
    assert reports[0]["status"] == "pending" and reports[5]["status"] == "compatible"
    # Same readings, new definition. No use of chest orientation.
    new_rules = json.loads(rules.read_text())
    new_rules["tags"].append(dict(name="lying_high", parent="lying", hold_ms=200,
                                  features={"pelvis_z_m": [.7, .08]}))
    alternate = folder / "alternate.json"
    alternate.write_text(json.dumps(new_rules))
    elevated = [dict(x, positive=x["name"] == "raised") for x in intervals]
    other, _ = validate(folder, inputs, "lying_high", elevated, alternate)
    assert other["tp"] == 18 and other["fp"] == 0 and other["pending"] == 2

    if len(sys.argv) > 1:
        import numpy as np
        truth_dir = Path(sys.argv[2]) if len(sys.argv)>2 else Path.home()/"avatar-tests/orientation-20261228/novel"
        truth = np.load(truth_dir/"truth.npy").reshape(3,400,3,12,3)
        turns = []
        for i in range(3):
            avatar = truth[i, :, i]
            assert avatar[:, [0,3], 2].min() > 1.2 and avatar[:, [6,9], 2].min() > .8
            start = 1000 + 100000*i
            turns.append(dict(node=str(i), tracker=0, start_ms=start, end_ms=start+40000, positive=False))
        negative, _ = validate(folder, sys.argv[1], "prone_near_floor", turns)
        assert negative["samples"] == 1117 and negative["fp"] == 0
        upright, _ = validate(folder, sys.argv[1], "standing", [dict(x, positive=True) for x in turns])
        assert upright["samples"] == 1117
