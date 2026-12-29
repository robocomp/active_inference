"""Exercise the actual C++ worker on a private DDS domain with synthetic room poses."""
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib
import pydsr as d

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    (tmp / "etc").mkdir()
    graph = d.DSRGraph(0, "pose_test", 41, str(root.parent / "lthm_agent/lthm_root.json"), True, 86)
    room = d.Node(41, "room", "room_1")
    room.attrs["level"] = d.Attribute(1, 41)
    graph.insert_node(room)
    enabled = "--current-only" not in sys.argv
    repertoire = tmp / "etc/postures.json"
    repertoire.write_bytes((root / "etc/postures.json").read_bytes())
    config = (root / "etc/config.toml").read_text()
    # Test the posture comparison independently of the shadow skeleton estimator.
    config = config.replace("\nShadow = true", "\nShadow = false")
    if not enabled:
        config = config.replace("PostureShadow = true", "PostureShadow = false")
    config = config.replace("domain = 0", "domain = 86").replace('SourceKind = "dsr"', 'SourceKind = "replay"')
    config = config.replace("etc/object_priors.toml",str(root/"etc/object_priors.toml"))
    for flag in ["tree", "graph", '"2d"', '"3d"']:
        config = config.replace(flag+" = true",flag+" = false")
    assert tomllib.loads(config)["Agent"]["domain"] == 86
    (tmp/"etc/config.toml").write_text(config)
    joints = [(0,0,1.8),(0,0,1.55)]
    for sign in (-1,1):
        joints.extend([(sign*.2,0,z) for z in (1.5,1.2,.9)])
    for sign in (-1,1):
        joints.extend([(sign*.12,0,z) for z in (1,.5,0)])
    joints.extend([(x,0,1.8) for x in (-.05,.05,-.1,.1)])
    pose = ",".join(str(v) for joint in joints for v in joint)
    (tmp/"etc/skeleton_replay.csv").write_text("".join(f"{i},2,{pose}\n" for i in range(60)))
    archive = tmp / "capture.jsonl"
    worker = subprocess.Popen([root/"bin/human_concept","etc/config.toml"], cwd=tmp,
                              env=dict(os.environ, QT_QPA_PLATFORM="offscreen", CORTEX_HUMAN_SHADOW_DIR=folder,
                                       CORTEX_POSTURE_RECORD=str(archive), CORTEX_POSTURE_TARGET="standing"))
    try:
        for i in range(75):
            time.sleep(.2)
            assert worker.poll() is None
            p = graph.get_node("person_2")
            if p and "human_motion" in p.attrs and p.attrs["human_motion"].value=="stationary":
                assert p.attrs["human_posture"].value=="standing"
                assert len(p.attrs["human_posture_scores"].value)==7
                if min(p.attrs["human_bones_m"].value) <= 0:
                    continue  # Wait for the independent calibration windows.
                assert abs(p.attrs["human_bones_m"].value[2] - .5) < 1e-5
                print("Recognition smoke passed", flush=True)
                break
        else:
            print([(n.name, n.type) for n in graph.get_nodes()],p, flush=True)
            raise RuntimeError("No standing/stationary observation")
        snapshot = tmp / "posture_comparisons.json"
        def wait_for(predicate):
            for _ in range(50):
                assert worker.poll() is None
                if snapshot.exists():
                    row = json.loads(snapshot.read_text())["rows"][-1]
                    if predicate(row):
                        return row
                time.sleep(.1)
            raise AssertionError("Missing expected posture comparison")
        if enabled:
            live = wait_for(lambda r: r.get("agree") and r["label"] == "standing")
            assert live["status"] == "compatible" and "standing" in live["terms"]
            assert archive.stat().st_mode & 0o077 == 0
            saved = tmp / "copy.jsonl"
            # Take only complete records while the worker is appending.
            saved.write_bytes(archive.read_bytes().rsplit(b"\n", 1)[0] + b"\n")
            replay = subprocess.check_output([root / "bin/posture_validate", repertoire, "standing", saved])
            inputs = list(map(json.loads, saved.read_text().splitlines()))
            reports = list(map(json.loads, replay.splitlines()))
            assert len(inputs) == len(reports) > 0
            for sample, result in zip(inputs, reports):
                assert len(sample["pose"]) == 54
                for field in ("scores", "status", "reason", "terms", "label"):
                    assert result[field] == sample[field], field
            print("Recorded worker inputs reproduce the live validator")
            rules = json.loads(repertoire.read_text())
            rules["tags"].append(dict(name="straight_knees", parent="standing",
                                      hold_ms=250, features={"knee_deg":[180,35]}))
            repertoire.write_text(json.dumps(rules))
            wait_for(lambda r: "straight_knees" in r.get("candidates", []))
            repertoire.write_text("{}")
            row = wait_for(lambda r: "load_error" in r)
            assert "straight_knees" in row["candidates"]
            rules["classes"][0]["name"] = "upright_test"
            rules["tags"][-1]["parent"] = "upright_test"
            repertoire.write_text(json.dumps(rules))
            row = wait_for(lambda r: r.get("label") == "upright_test")
            assert not row["agree"] and row["current"] == "standing"
            person = graph.get_node("person_2")  # Keep the owner of the pydsr attribute view alive.
            assert person.attrs["human_posture"].value == "standing"
            print("Posture reload, recovery and WM isolation passed")
        else:
            assert not snapshot.exists() and not archive.exists()
            print("Current-only recognition passed")
    finally:
        worker.terminate()
        worker.wait(timeout=10)
