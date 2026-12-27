"""Exercise the actual C++ worker on a private DDS domain with synthetic room poses."""
import os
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
    config = (root / "etc/config.toml").read_text()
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
    worker = subprocess.Popen([root/"bin/human_concept","etc/config.toml"], cwd=tmp,
                              env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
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
    finally:
        worker.terminate()
        worker.wait(timeout=10)
