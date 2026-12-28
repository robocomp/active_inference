"""Run the native worker against synthetic WM on reserved test domains 87/88."""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import pydsr as d

root = Path(__file__).resolve().parents[1]
wm = d.DSRGraph(0, "test_source", 41, str(root / "lthm_root.json"), True, 87)


def insert(kind, name, **attrs):
    node = d.Node(41, kind, name)
    for k, v in attrs.items():
        node.attrs[k] = d.Attribute(v, 41)
    wm.insert_node(node)
    return wm.get_node(name)


room = insert("room", "room_1", level=1)
joints = np.zeros((18, 3), dtype=np.float32)
joints[1, 2] = 1.5
joints[[8, 11], 2] = 1
joints[[9, 12], 2] = .5
p = insert("person", "person_2", person_id=2, human_detection_alive=True,
           model_generation=3, mesh_vertices=joints.flatten(),
           human_bones_m=np.array([.31,.26,.43,.44,.42,.29,.55],dtype=np.float32))
edge = d.Edge(p.id, room.id, "RT", 41)
edge.attrs["rt_translation"] = d.Attribute(np.array([1, 2, 1], dtype=np.float32), 41)
wm.insert_or_assign_edge(edge)
s = insert("semantic_grid", "skeleton", skeleton_count=1, skeleton_frame_id=1,
           skeleton_ids=np.array([2], dtype=np.float32))

with tempfile.TemporaryDirectory() as folder:
    config = Path(folder) / "test.toml"
    config.write_text((root / "etc/config.toml").read_text().replace(
        "domain     = 0", "domain     = 87").replace("domain     = 7", "domain     = 88"))
    import tomllib
    agent = tomllib.loads(config.read_text())["Agent"]
    assert (agent["dsr"]["domain"], agent["lthm"]["domain"]) == (87, 88)
    cmd = [root / "run.sh", "--config", config, "--db", Path(folder) / "test.db"]
    subprocess.check_call([*cmd, "create", "Ana"])
    proc = subprocess.Popen([*cmd, "live"], env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    try:
        for i in range(60):
            if proc.poll() is not None:
                raise RuntimeError("Worker exited during initialization")
            if wm.get_node("lthm_agent 39") is not None:
                break
            time.sleep(.2)
        assert wm.get_node("lthm_agent 39") is not None
        target = d.DSRGraph(0, "test_reader", 42, "", True, 88)
        rt = d.rt_api(wm)
        for i in range(2, 22):
            if i == 6:
                # The newest position is in the second block of a history edge.
                wm.delete_edge(room.id, p.id, "RT")
                for x in [8., 9.]:
                    rt.insert_or_assign_edge_RT(wm.get_node(room.id), p.id, [x,2.,1.], [0.,0.,0.])
                history = wm.get_edge(room.id,p.id,"RT")
                assert len(history.attrs["rt_translation"].value) > 3
            s.attrs["skeleton_frame_id"] = d.Attribute(i, 41)
            origin = i if 5 <= i <= 10 else i-1
            vector = [float(k == (0 if origin == i else origin)) for k in range(384)]
            s.attrs["skeleton_dinov3_s16"] = d.Attribute(np.array([origin,2,.9,*vector],dtype=np.float32),41)
            bins = ([1.]+[0.]*63)*2 + [0.]*64
            s.attrs["skeleton_region_hs"] = d.Attribute(np.array([i,2,*bins],dtype=np.float32),41)
            wm.update_node(s)
            time.sleep(.2)
        node = target.get_node("lthm_person_1")
        assert node.attrs["person_name"].value == "Ana"
        assert target.get_edge(target.get_node("root").id, node.id, "has")
        assert wm.get_node("lthm_person_1") is None
        data = subprocess.check_output([*cmd, "encounters"])
        import json
        encounter = json.loads(data)
        assert encounter["room"] == "room_1" and encounter["last_ms"] > encounter["first_ms"]
        sample = json.loads(subprocess.check_output([*cmd, "observations", "1"]).splitlines()[0])
        assert sample["generation"] == 3 and sample["x_m"] == 1, sample
        latest = json.loads(subprocess.check_output([*cmd, "observations", "1"]).splitlines()[-1])
        assert [latest[k] for k in ("x_m","y_m","z_m")] == [9,2,1], latest
        assert abs(sample["left_knee_deg"] - 180) < .01 and sample["torso_deg"] == 0
        # A predicted position is not an observation: the person is out of view, kept in the graph and moving in belief.
        stored = lambda: subprocess.check_output([*cmd, "observations", "1"])
        before = stored()
        for i in range(22, 34):
            p = wm.get_node("person_2")
            p.attrs["human_detection_alive"] = d.Attribute(False, 41)
            p.attrs["human_track_state"] = d.Attribute(np.array([i,2,.8,0,.1,0,.1],dtype=np.float32), 41)
            p.attrs["human_here_p"] = d.Attribute(.8, 41)
            wm.update_node(p)
            s.attrs["skeleton_frame_id"] = d.Attribute(i, 41)
            s.attrs["skeleton_ids"] = d.Attribute(np.array([] if i < 28 else [2], dtype=np.float32), 41)
            wm.update_node(s)
            time.sleep(.1)
        assert stored() == before, "a predicted position was stored as an observation"
        time.sleep(.6)
        assert data == subprocess.check_output([*cmd, "encounters"])
        subprocess.check_call([*cmd, "link", "1", "1"])
        assert len(subprocess.check_output([*cmd, "bones", "1"]).splitlines()) == 7
        assert len(subprocess.check_output([*cmd, "atlas", "1"]).splitlines()) == 1
        assert json.loads(subprocess.check_output([*cmd,"atlas","1"]))["region_mask"] == 3
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert proc.returncode == 0
    assert wm.get_node("lthm_agent 39") is None
    print("DSR smoke passed")
