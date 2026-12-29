"""The track affordance of the actual C++ worker, on private DDS domain 85: synthetic skeletons, camera and claim."""
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import pydsr as d

root = Path(__file__).resolve().parents[1]
F32 = np.float32
JOINTS = [(0, 0, 1.8), (0, 0, 1.55)]
for sign in (-1, 1):
    JOINTS.extend([(sign * .2, 0, z) for z in (1.5, 1.2, .9)])
for sign in (-1, 1):
    JOINTS.extend([(sign * .12, 0, z) for z in (1, .5, 0)])
JOINTS.extend([(x, 0, 1.8) for x in (-.05, .05, -.1, .1)])
CAMERA_Z, RANGE = .945, 3.


class World:
    """retina's `skeleton` node, the camera and the controller's claim, as the worker sees them."""

    def __init__(self, graph):
        self.g, self.frame = graph, 0
        self.room = self.node("room", "room_1", level=1)
        # 90 degrees of horizontal view
        self.zed = self.node("rgbd", "zed", cam_rgb_focalx=640, cam_rgb_focaly=640, cam_rgb_width=1280,
                             cam_rgb_height=720, cam_rgb_depth=3, cam_rgb_cameraID=0)
        self.look(0.)
        self.node("semantic_grid", "skeleton", skeleton_count=0, skeleton_frame_id=0)

    def node(self, kind, name, **attrs):
        n = d.Node(41, kind, name)
        for k, v in attrs.items():
            n.attrs[k] = d.Attribute(v, 41)
        self.g.insert_node(n)
        return self.g.get_node(name)

    def look(self, yaw):
        """Zero looks along +y of the room, where the person stands."""
        d.rt_api(self.g).insert_or_assign_edge_RT(self.g.get_node("room_1"), self.zed.id, [0., 0., CAMERA_Z], [0., 0., yaw])

    def skeleton(self, seen, capture_ms=None):
        self.frame += 1
        s = self.g.get_node("skeleton")
        xyz = [c for x, y, z in JOINTS for c in (x, y + RANGE, z - CAMERA_Z)] if seen else []
        for k, v in dict(skeleton_kp_xyz=np.array(xyz, F32), skeleton_kp_conf=np.array([.9] * (len(xyz) // 3), F32),
                         skeleton_ids=np.array([0.] if seen else [], F32), skeleton_count=int(seen),
                         skeleton_frame_id=self.frame).items():
            s.attrs[k] = d.Attribute(v, 41)
        if capture_ms is not None:
            s.attrs["skeleton_timestamp_ms"] = d.Attribute(capture_ms, 41)
        self.g.update_node(s)

    def run(self, seconds, seen, until=lambda: False):
        """10 Hz of frames; returns the seconds it took until the condition held, or None."""
        t0 = time.time()
        while time.time() - t0 < seconds:
            assert worker.poll() is None, "the worker died"
            self.skeleton(seen)
            time.sleep(.1)
            if until():
                return time.time() - t0
        return None

    def get(self, node, attr):
        n = self.g.get_node(node)
        if n is None or attr not in n.attrs:
            return None
        value = n.attrs[attr].value     # a view into n: copied before n is freed
        return np.array(value) if isinstance(value, np.ndarray) else value

    def claim(self, active, pending):
        n = self.g.get_node("aff_person_0_track")
        n.attrs["active"], n.attrs["epistemic_pending"] = d.Attribute(active, 41), d.Attribute(pending, 41)
        self.g.update_node(n)


def main():
    global worker
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "etc").mkdir()
        w = World(d.DSRGraph(0, "track_test", 41, str(root.parent / "lthm_agent/lthm_root.json"), True, 85))
        config = (root / "etc/config.toml").read_text().replace("domain = 0", "domain = 85")
        config = config.replace("etc/postures.json", str(root / "etc/postures.json"))
        config = config.replace("etc/object_priors.toml", str(root / "etc/object_priors.toml"))
        for flag in ["tree", "graph", '"2d"', '"3d"']:
            config = config.replace(flag + " = true", flag + " = false")
        (tmp / "etc/config.toml").write_text(config)
        log = open(tmp / "log", "w+")
        worker = subprocess.Popen([root / "bin/human_concept", "etc/config.toml"], cwd=tmp, stdout=log, stderr=log,
                                  env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        try:
            track = lambda: w.get("person_0", "human_track_state")
            here = lambda: w.get("person_0", "human_here_p")
            gone = lambda: w.g.get_node("person_0") is None

            # Seen: the belief is on the person, and the offer never asks to be chosen.
            assert w.run(20, True, lambda: w.g.get_node("aff_person_0_track") is not None), "no track affordance was offered"
            w.run(1, True)
            assert here() > .97 and len(track()) == 7, (here(), track())
            assert np.allclose(track()[:4], [0, RANGE, 0, 0], atol=.15), track()
            assert abs(time.time() * 1000 - w.get("person_0", "human_track_stamp_ms")) < 500
            offer = lambda a: w.get("aff_person_0_track", a)
            assert offer("aff_kind") == "track" and offer("epistemic_gain") == 0
            contract = [offer(a) for a in ("aff_lasting", "aff_policy", "aff_valid_attr", "aff_goal_attrs")]
            assert contract == [True, "orient", "human_here_p", ""], contract
            epoch = offer("epistemic_target_epoch")

            # Tracked, and lost from view because the camera looks elsewhere: kept, and less and less certain.
            w.claim(True, True)
            w.look(math.pi)
            spread = track()[4]
            assert w.run(5, False, gone) is None, "a tracked person was removed while the camera looked elsewhere"
            now = (here(), track()[4], w.get("person_0", "human_detection_alive"))
            assert now[0] >= .5 and now[1] > spread and not now[2], (now, spread)
            assert abs(time.time() * 1000 - w.get("person_0", "human_track_stamp_ms")) < 500
            assert offer("epistemic_target_epoch") == epoch, "the offer changed while it was executed"

            # The camera looks at the place and nobody is there: gone, but the node waits for the claim to end.
            w.look(0.)
            took = w.run(6, False, lambda: here() < .5)
            assert took and took > .5, took
            assert w.run(1, False, gone) is None, "the person was removed under a live claim"
            w.claim(False, False)
            assert w.run(5, False, gone), "a lost person stayed after the claim ended"
            time.sleep(.3)
            assert w.g.get_node("aff_person_0_track") is None and w.g.get_node("aff_person_0") is None

            # Nobody tracks: removed after DeathFrames, as always.
            assert w.run(10, True, lambda: not gone())
            w.run(1, True)
            took = w.run(8, False, gone)
            assert took and took > 2, took
            print("Track smoke passed", flush=True)
        except BaseException:
            log.seek(0)
            print("".join(log.readlines()[-25:]))
            raise
        finally:
            worker.terminate()
            worker.wait(timeout=10)


if __name__ == "__main__":
    main()
