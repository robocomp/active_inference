"""Black-box tests of the compiled CLI and persistent store."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cmd = [ROOT / "run.sh", "--db", self.path / "test.sqlite"]

    def call(self, *args):
        output = subprocess.check_output([*self.cmd, *args])
        return [json.loads(row) for row in output.splitlines()]

    def replay(self, frames):
        path = self.path / "input.jsonl"
        path.write_text("".join(json.dumps(dict(ms=ms, people=people)) + "\n"
                                for ms, people in frames))
        return self.call("replay", path)

    def test_group(self):
        pair = [[1, 2, "room_1"], [2, 3, "room_1"]]
        frames = [(ms, pair) for ms in (0, 1000, 2000, 3000, 4000, 7000)]
        frames += [(ms, [pair[0], [2, 3, "room_2"]]) for ms in range(8000, 13000, 1000)]
        self.assertEqual(self.replay(frames), [dict(id=1, stamp=3000, room="room_1",
                                                     kind="co_presence", encounters=[1, 2])])
        self.assertEqual(len(self.call("encounters")), 5)
        self.assertEqual(len(self.call("surprises")), 1)

    def test_profiles(self):
        self.assertEqual(self.call("create", "Ana"), [{"profile": 1}])
        for day in [0, 1]:
            start = 1800000000000 + day * 86400000
            self.replay([(start+i, [[10, 1, "room_1"]]) for i in (0, 100, 200)])
            self.call("link", str(day+1), "1")
        self.replay([(start+210, [[10, 1, "room_1"]])])
        self.assertIsNone(self.call("encounters")[2]["profile"])
        self.assertEqual(self.call("history", "1")[-1]["days"], 2)
        self.call("unlink", "1")
        self.assertEqual(self.call("history", "1")[-1]["observed_days"], 1)
        self.call("rename", "1", "Anna")
        self.assertEqual(self.call("profiles")[0]["name"], "Anna")
        self.assertEqual(len(self.call("edits")), 5)

    def test_invalid_link_is_atomic(self):
        self.call("replay", ROOT / "tests/pair.jsonl")
        failed = subprocess.run([*self.cmd, "link", "1", "99"], capture_output=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(self.call("edits"))
        self.assertIsNone(self.call("encounters")[0]["profile"])

    def test_trajectory(self):
        def person(room, x):
            return [10, 1, room, dict(x_m=x, y_m=1, z_m=.9, confidence=.8, posture="standing", motion="moving", speed_mps=.6)]
        self.replay([(100, [person("room_1", 1)]), (300, [person("room_1", 2)]),
                     (500, [[10, 1, "room_1"]]), (700, [person("room_2", 7)])])
        first, second = self.call("encounters")
        self.assertEqual((first["samples"], first["positions"], first["span_ms"]), (3, 2, 400))
        self.assertEqual(second["room"], "room_2")
        self.call("create", "Ana")
        for eid in ["2", "1"]:
            self.call("link", eid, "1")
        path = self.call("trajectory", "1")
        self.assertEqual([p["motion"] for p in path], ["moving", "moving", None, "moving"])
        self.assertEqual([p["x_m"] for p in path], [1, 2, None, 7])
        self.assertEqual([p["encounter"] for p in path], [1, 1, 1, 2])
        self.call("unlink", "1")
        self.assertEqual(len(self.call("trajectory", "1")), 1)
        self.assertEqual(len(self.call("observations", "1")), 3)
