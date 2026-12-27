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

    def test_identity(self):
        shape = [.31, .26, .43, .44, .42, .29, .55]

        def see(lengths):
            self.replay([(1000, [[10, 1, "room_1", {"bones_m": lengths}]])])

        def score(i):
            return self.call("identify", str(i))[0]

        see(shape)
        self.call("create", "Ana")
        self.call("link", "1", "1")
        self.assertEqual(len(self.call("bones", "1")), 7)
        self.assertEqual(score(1)["unknown_probability"], 1)
        see([x+.005 for x in shape])
        self.assertEqual(score(2)["suggestion"], 1)
        self.assertIsNone(score(2)["confirmed"])
        self.assertEqual(len(self.call("trajectory", "1")), 1)
        see([x*1.35 for x in shape])
        self.assertGreater(score(3)["unknown_probability"], .95)
        see(shape[:4]+[0,0,0])
        self.assertEqual(score(4)["candidates"], [])
        see(shape)
        self.call("create", "Bob")
        self.call("link", "5", "2")
        ambiguous = score(2)
        self.assertIsNone(ambiguous["suggestion"])
        a, b = ambiguous["candidates"]
        self.assertAlmostEqual(a["probability"], b["probability"])
        self.assertAlmostEqual(ambiguous["unknown_probability"] + a["probability"] + b["probability"],1)
        self.call("unlink", "5")
        self.assertEqual(self.call("bones","2"), [])
        self.assertEqual(score(2)["suggestion"], 1)

    def test_shadow_atlas(self):
        def view(i, quality=.95):
            embedding = [float(j == i) for j in range(384)]
            return [[10, 1, "room_1", dict(dinov3=embedding,view_quality=quality)]]
        for name in ("Ana","Bob"):
            self.call("create", name)
        self.replay([(1000,view(0,.8)),(1200,view(0)),(1400,view(0,.7))])
        self.call("link","1","1")
        self.assertEqual(len(self.call("atlas","1")),1)
        self.assertEqual(self.call("atlas","1")[0]["quality"],.95)
        self.assertEqual(self.call("identify","1")[0]["candidates"],[])
        self.replay([(2000,view(1))])
        self.call("link","2","2")
        self.replay([(3000,view(0))])
        score=self.call("identify","3")[0]
        self.assertTrue(score["shadow"])
        self.assertEqual(score["candidates"][0]["id"],1)
        self.assertGreater(score["candidates"][0]["probability"],.8)
        self.assertIsNone(score["suggestion"])  # below .85 with two eligible profiles
        self.assertIsNone(score["confirmed"])
        self.assertEqual(self.call("identify-bones","3")[0]["candidates"],[])
        self.assertEqual(len(self.call("trajectory","1")),3)
        self.call("link","3","2")
        self.assertEqual(self.call("identify","3")[0]["confirmed"],2)
        self.call("unlink","3")
        self.call("unlink","1")
        self.assertEqual(self.call("atlas","1"),[])
        self.assertIsNone(self.call("identify","3")[0]["suggestion"])
        self.replay([(4000,view(1,.1)),(4100,view(-1))])
        self.assertEqual(self.call("identify","4")[0]["candidates"],[])
        self.replay([(5000+100*i,view(i)) for i in range(12)])
        self.call("link","5","1")
        self.assertEqual(len(self.call("atlas","1")),8)

    def test_atlas_breaks_anatomy_tie_without_linking(self):
        def observe(index, stamp):
            metrics = {"bones_m":[.31,.26,.43,.44,.42,.29,.55],
                       "dinov3":[float(i==index) for i in range(384)],"view_quality":.95}
            self.replay([(stamp,[[11,2,"room_1",metrics]])])
        for index in (0,1):
            observe(index,1000)
            uid=str(index+1)
            self.call("create","avatar"+uid)
            self.call("link",uid,uid)
        observe(1,2000)
        self.assertIsNone(self.call("identify-bones","3")[0]["suggestion"])
        self.assertEqual(self.call("identify","3")[0]["suggestion"],2)
        self.assertIsNone(self.call("encounters")[2]["profile"])
        observe(1,1000+86400000*60)
        self.assertIsNone(self.call("identify","4")[0]["suggestion"])
        self.assertEqual(len(self.call("edits")),4)

    def test_regional_colour(self):
        def see(upper,lower,feet,stamp):
            metrics={"dinov3":[1]+[0]*383,"view_quality":.98,
                     "region_hs":[float(i==k) for k in (upper,lower,feet) for i in range(64)]}
            self.replay([(stamp,[[11,2,"room_1",metrics]])])
        for i in (0,1):
            see(i,1-i,3,1000)
            self.call("create","avatar"+str(i))
            self.call("link",str(i+1),str(i+1))
        see(1,0,-1,2000)
        baseline=self.call("identify-dino","3")[0]
        self.assertAlmostEqual(*[c["probability"] for c in baseline["candidates"]])
        score=self.call("identify","3")[0]
        self.assertTrue(score["shadow"])
        match,other=score["candidates"]
        self.assertEqual(match["id"],2)
        self.assertGreater(match["probability"],other["probability"])
        self.assertEqual(match["upper_hs"],1)
        self.assertEqual(other["lower_hs"],0)
        self.assertNotIn("footwear_hs",match)
        self.assertEqual(self.call("atlas","1")[0]["region_mask"],7)
        self.assertIsNone(self.call("encounters")[2]["profile"])
        see(1,0,-1,1000+86400000*10)
        self.assertLess(abs(self.call("identify","4")[0]["candidates"][0]["colour_log_weight"]),.001)
        self.assertEqual(len(self.call("edits")),4)
