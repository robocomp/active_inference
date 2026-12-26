import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tools.existence import focus_score as fs


def sq(cx, cy, s=1.0):
    return fs.rect(cx, cy, 0.0, s, s)


def straight_gt(x0=0.0, speed=1.0, n=21, dt=1000, yaw=-math.pi / 2, t0=1_000_000):
    """Robot driving +x (forward = yaw + pi/2 = 0)."""
    t = t0 + dt * np.arange(n)
    return fs.Gt(t, x0 + speed * np.arange(n) * dt / 1000.0, np.zeros(n), np.full(n, yaw))


def focus_rows(cycles):
    """cycles: list of (stamp, cycle, [(node_id, r_touch, path_focus, target_focus), ...])."""
    rows = []
    for st, c, objs in cycles:
        for nid, r, pf, tf in objs:
            rows.append(dict(stamp_ms=st, cycle=c, progress_m=0.0, robot_x=0.0, robot_y=0.0, robot_yaw=0.0, node_id=nid, node_name="o" + nid,
                             p_exist=1.0, pos_var_m2=0.01, r_touch=r, s_peak_m=0.0, path_focus=pf, target_focus=tf))
    return pd.DataFrame(rows).astype({"node_id": "string"})


class Geometry(unittest.TestCase):
    def test_distance_disjoint_overlap_plus(self):
        a = np.stack([sq(0, 0)])
        self.assertAlmostEqual(fs.convex_distance(a, sq(3, 0))[0], 2.0)
        self.assertAlmostEqual(fs.convex_distance(a, sq(3, 3))[0], 2 * math.sqrt(2))
        self.assertEqual(fs.convex_distance(a, sq(0.5, 0.2))[0], 0.0)
        plus = np.stack([fs.rect(0, 0, 0, 4.0, 0.2)])           # a cross: no vertex of either inside the other
        self.assertEqual(fs.convex_distance(plus, fs.rect(0, 0, 0, 0.2, 4.0))[0], 0.0)

    def test_footprint_is_controllers_hull(self):
        self.assertEqual(len(fs.BODY), 8)
        self.assertAlmostEqual(np.abs(fs.BODY[:, 0]).max(), 0.284)
        self.assertAlmostEqual(np.abs(fs.BODY[:, 1]).max(), 0.230)
        b = fs.body_at(0, 0, -math.pi / 2)                       # forward (+y) -> +x
        self.assertAlmostEqual(b[:, 0].max(), 0.230)
        self.assertAlmostEqual(b[:, 1].max(), 0.284)

    def test_nearest_face_and_a2(self):
        gt = fs.rect(2.0, 0.0, 0.0, 1.0, 1.0)                    # near face x = 1.5
        pub = fs.rect(2.1, 0.0, 0.0, 1.0, 1.0)                   # published 10 cm farther
        d, fwd, lat = fs.a2_error((0.0, 0.0), -math.pi / 2, pub, gt)   # robot heading +x
        self.assertAlmostEqual(d, 0.1)
        self.assertAlmostEqual(fwd, 0.1)
        self.assertAlmostEqual(lat, 0.0)
        d2, fwd2, lat2 = fs.a2_error((0.0, 0.0), -math.pi / 2, fs.rect(1.9, 0.1, 0.0, 1.0, 1.0), gt)
        self.assertAlmostEqual(d2, -0.1)                         # closer than truth: negative
        self.assertAlmostEqual(fwd2, -0.1)
        self.assertAlmostEqual(lat2, 0.0)   # the foot of the robot on each face is at y = 0

    def test_a2_inside_is_negative(self):
        d, _ = fs.nearest_face(sq(0, 0, 2.0), np.array([0.5, 0.0]))
        self.assertAlmostEqual(d, -0.5)


class Sweep(unittest.TestCase):
    def test_travel_cut_at_L(self):
        g = straight_gt()
        pl, travel = g.sweep(1_000_500)
        self.assertAlmostEqual(travel, 1.5, places=6)
        self.assertAlmostEqual(pl[0][0], 0.5, places=6)
        self.assertAlmostEqual(pl[-1][0], 2.0, places=6)
        steps = np.hypot(np.diff([p[0] for p in pl]), np.diff([p[1] for p in pl]))
        self.assertLessEqual(steps.max(), fs.STEP_M + 1e-9)

    def test_stationary_and_end_of_run(self):
        g = fs.Gt([0, 1000, 2000], [0, 0, 0], [0, 0, 0], [0, 0, 0])
        pl, travel = g.sweep(500)
        self.assertEqual(travel, 0.0)
        self.assertGreaterEqual(len(pl), 1)
        g2 = straight_gt(n=3)
        _, tr = g2.sweep(1_000_000)
        self.assertAlmostEqual(tr, 1.5)           # 2 m exist, L = 1.5 is covered
        _, tr2 = g2.sweep(1_001_500)
        self.assertLess(tr2, 1.5)

    def test_outside_gt_pose(self):
        self.assertIsNone(straight_gt().sweep(5)[0])

    def test_clearances_swept_body(self):
        g = straight_gt()
        pl, _ = g.sweep(1_000_000)
        cl = fs.true_clearances(pl, {"near": sq(1.0, 1.0, 0.2), "far": sq(1.0, 3.0, 0.2), "ahead": sq(5.0, 0.0, 0.2)})
        self.assertAlmostEqual(cl["near"], 1.0 - 0.1 - 0.284, places=6)     # lateral half-width of the body is 0.284
        self.assertAlmostEqual(cl["far"], 3.0 - 0.1 - 0.284, places=6)
        self.assertAlmostEqual(cl["ahead"], 5.0 - 0.1 - (1.5 + 0.23), places=6)   # body front reaches 1.5 + 0.23


class F1(unittest.TestCase):
    def test_hit_curve(self):
        g = straight_gt()
        fp = {"NEAR": fs.rect(5.0, 0.6, 0.0, 20.0, 0.2), "FAR": fs.rect(5.0, 3.0, 0.0, 20.0, 0.2)}   # long walls: clearance constant along the route
        node_gt = {"1": "NEAR", "2": "FAR"}
        f = focus_rows([(1_000_000, 0, [("1", 0.9, 1, 0), ("2", 0.1, 0, 0)]),        # right
                        (1_002_000, 2, [("1", 0.1, 0, 0), ("2", 0.9, 1, 0)]),        # wrong
                        (1_004_000, 4, [("9", 0.5, 1, 0)]),                           # slot node with no GT: a miss
                        (1_006_000, 6, [("1", float("nan"), 0, 0)])])                 # no slot: apart
        df, curve, c = fs.f1_curve(f, g, fp, node_gt)
        self.assertEqual(c["cycles_with_slot"], 3)
        self.assertEqual(c["cycles_no_slot"], 1)
        self.assertEqual(df["hit"].tolist(), [True, False, False])
        self.assertTrue(all(abs(df["clearance"] - (0.6 - 0.1 - 0.284)) < 1e-9))
        self.assertEqual(int(curve["cycles"].sum()), 3)
        row = curve[(curve.clearance_lo <= 0.216) & (curve.clearance_hi > 0.216)].iloc[0]
        self.assertEqual((int(row.cycles), int(row.hits)), (3, 1))
        self.assertAlmostEqual(c["hit_all"], 1 / 3)

    def test_ids_are_never_float(self):
        big = "35812606568562695"
        f = focus_rows([(1_000_000, 0, [(big, 0.9, 1, 0)])])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "controller_focus.csv"
            f.to_csv(p, index=False)
            self.assertEqual(fs.read_focus(p)["node_id"].iloc[0], big)
        self.assertNotEqual(str(int(float(big))), big)           # float64 would have rounded it


class F2(unittest.TestCase):
    def test_switches_dwell_same_object(self):
        f = focus_rows([(0, 0, [("a", 1, 1, 0)]), (1000, 2, [("a", 1, 1, 0)]), (3000, 4, [("b", 1, 1, 0)]),
                        (4000, 6, [("c", 1, 1, 0)]), (6000, 8, [("a", 1, 1, 0)]), (60000, 10, [("a", 1, 1, 0)])])
        r = fs.f2_switching(f, {"a": "X", "b": "X", "c": "Y"})
        self.assertEqual(r["switches"], 3)
        self.assertEqual(r["same_object"], 1)                     # a -> b
        self.assertEqual(r["diff_object"], 2)                     # b -> c, c -> a
        self.assertAlmostEqual(r["span_min"], 1.0)
        self.assertAlmostEqual(r["per_min"], 3.0)
        self.assertEqual(r["dwell_s"], [3.0, 1.0, 2.0])

    def test_no_slot_cycles_are_not_switches(self):
        f = focus_rows([(0, 0, [("a", 1, 1, 0)]), (1000, 2, [("a", 0.0, 0, 0)]), (2000, 4, [("a", 1, 1, 0)])])
        self.assertEqual(fs.f2_switching(f, {})["switches"], 0)


class F3(unittest.TestCase):
    def test_ratio_and_zero_second(self):
        f = focus_rows([(0, 0, [("a", 0.8, 1, 0), ("b", 0.2, 0, 0), ("c", 0.0, 0, 0)]),
                        (1, 2, [("a", 0.5, 1, 0), ("b", 0.0, 0, 0)]),
                        (2, 4, [("a", 0.0, 0, 0), ("b", 0.0, 0, 0)]),
                        (3, 6, [("a", float("nan"), 0, 0)]),
                        (4, 8, [("a", 0.4, 1, 0)])])
        r = fs.f3_margin(f)
        self.assertEqual(r["cycles"], 4)
        self.assertEqual(r["top_zero"], 1)
        self.assertEqual(r["second_zero"], 2)                     # cycle 2 (second 0) and cycle 8 (alone)
        self.assertEqual(r["ratios"].tolist(), [4.0])


class F4(unittest.TestCase):
    def test_ctrl_lines_and_cycle_rate(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "controller.log"
            p.write_text("noise\n[CTRL] fps=100.0 cpu=4% period mean 10.0 ms  WORST 11.0 ms\n[CTRL] fps=20.0 cpu=40% period mean 50.0 ms  WORST 90.5 ms\n")
            f = focus_rows([(0, 0, [("a", 1, 1, 0)]), (100, 2, [("a", 1, 1, 0)]), (200, 4, [("a", 1, 1, 0)])])
            r = fs.f4_rate(p, f)
        self.assertEqual(r["lines"], 2)
        self.assertEqual(r["fps"].tolist(), [100.0, 20.0])
        self.assertEqual(r["worst"].tolist(), [11.0, 90.5])
        self.assertAlmostEqual(r["cycle_rate_hz"], 20.0)         # 4 cycles in 0.2 s


class Timeline(unittest.TestCase):
    def test_focus_held_until_next_cycle(self):
        f = focus_rows([(1000, 0, [("a", 1, 1, 0), ("b", 0, 0, 0)]), (2000, 2, [("a", 0, 0, 0), ("b", 1, 0, 1)]), (3000, 4, [("a", 0, 0, 0)])])
        tl = fs.FocusTimeline(f)
        self.assertEqual(tl.state("a", 1500), "focused")
        self.assertEqual(tl.state("a", 2000), "unfocused")
        self.assertEqual(tl.state("b", 2500), "focused")          # target slot counts
        self.assertEqual(tl.state("b", 1500), "unfocused")
        self.assertEqual(tl.state("a", 500), "unlogged")
        self.assertEqual(tl.state("a", 3500), "unlogged")
        self.assertIn("a", tl.ever)
        self.assertIn("b", tl.ever)


if __name__ == "__main__":
    unittest.main()
