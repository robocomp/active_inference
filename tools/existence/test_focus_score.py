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


WBT = """
DEF DOOR_0 Door {
  hidden translation_4 0.575 -0.376 3.0e-12
  hidden rotation_4 0 0 -1 1.5708
  translation -3.5 7.0 0
  rotation 0 0 -1 1.57
  name "Door"
  size 0.1 1 2.1
  position -1.57
}
Wall { translation 1 2 3 }
DEF DOOR_1 Door {
  translation -4.0 9.5 0
  rotation 0 0 1 -1.5
  size 0.12 0.9 2.1
}
"""


class DoorGt(unittest.TestCase):
    def test_read_wbt_doors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.wbt"
            p.write_text(WBT)
            ds = fs.read_wbt_doors(p)
        self.assertEqual(sorted(ds), ["DOOR_0", "DOOR_1"])
        d0, d1 = ds["DOOR_0"], ds["DOOR_1"]
        self.assertEqual((d0.cx, d0.cy, d0.yaw, d0.width, d0.t), (-3.5, 7.0, -1.57, 1.0, 0.1))     # axis -z: yaw = -theta
        self.assertEqual((d1.cx, d1.cy, d1.yaw, d1.width, d1.t), (-4.0, 9.5, -1.5, 0.9, 0.12))      # axis +z: yaw = +theta

    def test_door_posts(self):
        a, b = fs.door_posts(fs.Door(0.0, 0.0, 0.0, 1.0, 0.1))
        self.assertTrue(np.allclose(a, fs.rect(0.0, -0.55, 0.0, 0.1, 0.1)))
        self.assertTrue(np.allclose(b, fs.rect(0.0, 0.55, 0.0, 0.1, 0.1)))      # the opening runs along local y
        a, b = fs.door_posts(fs.Door(1.0, 2.0, math.pi / 2, 1.0, 0.1))          # opening now along world -x
        self.assertTrue(np.allclose(sorted([a.mean(0)[0], b.mean(0)[0]]), [0.45, 1.55]))
        self.assertTrue(np.allclose([a.mean(0)[1], b.mean(0)[1]], [2.0, 2.0]))

    def test_doors_crossed_only_through_the_opening(self):
        d = {"D": fs.Door(0.0, 0.0, 0.0, 1.0, 0.1)}                            # opening along y, wall normal along x
        self.assertEqual(fs.doors_crossed(np.array([[-1.0, 0.1], [1.0, 0.1]]), d), ["D"])
        self.assertEqual(fs.doors_crossed(np.array([[-1.0, 0.6], [1.0, 0.6]]), d), [])    # through the wall beside it


class LogToWorld(unittest.TestCase):
    def test_round_trip_and_heading(self):
        row = dict(robot_x=2.0, robot_y=-1.0, robot_yaw=0.3)
        m = fs.log_to_world(row, (5.0, 4.0, 1.3))
        self.assertTrue(np.allclose(m(np.array([2.0, -1.0])), [5.0, 4.0]))                 # the robot lands on the gt pose
        fwd_log = np.array([2.0, -1.0]) + np.array([math.cos(0.3 + math.pi / 2), math.sin(0.3 + math.pi / 2)])
        fwd_w = np.array([5.0, 4.0]) + np.array([math.cos(1.3 + math.pi / 2), math.sin(1.3 + math.pi / 2)])
        self.assertTrue(np.allclose(m(fwd_log), fwd_w))                                    # forward axis maps to forward axis
        self.assertTrue(np.allclose(m(np.array([[2.0, -1.0], [3.0, -1.0]]))[1], [5.0 + math.cos(1.0), 4.0 + math.sin(1.0)]))


class TrueFocus(unittest.TestCase):
    def path(self):
        g = straight_gt()
        pl, _ = g.sweep(1_000_000)
        return pl, fs.arc_lengths(pl)

    def test_nearest_wins_and_none_is_empty(self):
        pl, arcs = self.path()
        fp = {"NEAR": sq(1.0, 0.6, 0.1), "FAR": sq(1.0, 1.2, 0.1)}
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.9), "NEAR")                       # 0.6 m is inside R, 1.2 m is not
        self.assertEqual(fs.true_focus(pl, arcs, {"FAR": fp["FAR"]}, R=0.9), "")
        self.assertEqual(fs.true_focus(pl, arcs, {}, R=0.9), "")

    def test_first_reached_not_least_distance(self):
        pl, arcs = self.path()
        fp = {"SOON": sq(0.1, 0.8, 0.1),        # enters R at the start, never closer than 0.75
              "LATE": sq(1.4, 0.3, 0.1)}        # much closer (0.25) but first inside R only after ~0.5 m of travel
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.9), "SOON")

    def test_tie_goes_to_smaller_distance_then_name(self):
        pl, arcs = self.path()
        fp = {"B": sq(0.0, 0.7, 0.1), "A": sq(0.0, -0.5, 0.1)}                          # both in R at s=0; A is closer
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.9), "A")
        fp = {"B": sq(0.0, 0.7, 0.1), "A": sq(0.0, -0.7, 0.1)}
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.9), "A")

    def test_door_is_its_posts_not_the_opening(self):
        pl, arcs = self.path()
        door = fs.Door(1.0, 0.0, 0.0, 1.0, 0.1)                                         # opening spans y in [-.5,.5]; wall normal along x
        fp = {"DOOR_0": fs.door_posts(door)}
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.3), "")                         # the robot passes through the gap: posts 0.5 away
        self.assertEqual(fs.true_focus(pl, arcs, fp, R=0.6), "DOOR_0")


class DoorNodes(unittest.TestCase):
    def cent(self, nid, name, x, y, n=5):
        return pd.DataFrame(dict(node_id=[nid] * n, node_name=[name] * n, wx=[x] * n, wy=[y] * n))

    def test_inside_vs_outside_half_width(self):
        doors = {"DOOR_0": fs.Door(0.0, 0.0, 0.0, 1.0, 0.1), "DOOR_1": fs.Door(5.0, 0.0, 0.0, 1.0, 0.1)}
        c = pd.concat([self.cent("1", "door_1", 0.4, 0.1), self.cent("2", "door_22", 0.6, 0.0),      # 0.41 < 0.5 mapped; 0.6 > 0.5 not
                       self.cent("3", "door_3", 4.9, -0.2), self.cent("4", "chair_1", 0.0, 0.0)])
        m = fs.map_door_nodes(c, doors)
        self.assertEqual(m, {"1": "DOOR_0", "3": "DOOR_1"})                              # chair is not a door; 2 stays unmapped


class F1v2(unittest.TestCase):
    def test_hits_by_the_same_rule(self):
        g = straight_gt()
        fp = {"NEAR": sq(1.0, 0.6, 0.1)}
        node_gt = {"1": "NEAR", "2": "OTHER"}
        def rows(stamp, cyc, nid, slot):
            return dict(stamp_ms=stamp, cycle=cyc, node_id=nid, node_name="o" + nid, path_focus=slot, r_touch=0.0)
        f = pd.DataFrame([rows(1_000_000, 0, "1", 1),           # true NEAR, slot NEAR: hit
                          rows(1_002_000, 2, "2", 1),           # true NEAR (sweep from t=2 s still passes it? x in 2..3.5: no)
                          rows(1_003_000, 4, "1", 0),
                          rows(1_000_000, 6, "1", 0)]).astype({"node_id": "string"})
        f.loc[f.cycle == 6, "stamp_ms"] = 1_000_000              # true NEAR, slot empty: miss
        f.loc[f.cycle == 4, "stamp_ms"] = 1_005_000              # x 5..: nothing in R, slot empty: hit
        f.loc[f.cycle == 2, "stamp_ms"] = 1_006_000              # nothing in R but slot filled: miss
        df, s = fs.f1_v2(f, g, fp, node_gt, R=0.9)
        by = dict(zip(df["cycle"], df["hit"]))
        self.assertEqual(by, {0: True, 2: False, 4: True, 6: False})
        self.assertEqual((s["filled_truth"], s["filled_hits"], s["empty_truth"], s["empty_hits"]), (2, 1, 2, 1))
        self.assertAlmostEqual(s["hit_all"], 0.5)


class V2Section(unittest.TestCase):
    def test_synthetic_run_end_to_end(self):
        """Robot drives +x through a door at x = 5 (opening centred on the path); the log frame is a rotated/shifted copy of the world."""
        g = straight_gt(n=21)                                    # x = 0..20 m, 1 m/s, stamps 1_000_000 + 1000 k
        door = fs.Door(5.0, 0.0, 0.0, 1.0, 0.1)
        th, off = 0.5, np.array([100.0, 200.0])
        R = fs.rot(th)
        to_log = lambda p: R @ np.asarray(p, float) + off      # world -> log; log yaw = world yaw + th
        rows = []
        for k, cyc in enumerate((0, 7, 14)):
            t = 1_000_000 + 1000 * (3 + 2 * k)                 # x = 3, 5, 7
            rx, ry = to_log((3.0 + 2 * k, 0.0))
            cx, cy = to_log((5.0, 0.0))
            for nid, nm, sl in (("77", "door_1", 1 if k == 0 else 0), ("88", "door_22", 0)):
                ox, oy = (cx, cy) if nid == "77" else tuple(to_log((5.1, 0.3)))   # a second door node 0.32 m off-centre: < w/2, maps too
                rows.append(dict(stamp_ms=t, cycle=cyc, robot_x=rx, robot_y=ry, robot_yaw=-math.pi / 2 + th, node_id=nid, node_name=nm,
                                 path_focus=sl, r_touch=0.0, q_zone=0.9, s_enter_m=0.0, obj_cx=ox, obj_cy=oy,
                                 plan_step="1:open room_2", plan_target="door_1" if nid == "77" else "", plan_target_id="77" if nid == "77" else "0"))
        f = pd.DataFrame(rows).astype({"node_id": "string"})
        legs = pd.DataFrame(dict(leg=[1], t0_ms=[1_000_000], t1_ms=[1_020_000]))
        out = []
        sm = fs.v2_section(out.append, "synthetic", Path("/nonexistent"), f, g, {}, {}, Path("/tmp"), legs, doors={"DOOR_0": door})
        txt = "\n".join(out)
        self.assertIn("median residual", txt)
        self.assertIn("R = 0.9", txt)                                         # no overlay config: the default, announced
        self.assertEqual(sm["F1v2_summary"]["cycles"], 3)
        # cycle 0 (x=3): the door posts (x=5, y=+-0.55) are within 0.9 m of the path centre only from x~4.2 -> inside the 1.5 m sweep; slot = door_1: hit
        self.assertTrue(bool(sm["F1v2"].set_index("cycle").loc[0, "hit"]))
        self.assertEqual(sm["plan"].iloc[0]["crossed"], ["DOOR_0"])
        self.assertTrue(bool(sm["plan"].iloc[0]["match"]))
        self.assertEqual(len(sm["plan_A"]) > 0, True)
        self.assertLess(fs.med(sm["plan_A"]["e_xy"]), 1e-6)                   # the mapped door centre is the GT door centre


class PlanFixes(unittest.TestCase):
    def test_repeated_label_is_two_steps(self):
        g = straight_gt(n=21)
        f = pd.DataFrame(dict(stamp_ms=[1_000_000 + 1000 * c for c in range(6)], cycle=range(6), node_id=["1"] * 6, node_name=["o"] * 6,
                              plan_step=["1:a", "1:a", "", "1:a", "2:b", "2:b"], plan_target=[""] * 6, plan_target_id=[""] * 6))
        ps, _ = fs.plan_steps(f, None, {}, {}, {}, g, f.iloc[:0])
        self.assertEqual(list(ps["step"]), ["1:a", "1:a", "2:b"])
        self.assertEqual(list(ps["cycles"]), [2, 1, 2])

    def test_unpositioned_target_claims_no_identity(self):
        g = straight_gt(n=21)
        f = pd.DataFrame(dict(stamp_ms=[1_000_000, 1_001_000], cycle=[0, 1], node_id=["1", "1"], node_name=["o", "o"], plan_step=["1:x", "1:x"],
                              plan_target=["door_3", "door_3"], plan_target_id=["55", "55"]))
        ps, pa = fs.plan_steps(f, None, {"55": "DOOR_0"}, {}, {}, g, f.iloc[:0])
        self.assertEqual(ps.iloc[0]["mapped_gt"], [])
        self.assertFalse(bool(ps.iloc[0]["match"]))
        self.assertEqual(len(pa), 0)

    def test_f1v2_excluding_the_plan_door(self):
        g = straight_gt()
        fp = {"DOOR_0": sq(1.0, 0.6, 0.1)}
        node_gt = {"1": "DOOR_0"}
        f = pd.DataFrame([dict(stamp_ms=1_000_000, cycle=0, node_id="1", node_name="door_1", path_focus=1, r_touch=0.0),
                          dict(stamp_ms=1_006_000, cycle=2, node_id="1", node_name="door_1", path_focus=0, r_touch=0.0)]).astype({"node_id": "string"})
        df, s = fs.f1_v2(f, g, fp, node_gt, R=0.9, plan_door={0: "DOOR_0"})
        self.assertEqual(s["excl_removed"], 1)
        self.assertEqual(s["excl_cycles"], 1)
        self.assertAlmostEqual(s["hit_all"], 1.0)           # cycle 0 hit, cycle 2 empty/empty hit
        _, s0 = fs.f1_v2(f, g, fp, node_gt, R=0.9)
        self.assertEqual(s0["excl_removed"], 0)

    def test_read_clearance_pref_pins_then_overlay_then_default(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d)
            R, note = fs.read_clearance_pref(c, "t")
            self.assertEqual(R, 0.9)
            self.assertIn("assumed", note)
            ov = c / "t_ov" / "fleet" / "controller" / "etc"
            ov.mkdir(parents=True)
            (ov / "config.toml").write_text("[Planner]\nClearancePref = 0.7\n")
            self.assertEqual(fs.read_clearance_pref(c, "t")[0], 0.7)
            (c / "t_pins.txt").write_text("x = 1\ncontroller: 125:ClearancePref = 0.55\n")
            R, note = fs.read_clearance_pref(c, "t")
            self.assertEqual(R, 0.55)
            self.assertIn("t_pins.txt", note)


class ReadFocusV2(unittest.TestCase):
    def test_plan_target_id_round_trips_as_string(self):
        big = "35812582677807119"
        f = pd.DataFrame(dict(stamp_ms=[1, 2, 3], cycle=[0, 1, 2], node_id=["1", "2", "3"], node_name=["a", "b", "c"],
                              plan_target_id=["", big, ""]))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "controller_focus.csv"
            f.to_csv(p, index=False)
            r = fs.read_focus(p)
        self.assertEqual(r["plan_target_id"].iloc[1], big)
        self.assertTrue(pd.isna(r["plan_target_id"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
