import math
import unittest

import pandas as pd

from tools.existence import census as c


def traj():
    return pd.DataFrame({"wall_ms": [1000, 2000, 3000, 4000], "robot_x": [0.0, 1.0, 2.0, 3.0],
                         "robot_y": [0.0] * 4, "robot_yaw": [0.0, 0.1, 0.2, 0.3]})


def look(stamp, L0, Lp, L, hit, first=0, cell=1, t_s=0.0):
    return dict(id="7", stamp_ms=stamp, t_s=t_s, looked=1, first=first, hit=hit, pd=0.9, pd_cell=0.9, m_cell=0.9, cell=cell,
                rho=0.5, run0=0, absent_q=0.1, L0=L0, L_pred=Lp, L=L)


class CensusTest(unittest.TestCase):
    def test_fall_start_last_local_max(self):
        self.assertEqual(c.fall_start([0, 1, 3, 2, 4, 1, -0.1]), 4)

    def test_fall_start_monotone(self):
        self.assertEqual(c.fall_start([5, 4, 2, -0.1]), 0)

    def test_false_needs_later_birth(self):
        rem = {"id": "1", "t_wall": 100.0}
        k = lambda births: c.classify(rem, births, "CHAIR_1")[0]
        self.assertEqual(c.classify(rem, [("2", 103.0, "CHAIR_1")], "CHAIR_1"), ("false", "2", 3.0))
        self.assertEqual(k([("2", 97.0, "CHAIR_1")]), "kept_gt")
        self.assertEqual(k([("1", 103.0, "CHAIR_1")]), "kept_gt")
        self.assertEqual(k([("2", 106.0, "CHAIR_1")]), "kept_gt")
        self.assertEqual(k([("2", 103.0, "CHAIR_2")]), "kept_gt")

    def test_phantom_kind(self):
        self.assertEqual(c.classify({"id": "1", "t_wall": 1.0}, [], "")[0], "phantom")
        self.assertEqual(c.classify({"id": "1", "t_wall": 1.0}, [], "?ungradable")[0], "other")

    def test_join_uses_stamp_ms(self):
        # t_s says 0 (would be the first row); stamp_ms says 3000 -> x = 2.0
        self.assertEqual(c.robot_pose_at(traj(), 3000)[0], 2.0)
        rows = pd.DataFrame([look(1000, 5, 5, 6, 1, first=0, t_s=0.0), look(3000, 6, 6, 5, 0, t_s=0.0),
                             look(4000, 5, 5, 4, 0, t_s=0.0)])
        summ, per = c.fall_decomposition(rows, traj())
        self.assertEqual(per["robot_dx_m"].tolist(), [0.0, 2.0, 1.0])  # poses at stamps 1000, 3000, 4000
        self.assertAlmostEqual(summ["robot_disp_m"], 3.0)

    def test_removal_without_tape_rows(self):
        nodes = pd.DataFrame([dict(agent="chair_concept", name="chair_1", id="9", t=1.0, gt="CHAIR_1")])
        tracks = pd.DataFrame({"wall_ms": [], "agent": [], "node_id": [], "exist_L": [], "exist_p": []})
        ex = pd.DataFrame([look(1000, 0, 0, 1, 1, first=1)])
        ex["agent"] = "chair_concept"
        rem = [dict(agent="chair_concept", id="9", path="class", t_wall=10.0, L_occ=math.nan, in_room=math.nan)]
        rdf, fdf = c.build_removals(rem, nodes, tracks, traj(), ex)
        self.assertTrue(bool(rdf["no_tape_rows"].iloc[0]))
        self.assertTrue(math.isnan(rdf["fall_dL"].iloc[0]))
        self.assertEqual(len(fdf), 0)

    def test_dL_parts_sum(self):
        rows = pd.DataFrame([look(1000, 0, 0, 7, 1, first=1), look(2000, 7, 6.5, 5.0, 0), look(3000, 5, 4.6, 3.0, 0),
                             look(4000, 3, 2.8, 1.0, 0)])
        summ, per = c.fall_decomposition(rows, traj())
        self.assertEqual(summ["n_fall_looks"], 3)
        self.assertAlmostEqual(summ["fall_dL"], summ["fall_dL_predict"] + per["dL_look"].sum(), places=9)
        self.assertAlmostEqual(summ["fall_dL"], 1.0 - 7.0, places=9)


if __name__ == "__main__":
    unittest.main()
