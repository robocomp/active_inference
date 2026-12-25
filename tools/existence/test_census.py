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
        rows = pd.DataFrame([look(1000, 0, 0, 6, 1, first=1, t_s=0.0), look(3000, 6, 6, 5, 0, t_s=0.0),
                             look(4000, 5, 5, 4, 0, t_s=0.0)])
        summ, per = c.fall_decomposition(rows, traj())
        self.assertEqual(per["robot_dx_m"].tolist(), [2.0, 1.0])  # anchor = first look; poses at stamps 1000, 3000, 4000
        self.assertAlmostEqual(summ["robot_disp_m"], 3.0)
        self.assertAlmostEqual(summ["fall_span_s"], 3.0)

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

    def test_fall_from_peak(self):
        rows = pd.DataFrame([look(1000, 0, 0, 3, 1, first=1), look(2000, 3, 3, 5, 1), look(3000, 5, 4.8, 4, 0),
                             look(4000, 4, 3.9, 2, 0)])
        self.assertEqual(c.fall_start(rows["L"].tolist()), 1)
        summ, per = c.fall_decomposition(rows, traj())
        self.assertEqual(summ["n_fall_looks"], 2)
        self.assertAlmostEqual(summ["fall_span_s"], 2.0)  # from the peak look at 2000
        self.assertEqual(per["robot_dx_m"].tolist(), [1.0, 1.0])
        self.assertAlmostEqual(summ["fall_dL"], 2 - 5)
        self.assertAlmostEqual(summ["fall_dL_misses"], -3.0)

    def test_misses_only_in_fall_dL_misses(self):
        rows = pd.DataFrame([look(1000, 0, 0, 7, 1, first=1), look(2000, 7, 7, 8, 1), look(3000, 8, 8, 6, 0),
                             look(4000, 6, 6, 5, 1)])
        # L = [7, 8, 6, 5]: peak at 1; fall = looks 2,3 (one miss -2, one hit -1)
        summ, _ = c.fall_decomposition(rows, traj())
        self.assertAlmostEqual(summ["fall_dL_misses"], -2.0)
        self.assertAlmostEqual(summ["fall_dL"], -3.0)

    def test_persistence_restricted(self):
        def r(stamp, hit, pd_, cell, first=0):
            d = look(stamp, 0, 0, 0, hit, first=first, cell=cell)
            d["pd"] = pd_
            d["agent"] = "chair_concept"
            return d
        ex = pd.DataFrame([r(1, 1, 0.9, 3, 1), r(2, 0, 0.9, 3), r(3, 0, 0.9, 3), r(4, 0, 0.0, 3), r(5, 0, 0.9, 3)])
        nodes = pd.DataFrame([dict(agent="chair_concept", name="c", id="7", t=0.0, gt="CHAIR_1")])
        p = c.persistence(ex, nodes)
        res = p[p["restricted"] & p["same_cell"]].iloc[0]
        allp = p[(~p["restricted"]) & p["same_cell"]].iloc[0]
        self.assertEqual(res["n_pairs_after_miss"], 1)   # only (2,3); pairs touching the pd=0 look are excluded
        self.assertEqual(allp["n_pairs_after_miss"], 3)  # (2,3), (3,4), (4,5)

    def test_parse_logs(self):
        import tempfile, pathlib
        lines = [
            "1798068562.730 chair_concept: [existence] removing chair id=35510921673572372: P(occupied) x in-room < 1/2 (L=-0.01, in-room 1.00)",
            "1798066313.056 bed_concept: [bed-class] removing id=35507140927946782: P(exists) (occupancy x class) x in-room < 1/2",
            "1798068731.423 toilet_concept: [tracker] BIRTH 'toilet_14' id=35511211416092703 at room (-2.18,1.28)",
            "1798068558.725 chair_concept: [tracker] RESURRECT chair_320 uid=21990232555840 p=0.950",
            "1798068898.626 chair_concept: [tracker] MERGE id=35511489246789652 into id=35511478173827092 (...)"]
        with tempfile.TemporaryDirectory() as d:
            pathlib.Path(d, "x.log").write_text("\n".join(lines) + "\n")
            rem, births = c.parse_logs(d)
        self.assertEqual([(r["agent"], r["id"], r["path"]) for r in rem],
                         [("chair_concept", "35510921673572372", "occupancy"), ("bed_concept", "35507140927946782", "class")])
        self.assertEqual(rem[0]["L_occ"], -0.01)
        self.assertEqual(rem[0]["in_room"], 1.0)
        self.assertEqual([(b["name"], b["id"]) for b in births], [("toilet_14", "35511211416092703")])
        self.assertEqual(c._sigmoid(-800.0), 0.0)


if __name__ == "__main__":
    unittest.main()
