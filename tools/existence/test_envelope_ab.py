import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from tools.existence import envelope_ab as e

GATE_HEAD = "stamp_ms,cycle,det,track_id,assigned_live,assigned_replay,z_rejected,has_cov,predicted,e_raw_m,e_pred_m,m2_centre,m2_centre_raw,shape_applied,shape_t,shape_k,gate,S_xx,S_yy,cost,ok,gate_mahalanobis,world_fraction,n_pts,t_self,t_out,t_top,t_bot,x_out,x_top,x_bot,v_out,v_top,v_bot\n"


def grow(stamp, cyc, det, tid, rep, cov, e_raw, shape_t, gate):
    # 34 columns; only the ones the rules read are meaningful
    return f"{stamp},{cyc},{det},{tid},0,{rep},0,{cov},0,{e_raw},nan,0,0,{1 if cov else 0},{shape_t},3,{gate}" + ",0" * 17 + "\n"


def ctx():
    gts = [NS(name="CHAIR_1", x=0.0, y=0.0, w=0.5, d=0.5, cls="chair"), NS(name="CHAIR_2", x=5.0, y=0.0, w=0.5, d=0.5, cls="chair")]
    return e.Ctx(room_at=lambda t: "7", to_world=lambda r, x, y: (x, y) if r == "7" else None,
                 candidates=lambda a: gts if a == "chair_concept" else [], unposed=lambda a: [], half_diag=lambda o: 0.5 * (o.w ** 2 + o.d ** 2) ** 0.5)


def write(root, arm, gate_rows, log, merges, dets):
    d = Path(root) / arm / "tourX"
    d.mkdir(parents=True)
    (d / "gate_chair.csv").write_text(GATE_HEAD + "".join(gate_rows))
    (d / "tracker_chair.log").write_text(log)
    (d / "merges_chair.csv").write_text("stamp_ms,cycle,keep_id,drop_id\n" + merges)
    (d / "dets_chair.csv").write_text("stamp_ms,cycle,det,label,x,y,assigned_id,cand_id,nearest_id,nearest_m,n_nodes\n" + dets)


class EnvelopeAB(unittest.TestCase):
    def test_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            big = "35510902547546132"  # 17 digits: a float64 round trip would change it
            big2 = "35510902547546133"
            dets = "1000,10,0,chair,0,0,0,1,0,nan,0\n2000,20,0,chair,5,0,0,1,0,nan,0\n3000,30,0,chair,2.5,0,0,1,0,nan,0\n"
            # off: one near assigned pair (t 12 > gate 10.6 would be rejected but assigned flag is the replay's), one far assignment
            off = [grow(1000, 10, 0, big, 1, 1, 0.1, 12.0, 10.6), grow(1500, 11, 0, big, 0, 1, 0.3, 11.0, 10.6),
                   grow(1600, 12, 0, big, 1, 1, 0.9, 5.0, 10.6)]
            on = [grow(1000, 10, 0, big, 1, 1, 0.1, 6.0, 10.6), grow(1500, 11, 0, big, 1, 1, 0.3, 7.0, 10.6),
                  grow(1600, 12, 0, big, 0, 1, 0.9, 5.0, 10.6)]
            log = (f"replay cycle     10 t=   1.00s  (+0.100,+0.000)  born id={big}\n"
                   f"replay cycle     20 t=   2.00s  (+5.100,+0.000)  born id={big2}\n"
                   "replay cycle     30 t=   3.00s  (+2.500,+0.000)  born id=35510902547546134\n")
            write(tmp, "off", off, log, f"1000,10,{big},{big2}\n", dets)
            write(tmp, "on", on, log, f"1000,10,{big},35510902547546134\n", dets)
            c = e.collect
            res = {a: c(Path(tmp) / a, ["tourX"], lambda t: ctx()) for a in ("off", "on")}
            g_off, g_on = res["off"][("tourX", "chair")]["gate"], res["on"][("tourX", "chair")]["gate"]
            # R3: pairs with covariance and e_raw <= 0.5: 2 in each arm; medians
            self.assertEqual((g_off["pairs"], g_on["pairs"]), (2, 2))
            self.assertEqual(e.med(g_off["t"]), 11.5)
            self.assertEqual(e.med(g_on["t"]), 6.5)
            self.assertEqual(g_on["dets_assigned"], 2)
            # R4: assigned pairs with covariance
            self.assertEqual((g_off["assigned_cov"], g_on["assigned_cov"]), (2, 2))
            # R5: assignment with e_raw > 0.5
            self.assertEqual((g_off["assigned_far"], g_on["assigned_far"]), (1, 0))
            # R6/R7: three births, two on the two chairs, the third (2.5, 0) is 2.5 m from both: phantom
            bl = res["on"][("tourX", "chair")]["births"]
            self.assertEqual([b["gt"] for b in bl], ["CHAIR_1", "CHAIR_2", ""])
            self.assertEqual(bl[0]["id"], big)                        # numeric id preserved, as str
            self.assertEqual(bl[0]["stamp_ms"], 1000)                 # the dets CSV stamp of the cycle, not t_s
            m_off = res["off"][("tourX", "chair")]["merges"]
            m_on = res["on"][("tourX", "chair")]["merges"]
            self.assertEqual(m_off[0]["kind"], "false")               # CHAIR_1 <- CHAIR_2
            self.assertEqual(m_on[0]["kind"], "unresolved")           # drop is a phantom
            text, v = e.report(res["off"], res["on"], ["tourX"])
            self.assertTrue(v["R5 chair"])
            self.assertTrue(v["R7 false merges chair"])
            self.assertTrue(v["R7 phantoms chair"])
            self.assertTrue(v["R3 chair"])                            # on median t 6.5 < gate 10.6
            self.assertIn(big, text)
            # swapped arms: R5 and R7 must fail
            _, v2 = e.report(res["on"], res["off"], ["tourX"])
            self.assertFalse(v2["R5 chair"])
            self.assertFalse(v2["R7 false merges chair"])

    def test_birth_unposed_and_ungradable(self):
        c = e.Ctx(room_at=lambda t: "1", to_world=lambda r, x, y: None, candidates=lambda a: [], unposed=lambda a: [1], half_diag=lambda o: 1)
        self.assertEqual(e.match_birth(c, "table_concept", 0, 0, 0), "?ungradable")
        c.to_world = lambda r, x, y: (x, y)
        self.assertEqual(e.match_birth(c, "table_concept", 0, 0, 0), "?unposed_gt")


if __name__ == "__main__":
    unittest.main()
