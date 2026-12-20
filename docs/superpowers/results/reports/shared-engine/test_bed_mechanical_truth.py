#!/usr/bin/env python3
"""Tests of bed_mechanical_truth.py: the functional of a plain box is its box.   python3 -I test_bed_mechanical_truth.py

Synthetic meshes (no Webots asset): a box body with the manifest's back panel (0.10 thick, 1.25 tall, full width) at its head, the
solid the model describes, seen from foot-side standpoints of the generic family. With noise-free data of a mesh that IS the
model's solid, the joint optimum must return that solid: H = the body top, w = the width, h = the depth including the panel.
Also: the mesh-frame helpers (head end, model yaw), the ray caster, and that a camera-only fit leaves the far side unbounded
(the camera never penalises empty box volume; only the beam's pass-through rays do), which is why the LiDAR channel is part of
the rule.
"""
import math, os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bed_mechanical_truth as B

TOL = 0.006   # m: the optimiser's tolerance and the beam's 6 mm-class sampling; a layer effect is centimetres


def bed_box(w, h, H, panel=True):
    """Body box over local y in [-h/2, h/2 - t] and the panel in [h/2 - t, h/2] (+y = head), centred at the origin."""
    t = 0.10
    if not panel: return B.box_tris(-w / 2, w / 2, -h / 2, h / 2, 0, H)
    return np.vstack([B.box_tris(-w / 2, w / 2, -h / 2, h / 2 - t, 0, H), B.box_tris(-w / 2, w / 2, h / 2 - t, h / 2, 0, 1.25)])


class Helpers(unittest.TestCase):
    def test_raycast(self):
        tris = B.box_tris(-1, 1, -1, 1, 0, 1)
        t = B.raycast(np.array([0, -5, 0.5]), np.array([[0, 1.0, 0], [0, -1.0, 0]]), tris)
        self.assertAlmostEqual(t[0], 4.0, places=9)
        self.assertTrue(np.isinf(t[1]))

    def test_head_end_and_yaw(self):
        tris = bed_box(1.6, 2.0, 0.6)                      # head at local +y
        ax, sign = B.bed_axes(tris)
        self.assertEqual((ax, sign), (1, 1.0))
        self.assertAlmostEqual(B.model_yaw(0.0, ax, sign), 0.0, places=12)
        # Bed.proto's layout: length along mesh x, head at -x, placed with yaw -pi/2 => head along world +y => model yaw 0
        self.assertAlmostEqual(math.remainder(B.model_yaw(-math.pi / 2, 0, -1.0), 2 * math.pi), 0.0, places=9)

    def test_sdf_of_box(self):
        P = B.load_params()
        th = np.array([0, 0, 0.6, 1.6, 2.0, 0.0])
        p = np.array([[0, 0, 0.7], [0.9, 0, 0.3], [0, -1.0, 0.3], [0, 0.95, 1.0]])
        d = B.sdf_solid(p, th, P)
        np.testing.assert_allclose(d, [0.1, 0.1, 0.0, -0.05], atol=1e-12)


class PlainBox(unittest.TestCase):
    """The functional of a box that IS the model's solid is that box."""

    @classmethod
    def setUpClass(cls):
        cls.P = B.load_params()
        cls.w, cls.h, cls.H = 1.60, 2.00, 0.60
        cls.tris = bed_box(cls.w, cls.h, cls.H)
        cls.P['yaw0'] = 0.0
        views = B.generic_views((0.0, 0.0), 0.0)
        cls.views = [v for v in views if v['group'] in ('d2.2_b+20', 'd1.7_b-40')]   # two standpoints: one side each
        cls.r = B.mechanical_truth(cls.tris, cls.views, cls.P, prior=False)

    def test_joint_returns_the_box(self):
        th = self.r['theta']
        np.testing.assert_allclose(th[2:5], [self.H, self.w, self.h], atol=TOL)
        np.testing.assert_allclose(th[:2], [0.0, 0.0], atol=TOL)
        self.assertLess(abs(th[5]), 0.01)

    def test_channels_agree(self):
        for k in ('theta_cam', 'theta_L'):
            np.testing.assert_allclose(self.r[k][2:5], [self.H, self.w, self.h], atol=TOL, err_msg=k)

    def test_top_anchor_target_is_the_top(self):
        for z in self.r['z_top']: self.assertAlmostEqual(z, self.H, delta=1e-3)


class OneSideCameraOnly(unittest.TestCase):
    def test_camera_alone_does_not_bound_the_far_side(self):
        """Camera only, one side seen: the solid may grow away from the seen side at (almost) no cost."""
        P = B.load_params(); P['yaw0'] = 0.0
        tris = bed_box(1.6, 2.0, 0.6)
        v = [g for g in B.generic_views((0.0, 0.0), 0.0) if g['group'] == 'd1.7_b+40']
        pts, cam, _ = B.camera_frame(tris, (v[0]['x'], v[0]['y']), (0.0, 0.0))
        f = B.CamFrame(pts, cam, P)
        th = np.array([0, 0, 0.6, 1.6, 2.0, 0.0]); f.stage(th, P)
        grown = th.copy(); grown[3] += 0.10; grown[0] -= 0.05            # far (-x) side pushed out 10 cm, near side fixed
        shrunk = th.copy(); shrunk[3] -= 0.10; shrunk[0] -= 0.05          # far side pulled in 10 cm (cuts into the seen top)
        e0, eg, es = f.energy(th, P), f.energy(grown, P), f.energy(shrunk, P)
        self.assertLess(eg - e0, 0.02 * (es - e0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
