"""Ray-cast depth through the producer, then through the evidence observer. No DDS, DSR or Webots."""
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evidence")]
import producer as g  # noqa: E402
from observer import Adapter, Clock, Episode, Geometry, inside as covers  # noqa: E402
from test_evidence import EPOCH, MONO, row  # noqa: E402

W, H, F = 640, 360, 224
# Camera 1 m above the floor, looking along room +x. Columns are camera right, forward and up.
POSE = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]], float)
X = 2.2                                                 # where the person lies
LYING = (X - .85, X + .85, -.25, .25, 0, .25)           # x0 x1 y0 y1 z0 z1
STANDING = (X - .15, X + .15, .9, 1.4, 0, 1.7)
BED = (1.8, 3.4, -2.4, -1.0, 0, .45)
BED_ITEM = dict(name="bed_1", kind="bed", polygon=[[1.8, -2.4], [3.4, -2.4], [3.4, -1.0], [1.8, -1.0]])


def render(boxes=(), hole=None, tilt=0., floor=0., pose=POSE, seed=0):
    """Depth along the forward axis with 2 mm noise. The hole returns nothing."""
    v, u = np.mgrid[:H, :W]
    ray = np.stack([(u - W / 2) / F, np.ones((H, W)), (H / 2 - v) / F], -1) @ pose[:3, :3].T
    o = pose[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (floor - o[2] + tilt * o[0]) / (ray[..., 2] - tilt * ray[..., 0])
        t[t <= 0] = np.inf
        if hole:
            x, y = o[0] + t * ray[..., 0], o[1] + t * ray[..., 1]
            t[(x > hole[0]) & (x < hole[1]) & (y > hole[2]) & (y < hole[3])] = np.inf
        for b in boxes:
            a = (np.array([b[0], b[2], b[4]]) - o) / ray
            c = (np.array([b[1], b[3], b[5]]) - o) / ray
            near, far = np.minimum(a, c).max(-1), np.maximum(a, c).min(-1)
            t = np.where((near <= far) & (near > 0) & (near < t), near, t)
    return (t + np.random.default_rng(seed).normal(0, .002, t.shape)).astype("<f4").tobytes()


EMPTY, OCCUPIED, UPRIGHT = render(), render([LYING]), render([STANDING])


def depth(t, image=EMPTY, frame=None, **change):
    head = dict(kind="depth", stamp=EPOCH + t, received_ms=EPOCH + t + 40, frame_id=t if frame is None else frame,
                width=W, height=H, fx=F, fy=F, cx=W / 2, cy=H / 2, room="room_1", room_T_camera=POSE.tolist(),
                transform_gap_ms=0, bytes=4 * W * H)
    return {**head, **change}, image


def objects(t, items=(), room="room_1"):
    return dict(kind="objects", stamp=EPOCH + t, received_ms=EPOCH + t, room=room,
                items=None if items is None else list(items)), None


def mask(t, label, centre, spread=.1):
    """Support points in the camera frame, as Retina publishes them."""
    p = np.random.default_rng(1).normal(centre, spread, (40, 3))
    return dict(kind="masks", stamp=EPOCH + t, received_ms=EPOCH + t + 60,
                items=[dict(label=label, points=((p - POSE[:3, 3]) @ POSE[:3, :3]).tolist())]), None


def produce(events, start=0, unit=None):
    unit = unit or g.Producer(EPOCH + start)
    return [s for s in (unit.push(*e) for e in events) if s], unit


def observe(snapshots, rows, start=0):
    """Serialized snapshots through the unmodified consumer."""
    clock = Clock(MONO)
    for t in range(-1000, 40001, 1000):
        clock.add(dict(epoch_ms=EPOCH + t, mono_ms=MONO + t))
    geometry = Geometry(not_before_ms=EPOCH + start)
    for s in snapshots:
        geometry.add(json.loads(json.dumps(s)))
    adapter, episode = Adapter(clock, geometry), Episode()
    events, hits = [], []
    for r in rows:
        events += adapter.feed(r, r["seconds"] * 1000)
    for e in events + adapter.advance(float("inf")):
        hit = episode.update(e)
        hits += [hit] if hit else []
        if e not in events:
            events.append(e)
    return events, hits


def support(snapshots, t, start=0, **kw):
    kw = {"x": X, **kw}
    e = observe(snapshots, [row(t, **kw)], start)[0][0]
    return e["support"], e["support_evidence"]["reason"]


class Floor(unittest.TestCase):
    def test_question_after_fall_and_expiry_under_the_body(self):
        views = [objects(0)]
        for t in range(0, 12001, 500):
            views += [objects(t), depth(t, UPRIGHT if t < 5000 else OCCUPIED)]
        snapshots, _ = produce(views)
        events, hits = observe(snapshots, [row(t, x=X) for t in range(5000, 12001, 100)])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["capture_ms"], 6000)
        self.assertEqual(hits[0]["evidence"]["support"]["source"], ["zed_depth"])
        self.assertEqual(hits[0]["evidence"]["support"]["evidence_age_ms"], 1500)     # last seen at 4500
        self.assertLess(abs(hits[0]["evidence"]["support"]["torso_above_floor_m"] - .2), .01)
        self.assertLess(hits[0]["uncertainty"]["floor_sigma_m"], .02)
        by_time = {e["capture_ms"]: e["support"] for e in events}
        self.assertEqual({t for t, s in by_time.items() if s == "floor"}, set(range(5000, 9501, 100)))
        # Floor beside the body is still being seen, so only the hidden part expires.
        self.assertTrue(any(r["stamp"] == EPOCH + 12000 for r in snapshots[-1]["clear_floor"]))

    def test_age_boundary_in_producer_and_consumer(self):
        first = [objects(0), depth(0)]
        snapshots, _ = produce(first)
        self.assertEqual(support(snapshots, 5000), ("floor", "clear_floor"))
        self.assertEqual(support(snapshots, 5001)[0], "unknown")
        for t, kept in ((5000, True), (5001, False)):
            snapshots, _ = produce([*first, objects(t), depth(t, OCCUPIED)])
            self.assertEqual(any(r["stamp"] == EPOCH for r in snapshots[-1]["clear_floor"]), kept)
            self.assertEqual(support(snapshots, t), ("floor", "clear_floor") if kept
                             else ("unknown", "floor_not_observed_clear"))

    def test_never_seen_floor_stays_unknown(self):
        snapshots, _ = produce([e for t in range(0, 3000, 500) for e in (objects(t), depth(t, OCCUPIED))])
        self.assertEqual(support(snapshots, 2500), ("unknown", "floor_not_observed_clear"))

    def test_holes_are_preserved(self):
        hole = (X - .45, X - .05, .0, .35)          # under one shoulder
        snapshots, _ = produce([objects(0), depth(0, render(hole=hole))])
        regions = [r["polygon"] for r in snapshots[0]["clear_floor"]]
        for x in np.arange(hole[0] + .051, hole[1] - .05, .02):
            for y in np.arange(hole[2] + .051, hole[3] - .05, .02):
                self.assertFalse(any(covers((x, y), p) for p in regions), (x, y))
        self.assertTrue(any(covers((X + .25, -.1), p) for p in regions))
        self.assertEqual(support(snapshots, 0), ("unknown", "floor_not_observed_clear"))

    def test_rectangles_cover_exactly_the_cells(self):
        unit = g.Producer(0)
        unit.origin = np.array([-3, 5])
        grid = np.random.default_rng(3).choice([0, 0, 7, 9], (30, 40))
        got = np.zeros_like(grid)
        for s, p in unit._rectangles(grid):
            (i0, j0), (i1, j1) = (np.round(np.array(p)[[0, 2]] / g.CELL).astype(int) - unit.origin)
            self.assertFalse(got[i0:i1, j0:j1].any())
            got[i0:i1, j0:j1] = s
        np.testing.assert_array_equal(got, grid)

    def test_floor_must_agree_with_the_room_datum(self):
        for image, reason in ((render(floor=.3), "floor_not_visible"), (render(floor=.12), "floor_disagrees_with_room"),
                              (np.full((H, W), np.nan, "<f4").tobytes(), "floor_not_visible")):
            snapshots, unit = produce([objects(0), depth(0, image)])
            self.assertEqual(unit.tally[reason], 1)
            self.assertIsNone(snapshots[0]["floor"])
            self.assertEqual(support(snapshots, 0)[0], "unknown")
        flat, _ = produce([objects(0), depth(0)])
        tilted, _ = produce([objects(0), depth(0, render(tilt=.012))])
        self.assertGreater(tilted[0]["floor"]["sigma"], 3 * flat[0]["floor"]["sigma"])


class People(unittest.TestCase):
    def test_cells_at_the_feet_are_not_floor(self):
        snapshots, _ = produce([objects(0), depth(0, UPRIGHT)])
        for x, y in ((X, 1.15), (X - .2, 1.0), (X - .25, 1.15)):        # inside, and within the skirt
            self.assertFalse(any(covers((x, y), r["polygon"]) for r in snapshots[0]["clear_floor"]))

    def test_person_mask_excludes_flat_returns(self):
        # A thin body lies inside the floor band, so depth alone would call it floor.
        thin = render([(X - .5, X + .5, -.2, .2, 0, .02)])
        without, _ = produce([objects(0), depth(0, thin)])
        self.assertEqual(support(without, 0)[0], "floor")
        head, _ = mask(100, "person", (X, 0, .02), (.25, .12, .003))
        snapshots, _ = produce([objects(0), depth(0, render(hole=(X - .6, X + .6, -.4, .4))), (head, None),
                                depth(200, thin)])
        self.assertEqual(support(snapshots, 200)[0], "unknown")


class Furniture(unittest.TestCase):
    scene = render([BED])
    on_bed = dict(x=2.6, z=.6)

    def views(self, items=(BED_ITEM,), label="bed", centre=(2.6, -1.7, .45)):
        return [objects(0, items), depth(0, self.scene), mask(50, label, centre), depth(500, self.scene)]

    def rows(self, t):
        r = row(t, **self.on_bed)
        for k in (2, 5, 8, 11):
            r["pose"][3*k+1] -= 1.7
        return r

    def ask(self, snapshots, t=500):
        e = observe(snapshots, [self.rows(t)])[0][0]
        return e["support"], e["support_evidence"]["reason"]

    def test_ceiling_over_furniture_is_not_a_support_surface(self):
        # Actual apartment failure: ZED sees a horizontal ceiling through the footprint.
        ceiling = (1.8, 3.4, -2.4, -1.0, 3.0, 3.05)
        for boxes, expected in (([ceiling], None), ([ceiling, BED], .45)):
            image = render(boxes, hole=BED[:4])
            snapshots, _ = produce([objects(0, [BED_ITEM]), depth(0, image),
                                    mask(50, "bed", (2.6, -1.7, .45)), depth(500, image)])
            actual = snapshots[-1]["furniture"][0]["support_z"]
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertAlmostEqual(actual, expected, places=2)

    def test_bed_seen_by_label_and_depth(self):
        snapshots, _ = produce(self.views())
        bed = snapshots[-1]["furniture"][0]
        self.assertAlmostEqual(bed["support_z"], .45, delta=.01)
        self.assertEqual(bed["stamp"], EPOCH + 50)          # the older of mask and depth
        self.assertEqual(self.ask(snapshots), ("furniture", "on_bed"))
        self.assertEqual(self.ask(snapshots, 5050)[0], "furniture")
        self.assertEqual(self.ask(snapshots, 5051), ("unknown", "furniture_overlap"))
        self.assertFalse(observe(snapshots, [self.rows(t) for t in range(500, 4000, 100)])[1])

    def test_unconfirmed_or_missing_bed_is_never_floor(self):
        for name, events, reason in (
                ("other label", self.views(label="sofa"), "furniture_overlap"),
                ("mask elsewhere", self.views(centre=(2.6, 1.5, .45)), "furniture_overlap"),
                ("no node", self.views(items=()), "floor_not_observed_clear"),
                ("graph unavailable", self.views(items=None), "floor_not_estimated"),
                ("graph never read", self.views()[1:], "floor_not_estimated")):
            with self.subTest(name):
                self.assertEqual(self.ask(produce(events)[0]), ("unknown", reason))

    def test_footprint_over_visible_floor_conflicts(self):
        wrong = dict(BED_ITEM, polygon=[[X - .5, -.5], [X + .5, -.5], [X + .5, .5], [X - .5, .5]])
        snapshots, _ = produce([objects(0, [wrong]), depth(0)])
        self.assertFalse(any(covers((X, 0), r["polygon"]) for r in snapshots[0]["clear_floor"]))
        self.assertEqual(support(snapshots, 0), ("unknown", "furniture_overlap"))

    def test_bad_furniture_reading_abstains(self):
        for items, room in (([dict(BED_ITEM, polygon=[[0, 0]])], "room_1"), ([dict(BED_ITEM, kind=None)], "room_1"),
                            ([], "room_2")):
            snapshots, unit = produce([objects(0, items, room), depth(0)])
            self.assertEqual(unit.tally["furniture_unavailable"], 1)
            self.assertEqual(support(snapshots, 0)[0], "unknown")
        snapshots, _ = produce([objects(0), depth(0), depth(5000), depth(5001)])
        self.assertEqual([s["floor"] is None for s in snapshots], [False, False, True])

    def test_ambiguous_height(self):
        def level(z, n):
            return np.c_[np.stack(np.meshgrid(np.arange(n * 4) * .0125, np.arange(40) * .0125), -1).reshape(-1, 2),
                         np.full(n * 160, z)]
        self.assertAlmostEqual(g.support_height(level(.45, 10), 0), .45)
        self.assertIsNone(g.support_height(np.r_[level(.45, 10), level(.8, 8) + [2, 0, 0]], 0))
        self.assertIsNone(g.support_height(level(.05, 10), 0))
        self.assertIsNone(g.support_height(np.empty((0, 3)), 0))


class Timing(unittest.TestCase):
    def test_republished_evidence_does_not_get_younger(self):
        events = [objects(0), depth(0, frame=7), depth(4000, frame=7), depth(0, frame=8)]
        snapshots, unit = produce(events)
        self.assertEqual((len(snapshots), unit.tally["depth_republished"]), (1, 2))
        # The same snapshot sent again under a new assembly stamp.
        again = [*snapshots, dict(snapshots[0], stamp=EPOCH + 5001)]
        self.assertEqual(support(again, 5000)[0], "floor")
        self.assertEqual(support(again, 5001)[0], "unknown")

    def test_future_stale_and_early_records(self):
        cases = [("depth_future", dict(received_ms=EPOCH + 999)), ("depth_stale", dict(received_ms=EPOCH + 6001)),
                 ("malformed", dict(received_ms=None)), ("malformed", dict(stamp=1.5)),
                 ("depth_malformed", dict(fx=0)), ("depth_malformed", dict(width=W + 1)),
                 ("depth_malformed", dict(cx=None))]
        for reason, change in cases:
            snapshots, unit = produce([objects(1000), depth(1000, **change), depth(1100, frame=2000)])
            self.assertEqual(unit.tally[reason], 1)
            self.assertEqual(len(snapshots), 1)             # and the next good frame still counts
        snapshots, unit = produce([depth(-1), objects(-1), mask(-1, "bed", (2, 0, 0))])
        self.assertFalse(snapshots)
        self.assertEqual(set(unit.tally), {"depth_before_trial", "objects_before_trial", "masks_before_trial"})
        # A capture before the frame cannot use it.
        self.assertEqual(support(produce([objects(1000), depth(1000)])[0], 999), ("unknown", "geometry_missing"))

    def test_trial_reset(self):
        snapshots, unit = produce([objects(0), depth(0)])
        self.assertEqual(support(snapshots, 2000, start=1000), ("unknown", "floor_stale"))
        unit.reset(EPOCH + 1000)
        after, _ = produce([depth(900), objects(1500), depth(1500, OCCUPIED)], unit=unit)
        self.assertEqual(len(after), 1)
        self.assertTrue(all(r["stamp"] == EPOCH + 1500 for r in after[0]["clear_floor"]))
        self.assertEqual(support(after, 1500)[0], "unknown")


class Transform(unittest.TestCase):
    def moved(self, dx=0., yaw=0.):
        c, s = np.cos(yaw), np.sin(yaw)
        T = np.array([[c, -s, 0, dx], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) @ POSE
        return T

    def test_a_moved_camera_loses_what_it_saw(self):
        for name, T, room, kept in (("still", self.moved(.01, .004), "room_1", True),
                                    ("translated", self.moved(.021), "room_1", False),
                                    ("turned", self.moved(0, .011), "room_1", False),
                                    ("other room", POSE, "room_2", False)):
            with self.subTest(name):
                view = depth(500, render([LYING], pose=T), room=room, room_T_camera=T.tolist())
                snapshots, unit = produce([objects(0), depth(0), objects(500, room=room), view])
                self.assertEqual(any(r["stamp"] == EPOCH for r in snapshots[-1]["clear_floor"]), kept)
                self.assertEqual(support(snapshots, 500)[0], "floor" if kept else "unknown")
                self.assertEqual(unit.tally.get("transform_changed", 0), 0 if kept else 1)

    def test_slow_drift_is_measured_from_the_first_pose(self):
        views = [objects(0)]
        for i in range(5):
            T = self.moved(.006 * i)
            views.append(depth(100 * i, render(pose=T), room_T_camera=T.tolist()))
        self.assertEqual(produce(views)[1].tally["transform_changed"], 1)

    def test_missing_stale_or_invalid_pose_abstains(self):
        skew = POSE.copy()
        skew[0, 1] = 1.1
        for reason, change in (("transform_missing", dict(room_T_camera=None)), ("transform_missing", dict(room="")),
                               ("transform_missing", dict(transform_gap_ms=None)),
                               ("transform_stale", dict(transform_gap_ms=501)),
                               ("transform_stale", dict(transform_gap_ms=-501)),
                               ("transform_invalid", dict(room_T_camera=skew.tolist()))):
            snapshots, _ = produce([objects(0), depth(0), depth(200, **change)])
            self.assertEqual(snapshots[-1]["producer"]["reason"], reason)
            self.assertEqual(support(snapshots, 100)[0], "floor")
            self.assertEqual(support(snapshots, 200)[0], "unknown")


class Stream(unittest.TestCase):
    def test_command_line(self):
        data = b"".join(json.dumps(h).encode() + b"\n" + (p or b"") for h, p in
                        [objects(0), depth(0), objects(500), depth(500, OCCUPIED)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "geometry.jsonl"
            command = [sys.executable, HERE / "producer.py", "--trial-start-ms", str(EPOCH), "--out", out]
            subprocess.run(command, input=data + data[:4000], check=True, capture_output=True)     # torn tail
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
            self.assertEqual(support([json.loads(x) for x in out.read_text().splitlines()], 500)[0], "floor")
            self.assertNotEqual(subprocess.run(command, input=data, capture_output=True).returncode, 0)

    def test_cpp_writer_round_trip(self):
        code = r'''
#include "wire.h"
#include <clocale>
using namespace rc::geometry_tap;
int main() {
    if (!std::setlocale(LC_ALL, "es_ES.UTF-8")) std::fprintf(stderr, "no es_ES");
    Depth d; d.stamp = 1798488000000; d.received_ms = d.stamp + 40; d.frame_id = 3; d.width = 2; d.height = 1;
    d.fx = 448.5; d.fy = 448; d.room = "room \"1\"\n"; d.gap_ms = -12; d.metres = {1.25f, NAN};
    write(stdout, d);
    d.room_T_camera = std::array<double, 16>{0,1,0,.25, -1,0,0,0, 0,0,1,.945, 0,0,0,1};
    write(stdout, d);
    write_masks(stdout, d.stamp, d.received_ms, {{"person", {{1.5f, 2, 3}}}, {"bed", {}}});
    write_objects(stdout, d.stamp, "r", std::nullopt);
    write_objects(stdout, d.stamp, "r", std::vector<Object>{});
    write_objects(stdout, d.stamp, "r", std::vector<Object>{{"bed_1", "bed", {{{0,0},{1,0},{1,2.5},{0,2.5}}}}});
}'''
        with tempfile.TemporaryDirectory() as tmp:
            source, binary = Path(tmp) / "w.cpp", Path(tmp) / "w"
            source.write_text(code)
            subprocess.run(["g++", "-std=c++23", "-Wall", "-Wextra", f"-I{HERE}", source, "-o", binary], check=True)
            done = subprocess.run([binary], check=True, capture_output=True)
            self.assertEqual(done.stderr, b"")
        (a, raw), (b, _), (m, _), (none, _), (empty, _), (one, _) = g.records(io.BytesIO(done.stdout))
        self.assertEqual((a["room"], a["room_T_camera"], a["fx"], a["cx"]), ('room "1"\n', None, 448.5, 1))
        np.testing.assert_array_equal(np.frombuffer(raw, "<f4"), np.array([1.25, np.nan], "f4"))
        self.assertEqual(b["room_T_camera"], [[0, 1, 0, .25], [-1, 0, 0, 0], [0, 0, 1, .945], [0, 0, 0, 1]])
        self.assertEqual(m["items"], [dict(label="person", points=[[1.5, 2, 3]]), dict(label="bed", points=[])])
        self.assertEqual((none["items"], empty["items"]), (None, []))
        self.assertEqual(one["items"][0]["polygon"][2], [1, 2.5])

    @unittest.skipUnless(os.environ.get("DEPTH_TAP"), "set DEPTH_TAP to a built depth_tap")
    def test_tap_refuses_production_domains(self):
        for args in ([], ["--graph-domain", "0", "--agent-id", "91"], ["--graph-domain", "7", "--agent-id", "91"],
                     ["--graph-domain", "85"], ["--graph-domain", "8x", "--agent-id", "91"]):
            done = subprocess.run([os.environ["DEPTH_TAP"], *args], capture_output=True, timeout=10)
            self.assertEqual((done.returncode, done.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
