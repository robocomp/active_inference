import json
from pathlib import Path
import random
import re
import stat
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent)]
from observer import Adapter, Clock, Episode, Geometry, LABELS, Tail, torso_of  # noqa: E402
import run  # noqa: E402
import stage1  # noqa: E402

EPOCH, MONO = 1_798_488_000_000, 5_000_000     # epoch and monotonic at trial zero
SQUARE = [[-1, -1], [1, -1], [1, 1], [-1, 1]]


def shifted(dx):
    return [[x + dx, y] for x, y in SQUARE]


def room(**change):
    base = dict(stamp=EPOCH, frame="room", floor=dict(z=0, sigma=.02, source="room_fit"),
                clear_floor=[dict(polygon=SQUARE, source="zed_depth")],
                furniture=[dict(kind="bed", polygon=shifted(5), support_z=.5, source="furniture_fit")])
    return stamped({**base, **change})


def stamped(snapshot, at=None):
    """Observe every region at the snapshot stamp unless the case sets its own."""
    snapshot = json.loads(json.dumps(snapshot))
    if at is not None:
        snapshot["stamp"] = at
    for r in [snapshot.get("floor"), *(snapshot.get("clear_floor") or []), *(snapshot.get("furniture") or [])]:
        if isinstance(r, dict):
            r["stamp"] = snapshot["stamp"] if at is not None else r.get("stamp", snapshot["stamp"])
    return snapshot


def row(t, x=0, z=.2, node="42", tracker=3, label="lying", score=.88, **change):
    pose = [None] * 54
    for k, dx, dy in ((2, -.25, .15), (5, -.25, -.15), (8, .25, .1), (11, .25, -.1)):
        pose[3*k:3*k+3] = [x + dx, dy, z]
    scores = [0.] * 7
    scores[2] = score
    return {**dict(schema=1, node=node, tracker=tracker, stamp=EPOCH + t, seconds=(MONO + t + 80) / 1000,
                   threshold=15, room_coordinates=True, fit_rejected=False, dropped=0, current=label,
                   current_scores=scores, confidence=[95] * 18, joint_std_mm=[12] * 18, pose=pose), **change}


def play(rows, snapshots=None, estimator="current", received=None):
    clock = Clock(MONO)
    for t in range(-8000, 40001, 1000):
        clock.add(dict(epoch_ms=EPOCH + t, mono_ms=MONO + t, sim_ms=t + 8000))
    geometry = Geometry()
    # The scene is genuinely re-observed every second here. Freshness has its own tests.
    for s in [room()] if snapshots is None else snapshots:
        for t in range(-8000, 40001, 1000):
            geometry.add(stamped(s, EPOCH + t))
    adapter, episode = Adapter(clock, geometry, estimator), Episode()
    events, hits = [], []
    for i, r in enumerate(rows):
        events += adapter.feed(r, received[i] if received else r["seconds"] * 1000)
    events += adapter.advance(float("inf"))
    for e in events:
        hits += [h for h in [episode.update(e)] if h]
    return events, hits, episode, adapter


def hold(n=15, step=100, start=5000, **kw):
    return [row(start + i * step, **kw) for i in range(n)]


class ClockAlignment(unittest.TestCase):
    def test_interpolates_drift_and_keeps_warm_up_negative(self):
        clock = Clock(1000)
        clock.add(dict(epoch_ms=9000, mono_ms=0))
        clock.add(dict(epoch_ms=10000, mono_ms=1000))
        clock.add(dict(epoch_ms=11040, mono_ms=2000))      # 40 ms of slew
        self.assertEqual(clock.capture(9500), (-500, None))
        self.assertEqual(clock.capture(10520), (500, None))
        self.assertEqual(clock.capture(11041), (None, "clock_unpaired"))
        self.assertEqual(clock.capture(8999), (None, "clock_unpaired"))

    def test_discontinuities(self):
        for jump, reason in ((100, None), (101, "clock_discontinuity"), (-1500, "clock_discontinuity")):
            clock = Clock(0)
            clock.add(dict(epoch_ms=0, mono_ms=0))
            clock.add(dict(epoch_ms=1000 + jump, mono_ms=1000))
            self.assertEqual(clock.capture((1000 + jump) / 2)[1], reason)
        clock = Clock(0)
        clock.add(dict(epoch_ms=0, mono_ms=0, sim_ms=50))
        clock.add(dict(epoch_ms=1000, mono_ms=1000, sim_ms=20))
        clock.add(dict(epoch_ms=3500, mono_ms=3500, sim_ms=2520))
        self.assertEqual(clock.capture(500)[1], "simulator_clock_reversed")
        self.assertEqual(clock.capture(2000)[1], "clock_gap")
        with self.assertRaises(ValueError):
            clock.add(dict(epoch_ms=3600, mono_ms=3500))

    def test_warm_up_never_counts(self):
        _, hits, episode, _ = play(hold(20, start=-2000))
        self.assertFalse(hits)
        self.assertEqual(episode.tally, {"warm_up": 20})

    def test_receipt_is_not_a_capture(self):
        _, hits, episode, _ = play(hold(), received=[MONO + 5000 + 100 * i + 501 for i in range(15)])
        self.assertFalse(hits)
        self.assertEqual(episode.tally["stale"], 15)


class Support(unittest.TestCase):
    def label(self, snapshot, **kw):
        geometry = Geometry()
        if snapshot:
            geometry.add(snapshot)
        support, evidence = geometry.support(EPOCH, torso_of(row(0, **kw)))
        return support, evidence["reason"]

    def test_three_outcomes(self):
        self.assertEqual(self.label(room()), ("floor", "clear_floor"))
        self.assertEqual(self.label(room(), x=5, z=.7), ("furniture", "on_bed"))
        self.assertEqual(self.label(None), ("unknown", "geometry_missing"))

    def test_abstains(self):
        bed = room()["furniture"]
        cases = [
            ("height_outside_floor_band", room(), dict(z=.36)),
            ("height_outside_floor_band", room(), dict(z=-.01)),
            ("floor_not_observed_clear", room(clear_floor=[]), {}),
            ("floor_not_observed_clear", room(clear_floor=[], furniture=[]), {}),   # no node is no proof
            ("floor_not_observed_clear", room(), dict(x=.9)),                       # hips beyond the clear area
            ("floor_not_estimated", room(floor=None), {}),
            ("floor_not_estimated", room(floor=dict(z=0, sigma=.11, source="room_fit")), {}),
            ("floor_not_estimated", room(floor=dict(z=0, sigma=.01, source="truth")), {}),
            ("floor_not_estimated", room(floor=dict(z=0, sigma=.01, source="assumed")), {}),
            ("geometry_invalid", room(clear_floor=[dict(polygon=SQUARE, source="rig")]), {}),
            ("geometry_invalid", room(furniture=[dict(bed[0], support_z="high")]), {}),
            ("geometry_incomplete", room(furniture=None), {}),
            ("geometry_incomplete", room(clear_floor=None), {}),
            ("geometry_invalid", room(furniture=["bed"]), {}),
            ("floor_not_estimated", room(floor="flat"), {}),
            ("geometry_not_in_room_frame", dict(stamp=EPOCH), {}),
            ("geometry_not_in_room_frame", room(frame="robot"), {}),
            ("geometry_missing", room(stamp=EPOCH + 1), {}),                        # not yet observed
            ("furniture_overlap", room(furniture=[dict(bed[0], polygon=shifted(1.2))]), {}),
            ("furniture_overlap", room(), dict(x=5, z=.2)),                         # below the mattress
            ("furniture_overlap", room(furniture=[dict(bed[0], kind="table")]), dict(x=5, z=.7)),
            ("overlap", room(furniture=bed * 2), dict(x=5, z=.7)),
            ("overlap", room(furniture=[dict(bed[0], polygon=SQUARE, support_z=.1)]), {}),
        ]
        for reason, snapshot, kw in cases:
            with self.subTest(reason=reason, kw=kw):
                self.assertEqual(self.label(snapshot, **kw), ("unknown", reason))

    def test_age_is_measured_from_the_observation(self):
        def ask(age, snapshot_age=0, part="all", trial=None, **kw):
            snap = room(stamp=EPOCH - snapshot_age)
            for name, regions in (("floor", [snap["floor"]]), ("clear", snap["clear_floor"]),
                                  ("furniture", snap["furniture"])):
                for r in regions:
                    r["stamp"] = EPOCH - (age if part in ("all", name) else snapshot_age)
            geometry = Geometry(not_before_ms=trial)
            geometry.add(snap)
            support, evidence = geometry.support(EPOCH, torso_of(row(0, **kw)))
            return support, evidence["reason"]
        bed = dict(x=5, z=.7)
        self.assertEqual(ask(0), ("floor", "clear_floor"))
        self.assertEqual(ask(5000), ("floor", "clear_floor"))
        self.assertEqual(ask(5000, 5000), ("floor", "clear_floor"))
        self.assertEqual(ask(5001, part="floor"), ("unknown", "floor_stale"))
        self.assertEqual(ask(5001, part="clear"), ("unknown", "clear_floor_stale"))
        self.assertEqual(ask(5000, **bed), ("furniture", "on_bed"))
        self.assertEqual(ask(5001, part="furniture", **bed), ("unknown", "furniture_overlap"))
        # Republishing changes only the snapshot stamp, and a region from the future is a fault.
        self.assertEqual(ask(-1), ("unknown", "geometry_unstamped_or_future"))
        self.assertEqual(ask(100, 200), ("unknown", "geometry_unstamped_or_future"))
        self.assertEqual(ask(100, trial=EPOCH - 100), ("floor", "clear_floor"))
        self.assertEqual(ask(101, trial=EPOCH - 100), ("unknown", "floor_stale"))
        old = room()
        del old["clear_floor"][0]["stamp"]
        geometry = Geometry()
        geometry.add(old)
        self.assertEqual(geometry.support(EPOCH, torso_of(row(0)))[1]["reason"], "geometry_unstamped_or_future")
        geometry.reset()
        self.assertEqual(geometry.support(EPOCH, torso_of(row(0)))[1]["reason"], "geometry_missing")

    def test_unconfirmed_furniture_blocks_but_never_supports(self):
        bed = dict(room()["furniture"][0], stamp=None, support_z=None)
        snap = room()
        snap["furniture"] = [bed]
        geometry = Geometry()
        geometry.add(snap)
        self.assertEqual(geometry.support(EPOCH, torso_of(row(0)))[0], "floor")
        for z in (.2, .7):
            self.assertEqual(geometry.support(EPOCH, torso_of(row(0, x=5, z=z)))[1]["reason"], "furniture_overlap")

    def test_assumed_fixture_is_offline_only(self):
        for allowed, support in ((True, "floor"), (False, "unknown")):
            geometry = Geometry(allow_fixture=allowed, not_before_ms=EPOCH)
            geometry.add(run.ASSUMED)
            self.assertEqual(geometry.support(EPOCH, torso_of(row(0)))[0], support)

    def test_torso_needs_three_joints_both_ends_and_metres(self):
        def without(*ks):
            r = row(0)
            for k in ks:
                r["pose"][3*k:3*k+3] = [None] * 3
            return r
        self.assertEqual(torso_of(without(2))["joints"], 3)
        self.assertIsNone(torso_of(without(2, 5)))
        self.assertIsNone(torso_of(without(2, 8)))
        hidden = row(0)
        hidden["confidence"][2] = hidden["confidence"][8] = 0
        self.assertIsNone(torso_of(hidden))
        self.assertIsNone(torso_of(row(0, pose=[v and v * 1000 for v in row(0)["pose"]])))

    def test_support_ignores_posture(self):
        a, _, _, _ = play([row(5000)])
        b, _, _, _ = play([row(5000, label="standing", score=0)])
        self.assertEqual(a[0]["support"], b[0]["support"])

    def test_only_floor_triggers(self):
        for snapshots, kw, tally in (([room()], dict(x=5, z=.7), "support_furniture"),
                                     ([], {}, "support_unknown")):
            _, hits, episode, _ = play(hold(40, **kw), snapshots)
            self.assertFalse(hits)
            self.assertEqual(episode.tally, {tally: 40})


class Episodes(unittest.TestCase):
    def test_one_check_with_evidence(self):
        _, hits, episode, _ = play(hold(200))
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual((hit["capture_ms"], hit["received_ms"]), (6000, 6080))
        self.assertLessEqual(hit["decided_ms"] - hit["received_ms"], 50)
        self.assertEqual(hit["evidence"]["captures"], 11)
        self.assertEqual(hit["uncertainty"]["floor_sigma_m"], .02)
        self.assertEqual(hit["evidence"]["support"]["source"], ["zed_depth"])

    def test_latch_survives_recovery_gap_and_new_track(self):
        rows = hold() + hold(20, start=7000, label="standing", score=0) + hold(40, start=12000, node="99", tracker=8)
        _, hits, episode, _ = play(rows)
        self.assertEqual(len(hits), 1)
        episode.reset()
        self.assertIsNone(episode.surprise)

    def test_confidence(self):
        for score, checks in ((.64, 0), (.65, 1), (1, 1), (1.01, 0), (float("nan"), 0), (None, 0)):
            self.assertEqual(len(play(hold(score=score))[1]), checks, score)
        for change in (dict(label="unknown"), dict(fit_rejected=True), dict(room_coordinates=False),
                       dict(current_scores=[1]), dict(fit_rejected=None)):
            self.assertFalse(play(hold(**change))[1], change)
        rows = hold()
        rows[7] = row(5700, score=.5)       # a contradiction restarts the dwell
        self.assertFalse(play(rows)[1])

    def test_node_churn(self):
        rows = [row(5000 + 100 * i, node=str(i // 2), tracker=i // 2) for i in range(15)]
        events, hits, _, adapter = play(rows)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["evidence"]["tracks"], 6)
        self.assertEqual(len(adapter.tracks), 8)
        self.assertNotIn("node", json.dumps(events))
        # A new track somewhere unreachable is another person or a bad fit. It restarts the dwell.
        wide = room(clear_floor=[dict(polygon=[[-9, -9], [9, -9], [9, 9], [-9, 9]], source="zed_depth")], furniture=[])
        moved = hold(8) + hold(8, start=5800, x=3, node="7", tracker=9)
        _, hits, episode, _ = play(moved, [wide])
        self.assertFalse(hits)
        self.assertEqual(episode.tally["ambiguous_association"], 1)

    def test_second_person(self):
        rows = [r for t in range(5000, 7000, 100) for r in (row(t), row(t, node="7", tracker=9))]
        events, hits, episode, _ = play(rows)
        self.assertFalse(hits)
        self.assertEqual(episode.tally, {"ambiguous_association": 20})
        late = play([row(5000), row(5000, node="7")], received=[MONO + 5080, MONO + 5200])[2]
        self.assertEqual(late.tally["late_second_person"], 1)
        self.assertFalse(late.streak)

    def test_duplicates_and_reordering(self):
        rows = [r for i in (0, 7) for r in [row(5000 + 100 * i)] * 10]
        _, hits, episode, _ = play(rows)
        self.assertFalse(hits)              # 20 rows, only two captures
        self.assertEqual(episode.tally, {"duplicate": 18, "qualifying": 2})
        rows = hold()
        rows.insert(6, row(5200))
        _, hits, episode, _ = play(rows, received=[MONO + 5700 + 10 * i for i in range(16)])
        self.assertEqual(episode.tally["out_of_order"], 1)

    def test_gap_reset(self):
        self.assertEqual(len(play([row(t) for t in (5000, 5800, 6600)])[1]), 1)
        _, hits, episode, _ = play([row(t) for t in (5000, 5500, 6301, 6900)])
        self.assertFalse(hits)
        self.assertEqual(episode.tally["gap_reset"], 1)
        self.assertEqual(len(episode.streak), 2)

    def test_brief_floor_pose_and_clock_fault(self):
        self.assertFalse(play(hold(5) + hold(20, start=5500, label="standing", score=0, z=1.1))[1])
        adapter = Adapter(Clock(MONO), Geometry())
        event, = adapter.feed(row(5000), MONO + 5080) + adapter.advance(float("inf"))
        self.assertEqual((event["kind"], event["reason"], event["reset"]), ("reject", "clock_unpaired", True))

    def test_agrees_with_reference_trigger(self):
        rng = random.Random(4201)
        fired = 0
        for _ in range(500):
            t, rows, received = 0, [], []
            for _ in range(25):
                t += rng.choice([50, 100, 200, 300, 800, 801])
                rows.append(row(t, z=rng.choice([.2] * 12 + [.5]), score=rng.choice([.9] * 12 + [.6]),
                                label=rng.choice(["lying"] * 12 + ["unknown"]),
                                fit_rejected=rng.random() < .05))
                received.append(MONO + t + rng.choice([80] * 12 + [510]))
            for i in range(1, 25):
                received[i] = max(received[i], received[i-1])
            events, hits, _, _ = play(rows, received=received)
            expected = stage1.trigger([e for e in events if e["kind"] == "observation"])
            self.assertEqual(hits[0]["received_ms"] if hits else None, expected)
            fired += expected is not None
        self.assertTrue(100 < fired < 500, fired)


class Files(unittest.TestCase):
    def test_estimators_and_label_order(self):
        source = (ROOT / "human_concept/src/recognition.cpp").read_text()
        order = re.search(r"labels\[\]\{(.*?)\}", source).group(1)
        self.assertEqual(tuple(re.findall(r'"(\w+)"', order)), LABELS)
        rows = hold(label="standing", score=0, scores=dict(lying=.9))
        for r in rows:
            r["label"] = "lying"
            r["current"] = "standing"
        self.assertFalse(play(rows)[1])
        self.assertEqual(play(rows, estimator="rules")[1][0]["evidence"]["estimator"], "rules")

    def test_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a"
            tail = Tail(path)
            self.assertEqual(tail.poll(), [])
            path.write_text('{"a":1}\n{"a"')
            self.assertEqual(tail.poll(), [{"a": 1}])
            with path.open("a") as f:
                f.write(':2}\nbad\n')
            self.assertEqual(tail.poll(), [{"a": 2}, None])
            path.write_text("")
            with self.assertRaises(ValueError):
                tail.poll()

    def test_missed_detections_are_reported_apart_from_missed_checks(self):
        self.assertEqual(run.missing([], 0, 3000, 100)["missed_slots"], 29)
        self.assertEqual(run.missing(range(0, 3000, 125), 0, 3000, 100)["missed_slots"], 0)
        geometry = Geometry()
        for t in range(0, 40001, 1000):
            geometry.add(stamped(room(), EPOCH + t))
        pairs = [dict(epoch_ms=EPOCH + t, mono_ms=MONO + t) for t in range(0, 40001, 1000)]
        rows = hold(30) + hold(30, start=15000, label="standing", score=0)
        windows = [dict(id=i, start_ms=EPOCH + s, end_ms=EPOCH + s + 3000, expect_check=x)
                   for i, s, x in (("seen", 5000, True), ("absent", 10000, True),
                                   ("wrong", 15000, True), ("upright", 15000, False))]
        results = [run.replay(rows, geometry, pairs, w)[0] for w in windows]
        self.assertEqual([r.get("miss") for r in results], [None, "no_readings", "no_check_from_readings", None])
        total = run.summary(results)
        self.assertEqual((total["checks"], total["positives"], total["false_checks"]), (1, 3, []))
        self.assertEqual(total["missed_detections"]["absent"], "29/30")

    def test_follow_growing_archive_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive, shapes, out = tmp / "readings.jsonl", tmp / "geometry.jsonl", tmp / "out"
            out.mkdir()
            archive.touch()
            archive.chmod(0o400)
            zero = time.monotonic() * 1000
            shapes.write_text(json.dumps(room(stamp=time.time() * 1000 + 5)) + "\n")
            process = subprocess.Popen([sys.executable, HERE / "run.py", "follow", archive, shapes, out,
                                        "--zero-mono-ms", str(zero), "--duration-ms", "2500"],
                                       stdout=subprocess.PIPE, text=True)
            time.sleep(.5)
            archive.chmod(0o600)
            with archive.open("a") as sink:
                archive.chmod(0o400)
                for _ in range(14):
                    stamp = round(time.time() * 1000)
                    time.sleep(.08)
                    print(json.dumps(row(0, stamp=stamp)), file=sink, flush=True)
            text = process.communicate(timeout=10)[0].splitlines()
            self.assertEqual(process.returncode, 0)
            hits = [json.loads(t) for t in text if '"surprise"' in t]
            self.assertEqual(len(hits), 1)
            self.assertTrue(80 <= hits[0]["received_ms"] - hits[0]["capture_ms"] <= 500)
            for name in ("observations.jsonl", "clock.jsonl", "tracks.json"):
                self.assertEqual(stat.S_IMODE((out / name).stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
