"""Read-only observations and one-check episodes from the human_concept posture archive.

Numeric limits are the frozen Stage 1 v1 values (docs/experiments/attentive-robot), except
where a comment names another origin. Nothing here opens DDS, writes to the graph, sends a
question or reads simulator truth.
"""
import json
import math
import os
from pathlib import Path
from statistics import median

LABELS = ("standing", "sitting", "lying", "crouching", "bending", "kneeling", "unknown")
LYING = LABELS.index("lying")               # order of Recognition::scores, checked by a test
SHOULDERS, HIPS = (2, 5), (8, 11)           # BODY_18 right and left
JOINTS = 18
OBSERVED = {"zed_depth", "lidar", "room_fit", "furniture_fit"}
FIXTURE = {"synthetic", "assumed"}          # accepted only when explicitly enabled
MAX_AGE_MS = 5000                           # oldest geometry evidence allowed at a capture
SETTLE_MS = 50                              # wait for a second person written for the same capture


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class Clock:
    """Host epoch to trial monotonic milliseconds, by interpolation between paired samples."""

    def __init__(self, zero_mono_ms, jump_ms=100, spacing_ms=2000):
        self.zero, self.jump, self.spacing = zero_mono_ms, jump_ms, spacing_ms
        self.pairs = []
        self.bad = []       # reason, or None, for each segment

    def add(self, pair):
        e, m, s = pair["epoch_ms"], pair["mono_ms"], pair.get("sim_ms")
        if not (number(e) and number(m) and (s is None or number(s))):
            raise ValueError("clock pair needs finite epoch_ms and mono_ms")
        if self.pairs:
            e0, m0, s0 = self.pairs[-1]
            if m <= m0:
                raise ValueError("clock pairs must advance in monotonic time")
            reason = None
            if abs((e - e0) - (m - m0)) > self.jump:
                reason = "clock_discontinuity"
            elif s is not None and s0 is not None and s < s0:
                reason = "simulator_clock_reversed"
            elif m - m0 > self.spacing:
                reason = "clock_gap"
            self.bad.append(reason)
        self.pairs.append((e, m, s))

    def capture(self, epoch_ms):
        """(trial ms, None) or (None, reason). Never extrapolates."""
        found = None
        for (e0, m0, _), (e1, m1, _), bad in zip(self.pairs, self.pairs[1:], self.bad):
            if not min(e0, e1) <= epoch_ms <= max(e0, e1):
                continue
            if bad:
                return None, bad
            if found is None:
                found = m0 + (epoch_ms - e0) * (m1 - m0) / (e1 - e0) if e1 > e0 else m0
        return (None, "clock_unpaired") if found is None else (round(found - self.zero), None)

    def host(self, mono_ms):
        return round(mono_ms - self.zero)


def inside(point, polygon):
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


class Geometry:
    """Room snapshots, each an epoch stamp, frame, floor, clear_floor list and furniture list.

    The floor and every region carry the stamp of the sensor frame that observed them. The
    snapshot stamp says when it was assembled and never makes its contents younger.
    """

    def __init__(self, allow_fixture=False, not_before_ms=None):
        self.sources = OBSERVED | (FIXTURE if allow_fixture else set())
        self.reset(not_before_ms)

    def reset(self, not_before_ms=None):
        """New trial. Evidence observed before not_before_ms (epoch) is never used."""
        self.snapshots, self.not_before = [], not_before_ms

    def _stamped(self, item, snap):
        """Structural check. A region cannot be younger than the snapshot that reports it."""
        return item.get("source") == "assumed" or (number(item.get("stamp")) and item["stamp"] <= snap["stamp"])

    def _fresh(self, item, epoch_ms):
        if item["source"] == "assumed":     # offline diagnostic, unreachable without allow_fixture
            return True
        return (0 <= epoch_ms - item["stamp"] <= MAX_AGE_MS and
                (self.not_before is None or item["stamp"] >= self.not_before))

    def add(self, snapshot):
        if not isinstance(snapshot, dict) or not number(snapshot.get("stamp")):
            raise ValueError("geometry snapshot needs a finite epoch stamp")
        self.snapshots.append(snapshot)
        self.snapshots.sort(key=lambda s: s["stamp"])

    def at(self, epoch_ms):
        """Latest snapshot already observed at the capture."""
        past = [s for s in self.snapshots if s["stamp"] <= epoch_ms]
        return past[-1] if past else None

    def _polygon(self, p):
        return (isinstance(p, list) and len(p) >= 3 and
                all(isinstance(v, (list, tuple)) and len(v) == 2 and all(map(number, v)) for v in p))

    def support(self, epoch_ms, torso):
        """Floor, furniture or unknown, plus the evidence. Never looks at the posture label."""
        snap = self.at(epoch_ms)

        def unknown(reason, **more):
            return "unknown", dict(reason=reason, **more)

        if torso is None:
            return unknown("torso_missing")
        if snap is None:
            return unknown("geometry_missing")
        age = round(epoch_ms - snap["stamp"])
        if snap.get("frame") != "room":
            return unknown("geometry_not_in_room_frame", age_ms=age)
        floor = snap["floor"] if isinstance(snap.get("floor"), dict) else {}
        clear, furniture = snap.get("clear_floor"), snap.get("furniture")
        if not (floor.get("source") in self.sources and number(floor.get("z")) and
                number(floor.get("sigma")) and 0 <= floor["sigma"] <= .10):
            return unknown("floor_not_estimated", age_ms=age)
        # An absent list means nobody looked. Only an explicit empty list says nothing was found.
        if not isinstance(clear, list) or not isinstance(furniture, list):
            return unknown("geometry_incomplete", age_ms=age)
        # A malformed or unsourced region invalidates the snapshot. Skipping it could hide furniture.
        if not all(isinstance(r, dict) and r.get("source") in self.sources and self._polygon(r.get("polygon"))
                   for r in [*clear, *furniture]) or not all(
                       f.get("support_z") is None or number(f["support_z"]) for f in furniture):
            return unknown("geometry_invalid", age_ms=age)
        # Unconfirmed furniture (null stamp) is legal. It blocks floor and can never be a support.
        if not all(self._stamped(r, snap) for r in [floor, *clear, *(f for f in furniture
                                                                      if f.get("stamp") is not None)]):
            return unknown("geometry_unstamped_or_future", age_ms=age)
        if not self._fresh(floor, epoch_ms):
            return unknown("floor_stale", age_ms=age)
        evidence = dict(age_ms=age, floor_source=floor["source"], floor_sigma_m=floor["sigma"],
                        torso_above_floor_m=round(torso["z"] - floor["z"], 3))
        under = [f for f in furniture if inside(torso["xy"], f["polygon"])]
        touched = [f for f in furniture if any(inside(p, f["polygon"]) for p in torso["points"])]
        resting = [f for f in under if f.get("kind") in ("bed", "sofa") and f.get("support_z") is not None
                   and (f.get("stamp") is not None or f["source"] == "assumed") and self._fresh(f, epoch_ms)
                   and 0 <= torso["z"] - f["support_z"] <= .40]
        seen = [[c for c in clear if inside(p, c["polygon"])] for p in torso["points"]]
        cleared = [next((c for c in cs if self._fresh(c, epoch_ms)), None) for cs in seen]
        on_floor = all(cleared) and 0 <= torso["z"] - floor["z"] <= .35
        if len(resting) > 1 or len(under) > 1 or (resting and on_floor):
            return unknown("overlap", **evidence)
        if resting:
            f = resting[0]
            return "furniture", dict(evidence, reason="on_" + f["kind"], source=f["source"],
                                     torso_above_support_m=round(torso["z"] - f["support_z"], 3))
        if touched:
            return unknown("furniture_overlap", **evidence)
        if not all(cleared):
            return unknown("clear_floor_stale" if all(seen) else "floor_not_observed_clear", **evidence)
        if not on_floor:
            return unknown("height_outside_floor_band", **evidence)
        stamps = [c["stamp"] for c in [floor, *cleared] if c["source"] != "assumed"]
        return "floor", dict(evidence, reason="clear_floor",
                             evidence_age_ms=round(epoch_ms - min(stamps)) if stamps else None,
                             source=sorted({c["source"] for c in cleared}))


def torso_of(row):
    """Median shoulder and hip position in the room, or None."""
    pose, conf, threshold = row.get("pose"), row.get("confidence"), row.get("threshold")
    if not isinstance(pose, list) or len(pose) != 3 * JOINTS:
        return None
    if conf is not None and not (isinstance(conf, list) and len(conf) == JOINTS and number(threshold)):
        return None

    def joints(ids):
        return [pose[3*k:3*k+3] for k in ids if all(map(number, pose[3*k:3*k+3])) and
                (conf is None or (number(conf[k]) and conf[k] >= threshold))]

    shoulders, hips = joints(SHOULDERS), joints(HIPS)
    points = shoulders + hips
    if len(points) < 3 or not shoulders or not hips:
        return None
    # Units check. Recognition ignores torsos under 0.15 m, and a body cannot exceed 1.2 m here.
    middle = [[sum(p[i] for p in g) / len(g) for i in range(3)] for g in (shoulders, hips)]
    if not .15 <= math.dist(*middle) <= 1.2:
        return None
    z = [p[2] for p in points]
    return dict(xy=(median(p[0] for p in points), median(p[1] for p in points)), z=median(z),
                points=[(p[0], p[1]) for p in points], joints=len(points),
                spread_z_m=round(max(z) - min(z), 3))


class Adapter:
    """Turn archive rows into one observation per capture for a single-person trial."""

    def __init__(self, clock, geometry, estimator="current"):
        if estimator not in ("current", "rules"):
            raise ValueError("estimator is current or rules")
        self.clock, self.geometry, self.estimator = clock, geometry, estimator
        self.pending = []
        self.received = None
        self.last_stamp = None
        self.last_keys = set()
        self.place = None
        self.tracks = {}        # private identity map: (node, tracker) -> opaque index
        self.dropped = 0

    def feed(self, row, received_mono_ms):
        """Return finished events. A capture closes on a newer stamp, or SETTLE_MS after receipt."""
        out = self.advance(received_mono_ms)

        def reject(reason):
            return out + [dict(kind="reject", reason=reason, stamp=row.get("stamp") if isinstance(row, dict) else None,
                               received_ms=self.clock.host(received_mono_ms), at_mono_ms=received_mono_ms,
                               reset=reason not in ("duplicate", "out_of_order"))]

        if not isinstance(row, dict) or type(row.get("stamp")) is not int or row["stamp"] <= 0 \
                or not isinstance(row.get("node"), str) or type(row.get("tracker")) is not int:
            return reject("malformed")
        if number(row.get("dropped")):
            self.dropped = max(self.dropped, row["dropped"])
        key = row["node"], row["tracker"]
        self.tracks.setdefault(key, len(self.tracks))
        stamp = row["stamp"]
        if self.pending:
            now = self.pending[0]["stamp"]
            if stamp == now:
                if any((r["node"], r["tracker"]) == key for r in self.pending):
                    return reject("duplicate")
                self.pending.append(row)
                self.received = received_mono_ms
                return out
            if stamp < now:
                return reject("out_of_order")
            out += self._close(received_mono_ms)
        elif self.last_stamp is not None and stamp <= self.last_stamp:
            if stamp < self.last_stamp:
                return reject("out_of_order")
            return reject("duplicate" if key in self.last_keys else "late_second_person")
        self.pending, self.received = [row], received_mono_ms
        return out

    def advance(self, now_mono_ms):
        if self.pending and now_mono_ms - self.received >= SETTLE_MS:
            return self._close(self.received + SETTLE_MS)
        return []

    def _close(self, at):
        rows, self.pending = self.pending, []
        row = rows[0]
        self.last_stamp = row["stamp"]
        self.last_keys = {(r["node"], r["tracker"]) for r in rows}
        capture, problem = self.clock.capture(row["stamp"])
        received = self.clock.host(self.received)
        if problem:
            return [dict(kind="reject", reason=problem, stamp=row["stamp"], received_ms=received,
                         at_mono_ms=at, reset=True)]
        label, score = self._estimate(row)
        torso = torso_of(row)
        support, evidence = self.geometry.support(row["stamp"], torso)
        reason = None
        if len(rows) > 1:
            reason = "ambiguous_association"
        elif row.get("room_coordinates") is not True:
            reason = "no_room_fit"
        elif row.get("fit_rejected") is not False:
            reason = "fit_rejected"
        elif label is None or score is None:
            reason = "invalid_score"
        elif torso:
            # Same reach as the pelvis gate in Recognition::update. Survives tracker churn, not a teleport.
            if self.place and math.dist(torso["xy"], self.place[1]) > \
                    .25 + 3 * (row["stamp"] - self.place[0]) / 1000:
                reason = "ambiguous_association"
            self.place = row["stamp"], torso["xy"]
        std = row.get("joint_std_mm")
        std = [std[k] for k in SHOULDERS + HIPS] if isinstance(std, list) and len(std) == JOINTS else []
        std = [v for v in std if number(v) and v >= 0]
        obs = dict(kind="observation", capture_ms=capture, received_ms=received,
                   decided_ms=self.clock.host(at), usable=reason is None, support=support,
                   label=label or "unknown", score=score, reason=reason, estimator=self.estimator,
                   track=self.tracks[row["node"], row["tracker"]], support_evidence=evidence)
        if torso:
            obs["torso"] = dict(z_m=round(torso["z"], 3), joints=torso["joints"],
                                spread_z_m=torso["spread_z_m"], max_joint_std_mm=max(std, default=None))
        return [obs]

    def _estimate(self, row):
        if self.estimator == "current":
            label, scores = row.get("current"), row.get("current_scores")
            ok = isinstance(scores, list) and len(scores) == len(LABELS)
            score = scores[LYING] if ok else None
        else:
            label, scores = row.get("label"), row.get("scores")
            score = scores.get("lying") if isinstance(scores, dict) else None
        return (label if label in LABELS else None), (score if number(score) and 0 <= score <= 1 else None)


class Episode:
    """Candidate streak plus a trial latch. At most one surprise until reset()."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.streak, self.last, self.surprise = [], -1, None
        self.tally = {}

    def _count(self, name):
        self.tally[name] = self.tally.get(name, 0) + 1

    def update(self, event):
        if event["kind"] == "reject":
            self._count(event["reason"])
            if event["reset"]:
                self.streak.clear()
            return None
        t = event["capture_ms"]
        if t < 0:
            self._count("warm_up")
            return None
        if t <= self.last:              # distinct stamps can round to one trial millisecond
            self._count("duplicate")
            return None
        if t - self.last > 800 and self.last >= 0:
            self._count("gap_reset" if self.streak else "gap")
            self.streak.clear()
        self.last = t
        reason = event["reason"]
        if reason is None:
            if event["support"] != "floor":
                reason = "support_" + event["support"]
            elif event["label"] != "lying":
                reason = "not_lying"
            elif event["score"] < .65:
                reason = "low_score"
            elif not 0 <= event["received_ms"] - t <= 500:
                reason = "stale"
        self._count(reason or "qualifying")
        if reason:
            self.streak.clear()
            return None
        self.streak.append(event)
        if self.surprise or len(self.streak) < 3 or t - self.streak[0]["capture_ms"] < 1000:
            return None
        run = self.streak
        self.surprise = dict(
            kind="surprise", hypothesis="unexplained_floor_posture", capture_ms=t,
            received_ms=event["received_ms"], decided_ms=event["decided_ms"],
            evidence=dict(captures=len(run), span_ms=t - run[0]["capture_ms"],
                          tracks=len({o["track"] for o in run}), estimator=event["estimator"],
                          support=event["support_evidence"]),
            uncertainty=dict(min_score=min(o["score"] for o in run),
                             torso_z_range_m=[min(o["torso"]["z_m"] for o in run),
                                              max(o["torso"]["z_m"] for o in run)],
                             max_joint_std_mm=max((o["torso"]["max_joint_std_mm"] for o in run
                                                   if o["torso"]["max_joint_std_mm"] is not None), default=None),
                             floor_sigma_m=event["support_evidence"]["floor_sigma_m"]))
        return self.surprise


class Tail:
    """Read complete JSONL records from a growing file without ever writing to it."""

    def __init__(self, path):
        self.path, self.offset, self.rest = Path(path), 0, b""

    def poll(self):
        """Parsed records. A corrupt line becomes None, which the adapter rejects."""
        try:
            with self.path.open("rb") as source:
                if os.fstat(source.fileno()).st_size < self.offset:
                    raise ValueError(f"{self.path} was truncated during the trial")
                source.seek(self.offset)
                data = source.read()
        except FileNotFoundError:
            return []
        self.offset += len(data)
        *lines, self.rest = (self.rest + data).split(b"\n")
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append(None)
        return out
