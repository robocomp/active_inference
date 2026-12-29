"""Room geometry for the evidence observer, from direct ZED depth returns within one trial.

Reads the record stream written by depth_tap (or a saved copy) and writes geometry JSONL. It holds
no DDS or graph handle. README.md lists the records, calibration and origin of each limit.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import binary_dilation

MAX_AGE_MS = 5000       # contract: oldest evidence at a capture, enforced again by the observer
CELL = .05              # m
RANGE = 5.0             # m of camera depth. The protocol places people at 2-4 m
MIN_RETURNS = 3         # direct floor returns in a cell in one frame
BAND = .03              # m about the fitted plane that counts as a floor return
HEADROOM = 2.0          # m above the floor in which a return blocks its cell
SKIRT = .15             # m around blocked cells. Covers feet, hands and edges that fall inside BAND
DATUM = .10             # m. The room frame has z = 0 on the floor (ROBOT_GEOMETRY.md)
TRANSFORM_GAP_MS = 500  # capture to nearest published robot pose
SHIFT, TRANSLATION = CELL, .02      # m. One cell at RANGE, and the protocol's displacement limit
HALF = int(np.ceil(RANGE * 1.5 / CELL))         # the grid is centred on the camera
DISC = np.hypot(*np.mgrid[-3:4, -3:4]) * CELL <= SKIRT + 1e-9
SUPPORTS = ("bed", "sofa")


def inside(xy, polygon):
    x, y = xy[..., 0], xy[..., 1]
    hit = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if y0 != y1:
            hit ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return hit


def finite(values, shape):
    try:
        a = np.asarray(values, float)
    except (TypeError, ValueError):
        return None
    return a if a.shape == shape and np.isfinite(a).all() else None


def points_of(depth, head):
    """Camera-frame points, x right, y forward, z up. Depth is along the forward axis."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > .2) & (depth <= RANGE))
    d = depth[v, u].astype(float)
    return np.stack([(u - head["cx"]) / head["fx"] * d, d, (head["cy"] - v) / head["fy"] * d], 1)


def fit_floor(p):
    """Trimmed plane z = ax + by + c through near-datum returns, and its robust residual."""
    p = p[np.abs(p[:, 2]) <= 1.5 * DATUM]
    if len(p) < 500:
        return None
    centre = p[:, :2].mean(0)
    A = np.c_[p[:, :2] - centre, np.ones(len(p))]
    keep = np.ones(len(p), bool)
    for _ in range(8):
        if keep.sum() < 500:
            return None
        k, _, rank, _ = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)
        if rank < 3:
            return None
        r = p[:, 2] - A @ k
        sigma = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) <= max(3 * sigma, .005)
    return centre, k, float(np.sqrt(np.mean(r[keep] ** 2)))


def plane_z(plane, xy):
    centre, k, _ = plane
    return (np.asarray(xy) - centre) @ k[:2] + k[2]


def support_height(p, floor_z):
    """Height of the dominant level surface among returns over a footprint, or None if ambiguous."""
    if len(p) == 0:
        return None
    _, cell = np.unique(np.floor(p[:, :2] / CELL).astype(int), axis=0, return_inverse=True)
    cell = cell.ravel()
    n = np.bincount(cell)
    low, high = np.full(len(n), np.inf), np.full(len(n), -np.inf)
    np.minimum.at(low, cell, p[:, 2])
    np.maximum.at(high, cell, p[:, 2])
    z = np.sort((np.bincount(cell, p[:, 2]) / n)[(n >= MIN_RETURNS) & (high - low <= BAND) & (low > floor_z + .1)])
    if len(z) < 20:
        return None
    votes = np.searchsorted(z, z + BAND, "right") - np.searchsorted(z, z - BAND, "left")
    best = z[votes.argmax()]
    rival = votes[np.abs(z - best) > 2 * BAND]
    if votes.max() < 20 or (len(rival) and 2 * rival.max() >= votes.max()):
        return None
    return float(np.median(z[np.abs(z - best) <= BAND]))


class Producer:
    def __init__(self, trial_start_ms):
        self.reset(trial_start_ms)

    def reset(self, trial_start_ms):
        """New trial. Nothing observed before trial_start_ms (epoch) is accepted or kept."""
        self.start = trial_start_ms
        self.last = dict(depth=-1, frame=-1, masks=-1)
        self.objects = None         # latest graph read, or None when unavailable
        self.tally = {}
        self._forget()

    def _forget(self):
        self.anchor = self.room = None
        self.seen = self.floor = self.plane = self.people = None
        self.confirmed, self.heights = {}, {}

    def _count(self, name):
        self.tally[name] = self.tally.get(name, 0) + 1

    def push(self, head, payload=None):
        """One record. A usable depth frame yields a snapshot, which may abstain."""
        kind = head.get("kind") if isinstance(head, dict) else None
        if kind not in ("depth", "masks", "objects") or type(head.get("stamp")) is not int \
                or type(head.get("received_ms")) is not int:
            return self._count("malformed")
        age = head["received_ms"] - head["stamp"]
        if head["stamp"] < self.start:
            return self._count(kind + "_before_trial")
        if not 0 <= age <= MAX_AGE_MS:
            return self._count(kind + ("_future" if age < 0 else "_stale"))
        return getattr(self, "_" + kind)(head, payload)

    def _objects(self, head, _):
        self.objects = head
        self._count("objects")

    def _masks(self, head, _):
        if head["stamp"] <= self.last["masks"]:
            return self._count("masks_republished")
        self.last["masks"] = head["stamp"]
        if self.anchor is None or head["stamp"] < self.anchored:
            return self._count("masks_without_transform")
        people = []
        for item in head.get("items") or []:
            p = finite(item.get("points"), (len(item.get("points") or []), 3))
            if p is None or not len(p):
                continue
            xy = (p @ self.anchor[:3, :3].T + self.anchor[:3, 3])[:, :2]
            if item.get("label") == "person":
                people.append(xy)
            for o in self._furniture(head["stamp"]) or []:
                if o["kind"] == item.get("label") and inside(np.median(xy, 0), o["polygon"]):
                    self.confirmed[o["name"]] = head["stamp"]
        self.people = head["stamp"], np.concatenate(people) if people else np.empty((0, 2))
        self._count("masks")

    def _furniture(self, stamp):
        """Objects read from the graph for this room, or None if that is unknown or malformed."""
        o = self.objects
        if o is None or o.get("room") != self.room or not isinstance(o.get("items"), list) \
                or abs(stamp - o["stamp"]) > MAX_AGE_MS:
            return None
        if not all(isinstance(i, dict) and isinstance(i.get("name"), str) and isinstance(i.get("kind"), str)
                   and finite(i.get("polygon"), (4, 2)) is not None for i in o["items"]):
            return None
        return o["items"]

    def _transform(self, head):
        """Accept the camera pose at the capture, or return why not. A moved camera loses all evidence."""
        T, gap = finite(head.get("room_T_camera"), (4, 4)), head.get("transform_gap_ms")
        if T is None or not head.get("room") or type(gap) is not int:
            return "transform_missing"
        R = T[:3, :3]
        if np.abs(R @ R.T - np.eye(3)).max() > 1e-3 or np.linalg.det(R) < 0 or (T[3] != [0, 0, 0, 1]).any():
            return "transform_invalid"
        if abs(gap) > TRANSFORM_GAP_MS:
            return "transform_stale"
        if self.anchor is not None:
            move = np.linalg.norm(T[:3, 3] - self.anchor[:3, 3])
            turn = np.arccos(np.clip((np.trace(self.anchor[:3, :3].T @ R) - 1) / 2, -1, 1))
            if head["room"] != self.room or move > TRANSLATION or move + RANGE * turn > SHIFT:
                self._forget()
                self._count("transform_changed")
        if self.anchor is None:
            self.anchor, self.room, self.anchored = T, head["room"], head["stamp"]
            self.origin = np.floor(T[:2, 3] / CELL).astype(int) - HALF
            self.seen = np.zeros((2 * HALF, 2 * HALF), np.int64)
        self.T = T
        return None

    def _depth(self, head, payload):
        stamp, size = head["stamp"], (head.get("height"), head.get("width"))
        if not all(type(n) is int and 0 < n <= 4096 for n in size) or type(head.get("frame_id")) is not int \
                or finite([head.get(k) for k in ("fx", "fy", "cx", "cy")], (4,)) is None \
                or min(head["fx"], head["fy"]) <= 0 or payload is None or len(payload) != 4 * size[0] * size[1]:
            return self._count("depth_malformed")
        # A second stamp on an old frame is a republication, not a new look.
        if stamp <= self.last["depth"] or head["frame_id"] <= self.last["frame"]:
            return self._count("depth_republished")
        self.last["depth"], self.last["frame"] = stamp, head["frame_id"]
        problem = self._transform(head)
        if not problem:
            self._look(np.frombuffer(payload, "<f4").reshape(size), head)
        return self._snapshot(head, problem)

    def _cells(self, xy):
        """Grid indices, and which points fall on the grid."""
        i = np.floor(np.asarray(xy) / CELL).astype(int) - self.origin
        ok = ((i >= 0) & (i < 2 * HALF)).all(1)
        return i[ok], ok

    def _look(self, depth, head):
        stamp = head["stamp"]
        p = points_of(depth, head) @ self.T[:3, :3].T + self.T[:3, 3]
        plane = fit_floor(p)
        if plane is None:
            return self._count("floor_not_visible")
        r = p[:, 2] - plane_z(plane, p[:, :2])
        cells, ok = self._cells(p[:, :2])
        r = r[ok]
        flat = cells[:, 0] * 2 * HALF + cells[:, 1]
        count = np.bincount(flat[np.abs(r) <= BAND], minlength=self.seen.size).reshape(self.seen.shape)
        blocked = np.bincount(flat[(np.abs(r) > BAND) & (r < HEADROOM)], minlength=self.seen.size) \
            .reshape(self.seen.shape) > 0
        if self.people is not None and abs(stamp - self.people[0]) <= TRANSFORM_GAP_MS:
            near, _ = self._cells(self.people[1])
            blocked[near[:, 0], near[:, 1]] = True
        clear = (count >= MIN_RETURNS) & ~binary_dilation(blocked, DISC)
        if not clear.any():
            return self._count("no_clear_floor")
        level = plane_z(plane, self._centres(np.argwhere(clear)))
        if np.abs(level).max() > DATUM:
            return self._count("floor_disagrees_with_room")
        # Cells hidden in this frame keep the stamp of the frame that last saw their floor.
        self.seen[clear] = stamp
        self.plane, self.floor = plane, stamp
        for o in self._furniture(stamp) or []:
            if o["kind"] in SUPPORTS:
                # Only downward sight lines can see the top of a level cushion or mattress.
                # A ceiling above the same footprint can otherwise win the height vote.
                below = p[p[:, 2] < self.T[2, 3]]
                z = support_height(below[inside(below[:, :2], o["polygon"])], float(np.mean(level)))
                if z is not None:
                    self.heights[o["name"]] = z, stamp

    def _centres(self, index):
        return (index + self.origin + .5) * CELL

    def _snapshot(self, head, problem):
        stamp = head["stamp"]
        out = dict(stamp=stamp, frame="room", floor=None, clear_floor=[], furniture=None,
                   producer=dict(version=1, sensor="zed", stream="depth", frame_id=head["frame_id"],
                                 room=head.get("room"), transform_gap_ms=head.get("transform_gap_ms"),
                                 received_ms=head["received_ms"]))
        furniture = None if problem else self._furniture(stamp)
        live = None if problem else (self.seen > 0) & (stamp - self.seen <= MAX_AGE_MS)
        reason = problem or ("furniture_unavailable" if furniture is None else
                             "no_recent_floor" if not live.any() or stamp - self.floor > MAX_AGE_MS else None)
        out["producer"]["reason"] = reason
        self._count(reason or "snapshot")
        if furniture is not None:
            out["furniture"] = [self._describe(o) for o in furniture]
        if reason:
            return out
        index = np.argwhere(live)
        xy = self._centres(index)
        z = plane_z(self.plane, xy)
        level = float(z.mean())
        # The observer uses one height, so tilt across the emitted cells is part of its uncertainty.
        out["floor"] = dict(z=round(level, 4), source="zed_depth", stamp=int(self.floor),
                            sigma=round(float(np.hypot(self.plane[2], np.abs(z - level).max())), 4))
        for o in furniture:
            under = inside(xy, o["polygon"])
            live[tuple(index[under].T)] = False
        out["clear_floor"] = [dict(source="zed_depth", stamp=int(s), polygon=p)
                              for s, p in self._rectangles(np.where(live, self.seen, 0))]
        return out

    def _describe(self, o):
        """Label and depth must both have seen it. The stamp is the older of the two."""
        height, looked = self.heights.get(o["name"], (None, None))
        confirmed = self.confirmed.get(o["name"])
        both = height is not None and confirmed is not None
        return dict(kind=o["kind"], polygon=o["polygon"], source="furniture_fit",
                    support_z=round(height, 3) if both else None,
                    stamp=int(min(looked, confirmed)) if both else None)

    def _rectangles(self, grid):
        """Exact cover of equal-stamp cells. Unseen cells stay outside every rectangle."""
        done, open_ = [], {}
        for i in range(len(grid) + 1):
            row = grid[i] if i < len(grid) else np.zeros(grid.shape[1], np.int64)
            cut = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
            runs = {(a, b, row[a]) for a, b in zip(cut, cut[1:]) if row[a]}
            for run in [r for r in open_ if r not in runs]:
                done.append((open_.pop(run), i, *run))
            for run in runs:
                open_.setdefault(run, i)
        ox, oy = self.origin

        def at(k):
            return round(float(k * CELL), 3)

        return [(s, [[at(ox + i0), at(oy + j0)], [at(ox + i1), at(oy + j0)],
                     [at(ox + i1), at(oy + j1)], [at(ox + i0), at(oy + j1)]]) for i0, i1, j0, j1, s in done]


def records(source):
    """Header line, then exactly `bytes` of payload. Stops quietly at a torn final record."""
    while line := source.readline():
        head = json.loads(line)
        size = head.get("bytes", 0)
        if type(size) is not int or not 0 <= size <= 4 * 4096 * 4096:
            raise ValueError("bad payload size")
        payload = source.read(size) if size else None
        if size and len(payload) != size:
            return
        yield head, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--trial-start-ms", type=int, help="epoch, for a saved stream")
    start.add_argument("--zero-mono-ms", type=float, help="trial zero as passed to evidence/run.py follow")
    parser.add_argument("--out", required=True, help="new owner-only geometry JSONL")
    args = parser.parse_args()
    zero = args.trial_start_ms
    if zero is None:
        zero = time.time() * 1000 - (time.monotonic() * 1000 - args.zero_mono_ms)
    producer = Producer(zero)
    with os.fdopen(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        for head, payload in records(sys.stdin.buffer):
            snapshot = producer.push(head, payload)
            if snapshot:
                print(json.dumps(snapshot, separators=(",", ":")), file=out, flush=True)
    print(json.dumps(producer.tally), file=sys.stderr)


if __name__ == "__main__":
    main()
