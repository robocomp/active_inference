"""Replay a posture archive over labelled windows, or follow a live archive for one trial.

Neither mode sends a question. Labelled windows are read by the report only, never by the observer.
"""
import argparse
import json
import os
from pathlib import Path
import time

from observer import Adapter, Clock, Episode, Geometry, Tail

# Offline diagnostic only. follow() builds Geometry() without fixtures, so it rejects this source.
ASSUMED = dict(stamp=0, frame="room", floor=dict(z=0, sigma=0, source="assumed"), furniture=[],
               clear_floor=[dict(source="assumed", polygon=[[-99, -99], [99, -99], [99, 99], [-99, 99]])])


def load(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source]


def private(path):
    """New owner-only file. Refuses to overwrite."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w")


def missing(stamps, start, end, period):
    """Detector slots with no reading. Archives have no rows for missed detections."""
    marks = [start, *sorted(set(stamps)), end]
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    return dict(period_ms=period, readings=len(set(stamps)), max_gap_ms=max(gaps),
                missed_slots=sum(max(0, round(g / period) - 1) for g in gaps),
                slots=round((end - start) / period))


def replay(rows, geometry, pairs, window, estimator="current", period=100):
    """One window as its own trial. Receipt is the recorded fit time (host monotonic seconds)."""
    start, end = window["start_ms"], window["end_ms"]
    clock = Clock(0)
    for pair in pairs:
        clock.add(pair)
    zero, problem = clock.capture(start)
    if problem:
        raise ValueError(f"window {window['id']} start: {problem}")
    clock.zero = zero
    adapter, episode = Adapter(clock, geometry, estimator), Episode()
    observations = []
    rows = [r for r in rows if start <= r["stamp"] < end]

    def take(events):
        for e in events:
            observations.append(e)
            episode.update(e)

    for row in rows:
        take(adapter.feed(row, row["seconds"] * 1000))
    take(adapter.advance(float("inf")))
    hit = episode.surprise
    detection = missing([r["stamp"] for r in rows], start, end, period)
    result = dict(id=window["id"], expect_check=window["expect_check"], check=bool(hit),
                  decided_ms=hit and hit["decided_ms"], received_ms=hit and hit["received_ms"],
                  tracks=len(adapter.tracks), dropped=adapter.dropped, tally=episode.tally,
                  detection=detection)
    if window["expect_check"] and not hit:
        result["miss"] = "no_readings" if not rows else "no_check_from_readings"
    return result, observations, hit


def summary(results):
    positive = [r for r in results if r["expect_check"]]
    negative = [r for r in results if not r["expect_check"]]
    return dict(checks=sum(r["check"] for r in positive), positives=len(positive),
                missed_checks=[r["id"] for r in positive if not r["check"]],
                false_checks=[r["id"] for r in negative if r["check"]], negatives=len(negative),
                missed_detections={r["id"]: f"{r['detection']['missed_slots']}/{r['detection']['slots']}"
                                   for r in results})


def follow(args):
    clock = Clock(args.zero_mono_ms)
    # Geometry evidence must come from this trial. Zero is known on the monotonic clock only.
    geometry = Geometry(not_before_ms=time.time() * 1000 - (time.monotonic() * 1000 - args.zero_mono_ms))
    adapter, episode = Adapter(clock, geometry, args.estimator), Episode()
    archive, shapes = Tail(args.archive), Tail(args.geometry)
    with private(args.out / "observations.jsonl") as out, private(args.out / "clock.jsonl") as clocks:
        while True:
            for snapshot in shapes.poll():
                try:
                    geometry.add(snapshot)
                except ValueError:      # an empty snapshot makes support abstain until a good one
                    geometry.add(dict(stamp=time.time() * 1000))
            rows = archive.poll()
            # Paired after the read, so every capture just read lies between two samples.
            now = time.monotonic() * 1000
            pair = dict(epoch_ms=time.time() * 1000, mono_ms=now)
            clock.add(pair)
            print(json.dumps(pair), file=clocks, flush=True)
            events = [e for row in rows for e in adapter.feed(row, now)] + adapter.advance(now)
            for e in events:
                print(json.dumps(e), file=out, flush=True)
                hit = episode.update(e)
                if hit:
                    print(json.dumps(hit), file=out, flush=True)
                    print(json.dumps(hit), flush=True)
            if clock.host(now) >= args.duration_ms:
                break
            time.sleep(.02)
    with private(args.out / "tracks.json") as out:
        json.dump([[*key, i] for key, i in adapter.tracks.items()], out)
    print(json.dumps(dict(tally=episode.tally, tracks=len(adapter.tracks), dropped=adapter.dropped)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    r = sub.add_parser("replay")
    r.add_argument("archive", type=Path)
    r.add_argument("windows", type=Path, help="JSONL: id, start_ms, end_ms (epoch), expect_check")
    r.add_argument("clock", type=Path, help="JSONL: epoch_ms, mono_ms, optional sim_ms")
    shape = r.add_mutually_exclusive_group()
    shape.add_argument("--geometry", type=Path)
    shape.add_argument("--assume-clear-floor", action="store_true", help="diagnostic, not evidence")
    f = sub.add_parser("follow")
    f.add_argument("archive", type=Path)
    f.add_argument("geometry", type=Path)
    f.add_argument("out", type=Path, help="existing private directory")
    f.add_argument("--zero-mono-ms", type=float, required=True)
    f.add_argument("--duration-ms", type=int, default=30000)
    for p in (r, f):
        p.add_argument("--estimator", choices=["current", "rules"], default="current")
    args = parser.parse_args()
    if args.action == "follow":
        return follow(args)
    geometry = Geometry(allow_fixture=args.assume_clear_floor)
    for s in [ASSUMED] if args.assume_clear_floor else load(args.geometry) if args.geometry else []:
        geometry.add(s)
    rows, pairs = load(args.archive), load(args.clock)
    results = [replay(rows, geometry, pairs, w, args.estimator)[0] for w in load(args.windows)]
    mode = "assumed_geometry" if args.assume_clear_floor else "recorded_geometry" if args.geometry else "no_geometry"
    print(json.dumps(dict(mode=mode, estimator=args.estimator, **summary(results), windows=results), indent=2))


if __name__ == "__main__":
    main()
