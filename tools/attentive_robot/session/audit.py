"""Summarize private fixed-camera pilots after collection, never as scored trials."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def audit(folder):
    report = json.loads((folder / "pilot.json").read_text())
    if report["mode"] != "pilot":
        raise ValueError("Expected pilot data")
    truth = {frame: (stamp, name) for stamp, frame, _, name in records(folder / "truth.jsonl")}
    start = truth[0][0]
    onset, pose = truth[200]
    # The supervisor steps at 25 ms. Trials use either every frame or every other frame.
    duration = truth[max(truth)][0] - start
    end = start + min(30000, duration)
    with (folder / "retina/etc/viewer_perf_zed_worker.csv").open() as stream:
        captures = [int(r["stamp"]) for r in csv.DictReader(stream)
                    if start <= int(r["stamp"]) <= end]
    timeline = [start, *captures, end]
    samples = list(records(folder / "observations.jsonl"))
    hits = [e for e in samples if e["kind"] == "surprise"]
    actions = report["actions"]
    asks = [a for a in actions if a["kind"] == "ask"]
    raw = list(records(folder / "actions.jsonl")) if (folder / "actions.jsonl").exists() else []
    if [{k: e[k] for k in ("kind", "ms", "value", "nonce", "target")} for e in raw] != actions:
        raise ValueError("Action log differs from summary")
    if len(asks) > 1 or len(hits) > 1 or (asks and not hits):
        raise ValueError("Repeated or ungrounded check-in")
    if asks:
        hit = hits[0]
        if not (hit["decided_ms"] <= asks[0]["ms"] <= hit["capture_ms"] + 500 and
                hit["evidence"]["captures"] >= 3 and hit["evidence"]["span_ms"] >= 1000 and
                0 <= hit["evidence"]["support"]["evidence_age_ms"] <= 5000):
            raise ValueError("Timing or evidence gate failed")
    counts = Counter(e["support"] for e in samples
                     if e.get("label") == "lying" and e["capture_ms"] >= onset - start)
    return dict(run=folder.name, pose=pose, observed_ms=duration,
                onset_ms=onset-start, frames=len(captures),
                worst_gap_ms=max(b-a for a, b in zip(timeline, timeline[1:])),
                lying_by_support=dict(counts), qualifying=report["observations"].get("qualifying", 0),
                latency_ms=asks[0]["ms"] - (onset-start) if asks else None,
                outcome=report["outcome"], dropped=report["dropped"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        print(json.dumps(audit(folder)))
