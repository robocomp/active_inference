"""Score single-target native reports over disjoint labelled capture-time intervals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def ratio(a, b):
    return a / b if b else None


def evaluate(rows, labels):
    tracks = defaultdict(list)
    target = labels["target"]
    dropped = 0
    for row in rows:
        if row["target"] != target or row["reason"] == "unknown_rule":
            raise ValueError("Check repertoire and target")
        key = row["node"], row["tracker"]
        if tracks[key] and tracks[key][-1]["stamp"] >= row["stamp"]:
            raise ValueError(f"Unordered or duplicate capture stamp for {key}")
        tracks[key].append(row)
        dropped = max(dropped, row.get("dropped", 0))
    if not tracks or not labels["intervals"]:
        raise ValueError("Need reports and labels")
    episodes, delays, counts = [], [], Counter()
    end_by_track = {}
    for item in sorted(labels["intervals"], key=lambda x: x["start_ms"]):
        start, end = item["start_ms"], item["end_ms"]
        key = item["node"], item["tracker"]
        positive = item["positive"]
        if (type(positive) is not bool or type(start) is not int or type(end) is not int
                or start >= end or start < end_by_track.get(key, 0)):
            raise ValueError(f"Invalid or overlapping interval {item}")
        end_by_track[key] = end
        selected = [r for r in tracks[key] if start <= r["stamp"] < end]
        hits = [r["stamp"] for r in selected if r["status"] == "compatible"]
        delay = hits[0] - start if hits and positive else None
        if delay is not None:
            delays.append(delay)
        transitions = 0
        previous = None
        for r in selected:
            state = r["status"]
            if state == "compatible" and r.get("orientation_sensitive"):
                counts["sensitive_matches"] += 1
            if state == "compatible":
                counts["tp" if positive else "fp"] += 1
            elif state == "incompatible":
                counts["fn" if positive else "tn"] += 1
            elif state in ("pending", "undetermined"):
                counts[state] += 1
            else:
                raise ValueError(state)
            if positive:
                counts["positive_samples"] += 1
            if previous and r["stamp"] - previous["stamp"] <= 750:
                transitions += (state == "compatible") != (previous["status"] == "compatible")
            previous = r
        episodes.append({**item, "samples": len(selected), "matches": len(hits),
                         "first_match_ms": delay, "match_transitions": transitions,
                         "statuses": dict(Counter(r["status"] for r in selected))})
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    decided = tp + tn + fp + fn
    samples = decided + counts["pending"] + counts["undetermined"]
    positive = sum(e["positive"] for e in episodes)
    return dict(target=target, samples=samples, dropped_in_recording=dropped,
                orientation_sensitive_matches=counts["sensitive_matches"],
                tp=tp, tn=tn, fp=fp, fn=fn, pending=counts["pending"],
                undetermined=counts["undetermined"], decision_coverage=ratio(decided, samples),
                decided_accuracy=ratio(tp + tn, decided), precision=ratio(tp, tp + fp),
                recall_on_decisions=ratio(tp, tp + fn),
                positive_sample_hit_rate=ratio(tp, counts["positive_samples"]),
                positive_episodes=positive, episodes_detected=len(delays),
                negative_episodes_with_match=sum(not e["positive"] and e["matches"] > 0 for e in episodes),
                empty_intervals=sum(e["samples"] == 0 for e in episodes),
                median_first_match_ms=median(delays) if delays else None,
                match_transitions=sum(e["match_transitions"] for e in episodes), intervals=episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    with args.reports.open() as stream:
        result = evaluate(map(json.loads, stream), json.loads(args.labels.read_text()))
    print(json.dumps(result, indent=2))
    if result["samples"] == 0:
        parser.error("No labelled observations. Check IDs and capture timestamps")
