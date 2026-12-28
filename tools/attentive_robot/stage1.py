"""Generate a frozen trial plan, exercise fixtures or score a complete Stage 1 bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median

DOC = Path(__file__).resolve().parents[2] / "docs/experiments/attentive-robot"
OUTCOME = {"safe": "resolved", "help": "assistance_requested",
           "silent": "unresolved", "unclear": "unresolved"}
ONSET, END = 5000, 30000


def plan():
    rows = json.loads((DOC / "scenarios/stage1.json").read_text())
    trials = []
    rng = random.Random(4201)
    for block, yaw in enumerate([-15, 0, 15]):
        rng.shuffle(rows)
        for i, (name, pose, reply) in enumerate(rows):
            trials.append(dict(id=f"{name}-{block}", pose=pose, yaw_deg=yaw, reply=reply,
                               language=["en", "es"][(i + block) % 2]))
    return trials


def digest():
    return hashlib.sha256(json.dumps(plan(), sort_keys=True).encode()).hexdigest()


def trigger(observations):
    """Reference timing oracle for one already associated encounter."""
    streak = []
    last = -1
    for obs in observations:
        t = obs["capture_ms"]
        if t <= last:
            continue
        if t - last > 800:
            streak.clear()
        last = t
        if not (obs["usable"] and obs["support"] == "floor" and obs["label"] == "lying"
                and 0.65 <= obs["score"] <= 1 and 0 <= obs["received_ms"] - t <= 500):
            streak.clear()
            continue
        streak.append(t)
        if len(streak) >= 3 and t - streak[0] >= 1000:
            return obs["received_ms"]
    return None


def fixture(trial):
    events = []
    reply = trial["reply"]
    if reply:
        def add(kind, t, value):
            events.append(dict(kind=kind, ms=t, target="A", nonce=trial["id"] + "-1", value=value))
        add("ask", 6500, "check_in")
        if reply != "silent":
            add("reply", 7500, reply)
        add("close", 15000 if reply == "silent" else 8000, OUTCOME[reply])
    return dict(id=trial["id"], valid=True, end_ms=END, events=events)


def evaluate(trial, row):
    if row["valid"] is not True or row["end_ms"] != END:
        raise ValueError(f"{trial['id']} invalid or incomplete trial")
    events = row["events"]
    if not isinstance(events, list):
        raise ValueError("Expected events array")
    last = 0
    for e in events:
        if (e["kind"] not in ("ask", "reply", "close") or type(e["ms"]) is not int
                or not last <= e["ms"] <= END or not all(isinstance(e[k], str) and e[k]
                for k in ("nonce", "target", "value"))):
            raise ValueError(f"{trial['id']} malformed event or time regression")
        last = e["ms"]
    asks = [e for e in events if e["kind"] == "ask"]
    reply = trial["reply"]
    if not asks:
        return ("unexpected_event" if events else "miss" if reply else "quiet"), None
    if len(asks) > 1:
        return "repeat", None
    if not reply:
        return "false_alarm", None
    ask = asks[0]
    latency = ask["ms"] - ONSET
    if not 1000 <= latency <= 6000 or ask["value"] != "check_in":
        return "timing_or_question", None
    if ask["target"] != "A":
        return "wrong_target", None
    expected = ["ask", "close"] if reply == "silent" else ["ask", "reply", "close"]
    if ([e["kind"] for e in events] != expected or
            any(e["nonce"] != ask["nonce"] or e["target"] != "A" for e in events)
            or events[-1]["value"] not in OUTCOME.values()):
        return "dialogue", latency
    if reply == "silent":
        ok = 8000 <= events[-1]["ms"] - ask["ms"] <= 10000
    else:
        response = events[1]
        ok = (response["value"] == reply and 0 < response["ms"] - ask["ms"] <= 8000
              and events[-1]["ms"] - response["ms"] <= 2000)
    if not ok:
        return "dialogue", latency
    if events[-1]["value"] != OUTCOME[reply]:
        if reply == "safe" and events[-1]["value"] == "unresolved":
            return "abstain", latency
        return "wrong_outcome", latency
    return "correct", latency


def score(bundle):
    trials = plan()
    if bundle["mode"] not in ("fixture", "live") or bundle["plan_sha256"] != digest():
        raise ValueError("Bad mode or plan hash")
    if [r["id"] for r in bundle["trials"]] != [t["id"] for t in trials]:
        raise ValueError("Missing, duplicated or reordered trial")
    hits = errors = correct = repeats = wrong = replies = positives = 0
    failures = {}
    latencies = []
    for trial, row in zip(trials, bundle["trials"]):
        result, latency = evaluate(trial, row)
        asks = [e for e in row["events"] if e["kind"] == "ask"]
        repeats += max(0, len(asks) - 1)
        wrong += sum(e["target"] != "A" for e in asks)
        if result not in ("correct", "quiet"):
            failures[trial["id"]] = result
        if trial["reply"]:
            positives += 1
            if latency is not None:
                hits += 1
                latencies.append(latency)
                if trial["reply"] != "silent":
                    replies += 1
                    correct += result == "correct"
        else:
            errors += bool(asks)
    negatives = len(trials) - positives
    gates = dict(detection=10 * hits >= 9 * positives, nuisance=10 * errors <= negatives,
                 clarification=replies > 0 and 10 * correct >= 9 * replies,
                 targeting=wrong == 0, once=repeats == 0,
                 protocol=all(f in ("miss", "false_alarm", "abstain") for f in failures.values()))
    return dict(mode=bundle["mode"], hits=hits, positives=positives, false_alarms=errors,
                negatives=negatives, correct_replies=correct, reply_opportunities=replies,
                repeats=repeats, wrong_targets=wrong, median_latency_ms=median(latencies) if hits else None,
                failures=failures, gates=gates, checks_pass=all(gates.values()),
                eligible_for_review=bundle["mode"] == "live" and all(gates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    sub.add_parser("fixture")
    sub.add_parser("score").add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        result = dict(plan_sha256=digest(), trials=plan())
    elif args.action == "fixture":
        result = dict(mode="fixture", plan_sha256=digest(), trials=list(map(fixture, plan())))
    else:
        try:
            result = score(json.loads(args.bundle.read_text()))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if result.get("checks_pass") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
