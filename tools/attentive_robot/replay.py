"""Diagnostic only for the 2026-12-28 orientation rig's three solo floor phases."""
import argparse
import json
from pathlib import Path
from stage1 import trigger


def replay(folder):
    with (folder / "truth.jsonl").open() as source:
        truth = {t: k for t, frame, k, name in map(json.loads, source)}
    with (folder / "readings.jsonl").open() as source:
        rows = list(map(json.loads, source))
    for phase in (1, 2, 3):
        start = min(t for t, k in truth.items() if k == phase)
        observations = []
        for r in rows:
            if truth.get(r["stamp"]) != phase:
                continue
            t = r["stamp"] - start
            observations.append(dict(capture_ms=t, received_ms=t, label=r["current"],
                                     usable=r["room_coordinates"] and not r["fit_rejected"],
                                     support="floor", score=r["current_scores"][2]))
        print(json.dumps(dict(mode="timing_only", run=folder.name, phase=phase,
                              readings=len(observations), trigger_ms=trigger(observations))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        replay(folder)
