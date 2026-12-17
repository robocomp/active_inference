"""Pick, per agent, the live track log that belongs to THIS run's pass.

A pass-2 run directory holds both the rotated pass-1 file (`<agent>_track_log.csv.<stamp>`, kept by
rc::diag::open_rotating) and the plain pass-2 file (`<agent>_track_log.csv`). They are never concatenated: each file is
assigned to the pass whose [first, last] `ts_ms` span in `<run>/gt_error.csv` contains the file's first `wall_ms`.
(The track log's first row is written after the agent's first update, so it lies inside the pass, not before it.)
If several files qualify the earliest is taken; an agent with no qualifying file is left out of the result.
"""
import csv
import os
import re

_NAME = re.compile(r"^(?P<agent>.+)_track_log\.csv(\.[0-9_]+)?$")


def _first_wall_ms(path: str):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd, None)
        row = next(rd, None)
    if head is None or row is None or "wall_ms" not in head:
        return None
    return int(row[head.index("wall_ms")])


def pass_window(run_dir: str):
    """(first, last) ts_ms of the run's gt_error.csv."""
    first = last = None
    with open(os.path.join(run_dir, "gt_error.csv"), newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["ts_ms"])
            first = t if first is None else first
            last = t
    if first is None:
        raise ValueError(f"{run_dir}/gt_error.csv has no rows")
    return first, last


def pass_logs(run_dir: str) -> dict[str, str]:
    start, end = pass_window(run_dir)
    tl = os.path.join(run_dir, "tracklogs")
    best: dict[str, tuple[int, str]] = {}
    for name in sorted(os.listdir(tl)):
        m = _NAME.match(name)
        if not m:
            continue
        path = os.path.join(tl, name)
        t0 = _first_wall_ms(path)
        if t0 is None or not (start <= t0 <= end):
            continue
        a = m.group("agent")
        if a not in best or t0 < best[a][0]:
            best[a] = (t0, path)
    return {a: p for a, (_, p) in sorted(best.items())}
