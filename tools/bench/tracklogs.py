"""Pick, per agent, the live track log that belongs to THIS run's pass.

A pass-2 run directory holds both the rotated pass-1 file (`<agent>_track_log.csv.<stamp>`, kept by
rc::diag::open_rotating) and the plain pass-2 file (`<agent>_track_log.csv`). They are never concatenated: each file is
assigned to the pass whose [first, last] `ts_ms` span in `<run>/gt_error.csv` contains the file's first `wall_ms`.
(The track log's first row is written after the agent's first update, so it lies inside the pass, not before it.)
Two or more qualifying files for one agent (e.g. a crash-restart mid-pass) raise AmbiguousPassLog, never a silent pick. An agent that
has files but none in the pass is returned in `missing`, not dropped. If no track-log file overlaps the gt_error window at all the
clocks disagree: ClockMismatch.
"""
import csv
import os
import re

_NAME = re.compile(r"^(?P<agent>.+)_track_log\.csv(\.[0-9_]+)?$")


class AmbiguousPassLog(Exception):
    pass


class ClockMismatch(Exception):
    pass


def _wall_span(path: str):
    """(first, last) wall_ms of a track log, or None when it has no rows."""
    first = last = None
    with open(path, newline="") as f:
        rd = csv.reader(f)
        head = next(rd, None)
        if head is None or "wall_ms" not in head:
            return None
        k = head.index("wall_ms")
        for row in rd:
            if len(row) <= k:
                continue
            t = int(row[k])
            first = t if first is None else first
            last = t
    return None if first is None else (first, last)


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


def pass_logs(run_dir: str) -> tuple[dict[str, str], list[str]]:
    """(agent -> log path of this pass, agents that have track-log files but none in this pass)."""
    start, end = pass_window(run_dir)
    tl = os.path.join(run_dir, "tracklogs")
    found: dict[str, list[str]] = {}
    seen: set[str] = set()
    overlap = False
    for name in sorted(os.listdir(tl)):
        m = _NAME.match(name)
        if not m:
            continue
        path = os.path.join(tl, name)
        a = m.group("agent")
        seen.add(a)
        span = _wall_span(path)
        if span is None:
            continue
        if span[0] <= end and span[1] >= start:
            overlap = True
        if start <= span[0] <= end:
            found.setdefault(a, []).append(path)
    if seen and not overlap:
        raise ClockMismatch(f"clock mismatch: gt_error ts_ms [{start}, {end}] overlaps no track-log wall_ms range in {tl}")
    for a, paths in found.items():
        if len(paths) > 1:
            raise AmbiguousPassLog(f"{a}: {len(paths)} track logs start inside the pass: {[os.path.basename(p) for p in paths]}")
    return {a: p[0] for a, p in sorted(found.items())}, sorted(seen - set(found))
