#!/usr/bin/env python3
"""Object replay bench, stage 1: the driver (spec docs/superpowers/specs/2026-12-17-replay-bench-design.md).

    python3 tools/bench/bench.py --set tools/bench/tapesets/stage1.tsv --build A=/path/tracker_replay [--build B=/path2]
                                 [--out DIR] [--jobs N]

For each pass of the tape set (a manifest: run_dir, world_wbt, gt_tsv, recorded_build[, reference_replayer]), each agent tape
(<run>/replay/<agent>/tracker_<class>_<t>.bin) and each build (a tracker_replay binary; the driver builds nothing):
  1. run `tracker_replay TAPE --csv OUT.csv` (all runs in parallel; each is one process of ~20 MB);
  2. self-check: the RECORDING-EQUIVALENT replay (TRUST below) must reproduce the tape and must equal the live track log
     (selfcheck.compare). Any failure -- no recording-equivalent replay, NOT REPRODUCED, a row that differs, no live log, an
     ambiguous or clock-mismatched pass, a run dir that does not exist, a complement not rebuilt -- marks that pass UNTRUSTED,
     printed in capitals at the top;
  3. score: room fits from the live log (room_fit), GT (gt.load), assignment and per-object scores (score.py).
Writes DIR/bench_report.txt, DIR/objects.csv (every scored row, with pass, build and the track's two verdicts), DIR/paired.csv
(two builds: the paired per-track differences) and DIR/replay/<pass>/<build>/<agent>.{csv,out}. DIR defaults to $BENCH_OUT,
else ./bench_out. The report holds nothing that varies between runs of the same tapes and builds (no wall time, no output
path): it is byte-identical. The wall time goes to the console and DIR/timing.txt.

PER-TRACK VERDICTS. tracker_replay's CSV carries two sticky per-instance verdicts on every row; the bench reads each node's
LAST row (its final verdicts). decision_verdict: REPRODUCED unless a tracker decision differed on the instance (births, merges,
track order, assignment); value_verdict: REPRODUCED unless its engine results, footprint or gate covariance differed. A
tracker_replay built before that split writes one `verdict` column: it is read as both (conservative). Spec decision 7: a
different engine VALUE is the measured effect, so paired differences use every track whose decision_verdict is REPRODUCED in
BOTH builds and that both builds match to the same GT object; decision-DIFFERS tracks followed another history and are scored
apart (their own line per class in section 3), with their count and share in section 4.
NOT REPLAYED: a node whose rows are all replayed == 0 (no usable dump) is ungraded, never scored, never paired (score.py).

TRUST. A pass is trusted when its recording-equivalent replay REPRODUCES the tape (decisions AND values) and equals the live
track log, and its camera mask complement was rebuilt on every frame that carried one with no probe-guard failure. The
recording-equivalent replay is the manifest's reference_replayer when the row names one (a pinned tracker_replay, run by the
driver in addition to the --build binaries, whatever its build id: a replay-side fix changes the id while the recorded agent
code is the same); otherwise it is the --build whose printed build id is the tape's.

POOLING. Per class and build, over passes: per-object errors (the time-mean and the final value of e_xy / e_yaw / e_size, as
score.summary) are averaged over every object of every pass; NEES quantiles are over every row of every pass. 95 % CIs are a
percentile bootstrap over PASSES (resampled with replacement, BOOT_N times, seed BOOT_SEED): passes are the independent
unit; objects and rows inside a pass are not. With one contributing pass the interval is that pass's value.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import multiprocessing
import math
import os
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from tools.bench import gt, room_fit, score, selfcheck, tracklogs

BOOT_N = 2000
BOOT_SEED = 20261217
DTYPES = {"room_id": "Int64", "node_id": "Int64"}

# The spec's "Known limits to state in every report" section, verbatim (test_limits_are_the_spec_verbatim keeps it so).
LIMITS = """- Stage 1 cannot see changes upstream of the tape: retina, the mask front-end, pixel ownership, or the self-body handling in
  frame construction.
- With a changed tracker, replayed births and associations can diverge from the recording. The per-belief frames are still
  the ones the live run built, so a counterfactual birth that the live run never made has no frames. tracker_replay already
  classifies AGREES / DIFFERS; the report must show how much of each run diverged."""

PER_OBJ = [("e_xy", "e_xy_m"), ("e_yaw", "e_yaw_rad"), ("e_size", "e_size_m")]
NEES = ["nees_pos", "nees_pos_fit", "nees_yaw", "nees_yaw_fit", "nees_size"]


# ---- manifest -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pass:
    run_dir: str
    world_wbt: str
    gt_tsv: str
    recorded_build: str
    reference_replayer: str = ""   # a pinned tracker_replay: the recording-equivalent replay of this pass (empty: none)

    @property
    def name(self) -> str:
        return Path(self.run_dir).name


def read_manifest(path) -> list[Pass]:
    """TSV with the header run_dir world_wbt gt_tsv recorded_build [reference_replayer]; '#' starts a comment line; an empty
    reference_replayer cell (or the 4-column form) means none. ~ and $VARS are expanded."""
    cols4 = ["run_dir", "world_wbt", "gt_tsv", "recorded_build"]
    out, head = [], None
    for ln in Path(path).read_text().splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.split("\t")
        if head is None:
            head = f
            if head not in (cols4, cols4 + ["reference_replayer"]):
                raise ValueError(f"{path}: bad header {head}")
            continue
        if len(f) == 4 and len(head) == 5:
            f = f + [""]
        if len(f) != len(head):
            raise ValueError(f"{path}: expected {len(head)} tab-separated fields: {ln!r}")
        out.append(Pass(*(os.path.expandvars(os.path.expanduser(x.strip())) for x in f)))
    names = [p.name for p in out]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: two passes share a directory name: {names}")
    return out


# ---- tracker_replay output ------------------------------------------------------------------------------------------
_INPUTS = re.compile(r"\(missing dumps (\d+)(?:, truncated dumps (\d+), instances with no dump (\d+))?\)")
_COMP = re.compile(r"camera mask complement: (\d+) updates carry it, (\d+) rebuilt, (\d+) failed the probe guard"
                   r"(?:, (\d+) without recorded inputs)?")
_SHAPE = re.compile(r"shape gate: (\d+) tracks? centre-only")
REF = "ref"   # the name the reference replayer's runs go under (replay/<pass>/ref/)


@dataclass
class ReplayOut:
    verdict: str = "?"
    tape_build: str = "?"
    replay_build: str = "?"
    mismatches: list = field(default_factory=list)
    births: list = field(default_factory=list)
    counters: dict = field(default_factory=dict)
    engine_mismatches: int = -1
    fp_diff: float = math.nan
    cov_diff: float = math.nan
    error: str = ""
    summary: list = field(default_factory=list)  # the tool's own summary lines (no wall time)
    rc: int = 0
    # replay inputs (tape properties): None when this tracker_replay does not print the count (built before the final fix)
    missing_dumps: int | None = None
    truncated_dumps: int | None = None
    no_dump_instances: int | None = None
    complement: tuple | None = None    # (carry, rebuilt, failed the probe guard, without recorded inputs | None)
    shape_centre_only: int | None = None


def parse_replay_out(text: str, rc: int = 0) -> ReplayOut:
    r = ReplayOut(rc=rc)
    for ln in text.splitlines():
        if ln.startswith("MISMATCH "):
            r.mismatches.append(ln[len("MISMATCH "):])
        elif ln.startswith(("live ", "replay ")):
            r.births.append(ln)
        elif ln.startswith("mismatching cycles:"):
            r.counters = {k: int(v) for k, v in re.findall(r"([a-z]+(?: order)?) (\d+)", ln.split(":", 1)[1])}
            r.summary.append(ln)
        elif ln.startswith("tracks from the replayed engine"):
            m = re.search(r"max \|footprint\| diff (\S+), max \|cov\| diff (\S+)", ln)
            if m:
                r.fp_diff, r.cov_diff = float(m.group(1)), float(m.group(2))
            m = _INPUTS.search(ln)
            if m:
                r.missing_dumps = int(m.group(1))
                r.truncated_dumps = None if m.group(2) is None else int(m.group(2))
                r.no_dump_instances = None if m.group(3) is None else int(m.group(3))
            r.summary.append(ln)
        elif ln.startswith("camera mask complement:"):
            m = _COMP.search(ln)
            if m:
                r.complement = (int(m.group(1)), int(m.group(2)), int(m.group(3)),
                                None if m.group(4) is None else int(m.group(4)))
        elif ln.startswith("shape gate:"):
            m = _SHAPE.search(ln)
            if m:
                r.shape_centre_only = int(m.group(1))
            r.summary.append(ln)
        elif ln.startswith("engine:"):
            m = re.search(r"(\d+) differ", ln)
            r.engine_mismatches = int(m.group(1)) if m else -1
            r.summary.append(ln)
        elif ln.startswith(("cycles ", "belief rows")):
            r.summary.append(re.sub(r" -> .*$", "", ln))
        elif ln.startswith("error:"):
            r.error = ln[len("error:"):].strip()
        elif ln.startswith("tape v"):
            m = re.search(r"recorded by build (\S+); replayed by build (\S+)", ln)
            if m:
                r.tape_build, r.replay_build = m.group(1), m.group(2)
            r.summary.append(ln)
        elif ln.strip() in ("REPRODUCED", "NOT REPRODUCED", "COUNTERFACTUAL, AGREES", "COUNTERFACTUAL, DIFFERS"):
            r.verdict = ln.strip()
    return r


def decisions_equal(r: ReplayOut) -> bool:
    return r.verdict in ("REPRODUCED", "COUNTERFACTUAL, AGREES")


def csv_verdicts(replay: pd.DataFrame) -> dict:
    """node -> (decision_verdict, value_verdict), from each node's LAST row of the replay CSV (the verdicts are sticky, so the
    last row is final). A CSV from a tracker_replay built before the split has one `verdict` column: read as both."""
    if not len(replay):
        return {}
    last = replay.drop_duplicates("node", keep="last")
    if {"decision_verdict", "value_verdict"} <= set(replay.columns):
        return {n: (str(d), str(v)) for n, d, v in zip(last["node"], last["decision_verdict"], last["value_verdict"])}
    if "verdict" in replay.columns:
        return {n: (str(v), str(v)) for n, v in zip(last["node"], last["verdict"])}
    return {n: ("unknown", "unknown") for n in last["node"]}


def not_replayed(replay: pd.DataFrame) -> set:
    """Nodes whose rows are ALL replayed == 0 (no usable dump): ungraded, never scored, never paired."""
    if not len(replay):
        return set()
    g = replay.groupby("node")["replayed"].max()
    return set(g.index[g == 0])


def complement_status(outs: list) -> tuple[str, bool, int, int]:
    """(text, problem, frames run with the term OFF, frames that failed the probe guard) over one pass's agents for one build.
    problem = rebuilt < carried or any probe failure. A pass whose complements all lack recorded inputs is a pre-1b tape."""
    cs = [o.complement for o in outs]
    if not cs or any(c is None for c in cs):
        return "not reported by this tracker_replay", False, 0, 0
    carry, reb, fail = (sum(c[k] for c in cs) for k in range(3))
    unrec = None if any(c[3] is None for c in cs) else sum(c[3] for c in cs)
    if carry == 0:
        return "none on this pass's tapes", False, 0, 0
    problem = reb < carry or fail > 0
    if unrec is not None and unrec == carry:
        return "not recorded (pre-1b tape)", problem, carry - reb, fail
    txt = f"{carry} carry, {reb} rebuilt, {fail} failed the probe guard" + (f", {unrec} without recorded inputs" if unrec else "")
    return txt, problem, carry - reb, fail


# ---- running ----------------------------------------------------------------------------------------------------------
def tapes_of(run_dir: str) -> tuple[dict[str, Path], list[str]]:
    """(agent -> its tracker tape, problems). An agent dir with no tape or two tapes is not replayed and is a problem of the
    pass (never a silent pick, never an abort of the whole run)."""
    out, problems = {}, []
    rd = Path(run_dir) / "replay"
    if not rd.is_dir():
        return out, [f"no replay/ directory in {run_dir}"]
    for a in sorted(p for p in rd.iterdir() if p.is_dir()):
        t = sorted(a.glob("tracker_*.bin"))
        if len(t) != 1:
            problems.append(f"{a.name}: {len(t)} tracker tapes in replay/{a.name} (not replayed)")
            continue
        out[a.name] = t[0]
    return out, problems


def class_of_tape(tape: Path) -> str:
    return re.match(r"tracker_(.+)_\d+\.bin$", tape.name).group(1)


def _run_one(exe: str, tape: Path, csv: Path) -> tuple[str, int]:
    csv.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([exe, str(tape), "--csv", str(csv)], capture_output=True, text=True)
    csv.with_suffix(".out").write_text(p.stdout + (("\n[stderr]\n" + p.stderr) if p.stderr else ""))
    return p.stdout, p.returncode


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES)


class _NoGtError(Exception):
    pass


# ---- per pass ---------------------------------------------------------------------------------------------------------
@dataclass
class PassData:
    p: Pass
    tapes: dict
    live: dict = field(default_factory=dict)          # agent -> live log path
    problems: list = field(default_factory=list)       # pass-level self-check failures (strings)
    notes: list = field(default_factory=list)          # pass-level information lines
    fits: dict = field(default_factory=dict)
    fit_lines: list = field(default_factory=list)
    room_area: dict = field(default_factory=dict)
    gt: list = field(default_factory=list)
    unvisited: dict = field(default_factory=dict)      # GT name -> its world room, which the robot never entered


def _live_frames(pd_: PassData) -> dict:
    return {a: read_csv(p) for a, p in pd_.live.items()}


def _prepare_pass(p: Pass, builds, polys_future) -> PassData:
    if not Path(p.run_dir).is_dir():   # a manifest row recorded ahead of its tour, or a moved directory: reported, not a crash
        return PassData(p, {}, problems=[f"run dir missing: {p.run_dir}"])
    tapes, tape_problems = tapes_of(p.run_dir)
    d = PassData(p, tapes, problems=list(tape_problems))
    if not d.tapes and not tape_problems:
        d.problems.append("no tapes under replay/")
    gte = Path(p.run_dir) / "gt_error.csv"
    if not gte.exists():
        d.problems.append("no gt_error.csv: no pass window (so no live log) and no room fit (every node ungradable)")
    try:
        if not gte.exists():
            raise _NoGtError

        logs, missing = tracklogs.pass_logs(p.run_dir)
        d.live = {a: v for a, v in logs.items() if a in d.tapes}
        for a in missing:
            d.problems.append(f"{a}: track-log files exist but none belongs to this pass")
        for a in sorted(set(logs) - set(d.tapes)):
            d.notes.append(f"{a}: live track log but no tape (not scored)")
        for a in sorted(set(d.tapes) - set(d.live) - set(missing)):
            d.problems.append(f"{a}: no live track log for this pass")
    except _NoGtError:
        pass
    except FileNotFoundError:
        d.problems.append("no tracklogs/ directory: no live log, so no self-check and no room_id (every node ungradable)")
    except (tracklogs.AmbiguousPassLog, tracklogs.ClockMismatch) as e:
        d.problems.append(f"{type(e).__name__}: {e} (no live log used for this pass)")
    d.gt = gt.load(p.gt_tsv, p.world_wbt)
    # room fits from every live log of the pass (more robot poses than any one agent)
    lives = [read_csv(v)[["wall_ms", "robot_x", "robot_y", "robot_yaw", "room_id"]] for v in d.live.values()]
    rows = pd.concat(lives, ignore_index=True) if lives else pd.DataFrame(
        {"wall_ms": pd.array([], "int64"), "robot_x": [], "robot_y": [], "robot_yaw": [], "room_id": pd.array([], "Int64")})
    rows = rows[rows["room_id"].notna()].sort_values(["wall_ms", "robot_x", "robot_y"], kind="mergesort")
    rows = rows.drop_duplicates().reset_index(drop=True)
    d.fits = room_fit.fit_rooms(rows, str(gte)) if len(rows) and gte.exists() else {}
    try:
        polys, why_no_polys = polys_future.result(), None
    except Exception as e:  # noqa: BLE001 -- any failure of the polygon reader is reported, and the hull fallback used
        polys, why_no_polys = {}, f"{type(e).__name__}: {e}"
    cross = _cross_check(rows, gte, d.fits)
    for rid in sorted(d.fits):
        f = d.fits[rid]
        line = (f"room {rid}: n={f.n} rejected={f.n_rejected} theta={f.theta:+.4f} sigma_theta={f.sigma_theta:.2g} "
                f"resid median={f.resid_median_m:.3f} m p90={f.resid_p90_m:.3f} m "
                + ("gradable" if f.gradable else f"UNGRADABLE ({f.reason})"))
        area = ""
        if f.gradable:
            X, Y, _ = f.to_world(f.cx0, f.cy0, 0.0)
            name = gt.room_of(polys, X, Y) if polys else None
            if name is not None:
                d.room_area[rid] = gt.polygon_area(polys[name])
                area = f"area: world {name} {d.room_area[rid]:.2f} m2 (fit centroid at world ({X:.2f}, {Y:.2f}))"
            else:
                why = why_no_polys or f"fit centroid at world ({X:.2f}, {Y:.2f}) in no room polygon"
                area = f"area: robot-path hull, biased small: {f.area_m2:.2f} m2 ({why})"
        d.fit_lines.append(line)
        if area:
            d.fit_lines.append("    " + area)
        d.fit_lines.append("    " + cross.get(rid, "cross-check: no gt_error room_est_* rows for this room"))
    # Rooms the robot never entered (no gt_error world pose inside the polygon): an unmatched GT object there was never in view
    # from inside its room, so it is not a miss. It stays a candidate in the assignment (it may have been seen through a
    # door); only an UNMATCHED one is moved from the misses to the ungraded list (_score). Without polygons nothing moves.
    if polys and gte.exists():
        g_ = pd.read_csv(gte, usecols=["gt_x", "gt_y"]).dropna()
        pts = np.unique(np.round(g_.to_numpy(float), 2), axis=0)
        visited = {gt.room_of(polys, float(x), float(y)) for x, y in pts}
        for g in d.gt:
            r = gt.room_of(polys, g.x, g.y) if g.cls is not None and math.isfinite(g.x) and math.isfinite(g.y) else None
            if r is not None and r not in visited:
                d.unvisited[g.name] = r
    return d


def _cross_check(rows: pd.DataFrame, gte: Path, fits: dict) -> dict:
    """Diagnostic (Task 4 ruling): per fitted room id, the gt_error room_name its rows fall on (majority of the nearest ticks)
    and an independent Procrustes fit of gt_error's own room_est_x/y against gt_x/y for that room name."""
    out = {}
    if not gte.exists() or not len(rows):
        return out
    g = pd.read_csv(gte)
    need = {"room_name", "room_est_x", "room_est_y", "gt_x", "gt_y", "ts_ms"}
    if not need <= set(g.columns):
        return {rid: "cross-check: gt_error.csv has no room_est_* columns" for rid in fits}
    g = g.sort_values("ts_ms", kind="mergesort").drop_duplicates("ts_ms").reset_index(drop=True)
    ts = g["ts_ms"].to_numpy(np.int64)
    if len(ts) < 2:
        return {rid: "cross-check: gt_error.csv has fewer than 2 ticks" for rid in fits}
    # the nearest tick, kept only within the median tick spacing: room_fit's matching rule
    tol = float(np.median(np.diff(ts)))
    t = rows["wall_ms"].to_numpy(np.int64)
    i = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    i = np.where(np.abs(ts[i - 1] - t) <= np.abs(ts[i] - t), i - 1, i)
    names = np.where(np.abs(ts[i] - t) <= tol, g["room_name"].to_numpy(object)[i], None)
    for rid in sorted(fits):
        sel = names[(rows["room_id"] == rid).to_numpy(bool)]
        sel = [s for s in sel if isinstance(s, str)]
        if not sel:
            continue
        vals, cnt = np.unique(np.array(sel, dtype=object).astype(str), return_counts=True)
        k = int(np.argmax(cnt))
        name, share = str(vals[k]), cnt[k] / len(sel)
        gg = g[(g["room_name"] == name) & g["room_est_x"].notna()]
        P = gg[["room_est_x", "room_est_y", "gt_x", "gt_y"]].to_numpy(float)
        f2 = room_fit._fit(rid, P)
        f = fits[rid]
        dth = math.remainder(f.theta - f2.theta, 2 * math.pi) if f2.gradable and f.gradable else math.nan
        out[rid] = (f"cross-check vs gt_error {name} ({share:.0%} of this room's rows): room_est fit n={f2.n} "
                    f"theta={f2.theta:+.4f} resid median={f2.resid_median_m:.3f} m p90={f2.resid_p90_m:.3f} m; "
                    f"theta(track log) - theta(room_est) = {dth:+.4f}")
    return out


# ---- scoring one (pass, build) ---------------------------------------------------------------------------------------
@dataclass
class Scored:
    assignment: score.Assignment | None
    objects: pd.DataFrame
    summary: pd.DataFrame
    verdicts: dict            # node -> (decision_verdict, value_verdict), from the replay CSV's last row
    node_cls: dict            # node -> class (every replayed node)
    not_replayed: set = field(default_factory=set)   # nodes with no replayed row (no usable dump)


def _score(d: PassData, csvs: dict, outs: dict, lives: dict) -> Scored:
    frames, verdicts, node_cls, classes, unrep = [], {}, {}, [], set()
    for a, tape in d.tapes.items():
        cls = class_of_tape(tape)
        classes.append(cls)
        rep = read_csv(csvs[a]) if csvs[a].exists() and csvs[a].stat().st_size else None
        if rep is None:
            continue
        for n in set(rep["node"]):
            node_cls[n] = cls
        verdicts.update(csv_verdicts(rep))
        unrep |= not_replayed(rep)
        if a in lives:
            frames.append(score.merge_live(rep, lives[a], cls))
        else:
            r = rep.copy()
            r["room_id"] = pd.array([pd.NA] * len(r), dtype="Int64")
            r["class"] = cls
            r["cov_source"] = "replay_full"
            r["on_tape"] = True
            frames.append(r)
    if not frames:
        return Scored(None, pd.DataFrame(columns=score.OUT_COLS), pd.DataFrame(), verdicts, node_cls, unrep)
    with warnings.catch_warnings():  # an all-NA Int64 room_id (a pass with no live log) keeps its Int64 dtype either way
        warnings.simplefilter("ignore", FutureWarning)
        b = pd.concat(frames, ignore_index=True)
    a = score.assign(b, d.gt, d.fits, d.room_area, classes=sorted(set(classes)))
    for g in [g for g in a.misses if g in d.unvisited]:
        a.misses.remove(g)
        a.ungraded.append(score.Ungraded("gt", g, a.gt[g].cls, "all", f"in world {d.unvisited[g]}, which the robot never "
                                         "entered in this pass (no gt_error pose inside it) and no belief claims: not a miss"))
    a.ungraded.sort(key=lambda u: (u.cls, u.kind, u.name, u.columns))
    o = score.object_scores(a, b)
    return Scored(a, o, score.summary(o, a), verdicts, node_cls, unrep)


# ---- statistics ------------------------------------------------------------------------------------------------------
def _per_object(o: pd.DataFrame) -> pd.DataFrame:
    """node -> time-mean and final of each PER_OBJ column (as score.summary)."""
    recs = []
    for node, rows in o.groupby("node", sort=True):
        r = {"node": node, "class": rows["class"].iloc[0], "gt_name": rows["gt_name"].iloc[0]}
        for short, col in PER_OBJ:
            v = rows[col].dropna()
            r[short + "_mean"] = float(v.mean()) if len(v) else math.nan
            r[short + "_final"] = float(v.iloc[-1]) if len(v) else math.nan
        recs.append(r)
    cols = ["node", "class", "gt_name"] + [s + k for s, _ in PER_OBJ for k in ("_mean", "_final")]
    return pd.DataFrame(recs, columns=cols)


def _boot(groups: list[np.ndarray], stat) -> tuple[float, float, float, int]:
    """(value, lo, hi, n): stat over the concatenation; percentile CI over resampled groups (passes); n = the passes that
    contribute a finite value. With n < 2 there is no interval (lo = hi = nan), not a zero-width one."""
    groups = [np.asarray(g, float)[np.isfinite(np.asarray(g, float))] for g in groups]
    groups = [g for g in groups if len(g)]
    if not groups:
        return math.nan, math.nan, math.nan, 0
    val = float(stat(np.concatenate(groups)))
    if len(groups) == 1:
        return val, math.nan, math.nan, 1
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(groups), size=(BOOT_N, len(groups)))
    bs = np.array([stat(np.concatenate([groups[j] for j in row])) for row in idx], float)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return val, float(lo), float(hi), len(groups)


def _f(x, fmt=".3f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, fmt)


def _ci(v, fmt=".3f") -> str:
    val, lo, hi, n = v
    if n == 0:
        return "n/a (0 passes)"
    if n == 1:
        return f"{_f(val, fmt)} CI n/a (1 pass)"
    return f"{_f(val, fmt)} [{_f(lo, fmt)}, {_f(hi, fmt)}] ({n} passes)"


# ---- the run ---------------------------------------------------------------------------------------------------------
def run(set_path: str, builds: list[tuple[str, str]], out_dir: Path, jobs: int | None = None) -> str:
    t_start = time.monotonic()
    passes = read_manifest(set_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = jobs or os.cpu_count() or 4
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        worlds = sorted({p.world_wbt for p in passes})
        polys_f = {w: ex.submit(gt.room_polygons, w) for w in worlds}
        # every tracker run at once
        runs = {}
        for p in passes:
            for a, tape in tapes_of(p.run_dir)[0].items():
                for bname, exe in builds + _ref_build(p):
                    csv = out_dir / "replay" / p.name / bname / f"{a}.csv"
                    runs[(p.name, bname, a)] = (csv, ex.submit(_run_one, exe, tape, csv))
        prep = {p.name: ex.submit(_prepare_pass, p, builds, polys_f[p.world_wbt]) for p in passes}
        outs = {k: parse_replay_out(*f.result()) for k, (_, f) in runs.items()}
        pdata = {k: f.result() for k, f in prep.items()}
    t_replay = time.monotonic() - t_start

    # self-check + scoring, one (pass, build) per job
    build_id = {}
    for (pn, bn, a), o in sorted(outs.items()):
        build_id.setdefault((pn, bn) if bn == REF else bn, o.replay_build)
    checks: dict = {}
    trusted: dict[str, bool] = {}
    for p in passes:
        d = pdata[p.name]
        fails = list(d.problems)
        ref = _ref_build(p)
        if p.reference_replayer and not ref:
            fails.append(f"reference replayer missing or not executable: {p.reference_replayer}")
        for a in d.tapes:
            for bn, _ in builds + ref:
                o = outs[(p.name, bn, a)]
                if o.rc not in (0, 1) or o.verdict == "?":
                    fails.append(f"{a}: build {bn} tracker_replay failed: rc={o.rc}, verdict {o.verdict}"
                                 + (f", error {o.error}" if o.error else "") + " (its rows for this pass are missing)")
                rec = bn == REF or (not ref and o.replay_build == o.tape_build and o.tape_build not in ("?", "unknown", ""))
                csv = runs[(p.name, bn, a)][0]
                sc = selfcheck.compare(str(csv), d.live[a]) if a in d.live and csv.exists() and csv.stat().st_size else None
                checks[(p.name, a, bn)] = (o, rec, sc)
            recs = [bn for bn, _ in builds + ref if checks[(p.name, a, bn)][1]]
            if o.tape_build != p.recorded_build:
                fails.append(f"{a}: tape says recorded by {o.tape_build}, manifest says {p.recorded_build}")
            if not recs:
                if p.reference_replayer:
                    continue   # already a failure of the pass: the reference replayer cannot run
                fails.append(f"{a}: NO RECORDING BUILD GIVEN (tape recorded by {o.tape_build}; builds: "
                             + ", ".join(f"{bn}={build_id.get(bn)}" for bn, _ in builds) + "; no reference_replayer)")
                continue
            o, _, sc = checks[(p.name, a, recs[0])]
            # the reference replayer is another build id by construction: "COUNTERFACTUAL, AGREES" = nothing differs
            ok_v = ("REPRODUCED", "COUNTERFACTUAL, AGREES") if recs[0] == REF else ("REPRODUCED",)
            if o.verdict not in ok_v:
                fails.append(f"{a}: {'reference replayer' if recs[0] == REF else 'recording build ' + recs[0]} gives {o.verdict}")
            if a in d.live and (sc is None or not sc.ok):
                fails.append(f"{a}: replay != live track log" + ("" if sc is None else _sc_why(sc)))
        # the camera mask complement, per build over the pass's agents (final fix I3)
        for bn, _ in builds + ref:
            os_ = [checks[(p.name, a, bn)][0] for a in d.tapes]
            txt, problem, off, fail = complement_status(os_)
            is_rec = bool(d.tapes) and all(checks[(p.name, a, bn)][1] for a in d.tapes)
            checks[(p.name, "complement", bn)] = (txt, problem, off, fail, is_rec)
            if problem and is_rec:
                fails.append(f"recording-equivalent build {bn}: camera mask complement {txt} (the replay is not the live run)")
        trusted[p.name] = not fails
        checks[(p.name, None, None)] = fails
    with cf.ProcessPoolExecutor(max_workers=min(jobs, max(1, len(passes) * len(builds))),
                                mp_context=multiprocessing.get_context("spawn")) as ex:
        fut = {}
        for p in passes:
            d = pdata[p.name]
            lives = _live_frames(d)
            for bn, _ in builds:
                csvs = {a: runs[(p.name, bn, a)][0] for a in d.tapes}
                o = {a: outs[(p.name, bn, a)] for a in d.tapes}
                fut[(p.name, bn)] = ex.submit(_score, d, csvs, o, lives)
        scored = {k: f.result() for k, f in fut.items()}

    report = _report(set_path, passes, builds, build_id, pdata, checks, trusted, scored, out_dir)
    (out_dir / "bench_report.txt").write_text(report)
    wall = time.monotonic() - t_start
    (out_dir / "timing.txt").write_text(f"wall {wall:.1f} s (tracker runs + pass preparation {t_replay:.1f} s), jobs {jobs}\n")
    print(f"bench: {len(runs)} tracker runs, {len(passes)} passes x {len(builds)} builds; wall {wall:.1f} s "
          f"(replays + preparation {t_replay:.1f} s) -> {out_dir / 'bench_report.txt'}")
    return report


def _ref_build(p: Pass) -> list[tuple[str, str]]:
    """[(REF, path)] when the pass names an executable reference replayer, else []."""
    r = p.reference_replayer
    return [(REF, r)] if r and os.path.isfile(r) and os.access(r, os.X_OK) else []


def _sc_why(sc) -> str:
    bad = {k: v for k, v in sc.max_abs_diff.items() if v != 0}
    s = f" (rows {sc.n_rows}, live {sc.n_live}, matched {sc.n_matched}, fallback {sc.n_fallback}, dup keys {sc.n_duplicate_keys}"
    if sc.not_replayable:
        s += ", not replayable"
    if bad:
        s += ", max|diff| " + " ".join(f"{k}={v:.3g}" for k, v in sorted(bad.items()))
    return s + ")"


# ---- the report -------------------------------------------------------------------------------------------------------
def _report(set_path, passes, builds, build_id, pdata, checks, trusted, scored, out_dir: Path) -> str:
    L = []
    w = L.append
    w("OBJECT REPLAY BENCH, stage 1")
    w(f"tape set: {set_path} ({len(passes)} passes)")
    untrusted = [p.name for p in passes if not trusted[p.name]]
    if untrusted:
        w("")
        w(f"UNTRUSTED: {len(untrusted)} OF {len(passes)} PASSES FAILED THE SELF-CHECK; THEIR SCORES ARE UNTRUSTED: "
          + ", ".join(untrusted).upper())
        for p in passes:
            for msg in checks[(p.name, None, None)]:
                w(f"SELF-CHECK FAILED: {p.name.upper()}: {msg.upper()}")
    w("")

    w("== 1. Builds")
    for bn, exe in builds:
        w(f"  {bn}  build {build_id.get(bn, '?')}  {exe}")
    w("")

    w("== 2. Self-check per pass and agent (the recording-equivalent replay vs the live track log), replay inputs, "
      "complement, room fits")
    for p in passes:
        d = pdata[p.name]
        ref = _ref_build(p)
        w(f"pass {p.name}  {'trusted' if trusted[p.name] else 'UNTRUSTED'}  (manifest recorded_build {p.recorded_build})")
        if p.reference_replayer:
            w(f"  reference replayer: {p.reference_replayer}"
              + (f" (build {build_id.get((p.name, REF), '?')}; recording-equivalent, whatever its id)" if ref else "  MISSING"))
        for msg in d.notes:
            w(f"  note: {msg}")
        for bn, _ in builds + ref:
            os_ = [checks[(p.name, a, bn)][0] for a in sorted(d.tapes)]
            if not os_:
                continue
            def tot(k):
                v = [getattr(o, k) for o in os_]
                return "n/a (older tracker_replay)" if any(x is None for x in v) else str(sum(v))
            w(f"  note: replay inputs (build {bn}): missing dumps {tot('missing_dumps')}, truncated dumps "
              f"{tot('truncated_dumps')}, instances with no dump {tot('no_dump_instances')}, centre-only under the shape gate (no dump) "
              f"{tot('shape_centre_only')}")
            txt, problem, off, fail, is_rec = checks[(p.name, "complement", bn)]
            w(f"  complement (build {bn}): {txt}" + ("  PROBLEM" if problem else ""))
            if problem and not is_rec:
                w(f"  note: build {bn} ran with complement OFF on {off} frames"
                  + (f" and failed the probe guard on {fail}" if fail else ""))
        for a in sorted(d.tapes):
            for bn, _ in builds + ref:
                o, rec, sc = checks[(p.name, a, bn)]
                role = ("reference replayer (recording-equivalent)" if bn == REF
                        else "recording build" if rec else "not the recording build: diagnostic only")
                scs = "no live log" if sc is None else (("ok" if sc.ok else "NOT OK") + _sc_why(sc))
                w(f"  {a:<22} {bn}: {o.verdict} ({role}); tape by {o.tape_build}; self-check {scs}")
                if bn == REF:
                    continue
                sc_ = scored[(p.name, bn)]
                cls_a = class_of_tape(d.tapes[a])
                nodes = [n for n, c in sorted(sc_.node_cls.items()) if c == cls_a]
                v = [sc_.verdicts.get(n, ("unknown", "unknown")) for n in nodes]
                dec, val = [x[0] for x in v], [x[1] for x in v]
                unk = sum(x not in ("REPRODUCED", "DIFFERS") for x in dec)
                w(f"      tracks {len(v)}: decisions REPRODUCED {dec.count('REPRODUCED')} DIFFERS {dec.count('DIFFERS')}; "
                  f"values REPRODUCED {val.count('REPRODUCED')} DIFFERS {val.count('DIFFERS')}"
                  + (f"; unknown {unk}" if unk else "")
                  + f"; not replayed (no dump) {sum(n in sc_.not_replayed for n in nodes)}"
                  f";  {o.summary[1] if len(o.summary) > 1 else ''}")
        for ln in d.fit_lines:
            w(f"  {ln}")
    w("")

    classes = sorted({c for s in scored.values() if s.assignment for c in s.assignment.classes})
    w(f"== 3. Per-class summary per build, pooled over TRUSTED passes (untrusted passes reported apart below); tracks whose "
      f"replayed DECISIONS differ are scored apart on their own line; 95% CI = percentile bootstrap over passes "
      f"(N={BOOT_N}, seed {BOOT_SEED})")
    w("  errors: per-object time-mean and final value, averaged over objects (m, rad, m); NEES: median / p90 over rows")
    good = [p for p in passes if trusted[p.name]]
    bad = [p for p in passes if not trusted[p.name]]
    for bn, _ in builds:
        w(f"build {bn}  (trusted passes: {', '.join(p.name for p in good) or 'none'})")
        for cls in classes:
            _class_block(w, good, scored, bn, cls)
    if bad:
        w("")
        w(f"UNTRUSTED PASSES (failed the self-check; NOT in the summary above): {', '.join(p.name for p in bad)}")
        for bn, _ in builds:
            w(f"build {bn}  UNTRUSTED")
            for cls in classes:
                _class_block(w, bad, scored, bn, cls)
    w("")

    paired, gt_changed = _paired(passes, builds, scored, trusted)
    bad4 = sorted(set(paired.loc[~paired["trusted"].astype(bool), "pass"])) if len(paired) else []
    w("== 4. Paired differences B - A per class (tracks scored in both builds, matched to the SAME GT object, whose replayed "
      "decisions reproduce in both: decision_verdict REPRODUCED; a value-only difference is the measured effect)"
      + (f"  UNTRUSTED: pooled over passes that failed the self-check ({', '.join(bad4)})" if bad4 else ""))
    if len(builds) < 2:
        w("  one build: no paired differences")
    else:
        (an, _), (bn, _) = builds[0], builds[1]
        for cls in classes:
            n_all, n_diff, n_unk, n_val, n_unrep = 0, 0, 0, 0, 0
            for p in passes:
                sa, sb = scored[(p.name, an)], scored[(p.name, bn)]
                nodes = {n for n, c in {**sa.node_cls, **sb.node_cls}.items() if c == cls}
                for n in nodes:
                    va = sa.verdicts.get(n, ("absent", "absent"))
                    vb = sb.verdicts.get(n, ("absent", "absent"))
                    n_all += 1
                    n_unrep += n in sa.not_replayed or n in sb.not_replayed
                    n_val += "DIFFERS" in (va[1], vb[1])
                    if "DIFFERS" in (va[0], vb[0]):
                        n_diff += 1
                    elif va[0] != "REPRODUCED" or vb[0] != "REPRODUCED":
                        n_unk += 1
            pc = paired[paired["class"] == cls]
            share = (f"decision DIFFERS {n_diff}/{n_all} ({_f(n_diff / n_all if n_all else math.nan, '.3f')})  "
                     f"value DIFFERS {n_val}/{n_all}  unknown/absent {n_unk}/{n_all}  not replayed {n_unrep}/{n_all}  "
                     f"GT changed {gt_changed.get(cls, 0)}/{n_all}")
            stats = []
            for short, _ in PER_OBJ:
                for k in ("_mean", "_final"):
                    col = "d_" + short + k
                    v = _boot([pc.loc[pc["pass"] == p.name, col].to_numpy() for p in passes], np.mean)
                    stats.append(f"{col} {_ci(v, '+.4f')}")
            w(f"  {cls:<13} paired {len(pc)}  {share}  " + "  ".join(stats))
    paired.to_csv(out_dir / "paired.csv", index=False, lineterminator="\n")
    w("")

    w("== 5. Phantoms and misses per pass")
    for p in passes:
        for bn, _ in builds:
            a = scored[(p.name, bn)].assignment
            if a is None:
                w(f"  {p.name} {bn}: nothing scored")
                continue
            w(f"  {p.name} {bn}{'' if trusted[p.name] else ' UNTRUSTED'}: phantoms {len(a.phantoms)} "
              f"[{', '.join(a.phantoms)}]  misses {len(a.misses)} [{', '.join(a.misses)}]")
    w("")

    w("== 6. Ungraded objects, with the reason")
    for p in passes:
        for bn, _ in builds:
            a = scored[(p.name, bn)].assignment
            tag = "" if trusted[p.name] else " UNTRUSTED"
            if a is None:
                w(f"  {p.name} {bn}{tag}: no replayed rows at all")
                continue
            for u in a.ungraded:
                w(f"  {p.name} {bn}{tag}  {u.kind:<5} {u.cls or '?':<13} {u.name:<22} [{u.columns}] {u.reason}")
    w("")

    w("== 7. Known limits (spec, verbatim)")
    w(LIMITS)

    objs = []
    for (pn, bn), s in sorted(scored.items()):
        o = s.objects.copy()
        o.insert(0, "build", bn)
        o.insert(0, "pass", pn)
        o["decision_verdict"] = [s.verdicts.get(n, ("absent", "absent"))[0] for n in o["node"]]
        o["value_verdict"] = [s.verdicts.get(n, ("absent", "absent"))[1] for n in o["node"]]
        o["trusted"] = trusted[pn]
        objs.append(o)
    objs = [o for o in objs if len(o)] or [objs[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        allobj = pd.concat(objs, ignore_index=True)
    allobj.to_csv(out_dir / "objects.csv", index=False, lineterminator="\n")
    return "\n".join(L) + "\n"


def _class_block(w, passes, scored, bn, cls):
    """One class's lines for one build over `passes`: the headline over tracks whose decisions reproduce, then (spec decision 7,
    "scored separately") a line of its own for the decision-DIFFERS (or verdict-less) tracks, if any."""
    counts = dict(n_phantom=0, n_miss=0, n_ungraded=0, n_pass=0)
    groups = {True: ([], []), False: ([], [])}   # decision REPRODUCED? -> (per-object frames, row frames), one per pass
    for p in passes:
        s = scored[(p.name, bn)]
        if s.assignment is None or cls not in s.assignment.classes:
            continue
        counts["n_pass"] += 1
        o = s.objects[s.objects["class"] == cls]
        keep = np.array([s.verdicts.get(n, ("absent",))[0] == "REPRODUCED" for n in o["node"]], bool)
        for k in (True, False):
            sel = o[keep == k]
            groups[k][0].append(_per_object(sel))
            groups[k][1].append(sel)
        row = s.summary.set_index("class").loc[cls]
        for k in ("n_phantom", "n_miss", "n_ungraded"):
            counts[k] += int(row[k])
    n_obj = {k: sum(len(g) for g in groups[k][0]) for k in (True, False)}
    w(f"  {cls:<13} passes holding the class {counts['n_pass']}  objects {n_obj[True]}  phantoms {counts['n_phantom']}  "
      f"misses {counts['n_miss']}  ungraded {counts['n_ungraded']}")
    _stat_lines(w, *groups[True])
    if n_obj[False]:
        w(f"    {cls} (decision DIFFERS: scored apart) objects {n_obj[False]}")
        _stat_lines(w, *groups[False])


def _stat_lines(w, groups_o, groups_r):
    per, nees = {}, {}
    for short, _ in PER_OBJ:
        for k in ("_mean", "_final"):
            per[short + k] = _boot([g[short + k].to_numpy() for g in groups_o], np.mean)
    w("      " + "  ".join(f"{k} {_ci(v)}" for k, v in per.items()))
    for c in NEES:
        if groups_r and c in groups_r[0]:
            nees[c] = (_boot([g[c].to_numpy() for g in groups_r], np.median),
                       _boot([g[c].to_numpy() for g in groups_r], lambda x: np.quantile(x, 0.9)))
    w("      " + "  ".join(f"{c} {_ci(m, '.2f')} / {_ci(q, '.2f')}" for c, (m, q) in nees.items()))


def _paired(passes, builds, scored, trusted) -> tuple[pd.DataFrame, dict]:
    """(paired rows, class -> number of decision-REPRODUCED-in-both tracks left out because B matched them to another GT
    object). A value_verdict DIFFERS track IS paired: a different engine value is the effect being measured (decision 7)."""
    cols = (["pass", "trusted", "class", "node", "gt_A", "gt_B"]
            + ["d_" + s + k for s, _ in PER_OBJ for k in ("_mean", "_final")])
    changed: dict[str, int] = {}
    if len(builds) < 2:
        return pd.DataFrame(columns=cols), changed
    (an, _), (bn, _) = builds[0], builds[1]
    recs = []
    for p in passes:
        sa, sb = scored[(p.name, an)], scored[(p.name, bn)]
        oa, ob = _per_object(sa.objects).set_index("node"), _per_object(sb.objects).set_index("node")
        for n in sorted(set(oa.index) & set(ob.index)):
            if sa.verdicts.get(n, ("absent",))[0] != "REPRODUCED" or sb.verdicts.get(n, ("absent",))[0] != "REPRODUCED":
                continue
            if oa.loc[n, "gt_name"] != ob.loc[n, "gt_name"]:
                changed[oa.loc[n, "class"]] = changed.get(oa.loc[n, "class"], 0) + 1
                continue
            r = {"pass": p.name, "trusted": trusted[p.name], "class": oa.loc[n, "class"], "node": n,
                 "gt_A": oa.loc[n, "gt_name"], "gt_B": ob.loc[n, "gt_name"]}
            for s, _ in PER_OBJ:
                for k in ("_mean", "_final"):
                    r["d_" + s + k] = ob.loc[n, s + k] - oa.loc[n, s + k]
            recs.append(r)
    return pd.DataFrame(recs, columns=cols), changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", required=True, help="tape-set manifest (TSV)")
    ap.add_argument("--build", action="append", required=True, help="NAME=/path/to/tracker_replay (one or two)")
    ap.add_argument("--out", default=None, help="output dir (default $BENCH_OUT, else ./bench_out)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel jobs (default: every CPU)")
    a = ap.parse_args(argv)
    builds = []
    for b in a.build:
        name, _, exe = b.partition("=")
        if not exe or not os.access(exe, os.X_OK):
            ap.error(f"--build {b}: expected NAME=/path/to/executable")
        builds.append((name, exe))
    if len(builds) > 2 or len({n for n, _ in builds}) != len(builds):
        ap.error("one or two builds, with distinct names")
    if any(n == REF for n, _ in builds):
        ap.error(f"the build name {REF!r} is reserved for the manifest's reference replayer")
    out = Path(a.out or os.environ.get("BENCH_OUT") or "bench_out")
    run(a.set, builds, out, a.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
