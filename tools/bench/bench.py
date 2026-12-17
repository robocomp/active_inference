#!/usr/bin/env python3
"""Object replay bench, stage 1: the driver (spec docs/superpowers/specs/2026-12-17-replay-bench-design.md).

    python3 tools/bench/bench.py --set tools/bench/tapesets/stage1.tsv --build A=/path/tracker_replay [--build B=/path2]
                                 [--out DIR] [--jobs N]

For each pass of the tape set (a manifest: run_dir, world_wbt, gt_tsv, recorded_build), each agent tape
(<run>/replay/<agent>/tracker_<class>_<t>.bin) and each build (a tracker_replay binary; the driver builds nothing):
  1. run `tracker_replay TAPE --csv OUT.csv` (all runs in parallel; each is one process of ~20 MB);
  2. self-check: the replay by the RECORDING build (the one whose printed build id is the tape's) must be REPRODUCED and must
     equal the live track log (selfcheck.compare). Any failure -- not the recording build, NOT REPRODUCED, a row that differs,
     no live log, an ambiguous or clock-mismatched pass -- marks that pass UNTRUSTED, printed in capitals at the top;
  3. score: room fits from the live log (room_fit), GT (gt.load), assignment and per-object scores (score.py).
Writes DIR/bench_report.txt, DIR/objects.csv (every scored row, with pass, build and the track's verdict), DIR/paired.csv
(two builds: the paired per-track differences) and DIR/replay/<pass>/<build>/<agent>.{csv,out}. DIR defaults to $BENCH_OUT,
else ./bench_out. The report holds nothing that varies between runs of the same tapes and builds (no wall time, no output
path): it is byte-identical. The wall time goes to the console and DIR/timing.txt.

PER-TRACK VERDICT (two-build mode). tracker_replay prints one verdict per TAPE and up to 200 `MISMATCH` lines, each naming a
cycle and, for births / merges / assignment, the scene time t (2 decimals); the replay CSV gives every live instance a row
per cycle with that same t_s. A track is DIFFERS when it has a row at the time of a mismatch (a mismatch at a cycle
"involves" every track alive then: the output does not name the track, so this is the conservative reading). A cycle-only
line (candidates / track order / hold) takes its time from another line of the same cycle, if any. If every mismatch counted
was printed and attributed and there are no engine / footprint / covariance differences (which carry no cycle), the other
tracks AGREE; otherwise they are `unknown`. A tape whose verdict is REPRODUCED or AGREES: every track AGREES. Paired
differences use only tracks that AGREE in both builds; the DIFFERS and unknown shares are printed per class.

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

    @property
    def name(self) -> str:
        return Path(self.run_dir).name


def read_manifest(path) -> list[Pass]:
    """TSV with the header run_dir world_wbt gt_tsv recorded_build; '#' starts a comment line. ~ and $VARS are expanded."""
    out, head = [], None
    for ln in Path(path).read_text().splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.split("\t")
        if head is None:
            head = f
            if head != ["run_dir", "world_wbt", "gt_tsv", "recorded_build"]:
                raise ValueError(f"{path}: bad header {head}")
            continue
        if len(f) != 4:
            raise ValueError(f"{path}: expected 4 tab-separated fields: {ln!r}")
        out.append(Pass(*(os.path.expandvars(os.path.expanduser(x.strip())) for x in f)))
    names = [p.name for p in out]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: two passes share a directory name: {names}")
    return out


# ---- tracker_replay output ------------------------------------------------------------------------------------------
_T = re.compile(r"t=\s*(-?[0-9.]+)s")
_CYC = re.compile(r"cycle\s+(\d+)")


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


def track_verdicts(r: ReplayOut, replay: pd.DataFrame) -> dict:
    """node -> AGREES | DIFFERS | unknown (module docstring)."""
    nodes = sorted(set(replay["node"]))
    if decisions_equal(r):
        return dict.fromkeys(nodes, "AGREES")
    t_of_cycle: dict[int, str] = {}
    for ln in r.births + r.mismatches:
        c, t = _CYC.search(ln), _T.search(ln)
        if c and t:
            t_of_cycle.setdefault(int(c.group(1)), f"{float(t.group(1)):.2f}")
    times, unattributed = set(), 0
    for ln in r.mismatches:
        t = _T.search(ln)
        c = _CYC.search(ln)
        if t:
            times.add(f"{float(t.group(1)):.2f}")
        elif c and int(c.group(1)) in t_of_cycle:
            times.add(t_of_cycle[int(c.group(1))])
        else:
            unattributed += 1
    complete = (unattributed == 0 and len(r.mismatches) == sum(r.counters.values()) and r.engine_mismatches == 0
                and r.fp_diff == 0.0 and r.cov_diff == 0.0 and not r.error)
    hit = {n for n, t in zip(replay["node"], replay["t_s"]) if f"{float(t):.2f}" in times}
    return {n: "DIFFERS" if n in hit else ("AGREES" if complete else "unknown") for n in nodes}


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
    verdicts: dict            # node -> verdict
    node_cls: dict            # node -> class (every replayed node)


def _score(d: PassData, csvs: dict, outs: dict, lives: dict) -> Scored:
    frames, verdicts, node_cls, classes = [], {}, {}, []
    for a, tape in d.tapes.items():
        cls = class_of_tape(tape)
        classes.append(cls)
        rep = read_csv(csvs[a]) if csvs[a].exists() and csvs[a].stat().st_size else None
        if rep is None:
            continue
        for n in set(rep["node"]):
            node_cls[n] = cls
        verdicts.update(track_verdicts(outs[a], rep))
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
        return Scored(None, pd.DataFrame(columns=score.OUT_COLS), pd.DataFrame(), verdicts, node_cls)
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
    return Scored(a, o, score.summary(o, a), verdicts, node_cls)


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
                for bname, exe in builds:
                    csv = out_dir / "replay" / p.name / bname / f"{a}.csv"
                    runs[(p.name, bname, a)] = (csv, ex.submit(_run_one, exe, tape, csv))
        prep = {p.name: ex.submit(_prepare_pass, p, builds, polys_f[p.world_wbt]) for p in passes}
        outs = {k: parse_replay_out(*f.result()) for k, (_, f) in runs.items()}
        pdata = {k: f.result() for k, f in prep.items()}
    t_replay = time.monotonic() - t_start

    # self-check + scoring, one (pass, build) per job
    build_id = {}
    for (pn, bn, a), o in sorted(outs.items()):
        build_id.setdefault(bn, o.replay_build)
    checks: dict = {}
    trusted: dict[str, bool] = {}
    for p in passes:
        d = pdata[p.name]
        fails = list(d.problems)
        for a in d.tapes:
            for bn, _ in builds:
                o = outs[(p.name, bn, a)]
                if o.rc not in (0, 1) or o.verdict == "?":
                    fails.append(f"{a}: build {bn} tracker_replay failed: rc={o.rc}, verdict {o.verdict}"
                                 + (f", error {o.error}" if o.error else "") + " (its rows for this pass are missing)")
                rec = o.replay_build == o.tape_build and o.tape_build not in ("?", "unknown", "")
                csv = runs[(p.name, bn, a)][0]
                sc = selfcheck.compare(str(csv), d.live[a]) if a in d.live and csv.exists() and csv.stat().st_size else None
                checks[(p.name, a, bn)] = (o, rec, sc)
            recs = [bn for bn, _ in builds if checks[(p.name, a, bn)][1]]
            if o.tape_build != p.recorded_build:
                fails.append(f"{a}: tape says recorded by {o.tape_build}, manifest says {p.recorded_build}")
            if not recs:
                fails.append(f"{a}: NO RECORDING BUILD GIVEN (tape recorded by {o.tape_build}; builds: "
                             + ", ".join(f"{bn}={build_id.get(bn)}" for bn, _ in builds) + ")")
                continue
            o, _, sc = checks[(p.name, a, recs[0])]
            if o.verdict != "REPRODUCED":
                fails.append(f"{a}: recording build {recs[0]} gives {o.verdict}")
            if a in d.live and (sc is None or not sc.ok):
                fails.append(f"{a}: replay != live track log" + ("" if sc is None else _sc_why(sc)))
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

    w("== 2. Self-check per pass and agent (the recording build's replay vs the live track log), room fits")
    for p in passes:
        d = pdata[p.name]
        w(f"pass {p.name}  {'trusted' if trusted[p.name] else 'UNTRUSTED'}  (manifest recorded_build {p.recorded_build})")
        for msg in d.notes:
            w(f"  note: {msg}")
        for a in sorted(d.tapes):
            for bn, _ in builds:
                o, rec, sc = checks[(p.name, a, bn)]
                role = "recording build" if rec else "not the recording build: diagnostic only"
                scs = "no live log" if sc is None else (("ok" if sc.ok else "NOT OK") + _sc_why(sc))
                w(f"  {a:<22} {bn}: {o.verdict} ({role}); tape by {o.tape_build}; self-check {scs}")
                sc_ = scored[(p.name, bn)]
                cls_a = class_of_tape(d.tapes[a])
                v = [sc_.verdicts.get(n) for n, c in sorted(sc_.node_cls.items()) if c == cls_a]
                w(f"      tracks {len(v)} (coarse: a track is DIFFERS if alive at a mismatching cycle; tracker_replay gives "
                  f"no track ids yet): AGREES {v.count('AGREES')}  DIFFERS {v.count('DIFFERS')}  unknown {v.count('unknown')}"
                  f";  {o.summary[1] if len(o.summary) > 1 else ''}")
        for ln in d.fit_lines:
            w(f"  {ln}")
    w("")

    classes = sorted({c for s in scored.values() if s.assignment for c in s.assignment.classes})
    w(f"== 3. Per-class summary per build, pooled over passes; 95% CI = percentile bootstrap over passes "
      f"(N={BOOT_N}, seed {BOOT_SEED})")
    w("  errors: per-object time-mean and final value, averaged over objects (m, rad, m); NEES: median / p90 over rows")
    for bn, _ in builds:
        contrib = [p.name for p in passes if scored[(p.name, bn)].assignment is not None]
        bad = [n for n in contrib if not trusted[n]]
        tag = f"  UNTRUSTED: pooled over passes that failed the self-check ({', '.join(bad)})" if bad else ""
        w(f"build {bn}{tag}")
        for cls in classes:
            per, nees, counts = {}, {}, dict(n_objects=0, n_phantom=0, n_miss=0, n_ungraded=0, n_pass=0)
            groups_o, groups_r = [], []
            for p in passes:
                s = scored[(p.name, bn)]
                if s.assignment is None or cls not in s.assignment.classes:
                    continue
                counts["n_pass"] += 1
                o = s.objects[s.objects["class"] == cls]
                groups_o.append(_per_object(o))
                groups_r.append(o)
                row = s.summary.set_index("class").loc[cls]
                for k in ("n_objects", "n_phantom", "n_miss", "n_ungraded"):
                    counts[k] += int(row[k])
            w(f"  {cls:<13} passes holding the class {counts['n_pass']}  objects {counts['n_objects']}  phantoms {counts['n_phantom']}  "
              f"misses {counts['n_miss']}  ungraded {counts['n_ungraded']}")
            for short, _ in PER_OBJ:
                for k in ("_mean", "_final"):
                    per[short + k] = _boot([g[short + k].to_numpy() for g in groups_o], np.mean)
            w("      " + "  ".join(f"{k} {_ci(v)}" for k, v in per.items()))
            for c in NEES:
                if groups_r and c in groups_r[0]:
                    nees[c] = (_boot([g[c].to_numpy() for g in groups_r], np.median),
                               _boot([g[c].to_numpy() for g in groups_r], lambda x: np.quantile(x, 0.9)))
            w("      " + "  ".join(f"{c} {_ci(m, '.2f')} / {_ci(q, '.2f')}" for c, (m, q) in nees.items()))
    w("")

    paired, gt_changed = _paired(passes, builds, scored, trusted)
    bad4 = sorted(set(paired.loc[~paired["trusted"].astype(bool), "pass"])) if len(paired) else []
    w("== 4. Paired differences B - A per class (tracks scored in both builds, matched to the SAME GT object, whose replay "
      "verdict AGREES in both; coarse: a track is DIFFERS if alive at a mismatching cycle; tracker_replay gives no track "
      "ids yet)" + (f"  UNTRUSTED: pooled over passes that failed the self-check ({', '.join(bad4)})" if bad4 else ""))
    if len(builds) < 2:
        w("  one build: no paired differences")
    else:
        (an, _), (bn, _) = builds[0], builds[1]
        for cls in classes:
            n_all, n_diff, n_unk = 0, 0, 0
            for p in passes:
                sa, sb = scored[(p.name, an)], scored[(p.name, bn)]
                nodes = {n for n, c in {**sa.node_cls, **sb.node_cls}.items() if c == cls}
                for n in nodes:
                    va, vb = sa.verdicts.get(n, "absent"), sb.verdicts.get(n, "absent")
                    n_all += 1
                    if "DIFFERS" in (va, vb):
                        n_diff += 1
                    elif va != "AGREES" or vb != "AGREES":
                        n_unk += 1
            pc = paired[paired["class"] == cls]
            share = (f"DIFFERS {n_diff}/{n_all} ({_f(n_diff / n_all if n_all else math.nan, '.3f')})  "
                     f"unknown {n_unk}/{n_all}  GT changed {gt_changed.get(cls, 0)}/{n_all}")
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
        o["verdict"] = [s.verdicts.get(n, "absent") for n in o["node"]]
        o["trusted"] = trusted[pn]
        objs.append(o)
    objs = [o for o in objs if len(o)] or [objs[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        allobj = pd.concat(objs, ignore_index=True)
    allobj.to_csv(out_dir / "objects.csv", index=False, lineterminator="\n")
    return "\n".join(L) + "\n"


def _paired(passes, builds, scored, trusted) -> tuple[pd.DataFrame, dict]:
    """(paired rows, class -> number of AGREES-in-both tracks left out because B matched them to another GT object)."""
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
            if sa.verdicts.get(n) != "AGREES" or sb.verdicts.get(n) != "AGREES":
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
    out = Path(a.out or os.environ.get("BENCH_OUT") or "bench_out")
    run(a.set, builds, out, a.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
