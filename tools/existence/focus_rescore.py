#!/usr/bin/env python3
"""Offline rescore of a stage-1 focus log under the two stage-2 candidate rules (owner 12-26).

    python3 -E -s -m tools.existence.focus_rescore tourER [--crossing DIR]

SECOND SCORING of a recording already scored once by focus_score (disclosed in the results note).

Rule P (path slot): the node with the largest r_touch in the cycle if that r_touch > 0, else NO focus. r_touch is already zero for
  anything the robot cannot touch within L = Controller.BlockageLookahead along the route ahead, so this is "closest along the path
  within the look-ahead" with no new constant.
Rule T (plan slot): the next item of the mission plan. Each leg's door while that leg runs (legs.tsv t0..t1), then the approach
  target after the last leg (the logged target slot). The stage-1 log only carries a door node while the controller holds it as a
  candidate, so the plan slot is filled only in the cycles where the leg's door node is in the log (reported).

Everything else (F1/F2/F3/S/A definitions, GT, clocks) is focus_score's, unchanged; the transformed log is fed to focus_score.score_run.
"""
from __future__ import annotations
import argparse, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from tools.existence import focus_score as fs


def rule_p(df: pd.DataFrame) -> pd.Series:
    top = df.groupby("cycle")["r_touch"].transform("max")
    # ties at a positive top: lowest node id (the logged tie-break); NaN r (no route) -> no slot
    cand = df[(df["r_touch"] == top) & (top > 0)].sort_values(["cycle", "node_id"]).drop_duplicates("cycle")
    out = pd.Series(0, index=df.index)
    out.loc[cand.index] = 1
    return out


def rule_t(df: pd.DataFrame, legs: pd.DataFrame, leg_doors: dict) -> pd.Series:
    out = pd.Series(0, index=df.index)
    for _, lg in legs.iterrows():
        name = leg_doors.get(int(lg["leg"]))
        m = (df["stamp_ms"] >= lg["t0_ms"]) & (df["stamp_ms"] <= lg["t1_ms"]) & (df["node_name"] == name)
        out[m] = 1
    after = df["stamp_ms"] > legs["t1_ms"].max()
    out[after & (df["target_focus"] == 1)] = 1
    return out


def leg_doors_from_log(controller_log: Path) -> dict:
    """leg k -> '<door>@robot' from '[mission] mission 'leg k': started' followed by the first "open '<door>'" line."""
    leg, out = None, {}
    for line in controller_log.read_text(errors="replace").splitlines():
        if "[mission] mission 'leg " in line and "started" in line:
            leg = int(line.split("'leg ")[1].split("'")[0])
        elif leg is not None and "[mission] open '" in line:
            out[leg] = line.split("open '")[1].split("'")[0] + "@robot"
            leg = None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--crossing", default=str(fs.CROSSING))
    a = ap.parse_args(argv)
    crossing = Path(a.crossing)
    run = crossing / f"{a.name}_p1"
    legs = pd.read_csv(run / "legs.tsv", sep="\t")
    doors = leg_doors_from_log(run / "logs" / "controller.log")
    raw = fs.read_focus(run / "controller_focus.csv")
    P = lambda s="": print(s)
    P(f"=== {a.name}: rescore under rule P (path: argmax r_touch if > 0, else empty) and rule T (plan: leg door, then target)")
    P(f"leg doors from controller.log: {doors}")

    # sanity: on cycles with top r > 0 the logged path slot must already be the argmax
    new = raw.copy()
    new["path_focus"] = rule_p(raw)
    new["target_focus"] = rule_t(raw, legs, doors)
    top = raw.groupby("cycle")["r_touch"].max()
    pos = top[top > 0].index
    lg = raw[raw.cycle.isin(pos) & (raw.path_focus == 1)].set_index("cycle")["node_id"]
    nw = new[new.cycle.isin(pos) & (new.path_focus == 1)].set_index("cycle")["node_id"]
    agree = (lg.reindex(pos) == nw.reindex(pos)).mean()
    P(f"sanity: cycles with top r > 0: {len(pos)}; logged path slot == rule P there: {agree:.3f}")

    ncyc = raw.cycle.nunique()
    nnan = int(top.isna().sum())
    filled = new[new.path_focus == 1].drop_duplicates("cycle")
    P(f"\n--- rule P occupancy: cycles {ncyc}; no route (r NaN) {nnan}; top r == 0 -> EMPTY {int((top == 0).sum())}; filled {len(filled)}")
    kinds = filled["node_name"].str.startswith("door").map({True: "door", False: "object"}).value_counts()
    P(f"  filled by kind: {kinds.to_dict()}")
    P(f"  filled by node: {filled['node_name'].value_counts().to_dict()}")

    # empty cycles: how close was the truly nearest object? (false empties)
    gtp = fs.Gt.read(run / "gt_pose.tsv")
    tss = fs.load_tss(crossing)
    gt_tsv = tss.base.gt_path(a.name, None)
    gts = tss.base.score_run(a.name, gt_tsv)["gt"]
    fp = fs.gt_footprints(tss, gts, gt_tsv)
    recs = []
    for cyc in top[top == 0].index:
        t = int(raw.loc[raw.cycle == cyc, "stamp_ms"].iloc[0])
        pl, travel = gtp.sweep(t, fs.L_LOOKAHEAD)
        if pl is None:
            continue
        cl = fs.true_clearances(pl, fp)
        near = min(cl, key=lambda k: (cl[k], k))
        recs.append(dict(cycle=cyc, clearance=cl[near], near=near))
    em = pd.DataFrame(recs)
    P("  EMPTY cycles by true clearance of the nearest GT object over the actual next 1.5 m (presentation bins):")
    for lo, hi in zip(fs.CLEAR_BINS[:-1], fs.CLEAR_BINS[1:]):
        m = em[(em.clearance >= lo) & (em.clearance < hi)]
        if len(m):
            P(f"    [{lo:5.2f}, {hi:5.2f})  {len(m):5d}   nearest: {m.near.value_counts().head(4).to_dict()}")

    # occupancy runs: switching including empty <-> filled
    seq = new.sort_values(["stamp_ms", "cycle"]).groupby("cycle", sort=False).apply(
        lambda g: (str(g.loc[g.path_focus == 1, "node_id"].iloc[0]) if (g.path_focus == 1).any() else "", int(g.stamp_ms.iloc[0])),
        include_groups=False)
    seq = sorted(seq.tolist(), key=lambda x: x[1])
    runs, cur, t0 = [], seq[0][0], seq[0][1]
    for sid, t in seq[1:]:
        if sid != cur:
            runs.append((cur, (t - t0) / 1000.0)); cur, t0 = sid, t
    runs.append((cur, (seq[-1][1] - t0) / 1000.0))
    span = (seq[-1][1] - seq[0][1]) / 60000.0
    obj_runs = [d for s, d in runs if s]
    emp_runs = [d for s, d in runs if not s]
    id_changes = sum(1 for i in range(1, len(runs)) if runs[i][0] and runs[i - 1][0])
    P(f"\n--- rule P switching over {span:.2f} min: holds of one node {len(obj_runs)}, empty spells {len(emp_runs)}, "
      f"node->other node without an empty spell between {id_changes}")
    P(f"  any change of the slot (incl. to/from empty) {len(runs) - 1} = {(len(runs) - 1) / span:.2f}/min")
    P(f"  hold duration s {fs.fmt_q(fs.quantiles(np.array(obj_runs)))}")
    P(f"  empty spell s   {fs.fmt_q(fs.quantiles(np.array(emp_runs)))}")

    # rule T occupancy
    tf = new[new.target_focus == 1].drop_duplicates(["cycle", "node_id"])
    P(f"\n--- rule T (plan slot): cycles filled {tf.cycle.nunique()} of {ncyc}; by node {tf['node_name'].value_counts().to_dict()}")
    for _, lg_ in legs.iterrows():
        n = doors.get(int(lg_["leg"]))
        inleg = raw[(raw.stamp_ms >= lg_["t0_ms"]) & (raw.stamp_ms <= lg_["t1_ms"])]
        have = inleg[inleg.node_name == n].cycle.nunique()
        P(f"  leg {int(lg_['leg'])} ({lg_['t1_ms'] - lg_['t0_ms']:.0f} ms, {inleg.cycle.nunique()} cycles): door {n} present in {have} cycles")

    # full focus_score metrics on the transformed log
    out = Path("/tmp/rescore") / f"{a.name}_ruleP"
    out.mkdir(parents=True, exist_ok=True)
    orig = fs.read_focus
    fs.read_focus = lambda path: new.copy()
    try:
        P(f"\n--- focus_score metrics on the transformed log (path = rule P, target = rule T)")
        fs.score_run(a.name, crossing, tss, sys.stdout)
    finally:
        fs.read_focus = orig


if __name__ == "__main__":
    main()
