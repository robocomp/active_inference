"""Read-only census of tracked-node removals (spec 2026-12-24 section 4).

python3 -I -m tools.existence.census --run <tour>_p1 --nodes <tour>_nodes.csv --exist-dir <dir> --out <dir>

Joins: logs/tracklogs use wall time; replay CSV rows are joined on `stamp_ms` (wall ms of the mask capture), never on `t_s`.
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

REBIRTH_WINDOW_S = 5.0  # fixed convention from the spec (false removal = same GT re-born within 5 s)

RE_OCC = re.compile(r"^(\d+\.\d+) (\w+): \[existence\] removing \w+ id=(\d+): .*?\(L=(-?[\d.]+), in-room ([\d.]+)\)")
RE_CLS = re.compile(r"^(\d+\.\d+) (\w+): \[\w+-class\] removing id=(\d+)")
# Re-births (RESURRECT) are covered by BIRTH: on tourEQ every RESURRECT line is preceded by a BIRTH line for the new id
# (same agent, same timestamp), so the false-removal rule uses the scorer's nodes table, which has every id.
RE_BIRTH = re.compile(r"^(\d+\.\d+) (\w+): \[tracker\] BIRTH '([^']+)' id=(\d+)")

REMOVAL_COLS = ["agent", "id", "name", "path", "t_wall", "age_s", "gt", "kind", "reborn_id", "reborn_gap_s", "L_occ", "L_cls",
                "in_room", "n_fall_looks", "fall_span_s", "fall_dL", "fall_dL_misses", "fall_dL_predict", "robot_disp_m",
                "robot_rot_rad", "n_cells_in_fall", "no_tape_rows"]
FALL_COLS = ["id", "stamp_ms", "hit", "pd", "pd_cell", "m_cell", "cell", "rho", "run0", "absent_q", "dL_predict", "dL_look",
             "robot_dx_m", "robot_drot_rad"]


def fall_start(L):
    """Index of the last local maximum (L[k] > L[k-1] and L[k] >= L[k+1]) before the end; 0 if none."""
    best = 0
    for k in range(1, len(L) - 1):
        if L[k] > L[k - 1] and L[k] >= L[k + 1]:
            best = k
    return best


def classify(removal, births_same_agent, gt):
    """-> (kind, reborn_id, gap_s). births_same_agent: iterable of (id, t_wall_s, gt). gt None/'?...' -> other; '' -> phantom."""
    if gt is None or str(gt).startswith("?"):
        return "other", "", math.nan
    if gt == "":
        return "phantom", "", math.nan
    t0 = removal["t_wall"]
    cands = [(t - t0, i) for i, t, g in births_same_agent
             if g == gt and str(i) != str(removal["id"]) and 0.0 < t - t0 <= REBIRTH_WINDOW_S]
    if cands:
        gap, i = min(cands)
        return "false", str(i), gap
    return "kept_gt", "", math.nan


def robot_pose_at(traj, t_ms):
    """Row of the sorted pooled track-log trajectory at t_ms: first row at or after t_ms, clipped (tour_stability_score rule)."""
    tw = traj["wall_ms"].to_numpy()
    i = int(np.clip(np.searchsorted(tw, t_ms), 0, len(tw) - 1))
    return (float(traj["robot_x"].iloc[i]), float(traj["robot_y"].iloc[i]), float(traj["robot_yaw"].iloc[i]))


def _wrap(a):
    return abs((a + math.pi) % (2 * math.pi) - math.pi)


def _motion(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1]), _wrap(p[2] - q[2])


def fall_decomposition(rows, traj):
    """rows: looked rows of one node ordered by stamp_ms. Returns (summary dict, per-look DataFrame) or (None, None) if empty."""
    rows = rows.sort_values("stamp_ms").reset_index(drop=True)
    if rows.empty:
        return None, None
    s = fall_start(rows["L"].tolist())
    # Anchor = the peak (s > 0) or the node's earliest looked row (s == 0, normally its first==1 look; if the tape starts
    # mid-life there is no first==1 row and the earliest looked row is the anchor). The anchor is excluded from the dL sums.
    fall = rows.iloc[s + 1:]
    if fall.empty:
        return None, None
    stamps = fall["stamp_ms"].tolist()
    anchors = [rows["stamp_ms"].iloc[s]] + stamps[:-1]
    dxs, drots = [], []
    for a, b in zip(anchors, stamps):
        d, r = _motion(robot_pose_at(traj, b), robot_pose_at(traj, a))
        dxs.append(d)
        drots.append(r)
    out = pd.DataFrame({
        "id": fall["id"].to_numpy(), "stamp_ms": fall["stamp_ms"].to_numpy(), "hit": fall["hit"].to_numpy(),
        "pd": fall["pd"].to_numpy(), "pd_cell": fall["pd_cell"].to_numpy(), "m_cell": fall["m_cell"].to_numpy(),
        "cell": fall["cell"].to_numpy(), "rho": fall["rho"].to_numpy(), "run0": fall["run0"].to_numpy(),
        "absent_q": fall["absent_q"].to_numpy(),
        "dL_predict": (fall["L_pred"] - fall["L0"]).to_numpy(), "dL_look": (fall["L"] - fall["L_pred"]).to_numpy(),
        "robot_dx_m": dxs, "robot_drot_rad": drots})
    t_first = anchors[0]
    total = pd.Series(fall["L"].to_numpy() - fall["L0"].to_numpy())
    cells = {int(c) for c in fall["cell"] if c >= 0}
    p0, p1 = robot_pose_at(traj, anchors[0]), robot_pose_at(traj, stamps[-1])
    disp, rot = _motion(p1, p0)
    summ = {"n_fall_looks": len(fall), "fall_span_s": (stamps[-1] - t_first) / 1000.0,
            "fall_dL": float(total.sum()),
            "fall_dL_misses": float(total[(fall["hit"] == 0).to_numpy()].sum()),
            "fall_dL_predict": float(out["dL_predict"].sum()),
            "robot_disp_m": disp, "robot_rot_rad": rot, "n_cells_in_fall": len(cells)}
    return summ, out


def parse_logs(logdir):
    """-> (removals list of dicts, births list of dicts) from every <agent>.log."""
    rem, births = [], []
    for f in sorted(Path(logdir).glob("*.log")):
        with open(f, errors="replace") as fh:
            for line in fh:
                m = RE_OCC.match(line)
                if m:
                    rem.append(dict(agent=m[2], id=m[3], path="occupancy", t_wall=float(m[1]),
                                    L_occ=float(m[4]), in_room=float(m[5])))
                    continue
                m = RE_CLS.match(line)
                if m:
                    rem.append(dict(agent=m[2], id=m[3], path="class", t_wall=float(m[1]), L_occ=math.nan, in_room=math.nan))
                    continue
                m = RE_BIRTH.match(line)
                if m:
                    births.append(dict(agent=m[2], t_wall=float(m[1]), name=m[3], id=m[4]))
    return rem, births


def load_tracklogs(tdir):
    frames = []
    for f in sorted(Path(tdir).glob("*_track_log.csv")):
        d = pd.read_csv(f, usecols=["wall_ms", "agent", "node_id", "exist_L", "exist_p", "robot_x", "robot_y", "robot_yaw"],
                        dtype={"node_id": str, "agent": str})
        frames.append(d)
    allr = pd.concat(frames, ignore_index=True)
    traj = allr.dropna(subset=["robot_x", "robot_y", "robot_yaw"]).sort_values("wall_ms").drop_duplicates("wall_ms")
    return allr, traj.reset_index(drop=True)


def load_exist(edir):
    frames = []
    for f in sorted(Path(edir).glob("tracker_*.csv")):
        d = pd.read_csv(f, dtype={"id": str})
        d["agent"] = f.stem[len("tracker_"):] + "_concept"
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _logit(p):
    return math.log(p / (1 - p)) if 0 < p < 1 else math.nan


def build_removals(rem, nodes, tracks, traj, ex):
    births = {a: [(str(r.id), float(r.t), r.gt) for r in g.itertuples()] for a, g in nodes.groupby("agent")}
    by_id = nodes.drop_duplicates("id").set_index("id")
    looked = ex[ex["looked"] == 1]
    groups = {i: g for i, g in looked.groupby("id")}
    rows, falls = [], []
    for r in rem:
        info = by_id.loc[r["id"]] if r["id"] in by_id.index else None
        gt = None if info is None else info["gt"]
        kind, reborn, gap = classify(r, births.get(r["agent"], []), gt)
        row = {c: math.nan for c in REMOVAL_COLS}
        row.update(agent=r["agent"], id=r["id"], name="" if info is None else info["name"], path=r["path"],
                   t_wall=r["t_wall"], age_s=math.nan if info is None else r["t_wall"] - float(info["t"]),
                   gt="" if gt is None else gt, kind=kind, reborn_id=reborn, reborn_gap_s=gap,
                   L_occ=r["L_occ"], in_room=r["in_room"], no_tape_rows=r["id"] not in groups)
        tr = tracks[(tracks["node_id"] == r["id"]) & (tracks["agent"] == r["agent"])
                    & (tracks["wall_ms"] <= r["t_wall"] * 1000.0 + 1000.0)].sort_values("wall_ms")
        if len(tr):
            last = tr.iloc[-1]
            row["L_cls"] = _logit(last["exist_p"] / _sigmoid(last["exist_L"]))
            if r["path"] == "class":
                row["L_occ"] = float(last["exist_L"])
        if r["path"] == "occupancy" and r["id"] in groups:
            summ, per = fall_decomposition(groups[r["id"]], traj)
            if summ:
                row.update(summ)
                falls.append(per)
        rows.append(row)
    rdf = pd.DataFrame(rows, columns=REMOVAL_COLS)
    fdf = pd.concat(falls, ignore_index=True) if falls else pd.DataFrame(columns=FALL_COLS)
    return rdf, fdf


PERS_COLS = ["agent", "same_cell", "n_pairs_after_miss", "n_miss_after_miss", "p_miss_after_miss", "mean_rho_applied",
             "restricted"]


def persistence(ex, nodes):
    """Consecutive looked, not-first look pairs of present (gt real; phantom and '?' excluded) nodes.
    restricted=True: both looks had the look term applied (pd > 0 and cell >= 0, the engine's own condition in ex::step);
    restricted=False: all pairs (old number, for comparison)."""
    gt = nodes.drop_duplicates("id").set_index("id")["gt"]
    real = {i for i, g in gt.items() if g != "" and not str(g).startswith("?")}
    d = ex[(ex["looked"] == 1) & (ex["id"].isin(real))].sort_values(["id", "stamp_ms"])
    prev = d.groupby("id").shift(1)
    ok = (d["first"] == 0) & prev["first"].notna()
    applied = (d["pd"] > 0) & (d["cell"] >= 0) & (prev["pd"] > 0) & (prev["cell"] >= 0)
    pairs = pd.DataFrame({"agent": d["agent"], "same_cell": (d["cell"] == prev["cell"]) & (d["cell"] >= 0),
                          "prev_miss": prev["hit"] == 0, "miss": d["hit"] == 0, "rho": d["rho"], "applied": applied})[ok]
    out = []
    for restricted, sub in ((True, pairs[pairs["applied"]]), (False, pairs)):
        for (a, sc), g in sub.groupby(["agent", "same_cell"]):
            am = g[g["prev_miss"]]
            n = len(am)
            out.append(dict(agent=a, same_cell=bool(sc), n_pairs_after_miss=n, n_miss_after_miss=int(am["miss"].sum()),
                            p_miss_after_miss=(am["miss"].sum() / n) if n else math.nan,
                            mean_rho_applied=float(am["rho"].mean()) if n else math.nan, restricted=restricted))
    return pd.DataFrame(out, columns=PERS_COLS)


def summary(rdf, fdf, pdf):
    L = []
    L.append(f"removals: {len(rdf)}  kinds: {rdf['kind'].value_counts().to_dict()}")
    L.append("Lambda (class log-odds term) is not in the logs (FilterLog=false): unavailable.")
    fal = rdf[rdf["kind"] == "false"]
    L.append(f"Q1 false removals: {len(fal)}; occupancy path {int((fal['path'] == 'occupancy').sum())}, "
             f"class path {int((fal['path'] == 'class').sum())}")
    fo = fal[(fal["path"] == "occupancy") & (~fal["no_tape_rows"].astype(bool))]
    if len(fo):
        L.append(f"Q2 false occupancy falls with tape rows: {len(fo)}; looks median {fo['n_fall_looks'].median():.0f} "
                 f"(max {fo['n_fall_looks'].max():.0f}), span median {fo['fall_span_s'].median():.2f} s, robot disp median "
                 f"{fo['robot_disp_m'].median():.2f} m, rot median {fo['robot_rot_rad'].median():.2f} rad")
        one = int((fo["n_cells_in_fall"] <= 1).sum())
        L.append(f"Q2 falls from at most one view cell: {one}/{len(fo)}; fall dL from misses {fo['fall_dL_misses'].sum():.2f} "
                 f"of total {fo['fall_dL'].sum():.2f} (predict part {fo['fall_dL_predict'].sum():.2f})")
    else:
        L.append("Q2 no false occupancy falls with tape rows")
    L.append("Q3 population: present objects only (gt real; phantom and '?' excluded); pairs = consecutive looked, not-first looks.")
    for restricted, label in ((True, "restricted to pd>0 and cell>=0 on both looks (engine's condition)"), (False, "all pairs (old)")):
        for sc in (True, False):
            g = pdf[(pdf["same_cell"] == sc) & (pdf["restricted"] == restricted)]
            n = int(g["n_pairs_after_miss"].sum())
            pm = g["n_miss_after_miss"].sum() / n if n else math.nan
            rho = (g["mean_rho_applied"].fillna(0) * g["n_pairs_after_miss"]).sum() / n if n else math.nan
            L.append(f"Q3 [{label}] same_cell={sc}: pairs after a miss {n}, P(miss|miss)={pm:.3f}, applied rho (mean)={rho:.3f}")
    ph = rdf[(rdf["kind"] == "phantom") & (rdf["path"] == "occupancy") & (~rdf["no_tape_rows"].astype(bool))]
    L.append("Q4 occupancy falls, phantom vs false: looks / cells / robot_disp_m / pd  (median | mean)")
    for name, g in (("phantom", ph), ("false", fo)):
        pds = fdf[fdf["id"].isin(g["id"])]["pd"]
        if len(g):
            f = lambda col: f"{g[col].median():.2f}|{g[col].mean():.2f}"
            L.append(f"   {name} n={len(g)}: {f('n_fall_looks')} / {f('n_cells_in_fall')} / {f('robot_disp_m')} / "
                     f"{pds.median():.3f}|{pds.mean():.3f}")
        else:
            L.append(f"   {name} n=0")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--exist-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    nodes = pd.read_csv(a.nodes, dtype={"id": str, "room_id": str, "gt": str}, keep_default_na=False)
    rem, _ = parse_logs(run / "logs")
    tracks, traj = load_tracklogs(run / "tracklogs")
    ex = load_exist(a.exist_dir)
    rdf, fdf = build_removals(rem, nodes, tracks, traj, ex)
    pdf = persistence(ex, nodes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(out / "removals.csv", index=False)
    fdf.to_csv(out / "fall_looks.csv", index=False)
    pdf.to_csv(out / "persistence.csv", index=False)
    text = summary(rdf, fdf, pdf)
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
