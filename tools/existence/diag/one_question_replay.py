"""Spec 2026-12-26 one-question §5.1: births the tape replay no longer makes with Tracker.OneQuestion on, against ground truth.
    python3 -I one_question_replay.py CROSSING_DIR REPLAY_DIR tourET tourES tourER
REPLAY_DIR holds <tour>_<class>.out and .csv from `tracker_replay ... --one-question on --gate-csv ...`.
A suppressed birth is LOST when, at that moment, no other live node of the same agent stands on the same GT object."""
import math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
X, R = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(X), str(X.parents[2])]
import tour_stability_score as S  # noqa: E402
BORN = re.compile(r"^(live|replay)\s+cycle\s+(\d+).*born id=(\d+)")
tot, lost_rows, cross_rows = [], [], []
for tour in sys.argv[3:]:
    r = S.base.score_run(tour, S.base.gt_path(tour, None))
    fits, gts, frames = r["fits"], r["gt"], r["frames"]
    tj = pd.concat([f[["wall_ms", "room_id"]] for f in frames.values()]).dropna().sort_values("wall_ms")
    tw, room = tj["wall_ms"].to_numpy(), tj["room_id"].to_numpy()
    N = pd.read_csv(X / "score_stability" / tour / f"{tour}_nodes.csv", dtype={"id": str}).drop_duplicates("id")
    N["gt"] = N["gt"].fillna("")
    for agent in S.AGENT_CLASS:
        c = agent.removesuffix("_concept")
        b = {"live": set(), "replay": set()}
        for ln in (R / f"{tour}_{c}.out").read_text(errors="replace").splitlines():
            if m := BORN.match(ln): b[m[1]].add(m[3])
        n = N[N.agent == agent].set_index("id")
        burst = {i for i in b["live"] if i in n.index and n.loc[i, "end"] == "merged" and n.loc[i, "life_s"] <= 1.0}
        gone = b["live"] - b["replay"]
        lost = no_gt = 0
        for i in gone:
            if i not in n.index or not n.loc[i, "gt"]: no_gt += 1; continue
            q = n.loc[i]
            alive = n[(n['gt'] == q['gt']) & (n.index != i) & (n.t < q.t) & ((n.t_end >= q.t) | (n.end == "held"))]
            if alive.empty:
                lost += 1; lost_rows.append(dict(tour=tour, agent=c, id=i, gt=q['gt'], t=round(q.t - n.t.min(), 1), life_s=round(q.life_s, 1), end=q.end,
                                                 later_births=int(((n['gt'] == q['gt']) & (n.t > q.t) & n.index.isin(b["replay"])).sum())))
        g = pd.read_csv(R / f"{tour}_{c}.csv", dtype={"track_id": str})
        # explained = assigned in the replay although the pair failed the gate
        e = g[(g.assigned_replay == 1) & (g.ok == 0)]
        cs = S.candidates(agent, gts)
        def gt_of(x, y, t):
            fit = fits.get(int(room[int(np.clip(np.searchsorted(tw, t), 0, len(tw) - 1))]))
            if fit is None or not fit.gradable or not cs: return ""
            wx, wy, _ = fit.to_world(x, y, 0.0)
            o = min(cs, key=lambda o: math.hypot(wx - o.x, wy - o.y))
            return o.name if math.hypot(wx - o.x, wy - o.y) <= S.half_diag(o) + 0.5 else ""
        cross = ungr = 0
        for _, w in e.iterrows():
            d, k = gt_of(w.det_x, w.det_y, w.stamp_ms), gt_of(w.trk_x, w.trk_y, w.stamp_ms)
            if not d or not k: ungr += 1
            elif d != k:
                cross += 1; cross_rows.append(dict(tour=tour, agent=c, cycle=w.cycle, det=d, node=k, e_m=round(w.e_raw_m, 2), p=round(w.p_one_seed, 2)))
        tot.append(dict(tour=tour, agent=c, born_live=len(b["live"]), born_replay=len(b["replay"] & b["live"]), extra=len(b["replay"] - b["live"]),
                        burst=len(burst), burst_left=len(burst & b["replay"]), gone_no_gt=no_gt, lost=lost,
                        explained=len(e), cross=cross, ungraded=ungr))
T = pd.DataFrame(tot); print(T.to_string(index=False))
print("\nper tour, all agents / without sofa"); num = T.columns[2:]
print(pd.concat({"all": T.groupby("tour")[num].sum(), "no_sofa": T[T.agent != "sofa"].groupby("tour")[num].sum()}).to_string())
print("\nLOST (no other node on that object at that moment)"); print(pd.DataFrame(lost_rows).to_string(index=False) if lost_rows else "none")
C = pd.DataFrame(cross_rows)
print("\nCROSS-OBJECT"); print(C.groupby(["tour", "agent", "det", "node"]).agg(n=("p", "size"), e_min=("e_m", "min"), e_max=("e_m", "max"), p_med=("p", "median")).to_string() if len(C) else "none")
