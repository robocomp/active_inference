"""5.0 go/no-go: for each unassigned detection, the track A would give it to (max P(one) among gate rows), and GT of both."""
import sys, math
from pathlib import Path
X = Path(sys.argv[1]); sys.path.insert(0, str(X)); sys.path.insert(0, str(X.parents[2]))
import numpy as np, pandas as pd
import tour_stability_score as S
base = S.base
out = []
for tour in sys.argv[2:]:
    r = base.score_run(tour, base.gt_path(tour, None))
    fits, gts, frames = r["fits"], r["gt"], r["frames"]
    traj = pd.concat([f[["wall_ms", "room_id"]] for f in frames.values()]).dropna().sort_values("wall_ms")
    tw, troom = traj["wall_ms"].to_numpy(), traj["room_id"].to_numpy()
    nodes = pd.read_csv(X / "score_stability" / tour / f"{tour}_nodes.csv", dtype={"id": str, "room_id": str})
    node_gt = dict(zip(nodes["id"], nodes["gt"].fillna("")))
    for agent in S.AGENT_CLASS:
        f = Path(f"/tmp/pone50/{tour}_{agent.removesuffix('_concept')}.csv")
        if not f.exists(): continue
        g = pd.read_csv(f, dtype={"track_id": str})
        g = g[g.has_cov == 1]
        cs = S.candidates(agent, gts)
        def gt_of(x, y, t):
            i = int(np.clip(np.searchsorted(tw, t), 0, len(tw) - 1))
            fit = fits.get(int(troom[i]))
            if fit is None or not fit.gradable or not cs: return ""
            wx, wy, _ = fit.to_world(x, y, 0.0)
            o = min(cs, key=lambda o: math.hypot(wx - o.x, wy - o.y))
            return o.name if math.hypot(wx - o.x, wy - o.y) <= S.half_diag(o) + 0.5 else ""
        assigned = g.groupby(["cycle", "det"])["assigned_replay"].max()
        un = assigned[assigned == 0].index
        gu = g.set_index(["cycle", "det"]).loc[g.set_index(["cycle", "det"]).index.isin(un)].reset_index()
        if gu.empty: continue
        best = gu.loc[gu.groupby(["cycle", "det"])["p_one_seed"].idxmax()]
        for _, b in best.iterrows():
            out.append(dict(tour=tour, agent=agent, cycle=b.cycle, det=b.det, track=b.track_id, p_one=b.p_one_seed,
                            e=b.e_raw_m, m2c=b.m2_centre, shape_t=b.shape_t, gate=b.gate,
                            det_gt=gt_of(b.det_x, b.det_y, b.stamp_ms), trk_gt_birth=node_gt.get(b.track_id, "?"),
                            trk_gt_now=gt_of(b.trk_x, b.trk_y, b.stamp_ms)))
df = pd.DataFrame(out)
df.to_csv("/tmp/pone50/unassigned_best.csv", index=False)
df["fires"] = df.p_one > 0.5
df["same_now"] = (df.det_gt == df.trk_gt_now) & (df.det_gt != "")
df["same_birth"] = (df.det_gt == df.trk_gt_birth) & (df.det_gt != "")
df["det_known"] = df.det_gt != ""
print(df.groupby(["tour", "agent"]).agg(unassigned=("fires", "size"), fires=("fires", "sum"),
      fires_same_now=("same_now", lambda s: int((s & df.loc[s.index, "fires"]).sum())),
      fires_diff_now=("same_now", lambda s: int((~s & df.loc[s.index, "fires"] & df.loc[s.index, "det_known"]).sum())),
      fires_det_nogt=("det_known", lambda s: int((~s & df.loc[s.index, "fires"]).sum())),
      p50=("p_one", "median")).to_string())
