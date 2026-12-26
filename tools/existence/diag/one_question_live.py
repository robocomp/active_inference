"""Spec 2026-12-26 one-question §5.3: live tour with Tracker.OneQuestion on (tourEU) against the same route without it (tourET).
    python3 -I one_question_live.py CROSSING_DIR tourET tourEU
Needs score_stability/<tour>/ (tour_stability_score.py). Node -> object mapping and room fits are that scorer's.
BURST = a node born and merged within 1 s (as in the replay report). CLOSEST VIEW = the measured rows of the object's nodes within 0.25 m of the smallest robot-object distance."""
import math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
X = Path(sys.argv[1]); sys.path[:0] = [str(X), str(X.parents[2])]
import tour_stability_score as S  # noqa: E402
RE_EX = re.compile(r"^([0-9.]+) .*\[tracker\] EXPLAIN det=(\S+) id=(\d+) .*?P\(one\)=([0-9.]+)")
RE_DW = re.compile(r"^([0-9.]+) \[(\S+)\] AI2 frame down-weighted: innovation chi2=([0-9.]+) .*weight ([0-9.e+-]+)")
ag, ob, ph, ex = [], [], [], []
for tour in sys.argv[2:]:
    r = S.base.score_run(tour, S.base.gt_path(tour, None)); fits = {float(k): v for k, v in r["fits"].items()}; gt = {o.name: o for o in r["gt"]}
    N = pd.read_csv(X / "score_stability" / tour / f"{tour}_nodes.csv", dtype={"id": str}).drop_duplicates("id"); N["gt"] = N["gt"].fillna("")
    O = pd.read_csv(X / "score_stability" / tour / f"{tour}_objects.csv").set_index("gt")
    rows = pd.concat([f for f in r["frames"].values()]); rows["id"] = rows["node_id"].map(lambda v: str(int(v)))
    for a in S.AGENT_CLASS:
        L = (X / f"{tour}_p1" / "logs" / f"{a}.log").read_text(errors="replace").splitlines()
        e = [m.groups() for ln in L if (m := RE_EX.match(ln))]; d = [m.groups() for ln in L if (m := RE_DW.match(ln))]
        n = N[N.agent == a]; name = dict(zip(n.id, n.name if False else n["name"]))
        hit = sum(any(name.get(i) == nm and 0 <= float(td) - float(t) <= 0.5 for td, nm, _, _ in d) for t, _, i, _ in e)
        ag.append(dict(tour=tour, agent=a[:-8], births=len(n), burst=int(((n.end == "merged") & (n.life_s <= 1)).sum()), phantom=int((n["gt"] == "").sum()),
                       explain=len(e), then_downweighted=hit, downweighted=len(d)))
        for t, det, i, p in e: ex.append(dict(tour=tour, agent=a[:-8], id=i, node=name.get(i, "?"), gt=N.set_index("id")["gt"].get(i, "?"), p=float(p)))
        for _, q in n[n["gt"] == ""].iterrows(): ph.append(dict(tour=tour, node=q["name"], x=q.x, y=q.y, life_s=round(q.life_s, 1), end=q.end))
    for g in O.index[O.seen]:
        o = gt[g]; w = rows[rows.id.isin(N[N["gt"] == g].id) & (rows.measured == 1)]; E = []
        for q in w[["cx", "cy", "yaw", "room_id", "robot_x", "robot_y", "w", "d"]].to_numpy(float):
            f = fits.get(q[3])
            if f is None or not f.gradable: continue
            wx, wy, _ = f.to_world(q[0], q[1], q[2]); s = sorted(q[6:8]); t = sorted([o.w, o.d]) if o.w and o.d else [math.nan] * 2
            E.append((math.hypot(q[0] - q[4], q[1] - q[5]), math.hypot(wx - o.x, wy - o.y), abs(s[0] - t[0]) + abs(s[1] - t[1])))
        E = np.array(E) if E else np.full((1, 3), math.nan); c = E[E[:, 0] <= E[:, 0].min() + 0.25] if len(E) and np.isfinite(E[0, 0]) else E
        ob.append(dict(tour=tour, gt=g, births=int(O.births[g]), held=bool(O.held_at_end[g]), rows=len(w), exy_med=np.median(E[:, 1]), closest_m=E[:, 0].min(), exy_closest=np.median(c[:, 1]),
                       esize_med=np.median(E[:, 2]), exy_last=E[-1, 1], drift_cm_per_m=O.drift_moving_cm_per_m[g], drift_cm=O.drift_moving_cm[g], size_drift_cm=O.size_drift_moving_cm[g], still_cm=O.drift_still_cm[g]))
A = pd.DataFrame(ag); print("PER AGENT"); print(A.pivot(index="agent", columns="tour").to_string())
print(A.groupby("tour").sum(numeric_only=True).to_string()); print("without sofa"); print(A[A.agent != "sofa"].groupby("tour").sum(numeric_only=True).to_string())
print("\nPER OBJECT (m, cm)"); print(pd.DataFrame(ob).sort_values(["gt", "tour"]).round(3).to_string(index=False))
print("\nPHANTOMS"); print(pd.DataFrame(ph).to_string(index=False) if ph else "none")
Z = pd.DataFrame(ex); print("\nEXPLAINED BY NODE"); print(Z.groupby(["tour", "agent", "node", "gt"]).p.agg(["size", "median"]).round(2).to_string() if len(Z) else "none")
