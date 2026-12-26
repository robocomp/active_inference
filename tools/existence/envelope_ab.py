"""Shape-envelope A/B: tracker replay with --shape-envelope-bbox off vs on, rules R3-R7 of
docs/superpowers/specs/2026-12-25-shape-statistic-envelope-design.md section 6 (fixed before any run).

python3 -I tools/existence/envelope_ab.py OFF_DIR ON_DIR --tours tourEN tourEO tourEP tourEQ \
        --crossing-dir <estimation_scripts/crossing> --out OUT.txt

OFF_DIR/<tour>/ and ON_DIR/<tour>/ hold, per class C, the replay's gate_C.csv, dets_C.csv, merges_C.csv, tracker_C.log
(tracker_replay --gate-csv --dets-csv --merges-csv, stdout).  Read-only on everything.

Rules, with the pooling decided here, before the run:
  R3  chair, table, toilet.  Pairs = (detection, track) with a covariance (has_cov) and e_raw_m <= 0.5.  Reported per class and
      tour: pairs, detections, the share of those detections assigned in the replay, median shape t (shape_applied rows) and
      median joint gate.  PASS (a class) when the ON median shape t, pooled over the tours, is under the ON median joint gate.
  R4  bed, sofa, nightstand, refrigerator.  Assigned has_cov pairs: ON must not fall below OFF (class total over the tours).
  R5  Assignments with e_raw_m > 0.5: ON must not exceed OFF for any class (class total over the tours).
  R6  Replay births per class, reported.
  R7  Phantoms (a birth with no GT object of its class within half-diagonal + 0.5 m) and false merges (keep and drop map to
      different GT objects): ON must not exceed OFF, per class total and overall.  Ids are numeric strings throughout.
Matching is the tour_stability_score.py convention (candidates / unposed / half_diag are imported, not copied).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

R3_CLASSES = ("chair", "table", "toilet")
R4_CLASSES = ("bed", "sofa", "nightstand", "refrigerator")
ALL_CLASSES = ("bed", "chair", "hood", "nightstand", "refrigerator", "sofa", "table", "toilet")
NEAR_M = 0.5
RE_BORN = re.compile(r"^replay\s+cycle\s+(\d+)\s+t=\s*[-0-9.]+s\s+\(([-+0-9.]+),([-+0-9.]+)\)\s+born id=(\d+)")


def read_csv(path):
    """Ids as str (they are 17 digits: float64 would round them); the rest as pandas infers."""
    p = Path(path)
    if not p.exists():
        return None
    head = pd.read_csv(p, nrows=0).columns
    ids = {c: str for c in ("track_id", "keep_id", "drop_id", "assigned_id", "cand_id", "nearest_id") if c in head}
    return pd.read_csv(p, dtype=ids)


def read_births(path, who="replay"):
    """[(cycle, x, y, id)] of the log's 'born id=' lines of WHO ('replay', or 'live' = the recording's own births). A
    resurrection is a new node too, as the BIRTH log line."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for ln in p.read_text(errors="replace").splitlines():
        if ln.startswith(who) and (m := RE_BORN.match("replay" + ln[len(who):])):
            out.append((int(m[1]), float(m[2]), float(m[3]), m[4]))
    return out


def read_centre_only(path):
    p = Path(path)
    if not p.exists():
        return 0
    m = re.search(r"shape gate: (\d+) tracks centre-only", p.read_text(errors="replace"))
    return int(m[1]) if m else 0


# ---- R3-R5 from the gate CSV ----------------------------------------------------------------------------------------------

def gate_stats(g):
    """Counts of one gate CSV (None -> zeros).  Detections are keyed (stamp_ms, cycle, det)."""
    z = dict(pairs=0, dets=0, dets_assigned=0, t=[], gate=[], assigned_cov=0, assigned_far=0)
    if g is None or len(g) == 0:
        return z
    near = g[(g["has_cov"] == 1) & (g["e_raw_m"] <= NEAR_M)]
    z["pairs"] = len(near)
    if len(near):
        key = near["stamp_ms"].astype(str) + "/" + near["cycle"].astype(str) + "/" + near["det"].astype(str)
        z["dets"] = key.nunique()
        z["dets_assigned"] = key[near["assigned_replay"] == 1].nunique()
        sa = near[near["shape_applied"] == 1]
        z["t"] = sa["shape_t"].tolist()
        z["gate"] = sa["gate"].tolist()
    asg = g[g["assigned_replay"] == 1]
    z["assigned_cov"] = int((asg["has_cov"] == 1).sum())
    z["assigned_far"] = int((asg["e_raw_m"] > NEAR_M).sum())
    return z


def pool(stats):
    o = dict(pairs=0, dets=0, dets_assigned=0, t=[], gate=[], assigned_cov=0, assigned_far=0)
    for s in stats:
        for k in ("pairs", "dets", "dets_assigned", "assigned_cov", "assigned_far"):
            o[k] += s[k]
        o["t"] += s["t"]
        o["gate"] += s["gate"]
    return o


def med(v):
    return float(np.median(v)) if len(v) else math.nan


# ---- R7: births and merges against the ground truth -----------------------------------------------------------------------

class Ctx:
    """What the matching needs; the real one wraps the scorer's fits / GT / frames, the unittest passes synthetic callables.
    room_at(stamp_ms) -> room key; to_world(room, x, y) -> (wx, wy) or None when the room is not gradable;
    candidates(agent) / unposed(agent) -> GT objects (name, x, y, w, d, cls); half_diag(o) -> metres."""
    def __init__(self, room_at, to_world, candidates, unposed, half_diag):
        self.room_at, self.to_world, self.candidates, self.unposed, self.half_diag = room_at, to_world, candidates, unposed, half_diag


def match_birth(ctx, agent, stamp_ms, x, y):
    """-> GT name, '' (phantom), '?unposed_gt' or '?ungradable' (tour_stability_score.py's node -> GT convention)."""
    w = ctx.to_world(ctx.room_at(stamp_ms), x, y)
    if w is None:
        return "?ungradable"
    cs = ctx.candidates(agent)
    if cs:
        o = min(cs, key=lambda o: math.hypot(w[0] - o.x, w[1] - o.y))
        if math.hypot(w[0] - o.x, w[1] - o.y) <= ctx.half_diag(o) + 0.5:
            return o.name
    return "?unposed_gt" if ctx.unposed(agent) else ""


def nearest_stamp(cyc_stamp, cycle):
    if cycle in cyc_stamp:
        return cyc_stamp[cycle]
    ks = np.array(sorted(cyc_stamp))
    return cyc_stamp[int(ks[np.argmin(np.abs(ks - cycle))])] if len(ks) else 0


def births_and_merges(ctx, cls, births, dets, merges, live_births=()):
    """births: [(cycle, x, y, id)], dets: dets CSV, merges: merges CSV -> (list of birth dicts, list of merge dicts).
    A birth's stamp is the dets CSV stamp of its cycle (wall ms of the mask capture, never t_s)."""
    agent = f"{cls}_concept"
    cyc_stamp = {} if dets is None or len(dets) == 0 else dict(zip(dets["cycle"].astype(int), dets["stamp_ms"].astype(int)))
    bl, gt_of = [], {}
    for cyc, x, y, nid in births:
        st = nearest_stamp(cyc_stamp, cyc)
        g = match_birth(ctx, agent, st, x, y)
        gt_of[nid] = g
        bl.append(dict(id=nid, cycle=cyc, stamp_ms=st, gt=g))
    # nodes the recording created but the replay did not (a counterfactual run differs): the replay still holds them from the tape's
    # dumps and may merge them, so their GT comes from the recording's birth line (counted in no birth table)
    for cyc, x, y, nid in live_births:
        if nid not in gt_of:
            gt_of[nid] = match_birth(ctx, agent, nearest_stamp(cyc_stamp, cyc), x, y)
    ml = []
    for r in ([] if merges is None else merges.itertuples()):
        a, b = gt_of.get(str(r.keep_id), "?nobirth"), gt_of.get(str(r.drop_id), "?nobirth")
        real = lambda s: bool(s) and not s.startswith("?")
        kind = ("false" if a != b else "same") if real(a) and real(b) else "unresolved"
        ml.append(dict(keep=str(r.keep_id), drop=str(r.drop_id), keep_gt=a, drop_gt=b, kind=kind))
    return bl, ml


# ---- driver ---------------------------------------------------------------------------------------------------------------

def collect(root, tours, ctx_of):
    """root/<tour>/..., ctx_of(tour) -> Ctx.  -> {(tour, cls): dict(gate=stats, births=[..], merges=[..], centre_only=int)}"""
    out = {}
    for t in tours:
        d = Path(root) / t
        ctx = ctx_of(t)
        for c in ALL_CLASSES:
            dets, merges = read_csv(d / f"dets_{c}.csv"), read_csv(d / f"merges_{c}.csv")
            bl, ml = births_and_merges(ctx, c, read_births(d / f"tracker_{c}.log"), dets, merges,
                                    read_births(d / f"tracker_{c}.log", "live"))
            out[(t, c)] = dict(gate=gate_stats(read_csv(d / f"gate_{c}.csv")), births=bl, merges=ml,
                               centre_only=read_centre_only(d / f"tracker_{c}.log"))
    return out


def report(off, on, tours):
    """-> (text, verdicts dict).  Tables per rule; verdicts as decided in the module docstring."""
    L, V = [], {}
    P = lambda r, c, k: r.get((k, c))

    def cls_total(res, c, f):
        return sum(f(res[(t, c)]) for t in tours)

    L.append("R3  chair, table, toilet: detections near a node with covariance (<= 0.5 m), their assigned share, shape t vs joint gate")
    L.append(f"{'class':<10}{'tour':<8}{'arm':<5}{'pairs':>7}{'dets':>7}{'assigned%':>10}{'med t':>9}{'med gate':>10}")
    for c in R3_CLASSES:
        for t in tours:
            for arm, res in (("off", off), ("on", on)):
                s = res[(t, c)]["gate"]
                sh = 100.0 * s["dets_assigned"] / s["dets"] if s["dets"] else math.nan
                L.append(f"{c:<10}{t:<8}{arm:<5}{s['pairs']:>7}{s['dets']:>7}{sh:>10.1f}{med(s['t']):>9.2f}{med(s['gate']):>10.2f}")
        for arm, res in (("off", off), ("on", on)):
            s = pool([res[(t, c)]["gate"] for t in tours])
            sh = 100.0 * s["dets_assigned"] / s["dets"] if s["dets"] else math.nan
            L.append(f"{c:<10}{'pooled':<8}{arm:<5}{s['pairs']:>7}{s['dets']:>7}{sh:>10.1f}{med(s['t']):>9.2f}{med(s['gate']):>10.2f}")
        s = pool([on[(t, c)]["gate"] for t in tours])
        V[f"R3 {c}"] = (len(s["t"]) > 0) and med(s["t"]) < med(s["gate"]) if len(s["t"]) else None
    L.append("")
    L.append("R4  assigned pairs with a covariance (off -> on)")
    L.append(f"{'class':<14}" + "".join(f"{t:>14}" for t in tours) + f"{'total':>14}")
    for c in R4_CLASSES:
        row = f"{c:<14}"
        for t in tours:
            row += f"{off[(t, c)]['gate']['assigned_cov']:>6} ->{on[(t, c)]['gate']['assigned_cov']:>5}"
        a, b = cls_total(off, c, lambda r: r["gate"]["assigned_cov"]), cls_total(on, c, lambda r: r["gate"]["assigned_cov"])
        L.append(row + f"{a:>6} ->{b:>5}")
        V[f"R4 {c}"] = b >= a
    L.append("")
    L.append("R5  assignments with centre distance > 0.5 m (off -> on)")
    L.append(f"{'class':<14}" + "".join(f"{t:>14}" for t in tours) + f"{'total':>14}")
    for c in ALL_CLASSES:
        row = f"{c:<14}"
        for t in tours:
            row += f"{off[(t, c)]['gate']['assigned_far']:>6} ->{on[(t, c)]['gate']['assigned_far']:>5}"
        a, b = cls_total(off, c, lambda r: r["gate"]["assigned_far"]), cls_total(on, c, lambda r: r["gate"]["assigned_far"])
        L.append(row + f"{a:>6} ->{b:>5}")
        V[f"R5 {c}"] = b <= a
    L.append("")
    L.append("R6  replay births (off -> on)")
    L.append(f"{'class':<14}" + "".join(f"{t:>14}" for t in tours) + f"{'total':>14}")
    for c in ALL_CLASSES:
        row = f"{c:<14}"
        for t in tours:
            row += f"{len(off[(t, c)]['births']):>6} ->{len(on[(t, c)]['births']):>5}"
        L.append(row + f"{cls_total(off, c, lambda r: len(r['births'])):>6} ->{cls_total(on, c, lambda r: len(r['births'])):>5}")
    L.append("")
    cnt = lambda r, k: sum(1 for b in r["births"] if b["gt"] == k)
    L.append("R7  phantoms (births of no GT object of the class), false merges (keep/drop on different GT objects); off -> on")
    L.append(f"{'class':<14}{'phantoms':>14}{'unposed':>10}{'ungradable':>12}{'merges':>10}{'false':>12}{'unresolved':>14}")
    tp = [0, 0]; tf = [0, 0]
    for c in ALL_CLASSES:
        ph = [cls_total(r, c, lambda x: cnt(x, "")) for r in (off, on)]
        up = [cls_total(r, c, lambda x: cnt(x, "?unposed_gt")) for r in (off, on)]
        ug = [cls_total(r, c, lambda x: cnt(x, "?ungradable")) for r in (off, on)]
        mg = [cls_total(r, c, lambda x: len(x["merges"])) for r in (off, on)]
        fm = [cls_total(r, c, lambda x: sum(1 for m in x["merges"] if m["kind"] == "false")) for r in (off, on)]
        un = [cls_total(r, c, lambda x: sum(1 for m in x["merges"] if m["kind"] == "unresolved")) for r in (off, on)]
        L.append(f"{c:<14}{ph[0]:>6} ->{ph[1]:>5}{up[0]:>4} ->{up[1]:>3}{ug[0]:>5} ->{ug[1]:>4}{mg[0]:>5} ->{mg[1]:>3}"
                 f"{fm[0]:>6} ->{fm[1]:>4}{un[0]:>6} ->{un[1]:>5}")
        V[f"R7 phantoms {c}"] = ph[1] <= ph[0]
        V[f"R7 false merges {c}"] = fm[1] <= fm[0]
        tp = [tp[0] + ph[0], tp[1] + ph[1]]; tf = [tf[0] + fm[0], tf[1] + fm[1]]
    L.append(f"{'all classes':<14}{tp[0]:>6} ->{tp[1]:>5}   false merges {tf[0]} -> {tf[1]}")
    V["R7 phantoms all"] = tp[1] <= tp[0]
    V["R7 false merges all"] = tf[1] <= tf[0]
    L.append("")
    L.append("R7 audit by numeric node id (phantom births; false merges as keep<-drop with their GT)")
    for arm, res in (("off", off), ("on", on)):
        for t in tours:
            for c in ALL_CLASSES:
                r = res[(t, c)]
                ph = [b["id"] for b in r["births"] if b["gt"] == ""]
                fm = [f"{m['keep']}<-{m['drop']} ({m['keep_gt']}|{m['drop_gt']})" for m in r["merges"] if m["kind"] == "false"]
                if ph or fm:
                    L.append(f"{arm:<4}{t:<8}{c:<13} phantom ids {ph}; false merges {fm}")
    L.append("")
    L.append("shape_centre_only (track-cycles gated on the centre alone, no dump), off / on, summed over classes")
    for t in tours:
        L.append(f"{t}: {sum(off[(t, c)]['centre_only'] for c in ALL_CLASSES)} / {sum(on[(t, c)]['centre_only'] for c in ALL_CLASSES)}")
    L.append("")
    L.append("VERDICTS")
    for k, v in V.items():
        L.append(f"{k:<28}{'n/a' if v is None else ('PASS' if v else 'FAIL')}")
    return "\n".join(L) + "\n", V


def real_ctx_factory(crossing_dir):
    cd = Path(crossing_dir).resolve()
    sys.path.insert(0, str(cd))
    sys.path.insert(0, str(cd.parents[2]))
    import tourEN_EO_score as base
    import tour_stability_score as tss
    cache = {}

    def ctx_of(tour):
        if tour in cache:
            return cache[tour]
        r = base.score_run(tour, base.gt_path(tour, None))
        fits, gts, frames = r["fits"], r["gt"], r["frames"]
        traj = pd.concat([f[["wall_ms", "room_id"]] for f in frames.values()]).dropna().sort_values("wall_ms")
        tw, tr = traj["wall_ms"].to_numpy(), traj["room_id"].to_numpy()
        fits_by = {str(int(float(k))): v for k, v in fits.items()}

        def room_at(t_ms):
            i = int(np.clip(np.searchsorted(tw, t_ms), 0, len(tw) - 1))
            return str(int(float(tr[i])))

        def to_world(room, x, y):
            fit = fits_by.get(room)
            if fit is None or not fit.gradable:
                return None
            wx, wy, _ = fit.to_world(x, y, 0.0)
            return wx, wy
        cache[tour] = Ctx(room_at, to_world, lambda a: tss.candidates(a, gts), lambda a: tss.unposed(a, gts), tss.half_diag)
        return cache[tour]
    return ctx_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("off"); ap.add_argument("on")
    ap.add_argument("--tours", nargs="+", required=True)
    ap.add_argument("--crossing-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctx_of = real_ctx_factory(a.crossing_dir)
    off, on = collect(a.off, a.tours, ctx_of), collect(a.on, a.tours, ctx_of)
    text, _ = report(off, on, a.tours)
    Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
