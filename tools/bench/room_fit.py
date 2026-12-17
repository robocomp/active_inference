"""Per-room room->world rigid fits (2-D Procrustes), same maths as calib_report.fit_room1.

Each track-log row (robot pose in the room frame) is paired with the nearest-in-time gt_error row (world pose); a
pair is dropped when the time gap exceeds the median gt_error tick spacing (a matching rule, not a model threshold).
Residuals are reported, never used to gate.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError


@dataclass
class RoomFit:
    room_id: int
    theta: float
    tx: float
    ty: float
    n: int
    resid_median_m: float
    resid_p90_m: float
    gradable: bool
    reason: str
    n_rejected: int = 0
    sigma_theta: float = math.nan
    cx0: float = math.nan  # room-frame centroid of the fitted robot positions (the fit's rotation pivot)
    cy0: float = math.nan
    area_m2: float = math.nan  # convex-hull area of the fitted robot positions (score.py's phantom-density fallback)

    def to_world(self, x, y, yaw):
        c, s = math.cos(self.theta), math.sin(self.theta)
        w = math.atan2(math.sin(yaw + self.theta), math.cos(yaw + self.theta))
        return c * x - s * y + self.tx, s * x + c * y + self.ty, w


def require_int_room_id(df: pd.DataFrame, who: str) -> None:
    """room ids are DSR node ids (~3e16 > 2^53): a float64 column has already rounded them, so it matches the wrong fit or
    none. Read the CSV with pandas' default (int64) and keep gaps as Int64; never let the column become float64."""
    if "room_id" in df and not pd.api.types.is_integer_dtype(df["room_id"]):
        raise TypeError(f"{who}: room_id must be an integer dtype (int64 / Int64), got {df['room_id'].dtype}: room ids "
                        "are DSR node ids above 2^53, which float64 cannot hold")


def _fit(room_id, P, n_rejected=0):
    """P: (n,4) array of (room_x, room_y, world_x, world_y)."""
    n = len(P)
    if n < 3:
        return RoomFit(room_id, 0.0, 0.0, 0.0, n, math.nan, math.nan, False, f"n={n} < 3", n_rejected)
    e = P[:, :2].mean(axis=0)
    g = P[:, 2:].mean(axis=0)
    a = P[:, :2] - e
    b = P[:, 2:] - g
    sxx = float((a * b).sum())
    sxy = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    th = math.atan2(sxy, sxx)
    c, s = math.cos(th), math.sin(th)
    tx, ty = g[0] - (c * e[0] - s * e[1]), g[1] - (s * e[0] + c * e[1])
    pred = np.stack([c * P[:, 0] - s * P[:, 1] + tx, s * P[:, 0] + c * P[:, 1] + ty], axis=1)
    r = np.hypot(*(P[:, 2:] - pred).T)
    # exactly collinear: the 2x2 scatter matrix is singular (det == 0 exactly); near-collinear shows up in sigma_theta
    scatter = a.T @ a
    degenerate = float(scatter[0, 0] * scatter[1, 1] - scatter[0, 1] ** 2) <= 0.0
    spread = float((a ** 2).sum())
    rms = math.sqrt(float((r ** 2).mean()))
    sig = rms / math.sqrt(spread) if spread > 0 else math.inf
    try:  # 2-D hull: .volume is the area; Qhull can still refuse a nearly collinear set that det > 0 let through
        area = 0.0 if degenerate else float(ConvexHull(P[:, :2]).volume)
    except QhullError:
        area = math.nan
    return RoomFit(room_id, th, float(tx), float(ty), n, float(np.median(r)), float(np.percentile(r, 90)),
                   not degenerate, "degenerate: collinear points" if degenerate else "",
                   n_rejected, sig, float(e[0]), float(e[1]), area)


def fit_rooms(track_rows: pd.DataFrame, gt_error_csv: str) -> dict:
    require_int_room_id(track_rows, "fit_rooms")
    gt = pd.read_csv(gt_error_csv, usecols=["ts_ms", "gt_x", "gt_y", "gt_theta"]).sort_values("ts_ms")
    ts = np.unique(gt.ts_ms.to_numpy(dtype=np.int64))
    if len(ts) < 2:
        return {int(r): RoomFit(int(r), 0.0, 0.0, 0.0, 0, math.nan, math.nan, False,
                                "gt_error has fewer than 2 unique ticks", 0)
                for r in set(track_rows["room_id"].tolist())}
    tol = float(np.median(np.diff(ts)))
    gt = gt.drop_duplicates("ts_ms").reset_index(drop=True)
    t = track_rows["wall_ms"].to_numpy(dtype=np.int64)
    i = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    i = np.where(np.abs(ts[i - 1] - t) <= np.abs(ts[i] - t), i - 1, i)
    ok = np.abs(ts[i] - t) <= tol
    out = {}
    rid = track_rows["room_id"].to_numpy()
    for r in sorted(set(rid.tolist())):
        m = ok & (rid == r)
        sel = track_rows[m]
        P = np.stack([sel.robot_x.to_numpy(float), sel.robot_y.to_numpy(float),
                      gt.gt_x.to_numpy()[i[m]], gt.gt_y.to_numpy()[i[m]]], axis=1)
        out[int(r)] = _fit(int(r), P, int((rid == r).sum() - m.sum()))
    return out
