import math

import numpy as np
import pandas as pd

from tools.bench import room_fit, score
from tools.bench.gt import GtObject

IDENT = {1: room_fit.RoomFit(1, 0.0, 0.0, 0.0, 50, 0.01, 0.02, True, "", 0, 0.001, cx0=0.0, cy0=0.0, area_m2=20.0)}


def _gt(name, cls, x, y, yaw=0.0, w=0.5, d=0.5, h=1.0, size_source="test", **kw):
    return GtObject(name, cls, x, y, yaw, w, d, h, size_source, **kw)


def _cov(sx=0.05, sy=0.05, sh=0.03, sw=0.04, sd=0.04, syaw=0.05):
    return np.diag([sx, sy, sh, sw, sd, syaw]) ** 2


def _rows(node, cls, states, cov, room=1, replayed=1, t0=0):
    """states: (n,6) array over (cx, cy, h, w, d, yaw); one measured row per state."""
    states = np.atleast_2d(np.asarray(states, float))
    n = len(states)
    covs = np.broadcast_to(np.asarray(cov, float), (n, 6, 6))
    d = dict(node_id=hash(node) & 0xFFFF, node=node, **{"class": cls}, room_id=room,
             capture_ms=t0 + np.arange(n) * 100, t_s=np.arange(n) * 0.1, measured=1, replayed=replayed)
    for k, c in enumerate(score.STATE):
        d[c] = states[:, k]
    d["var_yaw_marg"] = covs[:, 5, 5]
    for i in range(6):
        for j in range(6):
            d[f"c{i}{j}"] = covs[:, i, j]
    return pd.DataFrame(d)


def test_two_chairs_swapped_order_assigned():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0), _gt("CHAIR_B", "chair", 3.0, 0.0)]
    b = pd.concat([_rows("chair_1", "chair", [[3.02, 0.01, 1, .5, .5, 0]], _cov()),
                   _rows("chair_2", "chair", [[-0.01, 0.02, 1, .5, .5, 0]], _cov())])
    a = score.assign(b, gt, IDENT)
    assert a.matches == {"chair_1": "CHAIR_B", "chair_2": "CHAIR_A"}
    assert a.phantoms == [] and a.misses == []


def test_far_belief_is_phantom_and_its_gt_a_miss():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0)]
    b = _rows("chair_1", "chair", [[5.0, 0.0, 1, .5, .5, 0]], _cov())
    a = score.assign(b, gt, IDENT)
    assert a.phantoms == ["chair_1"] and a.matches == {} and a.misses == ["CHAIR_A"]


def test_gt_without_belief_is_miss():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0), _gt("CHAIR_B", "chair", 3.0, 0.0)]
    b = _rows("chair_1", "chair", [[0.03, 0.0, 1, .5, .5, 0]], _cov())
    a = score.assign(b, gt, IDENT)
    assert a.matches == {"chair_1": "CHAIR_A"} and a.misses == ["CHAIR_B"]
    s = score.summary(score.object_scores(a, b), a)
    row = s.set_index("class").loc["chair"]
    assert row.n_miss == 1 and row.n_phantom == 0 and row.n_objects == 1


def test_calibrated_stream_median_nees():
    """Errors drawn from the stated covariance: the median NEES is the chi-square median, within 3 standard errors of
    the sample median (SE = 1 / (2 f(m) sqrt(n)), f the chi-square density at its median m). A model statement."""
    rng = np.random.default_rng(11)
    n = 2000
    A = rng.normal(0, 0.03, (6, 6))
    C = A @ A.T + np.diag([0.002, 0.003, 0.001, 0.002, 0.002, 0.004])
    truth = np.array([1.0, -0.5, 0.9, 0.5, 0.55, 0.3])
    states = truth + rng.multivariate_normal(np.zeros(6), C, n)
    gt = [_gt("CHAIR_A", "chair", truth[0], truth[1], truth[5], w=truth[3], d=truth[4], h=truth[2])]
    fit = {1: room_fit.RoomFit(1, 0.0, 0.0, 0.0, 50, 0.0, 0.0, True, "", 0, 0.0, cx0=0.0, cy0=0.0, area_m2=20.0)}
    b = _rows("chair_1", "chair", states, C)
    a = score.assign(b, gt, fit)
    o = score.object_scores(a, b)
    assert len(o) == n

    def check(col, k):
        # chi-square median and density at the median, closed forms for k = 1, 2, 3 by numerical inversion
        from scipy.stats import chi2
        m = chi2.median(k)
        se = 1.0 / (2.0 * chi2.pdf(m, k) * math.sqrt(n))
        med = float(np.median(o[col]))
        assert abs(med - m) < 3 * se, (col, med, m, se)

    check("nees_pos", 2)
    check("nees_yaw", 1)
    check("nees_size", 3)
    assert (o.nees_size_dof == 3).all()


def test_ungradable_room_listed_with_reason():
    fits = dict(IDENT)
    fits[9] = room_fit.RoomFit(9, 0.0, 0.0, 0.0, 2, math.nan, math.nan, False, "n=2 < 3", 0)
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0)]
    b = _rows("chair_9", "chair", [[0.0, 0.0, 1, .5, .5, 0]], _cov(), room=9)
    a = score.assign(b, gt, fits)
    u = [x for x in a.ungraded if x.name == "chair_9"]
    assert len(u) == 1 and u[0].columns == "all" and "n=2 < 3" in u[0].reason and "room 9" in u[0].reason
    assert a.phantoms == [] and "chair_9" not in a.matches
    s = score.summary(score.object_scores(a, b), a).set_index("class").loc["chair"]
    assert s.n_ungraded >= 1 and "chair_9" in s.ungraded_reasons and "n=2 < 3" in s.ungraded_reasons


def test_round_table_yaw_error_zero():
    rng = np.random.default_rng(3)
    yaws = rng.uniform(-3, 3, 50)
    st = np.column_stack([np.full(50, -6.38), np.full(50, 2.27), np.full(50, .74), np.full(50, 1.2),
                          np.full(50, 1.2), yaws])
    gt = [_gt("TABLE_ROUND", "table", -6.3845, 2.2724, 1.234, w=1.2, d=1.2, h=0.74)]
    b = _rows("table_1", "table", st, _cov())
    a = score.assign(b, gt, IDENT)
    o = score.object_scores(a, b)
    assert a.matches == {"table_1": "TABLE_ROUND"}
    assert (o.e_yaw_rad == 0).all()
    assert o.nees_yaw.isna().all() and o.ungraded.str.contains("yaw").all()


def test_restored_not_on_tape_listed():
    """A live node with no replayed rows (a warm-start restore whose birth is not on the tape) is listed UNGRADED
    'not on tape', never dropped; it still claims its GT object, so that object is not counted as a miss."""
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0), _gt("CHAIR_B", "chair", 3.0, 0.0)]
    replay = _rows("chair_1", "chair", [[0.02, 0.0, 1, .5, .5, 0]], _cov()).drop(columns=["room_id", "class"])
    live = pd.DataFrame(dict(wall_ms=[100, 200], capture_ms=[0, 150], agent="chair_concept",
                             node=["chair_1", "chair_7"], node_id=[1, 7], **{"class": ["chair", "chair"]},
                             room_id=[1, 1], cx=[0.02, 2.98], cy=[0.0, 0.01], cz=0.5, yaw=0.0, w=.5, d=.5, h=1.0,
                             sd_x=.05, sd_y=.05, sd_yaw=.05, sd_w=.04, sd_d=.04, sd_h=.03, measured=1))
    b = score.merge_live(replay, live)
    a = score.assign(b, gt, IDENT)
    u = {x.name: x for x in a.ungraded}
    assert "chair_7" in u and u["chair_7"].reason.startswith("not on tape") and u["chair_7"].columns == "all"
    assert a.misses == [] and a.matches == {"chair_1": "CHAIR_A"}
    o = score.object_scores(a, b)
    assert set(o.node) == {"chair_1"}
    s = score.summary(o, a).set_index("class").loc["chair"]
    assert "chair_7: not on tape" in s.ungraded_reasons


def test_recorded_fallback_rows_ungraded_not_dropped():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0)]
    good = _rows("chair_1", "chair", [[0.01, 0.0, 1, .5, .5, 0]], _cov())
    rec = _rows("chair_1", "chair", [[0.02, 0.0, math.nan, .5, .5, 0]], np.full((6, 6), math.nan), replayed=0, t0=50)
    b = pd.concat([good, rec])
    a = score.assign(b, gt, IDENT)
    o = score.object_scores(a, b).sort_values("capture_ms")
    assert len(o) == 2
    r = o.iloc[1]
    assert r.replayed == 0 and math.isfinite(r.e_xy_m) and math.isnan(r.nees_pos) and math.isnan(r.e_h)
    assert "recorded fallback" in r.ungraded


def test_size_none_ungrades_size_only():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0, w=None, d=None, h=None, size_source="none", size_note="no mesh")]
    b = _rows("chair_1", "chair", [[0.01, 0.0, 1, .5, .5, 0]], _cov())
    a = score.assign(b, gt, IDENT)
    o = score.object_scores(a, b)
    assert math.isfinite(o.nees_pos.iloc[0]) and math.isnan(o.nees_size.iloc[0]) and math.isnan(o.e_w.iloc[0])
    assert any(x.name == "CHAIR_A" and x.columns == "size" and "no mesh" in x.reason for x in a.ungraded)


def test_pose_unknown_gt_listed_not_assigned():
    gt = [_gt("TABLE_1", "table", math.nan, math.nan, math.nan, pose_note="invalid quaternion")]
    b = _rows("table_1", "table", [[0.0, 0.0, .7, 1, 1, 0]], _cov())
    a = score.assign(b, gt, IDENT)
    assert a.misses == [] and any(x.name == "TABLE_1" and "invalid quaternion" in x.reason for x in a.ungraded)


def test_world_transform_and_rotated_covariance():
    """Room frame rotated by theta: the belief maps through the fit, and its position covariance rotates with it."""
    th = 0.8
    fit = {1: room_fit.RoomFit(1, th, 1.0, 2.0, 50, 0.0, 0.0, True, "", 0, 0.0, cx0=0.0, cy0=0.0, area_m2=20.0)}
    C = _cov(sx=0.2, sy=0.02)
    wx, wy, wyaw = fit[1].to_world(1.0, 0.0, 0.1)
    # the GT is off by 0.2 m along the room's x axis, which the rotated covariance must call a 1-sigma error
    gt = [_gt("CHAIR_A", "chair", wx + 0.2 * math.cos(th), wy + 0.2 * math.sin(th), wyaw)]
    b = _rows("chair_1", "chair", [[1.0, 0.0, 1, .5, .5, 0.1]], C)
    a = score.assign(b, gt, fit)
    o = score.object_scores(a, b)
    assert abs(o.nees_pos.iloc[0] - 1.0) < 1e-4 and abs(o.e_yaw_rad.iloc[0]) < 1e-6


def test_live_frame_diag_cov():
    live = pd.DataFrame(dict(wall_ms=[100], capture_ms=[0], agent="chair_concept", node=["chair_1"], node_id=[1],
                             **{"class": ["chair"]}, room_id=[1], cx=[0.05], cy=[0.0], cz=0.5, yaw=0.0, w=.5, d=.5,
                             h=1.0, sd_x=.05, sd_y=.05, sd_yaw=.05, sd_w=.04, sd_d=.04, sd_h=.03, measured=1))
    b = score.live_beliefs(live)
    assert (b.cov_source == "live_diag").all()
    a = score.assign(b, [_gt("CHAIR_A", "chair", 0.0, 0.0)], IDENT)
    o = score.object_scores(a, b)
    assert abs(o.nees_pos.iloc[0] - 1.0) < 1e-6


def test_deterministic_summary():
    gt = [_gt("CHAIR_A", "chair", 0.0, 0.0), _gt("CHAIR_B", "chair", 3.0, 0.0)]
    rng = np.random.default_rng(2)
    b = pd.concat([_rows("chair_1", "chair", rng.normal([3, 0, 1, .5, .5, 0], .03, (20, 6)), _cov()),
                   _rows("chair_2", "chair", rng.normal([0, 0, 1, .5, .5, 0], .03, (20, 6)), _cov())])
    out = []
    for frame in (b, b.iloc[::-1]):
        a = score.assign(frame, gt, IDENT)
        out.append(score.summary(score.object_scores(a, frame), a).to_csv(index=False))
    assert out[0] == out[1]


def test_merge_live_keeps_large_room_ids():
    """Room ids are DSR node ids (> 2^53): a replayed row with no exact live match must not go through float64."""
    big = 34548764039446533
    fits = {big: IDENT[1]}
    replay = _rows("chair_1", "chair", [[0.02, 0.0, 1, .5, .5, 0]] * 2, _cov()).drop(columns=["room_id", "class"])
    replay["node_id"] = 5
    live = pd.DataFrame(dict(wall_ms=[100], capture_ms=[0], agent="chair_concept", node=["chair_1"], node_id=[5],
                             **{"class": ["chair"]}, room_id=[big], cx=[0.02], cy=[0.0], cz=0.5, yaw=0.0, w=.5, d=.5,
                             h=1.0, sd_x=.05, sd_y=.05, sd_yaw=.05, sd_w=.04, sd_d=.04, sd_h=.03, measured=1))
    b = score.merge_live(replay, live)  # row 2 (capture 100) has no live row: its room is unknown, the reindex gap
    assert int(b.room_id.iloc[0]) == big and b.room_id.isna().iloc[1]
    a = score.assign(b, [_gt("CHAIR_A", "chair", 0.0, 0.0)], fits)
    assert a.matches == {"chair_1": "CHAIR_A"}
