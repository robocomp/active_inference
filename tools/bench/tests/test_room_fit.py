import math

import numpy as np
import pandas as pd

from tools.bench import room_fit


def _world(th, t, rng, n, t0=0):
    x = rng.uniform(-3, 3, n)
    y = rng.uniform(-3, 3, n)
    yaw = rng.uniform(-3, 3, n)
    c, s = math.cos(th), math.sin(th)
    X = c * x - s * y + t[0]
    Y = s * x + c * y + t[1]
    ts = t0 + np.arange(n) * 100
    return x, y, yaw, X, Y, ts


def _write(tmp_path, name, parts):
    # parts: list of (X, Y, ts, th) -> gt_error rows
    rows = []
    for X, Y, ts, th in parts:
        for i in range(len(ts)):
            rows.append((ts[i], X[i], Y[i], th[i]))
    p = tmp_path / name
    pd.DataFrame(rows, columns=["ts_ms", "gt_x", "gt_y", "gt_theta"]).sort_values("ts_ms").to_csv(p, index=False)
    return str(p)


def test_recovers_rigid_transform(tmp_path):
    rng = np.random.default_rng(1)
    th, t = 0.7, (-3.0, 4.0)
    x, y, yaw, X, Y, ts = _world(th, t, rng, 50)
    track = pd.DataFrame(dict(wall_ms=ts + 10, room_id=1, robot_x=x, robot_y=y, robot_yaw=yaw))
    gt = _write(tmp_path, "gt.csv", [(X + rng.normal(0, 0.01, 50), Y + rng.normal(0, 0.01, 50), ts, yaw + th)])
    f = room_fit.fit_rooms(track, gt)[1]
    assert f.gradable and f.n == 50
    assert abs(f.theta - th) < 1e-2
    assert math.hypot(f.tx - t[0], f.ty - t[1]) < 2e-2
    X2, Y2, YAW2 = f.to_world(x[0], y[0], yaw[0])
    assert math.hypot(X2 - X[0], Y2 - Y[0]) < 5e-2
    d = YAW2 - (yaw[0] + th)
    assert abs(math.atan2(math.sin(d), math.cos(d))) < 1e-2


def test_two_rows_not_gradable(tmp_path):
    rng = np.random.default_rng(2)
    x, y, yaw, X, Y, ts = _world(0.3, (1, 1), rng, 2)
    track = pd.DataFrame(dict(wall_ms=ts, room_id=7, robot_x=x, robot_y=y, robot_yaw=yaw))
    gt = _write(tmp_path, "gt.csv", [(X, Y, ts, yaw)])
    f = room_fit.fit_rooms(track, gt)[7]
    assert not f.gradable and f.reason == "n=2 < 3"


def test_rooms_fitted_independently(tmp_path):
    rng = np.random.default_rng(3)
    a = _world(0.7, (-3, 4), rng, 40, 0)
    b = _world(-1.9, (5, -2), rng, 40, 100000)
    track = pd.concat([
        pd.DataFrame(dict(wall_ms=a[5], room_id=1, robot_x=a[0], robot_y=a[1], robot_yaw=a[2])),
        pd.DataFrame(dict(wall_ms=b[5], room_id=2, robot_x=b[0], robot_y=b[1], robot_yaw=b[2]))])
    gt = _write(tmp_path, "gt.csv", [(a[3], a[4], a[5], a[2] + 0.7), (b[3], b[4], b[5], b[2] - 1.9)])
    r = room_fit.fit_rooms(track, gt)
    assert abs(r[1].theta - 0.7) < 1e-6 and abs(r[2].theta + 1.9) < 1e-6
    assert abs(r[2].tx - 5) < 1e-6 and abs(r[1].ty - 4) < 1e-6


def test_collinear_not_gradable(tmp_path):
    ts = np.arange(5) * 100
    x = np.arange(5.0)
    track = pd.DataFrame(dict(wall_ms=ts, room_id=3, robot_x=x, robot_y=0 * x, robot_yaw=0 * x))
    gt = _write(tmp_path, "gt.csv", [(x + 1, 0 * x + 2, ts, 0 * x)])
    f = room_fit.fit_rooms(track, gt)[3]
    assert not f.gradable and "collinear" in f.reason


def test_time_gap_rejection(tmp_path):
    ts = np.arange(10) * 100
    x = np.array([0, 1, 2, 0, 1, 2, 3, 0, 1, 2.0])
    y = np.array([0, 0, 1, 2, 1, 0, 2, 3, 1, 2.0])
    gt = _write(tmp_path, "gt.csv", [(x + 1, y + 2, ts, 0 * x)])
    wall = ts + np.array([0, 0, 0, 0, 0, 0, 0, 800, 0, 0])  # row 7 lands 600 ms past the last gt tick (spacing 100)
    track = pd.DataFrame(dict(wall_ms=wall, room_id=1, robot_x=x, robot_y=y, robot_yaw=0 * x))
    f = room_fit.fit_rooms(track, gt)[1]
    assert f.n_rejected == 1 and f.n == 9


def test_single_gt_tick(tmp_path):
    gt = _write(tmp_path, "gt.csv", [(np.array([1.0]), np.array([1.0]), np.array([5]), np.array([0.0]))])
    track = pd.DataFrame(dict(wall_ms=[5], room_id=1, robot_x=[0.0], robot_y=[0.0], robot_yaw=[0.0]))
    f = room_fit.fit_rooms(track, gt)[1]
    assert not f.gradable and "ticks" in f.reason


def test_sigma_theta_thin_spread_larger(tmp_path):
    rng = np.random.default_rng(5)
    n = 60
    ts = np.arange(n) * 100
    out = []
    for k, (sx, sy) in enumerate([(3.0, 3.0), (0.05, 0.05)]):
        x = rng.uniform(-sx, sx, n)
        y = rng.uniform(-sy, sy, n)
        X = x + rng.normal(0, 0.02, n)
        Y = y + rng.normal(0, 0.02, n)
        gt = _write(tmp_path, f"gt{k}.csv", [(X, Y, ts, 0 * x)])
        track = pd.DataFrame(dict(wall_ms=ts, room_id=1, robot_x=x, robot_y=y, robot_yaw=0 * x))
        out.append(room_fit.fit_rooms(track, gt)[1].sigma_theta)
    assert out[1] > 10 * out[0]


def test_centroid_and_hull_area(tmp_path):
    """cx0, cy0 = the room-frame centroid of the fitted robot positions; area_m2 = their convex hull's area."""
    x = np.array([0, 4, 4, 0, 2, 1.0])
    y = np.array([0, 0, 3, 3, 1, 2.0])
    ts = np.arange(len(x)) * 100
    gt = _write(tmp_path, "gt.csv", [(x + 1, y + 2, ts, 0 * x)])
    track = pd.DataFrame(dict(wall_ms=ts, room_id=1, robot_x=x, robot_y=y, robot_yaw=0 * x))
    f = room_fit.fit_rooms(track, gt)[1]
    assert abs(f.cx0 - x.mean()) < 1e-12 and abs(f.cy0 - y.mean()) < 1e-12
    assert abs(f.area_m2 - 12.0) < 1e-9


def test_float_room_id_rejected(tmp_path):
    import pytest
    ts = np.arange(5) * 100
    x = np.array([0, 1, 0, 1, 0.5])
    gt = _write(tmp_path, "gt.csv", [(x, x, ts, 0 * x)])
    track = pd.DataFrame(dict(wall_ms=ts, room_id=1.0, robot_x=x, robot_y=x[::-1], robot_yaw=0 * x))
    with pytest.raises(TypeError, match="room_id"):
        room_fit.fit_rooms(track, gt)
