import csv
import math

import numpy as np

from tools.bench import selfcheck

REPLAY_HDR = ["node_id", "node", "capture_ms", "t_s", "measured", "replayed", "cx", "cy", "h", "w", "d", "yaw",
              "var_yaw_marg"] + [f"c{i}{j}" for i in range(6) for j in range(6)]
LIVE_HDR = ("wall_ms,capture_ms,agent,node,node_id,class,room_id,cx,cy,cz,yaw,w,d,h,sd_x,sd_y,sd_yaw,sd_w,sd_d,sd_h,"
            "exist_L,exist_p,measured,mask_px,cam_pts,lidar_pts,robot_x,robot_y,robot_yaw,lambda_hat,innov_d2,innov_k,p_moved").split(",")


def g(x):
    return format(float(x), ".6g")


def sd(v):
    return float(np.sqrt(np.float32(max(0.0, v))))


def replay_row(node="bed_1", cap=1000, measured=1, replayed=1, cx=0.5, cy=1.5, h=0.7, w=1.6, d=2.1, yaw=0.01,
               vym=0.0025, diag=(0.0049, 0.0036, 0.0025, 0.0036, 0.0049, 0.0016)):
    cov = [0.0] * 36
    for i, v in enumerate(diag):
        cov[i * 6 + i] = v
    return dict(node_id=7, node=node, capture_ms=cap, t_s=1.0, measured=measured, replayed=replayed, cx=cx, cy=cy, h=h, w=w,
                d=d, yaw=yaw, var_yaw_marg=vym, **{f"c{i}{j}": cov[i * 6 + j] for i in range(6) for j in range(6)})


def live_row_for(r, measured=1):
    diag = [r[f"c{i}{i}"] for i in range(6)]
    row = dict.fromkeys(LIVE_HDR, "0")
    row.update(wall_ms="1", capture_ms=str(r["capture_ms"]), agent="bed_concept", node=r["node"], node_id="7", measured=str(measured),
               cx=g(r["cx"]), cy=g(r["cy"]), h=g(r["h"]), w=g(r["w"]), d=g(r["d"]), yaw=g(r["yaw"]),
               sd_x=g(sd(diag[0])), sd_y=g(sd(diag[1])), sd_h=g(sd(diag[2])), sd_w=g(sd(diag[3])), sd_d=g(sd(diag[4])),
               sd_yaw=g(sd(r["var_yaw_marg"])))
    return row


def write(tmp_path, replay, live):
    rp, lp = tmp_path / "replay.csv", tmp_path / "live.csv"
    with open(rp, "w", newline="") as f:
        wr = csv.DictWriter(f, REPLAY_HDR)
        wr.writeheader()
        wr.writerows(replay)
    with open(lp, "w", newline="") as f:
        wr = csv.DictWriter(f, LIVE_HDR)
        wr.writeheader()
        wr.writerows(live)
    return str(rp), str(lp)


def test_compare_exact(tmp_path):
    rows = [replay_row(cap=1000 + i, cx=0.5 + 0.01 * i) for i in range(5)]
    res = selfcheck.compare(*write(tmp_path, rows, [live_row_for(r) for r in rows]))
    assert res.ok and res.n_rows == 5 and res.n_matched == 5
    assert all(v == 0 for v in res.max_abs_diff.values())
    assert set(res.max_abs_diff) == {"cx", "cy", "h", "w", "d", "yaw", "sd_x", "sd_y", "sd_yaw", "sd_w", "sd_d", "sd_h"}


def _one_ulp_case():
    # a float32 whose neighbour prints differently at 6 significant digits (the live log's resolution)
    x = np.float32(0.5)
    while g(np.nextafter(x, np.float32(9))) == g(x):
        x = np.nextafter(x, np.float32(9))
    return float(x), float(np.nextafter(x, np.float32(9)))


def test_compare_one_ulp_off(tmp_path):
    x, x_up = _one_ulp_case()
    r = replay_row(cx=x)
    live = live_row_for(r)
    r2 = replay_row(cx=x_up)
    res = selfcheck.compare(*write(tmp_path, [r2], [live]))
    assert not res.ok
    assert res.max_abs_diff["cx"] > 0


def test_compare_missing_replay_row_not_ok(tmp_path):
    rows = [replay_row(cap=1000 + i) for i in range(3)]
    res = selfcheck.compare(*write(tmp_path, rows[:2], [live_row_for(r) for r in rows]))
    assert not res.ok and res.n_matched == 2 and res.n_live == 3


def test_compare_missing_live_row_not_ok(tmp_path):
    rows = [replay_row(cap=1000 + i) for i in range(3)]
    res = selfcheck.compare(*write(tmp_path, rows, [live_row_for(r) for r in rows[:2]]))
    assert not res.ok and res.n_matched == 2 and res.n_rows == 3


def test_unmeasured_rows_ignored_both_sides(tmp_path):
    a, b = replay_row(cap=1000), replay_row(cap=0, measured=0)
    res = selfcheck.compare(*write(tmp_path, [a, b], [live_row_for(a), live_row_for(b, measured=0)]))
    assert res.ok and res.n_rows == 1


def test_fallback_rows_counted_not_compared(tmp_path):
    a = replay_row(cap=1000)
    fb = replay_row(cap=1001, replayed=0, cx=float("nan"))
    live_fb = live_row_for(replay_row(cap=1001))
    res = selfcheck.compare(*write(tmp_path, [a, fb], [live_row_for(a), live_fb]))
    assert res.ok and res.n_fallback == 1 and res.n_rows == 1 and not res.not_replayable


def test_all_fallback_is_not_replayable(tmp_path):
    fb = [replay_row(cap=1000 + i, replayed=0, cx=float("nan")) for i in range(3)]
    res = selfcheck.compare(*write(tmp_path, fb, [live_row_for(replay_row(cap=1000 + i)) for i in range(3)]))
    assert res.not_replayable and res.n_fallback == 3 and res.n_rows == 0 and not res.ok


def test_sd_yaw_uses_var_yaw_marg(tmp_path):
    r = replay_row()
    live = live_row_for(r)
    r_bad = replay_row(vym=0.0036)
    res = selfcheck.compare(*write(tmp_path, [r_bad], [live]))
    assert not res.ok and res.max_abs_diff["sd_yaw"] > 0 and res.max_abs_diff["cx"] == 0


def test_nan_diag_gives_sd_zero_like_cpp_max():
    assert selfcheck._sd(float("nan")) == 0.0 and selfcheck._sd(-1.0) == 0.0
