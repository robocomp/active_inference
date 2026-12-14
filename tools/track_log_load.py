#!/usr/bin/env python3
"""Load the per-update track logs (common/track_log/track_log.h) of the object concept agents.

One CSV per agent per run, one row per belief-update cycle per owned instance, in the ROOM frame:
  wall_ms,capture_ms,agent,node,node_id,class,room_id,cx,cy,cz,yaw,w,d,h,sd_x,sd_y,sd_yaw,sd_w,sd_d,sd_h,
  exist_L,exist_p,measured,mask_px,cam_pts,lidar_pts,robot_x,robot_y,robot_yaw,
  lambda_hat,innov_d2,innov_k,p_moved   (GF2; innov_*, p_moved NaN on an aging row)
(measured=1: the cycle took a measurement; 0: the belief only aged. capture_ms is 0 on an aging cycle.)

  python3 tools/track_log_load.py RUN_DIR_OR_FILE...          # summary per object
  from track_log_load import load                              # -> pandas.DataFrame

Adds: range_m / bearing_rad (the robot->object viewpoint, bearing relative to the robot heading) and, when `truth` is
given ({node: (x, y, yaw)} in the room frame), err_xy_m / err_yaw_rad per row, so error-vs-viewpoint is one groupby.
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd


def load(*paths, truth=None, measured_only=False):
    """Load one or more track_log*.csv files (or run dirs holding them) into one DataFrame."""
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "track_log*.csv"))) if os.path.isdir(p) else [p]
    df = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    dx, dy = df.cx - df.robot_x, df.cy - df.robot_y
    df["range_m"] = np.hypot(dx, dy)
    df["bearing_rad"] = (np.arctan2(dy, dx) - (df.robot_yaw + math.pi / 2) + math.pi) % (2 * math.pi) - math.pi   # 0 = dead ahead (+y of the robot)
    if truth:
        t = pd.DataFrame.from_dict(truth, orient="index", columns=["tx", "ty", "tyaw"])
        df = df.join(t, on="node")
        df["err_xy_m"] = np.hypot(df.cx - df.tx, df.cy - df.ty)
        df["err_yaw_rad"] = (df.yaw - df.tyaw + math.pi) % (2 * math.pi) - math.pi
    return df[df.measured == 1] if measured_only else df


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = load(*sys.argv[1:])
    g = d.groupby(["agent", "node"])
    print(g.agg(rows=("wall_ms", "size"), measured=("measured", "sum"), p_exists=("exist_p", "last"), sd_x=("sd_x", "last"),
                sd_yaw=("sd_yaw", "last"), range_min=("range_m", "min"), range_max=("range_m", "max")).to_string())
