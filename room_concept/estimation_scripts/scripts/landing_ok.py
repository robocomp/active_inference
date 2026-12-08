#!/usr/bin/env python3
# landing_ok.py "<x> <y> <yaw>"  — did the teleported robot LAND where it was put, flat on the floor?
# (owner 2026-12-08, NAV1: start D02 overlapped Worktop3 by 0.12 m, the robot landed tilted ~13 deg, the ground-truth pose froze
#  for 10 min and the leg "failed" for a reason that was never the stack's.) A start that lands tilted, or pushed off its pose by
#  furniture, is not a valid test of the stack: warm_start_tour.sh VOIDS the run instead of grading it.
# Reads the Webots pose (tp.py get: "x y z yaw <yaw>  q=(qx,qy,qz,qw)"), prints one line and exits 0 (OK) or 1 (BAD).
# ⚠ HARNESS GATE, not a model threshold (CLAUDE.md "no thresholds" is about inference): it decides whether a run is a valid
# measurement. The limits are set from the physics, not fitted to any result: on the flat floor every one of 24 tours on
# 2026-12-08 landed at <= 0.23 deg and the teleport is exact; a 2 deg tilt means a wheel is up on something, and a 0.10 m shift
# (a third of the 0.325 m body radius) means the body was pushed out of an overlap.
import math, re, subprocess, sys, os
TILT_MAX_DEG, SHIFT_MAX_M = 2.0, 0.10
x0, y0, _ = (float(v) for v in sys.argv[1].split())
out = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tp.py"), "get"],
                     capture_output=True, text=True).stdout.strip().splitlines()
m = re.search(r"^\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+).*q=\(([-0-9.]+),([-0-9.]+),([-0-9.]+),([-0-9.]+)\)", out[-1] if out else "")
if not m:
    print("landing UNKNOWN: no Webots pose"); sys.exit(1)
x, y, _z, qx, qy, _qz, _qw = (float(v) for v in m.groups())
tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))   # body z axis vs world z
shift = math.hypot(x - x0, y - y0)
ok = tilt <= TILT_MAX_DEG and shift <= SHIFT_MAX_M
print(f"landing {'OK' if ok else 'BAD'}: tilt {tilt:.2f} deg (max {TILT_MAX_DEG}), shift {shift:.3f} m from the start (max {SHIFT_MAX_M})")
sys.exit(0 if ok else 1)
