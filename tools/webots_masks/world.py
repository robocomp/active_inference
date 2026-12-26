"""Teleports and recorder calls shared by the Webots mask test. Needs Webots (threerooms-piso-living) and the bridge."""
import os, sys, math, time, subprocess
import numpy as np
sys.path.insert(0, "/home/pbustos/software/sam3d-staged")
import wb
HERE = os.path.dirname(os.path.abspath(__file__))
OBJ = dict(sofa="SOFA_0", armchair="ARMCHAIR_0", chair="CHAIR_0")

class Recorder:
    def __init__(self): self.p = subprocess.Popen([f"{HERE}/recorder/build/recorder"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def __call__(self, d):
        self.p.stdin.write(d + "\n"); self.p.stdin.flush()
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("recorder died")
            if l.startswith(("ok", "fail")): return l.startswith("ok"), l.strip()
def yaw_of(q): return 2*math.atan2(q[2], q[3])
def robot_to(x, y, yaw, settle=0.6):
    """yaw = node yaw (the camera looks along node yaw + 90 deg). Returns the pose read back after settling."""
    wb.set_xy_yaw("shadow", x, y, yaw, 0.0281); time.sleep(settle); p, q = wb.get("shadow")
    return p, q, math.hypot(p[0]-x, p[1]-y), abs(math.remainder(yaw_of(q) - yaw, 2*math.pi))
def sweeps(path):
    b = open(path, "rb").read(); out = []; i = 0
    while i < len(b):
        n = int(np.frombuffer(b, np.uint32, 1, i)[0]); i += 4; out.append(np.frombuffer(b, np.float32, 3*n, i).reshape(n, 3)); i += 12*n
    return out
def helios_to_body(P): return P*[-1, 1, -1] + [0, -0.155, 1.1075]
