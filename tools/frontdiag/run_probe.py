"""Mask-complement probe (spec 2026-12-23-mask-complement-probe-design). usage: run_probe.py OUT_DIR JOBS REPLAY_BIN [check]
Arm D2 = --no-complement (front-diag; its rows include LE/LT). 'check' = D0 on 3 stems into run/D0chk."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, jobs, R = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
check = len(sys.argv) > 4 and sys.argv[4] == "check"
ST = os.path.expanduser("~/replay_tapes/webots_masks/stationary")
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
B = ls(f"{ST}/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin")) + \
    ls(f"{ST}/dumps_webots", lambda x: "_true_live" in x and "dev" not in x) + \
    ls(f"{out}/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
truth = f"{out}/truth.txt"
if check:
    keep = {"syn_wall00_live", "sofa_wall1_true_live", "syn_fridge00_live"}
    JOBS = [("D0chk", b, [], {}) for b in B if os.path.basename(b)[:-4] in keep]
else:
    JOBS = [(a, b, ["--no-complement"], e) for b in B for a, e in (("D2", {}),)]
def one(j):
    arm, b, extra, env = j; n = os.path.basename(b)[:-4]; d = f"{out}/run/{arm}"; os.makedirs(d, exist_ok=True)
    for x in (f"{d}/{n}.csv", f"{d}/{n}.csv.scan.csv", f"{d}/{n}.csv.joint.csv"):
        if os.path.exists(x): os.remove(x)
    r = subprocess.run([R, b, "--allow-defaults"] + extra + ["--front-diag", truth, f"{d}/{n}.csv"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, env=dict(os.environ, **env))
    open(f"{d}/{n}.log", "w").write(r.stderr); return arm, n, r.returncode
print("jobs", len(JOBS), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for arm, n, rc in ex.map(one, JOBS): print(arm, n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
