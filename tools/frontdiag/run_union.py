"""Complement-on-unions probe runner (spec 2026-12-23-complement-union-probe-design). usage: run_union.py JOBS REPLAY_BIN
A: --complement-decomp on S1, W, F, MPB → maskprobe/run/A/<stem>.csv.  B: --front-diag D0 / D2 (--no-complement) on MPB → run/B0, run/B2."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
jobs, R = int(sys.argv[1]), sys.argv[2]
H = os.path.expanduser("~/replay_tapes/webots_masks"); out = f"{H}/maskprobe"; truth = f"{out}/truth.txt"
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
S1 = ls(f"{H}/stationary/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin"))
W = ls(f"{H}/stationary/dumps_webots", lambda x: "_true_live" in x and "dev" not in x)
F = ls(f"{H}/frontdiag/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
B = ls(f"{out}/dumps_mpb", lambda x: x.startswith("syn_mpb") and x.endswith("_live.bin"))
JOBS = [("A", b, ["--complement-decomp"], {}) for b in S1 + W + F + B] + \
       [(a, b, x + ["--front-diag"], {}) for b in B for a, x in (("B0", []), ("B2", ["--no-complement"]))]
def one(j):
    arm, b, extra, env = j; n = os.path.basename(b)[:-4]; d = f"{out}/run/{arm}"; os.makedirs(d, exist_ok=True)
    for x in (f"{d}/{n}.csv", f"{d}/{n}.csv.scan.csv", f"{d}/{n}.csv.joint.csv"):
        if os.path.exists(x): os.remove(x)
    r = subprocess.run([R, b, "--allow-defaults"] + extra + [truth, f"{d}/{n}.csv"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, env=dict(os.environ, **env))
    open(f"{d}/{n}.log", "w").write(r.stderr); return arm, n, r.returncode
print(len(S1), len(W), len(F), len(B), "jobs", len(JOBS), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for arm, n, rc in ex.map(one, JOBS): print(arm, n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
