"""Corrected P2 arms (face terms OFF so the complement is really in the objective). usage: run_arms.py JOBS REPLAY_BIN ARM [ARM...]
Arms: N0 = --no-face-obs (points + footprint + complement), N2 = --no-face-obs --no-complement, N3 = --no-face-obs --soft-silhouette.
All with --front-diag on S1, W, F, MPB → ~/replay_tapes/webots_masks/maskprobe/run/<ARM>/<stem>.csv. Needs the probe-branch replay (07798775+)."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
jobs, R, arms = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
X = {"N0": ["--no-face-obs"], "N2": ["--no-face-obs", "--no-complement"], "N3": ["--no-face-obs", "--soft-silhouette"],
     "N4": ["--no-face-obs", "--silhouette"]}
H = os.path.expanduser("~/replay_tapes/webots_masks"); out = f"{H}/maskprobe"; truth = f"{out}/truth.txt"
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
S1 = ls(f"{H}/stationary/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin"))
W = ls(f"{H}/stationary/dumps_webots", lambda x: "_true_live" in x and "dev" not in x)
F = ls(f"{H}/frontdiag/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
B = ls(f"{out}/dumps_mpb", lambda x: x.startswith("syn_mpb") and x.endswith("_live.bin"))
JOBS = [(a, b, X[a] + ["--front-diag"]) for a in arms for b in S1 + W + F + B]
def one(j):
    arm, b, extra = j; n = os.path.basename(b)[:-4]; d = f"{out}/run/{arm}"; os.makedirs(d, exist_ok=True)
    for x in (f"{d}/{n}.csv", f"{d}/{n}.csv.scan.csv", f"{d}/{n}.csv.joint.csv"):
        if os.path.exists(x): os.remove(x)
    r = subprocess.run([R, b, "--allow-defaults"] + extra + [truth, f"{d}/{n}.csv"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True)
    open(f"{d}/{n}.log", "w").write(r.stderr); return arm, n, r.returncode
print(len(S1), len(W), len(F), len(B), "jobs", len(JOBS), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for arm, n, rc in ex.map(one, JOBS): print(arm, n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
