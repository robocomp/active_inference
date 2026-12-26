"""Complement per-sample inspection runner (spec 2026-12-23-complement-union-probe-design, Amendment 1). usage: run_samples.py JOBS REPLAY_BIN"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
jobs, R = int(sys.argv[1]), sys.argv[2]
H = os.path.expanduser("~/replay_tapes/webots_masks"); out = f"{H}/maskprobe"; truth = f"{out}/truth.txt"
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
B = ls(f"{H}/stationary/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin")) + \
    ls(f"{H}/stationary/dumps_webots", lambda x: "_true_live" in x and "dev" not in x) + \
    ls(f"{H}/frontdiag/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
d = f"{out}/run/S"; os.makedirs(d, exist_ok=True)
def one(b):
    n = os.path.basename(b)[:-4]
    for x in (f"{d}/{n}.csv", f"{d}/{n}.csv.samples.csv"):
        if os.path.exists(x): os.remove(x)
    r = subprocess.run([R, b, "--allow-defaults", "--complement-samples", truth, f"{d}/{n}.csv"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True)
    open(f"{d}/{n}.log", "w").write(r.stderr); return n, r.returncode
print("jobs", len(B), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for n, rc in ex.map(one, B): print(n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
