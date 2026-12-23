"""Frontal depth diagnostic runner (spec 2026-12-23-frontal-depth-diagnostic). usage: run.py OUT_DIR JOBS
Sets S1 (synthetic wall sofas), W (Webots TRUE live), F (fridge-shaped boxes); arms D0 (today), D1 (camera class boosts off).
Writes OUT_DIR/run/<arm>/<stem>.csv (+ .scan.csv) and .log; OUT_DIR/truth.txt = truth_all + the F truth."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, jobs = os.path.abspath(sys.argv[1]), int(sys.argv[2])
R = "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/countable_concept/tests/build/replay"
ST = os.path.expanduser("~/replay_tapes/webots_masks/stationary")
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
S1 = ls(f"{ST}/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin"))
W = ls(f"{ST}/dumps_webots", lambda x: "_true_live" in x and "dev" not in x)
F = ls(f"{out}/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
truth = f"{out}/truth.txt"
open(truth, "w").write(open(f"{ST}/truth_all.txt").read() + open(f"{out}/dumps_fridge/truth.txt").read())
ARMS = {"D0": [], "D1": ["--depth-unobs", "0", "--top-precision", "0"]}
JOBS = [(a, b) for b in S1 + W + F for a in ARMS]
def one(j):
    arm, b = j; n = os.path.basename(b)[:-4]; d = f"{out}/run/{arm}"; os.makedirs(d, exist_ok=True)
    for x in (f"{d}/{n}.csv", f"{d}/{n}.csv.scan.csv"):
        if os.path.exists(x): os.remove(x)
    r = subprocess.run([R, b, "--allow-defaults"] + ARMS[arm] + ["--front-diag", truth, f"{d}/{n}.csv"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    open(f"{d}/{n}.log", "w").write(r.stderr)
    return arm, n, r.returncode
print(len(S1), len(W), len(F), "jobs", len(JOBS), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for arm, n, rc in ex.map(one, JOBS): print(arm, n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
