"""Runs the joint-solve gate (spec 2026-12-22-joint-solve-gate) on every dump, in parallel. usage: gate_run.py OUT_DIR JOBS [live|cam|all]
Deciding dumps first (camera + LiDAR), then camera-only. NGOOD per Webots dump = its detected good looks (TRUE: mask px > 0; YOLOE: found)."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, jobs, which = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
R = "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/countable_concept/tests/build/replay"
ST = os.path.expanduser("~/replay_tapes/webots_masks/stationary"); REC = os.path.expanduser("~/replay_tapes/webots_masks/rec")
os.makedirs(out, exist_ok=True)
def dumps(kind):
    L = []
    for d in ("dumps_syn", "dumps_webots"):
        L += [f"{ST}/{d}/{f}" for f in sorted(os.listdir(f"{ST}/{d}")) if f.endswith(f"_{kind}.bin")]
    return L
def ngood(b):
    n = os.path.basename(b)[:-4]
    if n.startswith("syn_"): return 0, None
    scene, mask = n.rsplit("_", 2)[0], n.rsplit("_", 2)[1]
    M = json.load(open(f"{REC}/{scene}/masks.json"))
    det = lambda x: (x.get("px", 0) > 0) if mask == "true" else bool(x.get("found"))
    good = sum(1 for x in M if x["name"] != "bad" and det(x)); bad = sum(1 for x in M if x["name"] == "bad" and det(x))
    return good, good + bad
def one(b):
    n = os.path.basename(b)[:-4]; g, expect = ngood(b)
    r = subprocess.run([R, b, "--allow-defaults", "--joint-solve", f"{out}/{n}.csv", str(g)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    open(f"{out}/{n}.log", "w").write(r.stderr)
    found = next((int(l.split("joint solve: ")[1].split()[0]) for l in r.stderr.splitlines() if "looks found" in l), -1)
    chk = "" if expect is None or found == expect else f" LOOK-COUNT MISMATCH found {found} expected {expect}"
    return n, r.returncode, chk
L = (dumps("live") if which in ("live", "all") else []) + (dumps("cam") if which in ("cam", "all") else [])
with ThreadPoolExecutor(jobs) as ex:
    for n, rc, chk in ex.map(one, L): print(n, "ok" if rc == 0 else f"rc {rc}", chk, flush=True)
print("ALL_DONE", flush=True)
