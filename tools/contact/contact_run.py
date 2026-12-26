"""Runs the contact-constraints test (spec 2026-12-22-contact-constraints-joint-solve + amendment), every arm, in parallel.
usage: contact_run.py OUT_DIR JOBS. Writes OUT_DIR/<arm>/<stem>.csv|.log. Deciding arms first. A0 on S1/S1f/W is the gate's run (reused).
NGOOD per Webots dump as the gate (good looks from masks.json), so the 'good' solve exists for R4."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, jobs = os.path.abspath(sys.argv[1]), int(sys.argv[2])
R = "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/countable_concept/tests/build/replay"
ST = os.path.expanduser("~/replay_tapes/webots_masks/stationary"); REC = os.path.expanduser("~/replay_tapes/webots_masks/rec")
NB = os.path.expanduser("~/replay_tapes/webots_masks/contact/dumps_nb")
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
S1 = ls(f"{ST}/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin"))
S1f = ls(f"{ST}/dumps_syn", lambda x: x.startswith("syn_free") and x.endswith("_live.bin"))
W = ls(f"{ST}/dumps_webots", lambda x: "_true_live" in x and not "dev" in x)
S2 = ls(NB, lambda x: x.endswith("_live.bin"))
def ngood(b):
    n = os.path.basename(b)[:-4]
    if n.startswith("syn_"): return 0
    scene = n.rsplit("_", 2)[0]; M = json.load(open(f"{REC}/{scene}/masks.json"))
    return sum(1 for x in M if x["name"] != "bad" and x.get("px", 0) > 0)
ARMS = {"A0": [], "A1": ["--constraints", "wall"], "A2": ["--constraints", "wall+nb", "--neighbours", f"{NB}/neighbours_est.txt"],
        "A2s": ["--constraints", "wall+nb", "--neighbours", f"{NB}/neighbours_shift.txt"],
        "A2f": ["--constraints", "wall+nb", "--neighbours", f"{NB}/neighbours_true.txt"]}
FACES = ["--face-obs", "--lidar-face-obs"]   # amendment 12-23: the faces arm
ARMS.update({"F0": FACES, "F1": FACES + ARMS["A1"], "F2": FACES + ARMS["A2"]})
JOBS_A = [("A1", b) for b in S1 + W] + [("A2", b) for b in S2] + [("A1", b) for b in S1f] + \
       [("A0", b) for b in S2] + [("A1", b) for b in S2] + [("A2s", b) for b in S2] + [("A2f", b) for b in S2]
JOBS_F = [("F1", b) for b in S1 + W] + [("F2", b) for b in S2] + [("F0", b) for b in S1f + S1 + W] + [("F1", b) for b in S1f] + \
         [("F0", b) for b in S2] + [("F1", b) for b in S2]
JOBS = JOBS_F if os.environ.get("CONTACT_FACES") else JOBS_A
def one(j):
    arm, b = j; n = os.path.basename(b)[:-4]; os.makedirs(f"{out}/{arm}", exist_ok=True)
    r = subprocess.run([R, b, "--allow-defaults"] + ARMS[arm] + ["--joint-solve", f"{out}/{arm}/{n}.csv", str(ngood(b))],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    open(f"{out}/{arm}/{n}.log", "w").write(r.stderr)
    return arm, n, r.returncode
print(len(S1), len(S1f), len(W), len(S2), "jobs", len(JOBS), flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for arm, n, rc in ex.map(one, JOBS): print(arm, n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
