"""Amendment 12-23: the latents at E and T* (FRONT_DIAG_LAT_ONLY=1), arm D0, every scene. usage: run_lat.py OUT_DIR JOBS"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, jobs = os.path.abspath(sys.argv[1]), int(sys.argv[2])
R = "/home/pbustos/robocomp/components/active_inference.worktrees/view-information/countable_concept/tests/build/replay"
ST = os.path.expanduser("~/replay_tapes/webots_masks/stationary")
ls = lambda d, f: sorted(f"{d}/{x}" for x in os.listdir(d) if f(x))
B = ls(f"{ST}/dumps_syn", lambda x: x.startswith("syn_wall") and x.endswith("_live.bin")) + \
    ls(f"{ST}/dumps_webots", lambda x: "_true_live" in x and "dev" not in x) + \
    ls(f"{out}/dumps_fridge", lambda x: x.startswith("syn_fridge") and x.endswith("_live.bin"))
d = f"{out}/run/L0"; os.makedirs(d, exist_ok=True)
def one(b):
    n = os.path.basename(b)[:-4]
    if os.path.exists(f"{d}/{n}.csv"): os.remove(f"{d}/{n}.csv")
    r = subprocess.run([R, b, "--allow-defaults", "--front-diag", f"{out}/truth.txt", f"{d}/{n}.csv"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True, env=dict(os.environ, FRONT_DIAG_LAT_ONLY="1"))
    open(f"{d}/{n}.log", "w").write(r.stderr); return n, r.returncode
with ThreadPoolExecutor(jobs) as ex:
    for n, rc in ex.map(one, B): print(n, "ok" if rc == 0 else f"rc {rc}", flush=True)
print("ALL_DONE", flush=True)
