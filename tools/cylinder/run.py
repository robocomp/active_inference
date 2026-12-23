#!/usr/bin/env python3
"""Task 9 run: cylinder replay on set B (bottles) and set C (floor cylinders), 20 stems each, -j N in parallel.
usage: run.py OUTDIR [-jN]     writes OUTDIR/B.csv and OUTDIR/C.csv (one row per stem, concatenated after all finish)."""
import os, subprocess, sys, glob
from concurrent.futures import ThreadPoolExecutor
wt = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
replay = os.path.join(wt, "countable_concept/tests/build/replay")
tapes = os.path.expanduser("~/replay_tapes/webots_masks/cylinder")
sets = {"B": (tapes + "/dumps_bottle", os.path.join(wt, "common/concept_manifest/bottle.concept.toml")),
        "C": (tapes + "/dumps_cyl", os.path.join(wt, "countable_concept/tools/multiview/cards/cyl_floor.concept.toml"))}
out = sys.argv[1]; jobs = int(next((a[2:] for a in sys.argv[2:] if a.startswith("-j")), "16"))
os.makedirs(out, exist_ok=True)
def one(args):
    s, dump = args
    stem = os.path.basename(dump)[:-4]
    o = f"{out}/{s}_{stem}.csv"
    for p in (o, o + ".joint.csv"):
        if os.path.exists(p): os.remove(p)
    d, card = sets[s]
    with open(f"{out}/{s}_{stem}.log", "w") as lg:
        r = subprocess.run([replay, dump, "--allow-defaults", "--cylinder", d + "/truth.txt", o, "--card", card], stdout=lg, stderr=subprocess.STDOUT)
    print(s, stem, "rc", r.returncode, flush=True)
tasks = [(s, f) for s in sets for f in sorted(glob.glob(sets[s][0] + "/*_live.bin"))]
print(len(tasks), "stems", flush=True)
with ThreadPoolExecutor(jobs) as ex: list(ex.map(one, tasks))
for s in sets:
    with open(f"{out}/{s}.csv", "w") as f:
        for p in sorted(glob.glob(f"{out}/{s}_*_live.csv")): f.write(open(p).read())
print("done", flush=True)
