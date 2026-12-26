"""Runs the unmodified engine (countable_concept/tests/build/webots_masks) on every recorded scene, in parallel.
usage: engine.py REC_DIR OUT_DIR [SCENE_SUBSTRING...]   Per class: sofa = the concept-loop sofa card + tour config; chair = the
concept-loop chair card + its countable.toml; armchair = the sofa's, size prior replaced by 0.85+-0.12 x 0.88+-0.08 (card AND config)."""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ORACLE = "--oracle" in sys.argv; A = [a for a in sys.argv if a != "--oracle"]   # --oracle: sofa/armchair cards with the TRUE part fractions
rec, out = A[1], os.path.abspath(A[2]); pre = tuple(A[3:]) or ("",); os.makedirs(out, exist_ok=True)
R = "/home/pbustos/robocomp/components/active_inference.worktrees"; V = f"{R}/view-information/countable_concept"; CL = f"{R}/concept-loop"
MAN = f"{R}/view-information/common/concept_manifest"; SENS = f"{V}/tools/replay/helios_sensor_model_webots.txt"; EXE = f"{V}/tests/build/webots_masks"
def sub(t, pat, val):
    n = len(re.findall(pat, t, flags=re.M)); assert n == 1, (pat, n); return re.sub(pat, lambda m: m.group(1) + val, t, flags=re.M)
card = open(f"{CL}/common/concept_manifest/sofa.concept.toml").read(); cfg = open(f"{CL}/sofa_concept/etc/config.tour.toml").read()
blk = card[card.index("[prior.footprint]"):card.index("[prior.height]")]; nb = blk
for k, v in (("mean_m", "0.85"), ("std_m", "0.12"), ("depth_mean_m", "0.88"), ("depth_std_m", "0.08")): nb = sub(nb, rf"^({k} = )[0-9.]+", v)
open(f"{out}/armchair.concept.toml", "w").write(card.replace(blk, nb))
for k, v in (("AI2PriorFootprintM", "0.85"), ("AI2PriorFootprintStd", "0.12"), ("AI2PriorDepthM", "0.88"), ("AI2PriorDepthStd", "0.08")): cfg = sub(cfg, rf"^({k} = )[0-9.]+", v)
open(f"{out}/armchair.config.toml", "w").write(cfg)
C = dict(sofa=(f"{CL}/sofa_concept/etc/config.tour.toml", f"{CL}/common/concept_manifest/sofa.concept.toml", "sofa"),
         armchair=(f"{out}/armchair.config.toml", f"{out}/armchair.concept.toml", "sofa"),
         chair=(f"{CL}/chair_concept/etc/countable.toml", f"{CL}/common/concept_manifest/chair.concept.toml", "chair"))
if ORACLE:
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_cards.py"), C["sofa"][1], C["armchair"][1], out], check=True)
    C["sofa"] = (C["sofa"][0], f"{out}/sofa.oracle.concept.toml", "sofa"); C["armchair"] = (C["armchair"][0], f"{out}/armchair.oracle.concept.toml", "sofa")
S = [s for s in sorted(os.listdir(rec)) if any(p in s for p in pre) and os.path.exists(f"{rec}/{s}/looks.txt")]
def one(s):
    cf, cd, cls = C[s.split("_")[0]]
    r = subprocess.run([EXE, MAN, cf, cd, cls, SENS, os.path.abspath(f"{rec}/{s}"), f"{out}/{s}.csv"], capture_output=True, text=True)
    open(f"{out}/{s}.log", "w").write(r.stdout + r.stderr); return s, r.returncode
with ThreadPoolExecutor(max(1, min(12, os.cpu_count() // 2))) as ex:
    for s, rc in ex.map(one, S): print(s, "ok" if rc == 0 else f"FAILED {rc}", flush=True)
