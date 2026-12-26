"""Fixed rules of the spec. usage: score.py boxer.json cutr.json inside.json"""
import json, sys, math, numpy as np
from scipy.stats import binomtest, spearmanr
from common import PRIOR, TRUTH
B = json.load(open(sys.argv[1])); C = json.load(open(sys.argv[2])); I = json.load(open(sys.argv[3])); R = B["rows"]
CUTV = "sofa/v_d1.8_a-60"; rng = np.random.default_rng(1); rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
S = lambda cond: [r for r in R if r["cond"] == cond]; full = [r for r in S("full") if r["view"] != CUTV]
base = {r["view"]: r for r in S("baseline")}
print("per view (errors m, deg):  Boxer full: w d H | centre | yaw | corner | sigma   ||  visible points: w d | centre")
for r in S("full"):
    b = base[r["view"]]
    print(f"{r['view']:24s} {r['ew']:+.2f} {r['ed']:+.2f} {r['eH']:+.2f} | {r['ec']:.2f} | {r['eyaw']:+5.0f} | {r['corner']:.2f} | {math.exp(r['logvar']/2):.2f}  || {b['ew']:+.2f} {b['ed']:+.2f} | {b['ec']:.2f}")
print("\nA size: mean (err/prior sd)^2 over w,d — Boxer | visible points | prior mean")
A = []
for c in ("sofa", "armchair", "chair"):
    p = PRIOR[c]; z = lambda rows: float(np.mean([[(r["ew"]/p[0][1])**2, (r["ed"]/p[1][1])**2] for r in rows]))
    q = [r for r in full if r["cls"] == c]; a = z(q); A.append(a < 1); T = TRUTH[c]
    pm = np.mean([((p[0][0]-T[0])/p[0][1])**2, ((p[1][0]-T[1])/p[1][1])**2])
    print(f"  {c:9s} n={len(q)}  {a:.2f} {'pass' if a < 1 else 'FAIL'} | {z([base[r['view']] for r in q]):.2f} | {pm:.2f}   rms w {rms([r['ew'] for r in q]):.3f} d {rms([r['ed'] for r in q]):.3f} H {rms([r['eH'] for r in q]):.3f}; prior-mean err w {p[0][0]-T[0]:+.2f} d {p[1][0]-T[1]:+.2f}")
print("A:", "PASS" if all(A) else "FAIL")
d = np.array([r["ec"] - base[r["view"]]["ec"] for r in full]); bs = rng.choice(d, (10000, len(d))).mean(1); ci = np.percentile(bs, [5, 95])
print(f"B centre: Boxer rms {rms([r['ec'] for r in full]):.3f}, points rms {rms([base[r['view']]['ec'] for r in full]):.3f}, mean diff {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ->", "PASS" if ci[1] < 0 else "FAIL")
for c in ("sofa", "armchair", "chair"): q = [r for r in full if r["cls"] == c]; print(f"   {c}: Boxer {rms([r['ec'] for r in q]):.3f}  points {rms([base[r['view']]['ec'] for r in q]):.3f}")
tw = {r["view"]: r for r in S("twin")}; cut = S("cut"); V = [k for k in tw if any(r["view"] == k for r in cut)]
dv = [np.mean([r["logvar"] for r in cut if r["view"] == k]) - tw[k]["logvar"] for k in V]
k = sum(x > 0 for x in dv); p = binomtest(k, len(dv), .5, alternative="greater").pvalue
al = S("full") + S("twin") + cut; vs = sorted({r["view"] for r in al}); by = {u: [(r["logvar"], r["corner"]) for r in al if r["view"] == u] for u in vs}
rho = spearmanr(*np.array(sum(by.values(), [])).T)[0]
bs = [spearmanr(*np.array(sum([by[u] for u in rng.choice(vs, len(vs))], [])).T)[0] for _ in range(3000)]; cr = np.percentile(bs, [5, 95])
print(f"C(i) variance higher when cut: {k}/{len(dv)} views, p={p:.4f}; C(ii) rank correlation {rho:.2f} [{cr[0]:.2f},{cr[1]:.2f}] ->", "PASS" if p < .05 and cr[0] > 0 else "FAIL")
print("   condition: n, rms w, d, centre, corner mean, sigma mean, corner/sigma")
for n, q in [("full uncut", full), ("twin", list(tw.values()))] + [(f"cut {f:.0%}", [r for r in cut if r["frac"] == f]) for f in (.25, .5)] + [("2D box jitter", [r for r in S("jitter") if r["view"] != CUTV])]:
    s = [math.exp(r["logvar"]/2) for r in q]; e = [r["corner"] for r in q]
    print(f"   {n:14s} {len(q):3d}  {rms([r['ew'] for r in q]):.3f} {rms([r['ed'] for r in q]):.3f} {rms([r['ec'] for r in q]):.3f}  {np.mean(e):.3f} {np.mean(s):.3f} {np.mean(e)/np.mean(s):.2f}")
q = C["rows"]; h = [r for r in q if not r["miss"]]
print(f"\nCuTR: found {len(h)}/{len(q)}; on the views it found (uncut):")
for c in ("sofa", "armchair", "chair"):
    a = [r for r in h if r["cls"] == c and r["view"] != CUTV]; b = [r for r in full if r["view"] in {x["view"] for x in a}]
    if a: print(f"   {c} n={len(a)}  CuTR w {rms([r['ew'] for r in a]):.3f} d {rms([r['ed'] for r in a]):.3f} c {rms([r['ec'] for r in a]):.3f} corner {np.mean([r['corner'] for r in a]):.3f} | Boxer w {rms([r['ew'] for r in b]):.3f} d {rms([r['ed'] for r in b]):.3f} c {rms([r['ec'] for r in b]):.3f} corner {np.mean([r['corner'] for r in b]):.3f}")
print(f"\ntime ms (median) Boxer {np.median([r['ms'] for r in S('full')]):.0f}, CuTR {np.median([r['ms'] for r in q]):.0f}; GPU MB Boxer {B['gpu_mb']:.0f}, CuTR {C['gpu_mb']:.0f}")
print("\nPart 2, inside the box (uncut views)")
for cond in ("true_box", "boxer_box"):
    a = [r for r in I if r["cond"] == cond and r["view"] != CUTV]; k = sum(r["front_ok"] for r in a); z = np.mean([(r["eseat"]/r["sd_seat"])**2 for r in a]); p = binomtest(k, len(a), .5, alternative="greater").pvalue
    print(f"  {cond}: front right {k}/{len(a)} p={p:.4f}; seat rms {rms([r['eseat'] for r in a]):.3f} m, mean (err/prior sd)^2 {z:.2f} ->", "useful" if z < 1 and p < .05 else "NOT useful", "| wrong:", [r["view"] for r in a if not r["front_ok"]])
