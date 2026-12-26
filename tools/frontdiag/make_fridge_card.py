"""Fridge-shaped single-box card in the sofa card's format (spec 2026-12-23-frontal-depth-diagnostic, set F).
usage: make_fridge_card.py SOFA_CARD OUT. The refrigerator card's numbers (common/concept_manifest/refrigerator.concept.toml):
footprint 0.60 +- 0.08 on both axes, height 1.90 +- 0.30; the height bounds are the 0.999 matched-moment log-normal bounds, as the
sofa card computes its own. [concept] stays 'sofa' (the harness's config names it); [shape] is dropped by the harness for shape 0."""
import math, re, sys
m, s, z = 1.90, 0.30, 3.090232
sl = math.sqrt(math.log(1 + (s / m) ** 2)); mu = math.log(m) - sl ** 2 / 2
hi, lo = math.exp(mu + z * sl), math.exp(mu - z * sl)
SET = {"model.geometry": {"z_top_m": 1.90, "extent_m": 1.90},
       "prior.footprint": {"mean_m": 0.60, "std_m": 0.08, "depth_mean_m": 0.60, "depth_std_m": 0.08},
       "prior.height": {"mean_m": 1.90, "std_m": 0.30, "band_top_m": hi},
       "prior.identity": {"height_min_m": lo, "height_soft_m": 0.30}}
sec, out, done = None, [], set()
for line in open(sys.argv[1]):
    h = re.match(r"^\[([^\[\]]+)\]\s*$", line)
    if h: sec = h.group(1)
    k = re.match(r"^(\w+)\s*=", line)
    if sec in SET and k and k.group(1) in SET[sec]:
        line = f"{k.group(1)} = {SET[sec][k.group(1)]!r}\n"; done.add((sec, k.group(1)))
    out.append(line)
want = {(a, b) for a in SET for b in SET[a]}
assert done == want, f"not found: {want - done}"
open(sys.argv[2], "w").write("".join(out))
print("fridge card:", sys.argv[2], "height bounds", lo, hi)
