# Complement on unions — invariance decomposition + missing-part masks (probe design, 12-23)

Owner 12-23: "yes, write the probe design and run it" — ideas 1 and 3 taken from the external study
`~/Documents/CORTEX-likelihood-2026-12-23/CORTEX-likelihood-study.md` (§1 hidden-geometry invariance; §10 missing-part masks).

## Why

P2 (`results/2026-12-23-mask-complement-probe.md`) found that the mask complement (`countable_mask_complement.h`) holds a
single box's depth but pulls a union of parts ~30 cm shallow (synthetic sofas: camera state at the truth −30.1 cm with it, 0.0
without). Three explanations were open:
1. card proportions ≠ the object's — **ruled out on the synthetic set**: `multiview.cpp` renders the sofa from the card's own
   fixed fractions (`kSofa`, "the card's own convention"), so model and object have the same parts;
2. self-occlusion among the object's own parts (a stated limit of the term: its only visibility test is per-face back-face
   culling plus walls/neighbours);
3. the wall occlusion V for sofas standing against a wall.

And a fourth, from the study (§10: removing the backrest's pixels left 0/16 depths within 2 SD): a mask missing a part makes
the complement charge that part's faces, which pulls the box shallow. This is a likely mechanism on real masks.

## Probe A — where the complement's pull comes from (decomposition)

**Tool:** `replay --complement-decomp TRUTH OUT`. On the frames the joint solve keeps (every 12th), at the camera state
c = θ_T moved along the depth line (h = h_T + δ, centre δ/2 along b̂, the front preserved — the study's "move rear, preserve
front"), latents zero, δ ∈ {−0.30, −0.28, …, +0.30}: call `rc::complement::residuals` exactly as
`accumulate_mask_complement` stages it (same parts, same point variance) and keep every slot's E_i = r_i²/2. The term itself
is not changed.

Each slot is (part, face axis k, sign, cell). Each sample with E_i > 0 is classed:
- **self**: the segment camera → sample crosses another part of the same model before the sample (slab test, t < ρ − 1 mm);
- **wall**: V < 0.99 (a wall or neighbour within reach behind/at the sample);
- **other**: neither.

Rows: `stem, δ, part, face(k,sign), class, ΣE, n`, summed over the kept frames.

**Measures (fixed before the run):**
- δ_min = argmin over δ of the total complement energy on the line; drop D = E(0) − E(δ_min) (≥ 0).
- The drop split by class and by part×face: D_class = E_class(0) − E_class(δ_min).
- **Verdict per set:** the class with the largest D_class names the cause if D_class ≥ D/2; otherwise "mixed". Also report the
  three part×faces with the largest drop, and the energy at δ = 0 by class.
- Sets: S1 (20 synthetic wall sofas), W (16 Webots), F (20 fridge boxes; self = 0 by construction — the check that the
  classifier is sound).

## Probe B — masks missing the backrest

**Data:** a new multiview switch `MV_FAULT_BACK=1` (with `MV_DUMP_DIR`): the S1 recipe (sofa, wall, V5, live, the same 20
draws) with the backrest's label (part 1) removed from every look's mask, as the existing `MP` fault does for one random part.
Names `syn_mpb{NN}_live`. Unset, the dumps are `cmp`-identical to today's (checked on shard 0).

**Arms:** D0 (today) and D2 (`--no-complement`) with `--front-diag`, plus Probe A's decomposition on the same 20.

**Measures (same rules as P2):**
- per DOF, paired |error| D0 vs D2: helps / hurts / neutral (≥ half the scenes and the median's sign);
- the camera state's depth offset at the truth (LE/LT rows), D0 vs D2;
- against S1 (whole masks): how much the missing backrest adds to the depth error, with and without the complement.

## Decision table

| Result | Reading | Next |
|---|---|---|
| A: "self" carries the drop on S1/W | unmodelled self-occlusion is the cause | design: per-sample visibility against the model's own parts (first crossing over parts — the same order the queued union design needs) |
| A: "wall" carries it | V's treatment of the supporting wall | design: V for the object's own contact wall |
| A: "other" / mixed | neither named mechanism | report the top part×faces; inspect those samples before any design |
| B: complement hurts depth much more on MPB than on S1 | missing parts are amplified by the complement | the complement needs P(part in mask) — a per-part mask-miss probability, not ε alone |

## Constraints

No change to any term. One generation, one run, one scoring; errors against the truth are read only after the run. Tools on
a separate branch (`probe/complement-union`, worktree `../mask-probe`) so the cylinder plan's work is untouched; replay built
there.

## Amendment 1 (12-23, after P3) — per-sample inspection, fixed before running

P3 classed the drop as "other", concentrated on edge-on / grazing faces. The decision table's next step is to inspect those
samples. Hypothesis under test: a correct face whose image lies along the mask outline has s ≈ 0, hence c ≈ ½ per sample, and
its cost grows with its projected area, which grows with depth (a shrink bias).

**Tool:** `replay --complement-samples TRUTH OUT` on the same kept frames and depth line as `--complement-decomp`. Each
(frame, slot) is classed ONCE, from its sample at the truth (δ = 0):
- z-class from z = s/σ_px: **in** (z > 2), **strip** (|z| ≤ 2), **out** (z < −2);
- angle bin from cos ψ = facing/ρ (face normal vs the direction to the camera): [0, 0.1), [0.1, 0.3), [0.3, 0.6), [0.6, 1].

For every δ the tool sums E_i by (z-class, angle bin) of the slot's truth class: rows `stem,delta,zclass,abin,E,n`
(`OUT`). It also writes the δ = 0 samples: `stem,frame,part,k,sign,a,b,s_px,sigma_px,z,c,cospsi,V,w,E` (`OUT.samples.csv`).
The per-δ class sums must equal the term's energy (sum check, as before).

**Measures:** per set (S1, W, F), with δ_min the complement's own minimum on the line (as P3):
- the drop D = E(0) − E(δ_min) split by z-class and by angle bin;
- the energy at the truth split the same way.

**Rule:**
- **confirmed** if the strip class carries ≥ D/2 of the drop on S1;
- **refuted (projection/geometry mismatch)** if the out class carries ≥ D/2 — then the predicted faces truly fall outside
  the mask, and the next question is the camera model / mask raster, not the term's outline treatment;
- **mixed** otherwise.

W and F are read the same way, report-only.
