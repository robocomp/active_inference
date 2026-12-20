# CM1 — class mixups in the object agents (bed on ARMCHAIR_0, chair on SOFA_0)

Branch `fix/cm1-class-mixups` (worktree cm1), base integ/int10 9ced1317. Evidence: `room_concept/estimation_scripts/crossing/tour6_p1`,
`tour6w_p2`, `tour6w/repertory_after_p{1,2}.json`.

## 1. What the detector output on those objects

**The logs cannot answer "which classes and scores" completely, and that is itself a finding.** retina logs no per-detection
record (its log is SemanticMasks counts, stream rates and config); the concept agents log one sampled mask line (`masks=… label=…
conf=…`) every ~3 s for one instance, and only for their OWN label. No log line anywhere mentions `sofa` or `armchair` outside
retina's `Yolo.accepted_labels`, which does include both: retina publishes sofa/armchair masks on the graph and no agent reads them.
What the logs do show:

- **chair_323 (0.86 m from SOFA_0).** Born at t=…127.96 from two consecutive chair-labelled mask clusters at the sofa:
  `det slice=6 xy=(0.32,-1.87)` at …126.885 and `det slice=8 xy=(0.53,-1.83)` at …127.959 (chair_concept.log). Cold-start cloud
  `ext_major=1.022 ext_minor=0.291` H 0.71 (a sofa fragment, twice a chair's 0.48 m width). It was fitted for ~1.5 s (RT-cov
  updates …128.3–129.4), then every `[existence]` line has `miss P_D=0.000` (out of view): it HELD at p=0.974 until the room was
  left (…154.3). No later chair mask on it was logged. Stored by LTOM with exist_prob 0.974, w 0.30 d 0.72 h 0.75.
- **bed_28 (0.60 m from ARMCHAIR_0).** Born at …002.87 from one bed detection (`det slice=4 xy=(1.53,-0.67)`); cold-start cloud
  `1.095 x 0.179` (one face), H 0.76; the fit then grew to the bed prior (w 1.58, h 1.82 at …016.9). The one sampled mask is
  `label='bed' conf=0.27` (just above YOLOE's 0.25 floor). After that the occupancy channel saw MISSES at high P_D (0.70–0.98):
  P(exists) 0.96 → 0.30 (…013) → 0.0016 (…023) → 2e-13 at exit. LTOM stored it with **exist_prob 2.1e-13** (exist_sum 20 over 303
  sightings) and still offered a recall of it in pass 2.
- **Pass 2:** no bed or chair birth anywhere near the armchair or the sofa.

So the detector was **not** consistently wrong: each mixup is a short burst (one to two frames, ~1 s) of a wrong label from one
view, not a label that keeps coming back. The premise "both stayed near-certain because the detector keeps producing masks of the
wrong class" holds for neither: **chair_323 stayed near-certain because it was never looked at again** (HOLD out of view, the
designed behaviour), and **bed_28 did not stay near-certain** — its own detector stopped firing and occupancy took it to ~0 within
20 s; it lingered as a node only because EX1 removes at P = 0 exactly (`existence::keep(p) = p > 0`), and LTOM stored the dead
record. Neither log can say whether the detector flipped between classes across views (no record of the other labels).

## 2. Is there cross-class competition on SIZE today?

**Yes in the model, no in effect — a defect, not a missing term.** The class factor (`apply_class_factor`, `class_log_evidence`)
scores a likelihood-only (H, w, h) summary against the class's own size prior versus a broad "other furniture" (N(class mean, 1 m)).
With an armchair-sized summary that is Λ ≈ −22 for bed (P(bed) ≈ 0): the size prior is in the evidence and is not too weak.

But the summary (`CountableBelief::update_size_likelihood`) was **linearised at the posterior**, which carries the class size prior.
When the posterior box is bigger than the cloud — a bed box around an armchair — the armchair's side faces lie 0.45 m inside the box,
the [box, clutter] mixture gives them to clutter, and the frame's information on (w, h) is **exactly 0**. Λ is then the height's
alone, and an armchair (0.75) shares a mattress's height (0.65 ± 0.10): measured on the synthetic armchair, 30 frames labelled bed,
Λ = +2.2, **P(bed) = 0.97** (red test, below). The same mechanism holds when the box is smaller than the cloud and the excess points
are far from its faces. The posterior itself also never shrinks to the armchair (the interior points never pull) — a fit issue left
as is here.

## 3. Do the classes compete for one physical object?

Partly, and not in the class factor:
- **Birth:** a foreign claim discounts birth evidence (`[chair-filter] birth cand … CLAIMED by 'table_66' (29%): birth_ev x0.71`),
  and the PMB explains masks at a known foreign object of a MEASURED confused class (`mask_pd_by_visibility.csv` `conf` rows: chair
  ← nightstand/table/toilet, table ← bed/nightstand, bed ← chair/table).
- **Fit:** points already explained by another object are excluded (`[exclusion] point dropped`).
- **Class factor:** no competition. Λ is each class against a generic alternative; the singleton inhibition is within one class.
  bed_concept and chair_concept could both hold the same object with no term linking them.
- **sofa and armchair have no agent**, so no claim exists for them: nothing explains a bed/chair mask on them, the confusion table
  has no sofa/armchair rows (the FD1 base world had none to measure), and their own masks are published and read by no one.

## Fix implemented — (a), the size evidence at the data's mode

`countable_concept/src/countable_belief.cpp`, `update_size_likelihood` only (no existence file touched): the summary is a Laplace
approximation of p(cloud | H, w, h), so it is now linearised at the better (lower data-only mixture energy) of two points — the
posterior, as before, and the cloud's own box (posterior yaw and H; footprint centre and extents the cloud spans along the body axes,
q0.03..q0.97 of the points in the body's vertical band). A cloud the posterior explains as well (a real member, a partial view)
keeps the posterior — the cloud box loses ties because its 3 % tails lie just outside it. No threshold or fitted constant; flagged
in the code as MODE SELECTION (the Laplace about the better of two candidate modes, not a two-component mixture).

Synthetic test, red first: `countable_concept/tests/class_mixup_test.cpp` (+ CMake entry).

| case (30 frames, labelled as the class) | before | after |
|---|---|---|
| armchair 0.75 x 0.85 x 0.85 as bed, all faces | Λ +2.2, P 0.97 FAIL | Λ −23.2, P 0.0000 |
| armchair as bed, front + side + top | Λ +2.1, P 0.97 FAIL | Λ −24.8, P 0.0000 |
| sofa 0.85 x 2.0 x 0.9 as chair | P 0.0000 | P 0.0000 |
| real bed (seeded at class size / small) | P 0.998 | P 0.998 |
| real bed, foot face + top | P 0.998 | P 0.998 |
| real bed, half occluded sideways | — | P 0.992 (w stays silent, as it should) |
| real chair | P 0.9998 | P 0.9998 |

**What it does not cover:** an extent no point bounds. bed_28 was a ONE-face cloud (1.10 x 0.18): its width is bounded only from
below by the points (w ≥ 1.10), so the summary stays silent on w and on depth, before and after this fix. Bounding it from above
needs negative evidence — free space or the mask silhouette (pixels outside the mask where a wider box would project). That is the
next model term if the one-face case matters; it is not in this change.

## (b) Multi-view label consistency — evaluated, not built

A per-node Dirichlet over classes, updated per view with a confusion model, is the right shape (Zhang, Gorlo, Carlone 2026), and it
does NOT strictly need retina top-k: the end2end detector publishes, per frame, every accepted class's mask, so a view of the
armchair yields e.g. an `armchair` mask over the same pixels as (or instead of) the `bed` one — argmax counts per view are an
observation of the label distribution. What it needs:
1. a node ↔ foreign-label-mask association (the agents read only their own label today; MaskIngestor has all slices with label +
   confidence, so this is consumer-side work in the countable worker), and
2. a confusion P(label ℓ | class c) that includes classes with no agent (sofa, armchair, …). The measured table has none of those
   rows. Without a measurement it must be a generic symmetric prior (P(ℓ = c | c) = π_cls = 0.8, the rest spread uniformly over the
   detector's other accepted labels), stated as such.
Why not now: the live evidence does not show label flipping across views (the logs have no record of the other labels), the
existing occupancy channel already counts a view with no own-label mask as a miss (that is what killed bed_28), and the size term
above addresses the observed failure without new plumbing. Measuring the confusion first is cheap: retina has `ZedDump` with
`dump_masks` (mask_dump_csv.h writes label + label_id per mask); one tour with it on gives the sofa/armchair → bed/chair rows.

## (c) Top-k scores from retina — estimate

The live model `yoloe-26x-seg-household-v4.onnx` is **end2end** (one class per row, `parse_detections_end2end`); the runner-up
fields `SegDetection::second_*` exist but are filled only on the legacy layout, which is not what runs. Top-k therefore needs
(1) a re-export of the ONNX head with per-class scores (`retina/tools/export_yoloe_household.py`), (2) two new mask attributes
(e.g. `mask_topk_label_ids`, `mask_topk_confidences`) registered in cortex's `dsr_attr_name.h` — a cortex reinstall by the owner —
(3) graph_publisher + MaskIngestor fields (backward compatible: absent = argmax only). Not small; not done. (b) works on argmax
counts without it; top-k sharpens each view's likelihood from a count to a soft label.

## Existence-side edits (coordination with ph1)

**None.** No `countable_existence*.{h,cpp}` file was touched. The change is in `countable_belief.cpp` (`update_size_likelihood`)
plus a new test and its CMake entry.

## Other findings (not fixed)

- LTOM stores and re-offers a record whose exist_prob is 2e-13 (bed_28 recall offered twice in pass 2).
- EX1 removes only at P(exists) = 0 exactly, so a node at 1e-13 lingers until the room is left (bed_28: 130 s).
- `Concept.FilterLog = false` in bed/chair configs: Λ / class L are never logged live, so this question could not be answered from
  the run; turning it on for the next tour costs nothing.
- The fitter does not shrink a box that is too big for its cloud (interior points are clutter, no pull).
