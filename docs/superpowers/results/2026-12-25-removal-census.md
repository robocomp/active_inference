# Removal census on tours EN/EO/EP/EQ (step 1 of removal and permanence, 2026-12-25)

Spec: `docs/superpowers/specs/2026-12-24-removal-permanence-design.md` §4. Plan: `docs/superpowers/plans/2026-12-25-removal-census.md`.

Tools:
- `tools/existence/run_census.sh` replays every tracker tape (with the stamp_ms, rho, run0 and L_pred columns, 5f664588/7eee96e7) and
  runs `tools/existence/census.py` (85a44a2f);
- `tools/existence/detector_memory.py` does the Q3 analysis below.

Tables: `2026-12-25-removal-census-<tour>-removals.csv`, `-summary.txt`, and `2026-12-25-removal-census-detector-memory.txt`.

## Fidelity

All 32 tapes replay. The occupancy removals match exactly: **86 live = 86 replay, 0 differ**, and the logs have 86
`[existence] removing` lines.
- The existence values match bit for bit on every tape.
- On the EN and EP sofa tapes the verdict is DIFFERS, because of earlier tracker association/birth mismatches. These are identical with the
  pre-change binary, and the existence step on them is identical too.
- The new binary prints COUNTERFACTUAL, AGREES rather than REPRODUCED only because its build id differs from the recording's.

The class-path removals (124) are decided in `apply_class_factor`, which the tape does not record. They come from the logs and the
track logs.

## Q1: which path removes real objects

210 removals over the four tours:

| | false (re-born ≤ 5 s) | real, not re-born | phantom | `?` GT | total |
|---|---|---|---|---|---|
| occupancy | 73 | 11 | 0 | 2 | 86 |
| class | 90 | 27 | 1 | 6 | 124 |
| total | **163** | 38 | **1** | 8 | 210 |

- **78 % of all removals are false. Only one removal in four tours is of a phantom** (a hood, on the class path, at 0.3 s).
- The class path carries 55 % of the false removals and the occupancy path 45 %. Neither dominates.
- By agent:
  - chair: 49 occupancy + 26 class;
  - sofa: 15 occupancy + 42 class;
  - the rest: 9 occupancy + 22 class.

### The class path: newborns removed by the product rule

The false class removals happen at a median age of **1.9 s** after a median of 16 looks and 1 hit. At the last look before removal:
- the occupancy L on the tape has a median of **0.46** (p_occ ≈ 0.61);
- the class log-odds is at its prior, 1.39 (π = 0.8);
- p_occ × p_cls ≈ 0.49 < ½, so the node is removed.

`apply_class_factor` (`specificworker_lifecycle.cpp:837`) deletes on `keep(p_exists() × in_room)` with p_exists = occupancy × class. A
newborn at L_occ = 0 starts at 0.5 × 0.8 = 0.4, already on the deletion side. That is the case the `ex::step` comment
(`countable_existence_step.h`) cites as the reason the class factor must NOT enter the occupancy decision. The comment says the class
factor "has its own removal on its own evidence", but this code removes on the product.

Λ is not in the logs (FilterLog = false), so I can't show whether Λ moved. The class log-odds at its prior and the young age say these
nodes had no class evidence against them.

## Q2: what carries the false occupancy falls

There are 73 falls, all with tape rows. Each is measured from the last local maximum of L, or from the first look, to the removal.

| | median | IQR |
|---|---|---|
| looks in the fall (all) | 59 | 19 – 139 |
| looks where the look term applied (pd > 0) | 40 | 19 – 71 |
| hits among those | 3 hits in 3875 looks, pooled | |
| span | 6.3 s | 2.1 – 13.9 s |
| robot displacement | 0.91 m | 0.19 – 1.60 m |
| robot rotation | 0.73 rad | 0.33 – 1.14 rad |
| view cells in the fall | 2 | 1 – 3 |
| fall ΔL | −5.1 nats | −6.6 – −3.8 |
| of which the hazard predict | −0.00 | |
| per-look ΔL of a miss (median) | −0.05 nats | |
| applied ρ (median) | 0.77 | |
| predictive P_D of the look (pd_cell, median) | 0.22 | |

- The falls are made of **many small misses**: about 40 at −0.05 nats each over about 6 s, while the robot moves about 0.9 m.
- They are not the "four misses in 0.4 s" of the toilet_14 trace. Only **29 of 73** falls (40 %) stay within one view cell.
- The detector reports nothing for these nodes during the whole fall: 3 hits in 3875 looks.

## Q3: the detector's memory, measured against what the engine assumes

The population is the looks where the engine applied the look term (pd > 0, cell ≥ 0), on nodes mapped to a real GT object: 17325
looks. The truth is used only to choose present objects, as the spec's Q3 defines. No errors against the truth are used.

Correlation of the detector outcomes (hit or miss) against the capture-time lag:

| lag | r, all pairs | r, same view cell | P(miss \| miss) | applied model: first-order chain ρ(0.1 s)^k |
|---|---|---|---|---|
| ≤ 0.15 s | 0.855 | 0.854 | 0.973 | 0.77 |
| 0.3 – 0.6 s | 0.753 | 0.748 | 0.955 | ≈ 0.3 – 0.6 |
| 0.6 – 1.2 s | 0.706 | 0.698 | 0.945 | ≈ 0.1 – 0.3 |
| 2.5 – 5 s | 0.521 | 0.517 | 0.900 | ≈ 0 |
| 5 – 10 s | 0.413 | 0.445 | 0.851 | 0 |
| 10 – 20 s | 0.306 | 0.355 | 0.806 | 0 |

- **The detector's misses have long memory:** r ≈ 0.5 at 5 s and 0.3 at 20 s. The same-cell and all-pairs curves are equal, so the
  memory is not a standpoint effect.
- The engine conditions each look only on the previous one (`p_det_given(q, prev, ρ(dt))`, `look_log_lr_assoc`). A chain of 0.1 s
  steps with ρ ≈ 0.77 decorrelates within about a second. A 6 s miss run is therefore counted as many nearly independent pieces of
  evidence. The class cell's d latent (`vd`) adds memory per class view cell, not per object.

**Calibration: the predictive P_D overstates detection on present objects:**

| pd_cell (predicted) | 0.05 | 0.15 | 0.29 | 0.49 | 0.70 | 0.90 |
|---|---|---|---|---|---|---|
| hit rate | 0.08 | 0.10 | 0.12 | 0.24 | 0.47 | 0.75 |

By class, predicted against measured:

| class | predicted | measured |
|---|---|---|
| chair | 0.24 | 0.026 |
| table | 0.22 | 0.022 |
| toilet | 0.42 | 0.030 |
| bed | 0.47 | 0.35 |
| hood | 0.48 | 0.21 |
| refrigerator | 0.66 | 0.74 |
| nightstand | 0.30 | 0.51 |
| sofa | 0.32 | 0.37 |

On EQ, the chair tape has 3313 mask frames, and only 43 of them carry any chair hit. The chair nodes are measured 43 times in 5601
node-cycles.

**Open:** for chairs, the tracker log lines show chair detections that were mostly not assigned to existing nodes (122 detections, 2
assigned, in the sampled lines). Those lines are printed on birth cycles, so the sample is biased. Whether chair masks exist but fail
association, or the detector does not return them, is not settled by this census. The tape records the per-detection assignment
(`CycleOut.assignment`, `cand_of_det`), so one replay counter would settle it.

## Q4: phantom falls

There are no phantom occupancy removals in the four tours, so there is nothing to compare. The single phantom removal is a hood on the
class path.

The pass rule "every phantom removed today is still removed" therefore constrains almost nothing on these tapes. Any fix must be
checked on a run with phantoms, such as the radiator/bed_30 case.

## Which branch (spec §5)

- **(a) is not supported as written.**
  - (a) needs the falls to come from misses repeated at one standpoint. Only 40 % of falls stay in one cell, and the robot moves about
    0.9 m during a fall.
  - The measured memory does not depend on the standpoint: same-cell and all-pairs correlations are equal.
  - What the data show is a related but different defect: the miss memory is long in TIME (seconds), and the engine models it as a
    first-order chain that forgets in about a second.
  - On top of that, the predictive P_D overstates detection, by about 10× for chairs, tables and the toilet.
- **(b) holds for 55 % of the false removals:** the class path removes newborns through the product rule, at about 2 s of age. This is
  a decision-rule question rather than an evidence question. The engine's own comment says the class factor should not decide on the
  product.
- **So this is branch (c): neither (a) nor (b) alone explains the false removals.** As the spec says, I report and stop. Three
  candidate directions:
  1. the class-path removal rule;
  2. the miss memory as a long-memory process: a per-object detectability latent, like the per-cell d but per node, which is the
     codebase's common-mode pattern;
  3. P_D calibration in tour conditions.

  Plus one cheap measurement to settle the chair question (detector against association). Each needs the owner's decision.

## Disclosure

- The census tool's fall anchor and the Q3 population rule were corrected in review before the four-tour run. A fall that starts at
  the first look was anchored to its own first falling look, and the population now counts only looks where the engine applied the
  look term.
- The calibration and memory analysis (`detector_memory.py`) was added after seeing the census output. It is descriptive and uses GT
  only to select present objects.
- No engine code was changed beyond the four replay CSV columns.

## Follow-up (12-25): the chair counter, and the class rule fixed

**Detection fates** (`tracker_replay --dets-csv`, a2f9a4dc, + `tools/existence/det_fates.py`; full table in
`2026-12-25-removal-census-det-fates.txt`). Each detection the tracker received on a new mask frame is counted with its LIVE outcome
from the tape.

Chair masks exist; they fail association:
- On every tour, 81–87 % of the unassigned chair detections lie within 0.5 m of a live chair node, at a median of about 0.1 m.
- tourEQ: 43 of 2410 assigned, 526 fed a birth candidate, 1841 neither.
- The same holds for the toilet (96–100 % within 0.5 m), the hood (77–92 %) and the table (46–74 %).
- The sofa and the bed differ: their unassigned detections are mostly 0.7 m or more from any node, or have no node at all.

So for these classes the "misses" that drive the occupancy falls are frames where the object's own mask was present but
not assigned. Suspects: the shape statistic in the gate, and the predicted visible centroid ẑ(θ) (LIKELIHOOD.md §3.4 GAP 1, GAP 4).

**Class rule:** fixed in a0213b9f + 186d25c7 (spec `2026-12-25-class-removal-rule-design.md`). The class factor removes only when
σ(L_cls) < ½. The published p is unchanged. Unit-tested. Same 7 known ctest failures. Not yet run live.

## Follow-up 2 (12-25): why the masks go unassigned: the shape gate

**Tools:**
- `InstanceTracker::pair_gate`: the per-pair gate test factored out of `update`, c80cbc4c. The replay is byte-identical before and
  after on the 8 tourEQ tapes.
- `tracker_replay --gate-csv`, with the shape statistic's per-term breakdown (c901b74d, 7afa0eab).
- `tools/existence/gate_why.py`.

Full output: `2026-12-25-removal-census-gate-why.txt`.

**Every** unassigned chair, table, toilet and hood detection within 0.5 m of a live node, on all four tours, fails on the shape
statistic. None fails on the centre (z gate, centre Mahalanobis, no-covariance fallback, or lost to another detection).

| class | centre m² (median) | shape t (median) | joint gate | dominant term | its 97 % excess vs √v |
|---|---|---|---|---|---|
| chair | 0.1 – 0.2 | 152 – 184 | 12.5 | bottom (alone > gate in 84–94 %) and top (80–93 %) | bottom 27–32 cm vs 2.9 cm; top ~48 cm vs 6–7 cm |
| table | 0.3 – 0.6 | 335 – 527 | 12.5 | bottom (alone > gate in 99 %) | 53–66 cm vs 2.9 cm |
| toilet | 0.2 – 0.3 | 148 – 164 | 12.5 | top | ~55 cm |
| hood | 0.01 – 0.35 | 14 – 50 | 12.5 | mixed | smaller |

The self-body term is 0 everywhere. The predicted visible centroid ẑ plays no part in the replay: the replay has no prediction hook, and it reproduces every live assignment on these tapes. (Corrected 12-25: the live agent does wire the hook, `specificworker_lifecycle.cpp:401`; see LIKELIHOOD §3.4.)

**Mechanism** (one typical tourEQ chair mask, 1321 points, shape t = 175; `/tmp/census/tourEQ/chair_example_1.csv`):

The believed chair has six parts:
- a seat at z 0.41–0.46 m;
- a back 3 cm thick, up to 0.84 m, placed 25 cm behind the seat centre;
- four 2 cm legs.

`shape_statistic` scores each point against the part NEAREST IN PLAN (the tallest if it is inside several), and takes that part's top and
bottom:
- The mask's backrest points stand 15 cm behind the seat centre, up to 1.03 m. They fall inside the seat's footprint, so they are scored
  against the seat's top: about 50 cm "above the top".
- The leg points miss the 2 cm leg boxes by a few centimetres. They are scored against the seat's bottom (0.41 m): 16–37 cm "below the
  bottom".
- The bottom variance of a floor-standing body is 0, so its allowance is the detector's edge σ alone, 2.9 cm.

A few centimetres of horizontal misplacement of a thin part becomes tens of centimetres of vertical excess, against 3 cm. The table is the
same: its legs, under the top, are scored against the top's bottom.

**The loop this closes:**
1. A newborn node has no covariance, so the 0.4 m metric gate admits its masks.
2. Once it has a covariance, the shape gate rejects its own masks, every one for the chair on most cycles. The belief can no longer be
   corrected.
3. Existence counts a miss on each of those frames.
4. L falls and the node is removed.
5. The next mask births a fresh node through the metric gate.

That is the chair/table/toilet churn of the census.

**Reading** (a proposal for the owner, not a change): the gate's own model ("a detection puts its points ON the object's solid... only
points BEYOND the believed solid cost") is right. Its implementation measures "beyond" per plan-nearest part, vertically, rather than as
the distance outside the union of the parts in 3D. It also gives the parts' placement no uncertainty beyond the boundary σ.
