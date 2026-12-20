# PH1 — why phantoms stayed near-certain (tour6_p1 cold, tour6w_p2 warm)

Branch `fix/ph1-phantom-existence` (worktree `active_inference.worktrees/ph1`, base integ/int10 9ced1317). Evidence: the run dirs
`room_concept/estimation_scripts/crossing/tour6_p1`, `tour6w_p2` (logs, fe_census.csv, calib_report.txt). Existence log lines are
sampled every ~3 s (`should_log`), so "looks" below are sampled looks (≈1 in 30 of the 10 Hz looks).

## 0. The headline: the ground truth was stale for 3 of the 6 room_1 phantoms' neighbourhood

`fixtures/three_rooms_objects_tour1/gt_objects.tsv` was made 2026-12-08 23:16. On 2026-12-09 webots-shadow commits `7398d5b`
("round kitchen table ... and CHAIR_0/CHAIR_2 moved +0.3 x, +0.4 y") and `664bab8` ("CHAIR_0/CHAIR_2 nudged") moved them; the tour ran
2026-12-10 21:02 on the moved world. World file vs fixture: CHAIR_0 (-6.703, 1.669) vs (-6.908, 1.433); CHAIR_2 (-5.716, 2.333) vs
(-6.122, 1.904); TABLE_ROUND (-6.385, 2.272) vs (-6.685, 1.872). Every other object agrees to the mm.

Re-grading with the world-file positions (patched copy of `calib_report.py` in the scratchpad, run dirs untouched):
- chair_320: 0.77 m → **0.19 m from CHAIR_2 (p1), 0.16 m (p2): REAL**, not a phantom.
- chair_321: 0.28 → 0.14 m from CHAIR_0 (real either way).
- Pass 1: ECE 0.208 → **0.141**, AUROC 0.660 → **0.915**. Pass 2: ECE 0.471 → **0.207**, AUROC 0.547 → **0.760**.
- chair_327 (p2) is 0.43 m from CHAIR_0 at tolerance 0.38: it is CHAIR_0 itself re-born under a new name (§3), not a duplicate.

The fixture should be re-made from the current world before the next calibration report (not done here: outside this branch).

## 1. Each phantom: line of sight after birth, looks, P_D, p_f, blind angle

| node | what it is | in view after birth (sampled looks) | outcome |
|---|---|---|---|
| bed_28 (p1) | bed mask on ARMCHAIR_0 (mislabel) | 15 of 49 in view (P_D 0.07–0.95, p_f 0.04–0.07), 14 misses, 1 hit at P_D 0.23 | p 0.93–0.96 for ~8 s after birth (before its first full view), then 0.30 → 0.008 → 4e-4 within 10 s, L −29 by 33133. **The model worked.** The blind-angle Beta did absorb part of the misses from cell 36 (cell E[d] 0.97 → 0.49 → 0.30 → 0.23 → 0.18 over four sampled misses), slowing but not stopping the decay. |
| chair_323 (p1) | chair mask on the sofa/armchair (cloud 1.02 × 0.29 m, H 0.72) | born 33128, 1 of 7 in view (P_D 0.306, miss); P_D 0 (table 0.000, unoccluded 1.00: out of the FOV) for the rest until the robot left room_1 at 33154 | held at p 0.974 by the occlusion/out-of-view HOLD — correct by design; its L 5.5 came from ~3 s of the detector's confused hits at birth. Blind angle not involved (P_D 0 ⇒ no update). |
| hood_30 (p2) | hood mask on the cabinets/closet at world (-6.75, 6.85) (CABINET_3 0.6 m) — mislabel | 1 of 20 in view; L reached 18.2 in the 3 s of confused hits right after birth, then P_D 0 (out of view) until the robot left at 33725 | held at p 0.83 by HOLD. Not a duplicate, not the blind angle. |
| chair_320 (p1, p2) | REAL CHAIR_2 (§0) | 21 / 14 in view, 2 / 0 misses | correctly high. |
| chair_327 (p2) | REAL CHAIR_0 under a new name (§3) | 5 in view, 2 hits | one census sample (0.984) at the very end of the tour. |

So no phantom in these runs was held near-certain *while being looked at*. The ones held were out of view (HOLD), and the one that
was looked at (bed_28) died. The mislabel cases (bed_28, chair_323, hood_30) are confirmed by the detector's class confusion — a
class-evidence matter for cm1, not existence.

## 2. Mislabels vs existence

bed_28 (bed on an armchair), chair_323 (chair on the sofa) and hood_30 (hood on the cabinets/closet) all received masks of the wrong
class every frame they were in view right after birth; existence of "an object of this class here" was confirmed by the confusion.
Separate case: cm1.

## 3. Duplicates and double-counting

- **No duplicate pair existed in these runs** once the GT is corrected: room_1 had chair_320 = CHAIR_2, chair_321 = CHAIR_0,
  chair_322 = CHAIR_1. chair_327 was born at CHAIR_0 at 34035 after chair_321 had been dropped at 33725 ("left behind in another room");
  they never coexisted. chair_321 was not recalled because its published p was 0.0006 at the drop (the class factor, §5), so the
  re-sighting got a new name (and an identity link to the old phantom chair_323, p 0.43). That is the identity path, not existence.
- **The tracker never gives one mask to two nodes** (greedy 1-to-1 per mask, `multi_det_per_track` = several masks per node).
- **But the existence model double-counted in a different way — fixed here.** The update's ¬E hypothesis said
  P(hit | ¬E) = p_f (clutter only, ~5e-4). A duplicate next to a real chair receives the twin's masks whose centroid falls nearer
  it: measured on the agent's own tracker, 11.4 % of a twin's masks at 0.5 m, 13.4 % for an unfitted wide duplicate at 0.4 m. Each
  stolen mask then read as ~7 nats that the duplicate exists. In the synthetic test the duplicate GAINED +6.3 ± 0.7 nats in 60 s of
  full view next to its twin, i.e. it was confirmed by the real chair's masks. Also seen live: the detector emits two masks of one
  chair 3 cm apart in ~5 % of chair cycles (e.g. 33636: slices 4 and 16 of CHAIR_0), which is the same leak when a second node is
  near.

## 4. hood_30's birth despite HB1 — and bed_29's wall seed

- hood_30: HB1 is the placement prior, and it worked: "P(against the wall) prior 0.98 → posterior 3.37e-51 (log −128.78 vs free
  −12.57) → FREE (cloud seed)". The hood was not born *at the wall*; it was **admitted** — a hood-labelled cloud 1.23 × 0.26 m, top
  1.43 m, 2–3 m from any wall, on the cabinets/closet. Admission (birth_admit_plausibility 0, the birth-evidence factors) is EX1's
  explicitly unaddressed item 4; the class mixup is cm1's.
- bed_29 (p1, coordinator's addition): the per-wall likelihood did not reject a 1 m offset **because there is none**. The cloud spans
  0.873–2.126 m off the wall (p5..p95): exactly the visible front of a 2.10 m bed whose head end is hidden behind its own mattress
  from a camera at its foot. The cloud's *centroid* (cy 2.16) is not the bed's centre. BED_1 in the world stands flush against the
  north wall between the two nightstands (world file), so the flush seed (cy 3.11) is the truth. The fit confirms it: after the first
  frames it sat at cy 3.06–3.09, h 2.07–2.13, for 300 s at 0.5–1.1 nats/point. The large early energy is the seed SHAPE against 28 873
  cold-start points (fit_nll/pt 10.0 × ~2.5e4 points ≈ the quoted 2.2–2.5e5 nats: class-mean H 0.72 against a 0.95 m cloud top, the
  headboard) and the first non-exempt frame weighed at chi2 43150 (inlier weight 0) against a 30 cm seed σ; it does not shrink σ
  wrongly and the shape converged. Not the hood's cause, and nothing to fix in placement. (The ai2 CSV with the per-update energies
  was not kept in the run dir; the 2.2e5 figure is reconstructed from fit_nll/pt × points, flagged.)

## 5. Real objects at low p

Occupancy is high and the **class factor** is low. From each logged line, L_cls = logit(p / σ(L)) (base births: p = occupancy × class):
- chair_321 (p2, real CHAIR_0): occupancy L +4.8 … +11.5, L_cls −13.3 at its first measured cycle, −6.9 at the second, then
  ≈ −6 for the rest (p 0.0002–0.003). It sat there because the class factor only moves on measured cycles and the hazard relaxes it to
  π at 2.5e-5/s. The fitted state (H 0.905, w 0.494, h 0.405, σ 2 cm) gives Λ = +5.95 against the chair prior, so the −13 came from
  the likelihood-only size summary / singleton term, not the state (`SingletonInhibition = 1.0` on chairs: every chair with larger Λ
  subtracts its p — chairs are not singletons).
- chair_322 (p1, real CHAIR_1): occupancy +6.5 … +12.4, L_cls median −0.47 (p median 0.385).
This is class evidence (cm1), not existence; the existence model is not where real objects lost p.

Also found (existence, not fixed here): **hits at P_D = 0**. chair_324 10 of 24 sampled hits, nightstand_49 12 of 14 (p1), 7 of 9
(p2), chair_321 4 of 13 were hits while the model said P_D = 0. The line of sight is a binary centre ray, and an occluder blocks the
whole object whenever the vertical bands overlap at all — a chair whose backrest shows above the round table, a nightstand beside the
bed claim. The hit then carries LR = 1 (wasted), and misses from those views are held. A continuous visible share (the target's
height above the occluder top, or the silhouette's own occlusion which already measures it) would replace the switch. The same
centre-ray test lets a duplicate standing behind its twin be held by occlusion by the twin itself.

## 6. The fix (existence/association): each mask is explained once

`countable_concept/src/countable_existence_model.h`, ASSOCIATION section; wired in `countable_existence.cpp`.
- π_ji = P(a mask of j's object is associated to node i) under the tracker's own rule (centroid ~ N(x̂_j, P_j + R²I), lowest
  ½(m² + ln|S|) among gated nodes). Computed exactly along each ray in the source's whitened frame (every node's m² and cost are
  quadratics in r, the winner changes only at their roots, and ∫ r e^(−r²/2) is closed form); only the angle is discretised
  (`kAssocRays = 128`, flagged numerical). An isolated node's own share is exactly 1 − e^(−γ/2).
- ¬E: a hit is clutter OR a neighbour's mask (each neighbour j emits with p_j·D_j, its existence × predictive P_D before this frame,
  thinned by π_ji). E: the node's own detector thinned by π_ii, OR the same.
- The detector's ACF ρ is the detector's; association is an i.i.d. thinning under the tracker's stated noise. A thinned chain keeps
  rate q·π and lag correlation ρπ(1−q)/(1−πq); independent sources OR-combine. Each hypothesis is read as one two-state chain
  matched to that rate and lag-1 correlation (⚠ approximation, exact at ρ = 0). Without this the twin's isolated stolen masks were
  read against a ¬E chain expecting bursts, and the duplicate still rose (+4.5 nats) even with the right π.
- Two passes per frame: geometry/predictive of every node first (the neighbours enter at their pre-frame state: mean-field, ⚠ not
  the joint association posterior), then the updates. `ex_p_false` now stores P(hit | ¬E) incl. the leak (the look gain's p_f) and
  `look_p_detect` is multiplied by the node's own share (`CountableInstance::ex_own_share`, new).
- Isolated nodes change slightly: own share 0.989 (a real mask outside its own 3σ gate is a miss for the tracker), and clutter is an
  independent source under E (weight p_f ~1e-3 in the lag correlation).

Flagged, not done: split masks of one object (two masks of the same chair, ~5 % of chair cycles) are not in the generative model;
clutter persistence is still borrowed from the detector ACF (EX1); existence of a neighbour (p_j) is treated as part of its
emission chain with the detector's ρ (existence is in fact fully persistent).

## 7. Tests (red first)

`countable_concept/tests/phantom_association_test.cpp` (new, CMake + ctest entry). Generative process = the model's stated noise;
association by the agent's `rc::InstanceTracker` with the countable parameters; intervals fixed before running (z 3.8906).
Red (stub = the EX1 model, no association term): 16 FAILED — shares 1/0 vs tracker 0.879/0.114; isolated own share 1 vs 0.988891;
(2) duplicate ΔL **+6.33 ± 0.67** in 60 s next to its twin; (3) Σ(ΔL − predicted) **+194 ± 11** for the duplicate (isolated control
0.05 ± 0.38, already fine).
Green:
- (1) model vs tracker shares, three geometries, all inside Wilson intervals (e.g. 0.1121 vs 0.1142 [0.1082, 0.1205]; wide
  duplicate dup→real 0.2619 vs 0.2619); isolated 0.988891 = closed form.
- (2) agent's ρ 0.751, 60 s, one place: duplicate (hit rate 10.8 %) ΔL **−10.06 ± 0.40**; real chair **+7.38 ± 0.73**.
- (3) ρ 0, 30 s: duplicate ΔL −8.53, Σ(ΔL − predicted) −0.11 ± 1.07; isolated phantom −12.09, 0.05 ± 0.38 — the phantom decays at
  the model's predicted rate.

## 8. CM1's two existence items

- chair_323 held at 0.974: agreed, HOLD by design (§1), not a decay failure.
- bed_28: p reached 2e-13 in 20 s but the node lived 130 s, because the EX1 rule deletes only when the published float is 0.
  **Recall already does the second half.** `common/recall_match/recall_candidates.h:75` reads the stored `obj_exist_prob` into each
  candidate's log prior (XP1), so the 2.1e-13 record enters with log prior −29.2 against the other hypotheses. In pass 2 LTOM
  *offered* it twice in room_1 (ltom 1609, 34018: `ltom_recall_32985348833308`), and it never won: no bed was born or resurrected
  in room_1. An offer is a statement of the store, not a belief change, and the store only offers it. Nothing to fix there.
  **The removal half (proposed, NOT implemented — it changes EX1's §3 decision rule; owner call):** the model answer is a two-part
  code. Keeping a node means describing it: its geometry belief carries D = KL(q(θ) ‖ p_class(θ)) nats over the class prior,
  the information the node holds. It explains the data by odds e^L. The node is worth keeping while the odds pay for its description:
  keep iff L > −D, i.e. P(E) / P(¬E) > e^(−D). That is a decision derived from the model (no constant): D comes from the node's own
  posterior vs its class prior (≈ Σ log(σ_prior/σ_post) per dof, ~15–25 nats for a fitted chair or bed), so a well-measured node
  needs more evidence against it before it goes, and a vague one goes sooner. For bed_28 (L −17.7 at 33118, −20.9 at 33121) that is
  deletion ~118 s after birth, only ~10 s before it left with the room in this run (L stalled at −7.8 for 40 s while out of
  view); the rule matters for a phantom in the room the robot stays in, where the float-underflow rule never fires. It needs the class prior covariance in the instance (the belief holds its
  prior mean; Σ_prior is in CountableBeliefParams) and a change to `ex::keep` and to the lifecycle §3 text; not done here.

## 9. Suite

All targets built via mem_make (agent binary `countable_concept` and every test target, no warnings).
`LANG=es_ES.UTF-8 ctest -j4 --timeout 2400 -E pmb_calibration_known_failure`: **89/91 pass**; the 2 failures are the known
`motion_weight_spin_known_failing` / `motion_weight_rho0_known_failing`. existence_model_test (EX1's sections 1–10), the goldens and
replays pass unchanged; nothing re-recorded. Not run live.
