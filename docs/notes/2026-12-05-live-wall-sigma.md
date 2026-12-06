# Live per-wall σ for recalled rooms — design note (2026-12-05)

Status: proposal for the owner. Nothing built. Follows f056d691 (`delimiting_polygon_cov`, branch feat/polygon-cov).

## The gap

`delimiting_polygon_cov` carries, per edge i (vertex i→i+1), the covariance of (offset along the inward normal, angle)
about the edge midpoint = statistical part + model part (corner_model_sigma 0.02 m).

- **Survey (first visit), before adoption:** the statistical part comes from the wall map (`wall_cov`, the window's
  wall marginal information). Good.
- **After adoption (`map_layout_adopted_`), and for every recalled room:** the wall map no longer runs
  (room_concept_wall_slam.cpp, "after promotion the wall map has no consumer"). `derived_wall_cov_` is cleared, so
  the attribute falls back to the **model term only**. The tours run MapMode=ltsm, so every recalled room publishes the
  same σ for every edge, whatever the robot has seen. A wall seen from 40 cm for two minutes and a wall never seen
  this visit report the same uncertainty.

## Proposal: the σ is the layout refiner's own posterior, carried through LTSM

After adoption the outline's estimator **is** `rc::refine::LayoutRefiner` (layout_refiner.h). It already has the
likelihood we need. It scores the shadow-SLAM evidence cells against the polygon:

- the model: a surface cell at distance d from the polygon has likelihood (1-ε)·N(d; 0, σ) + ε/R_eff;
- σ and ε are fitted by EM;
- each cell is weighted by its occupancy posterior CS_i;
- each cell is also weighted by w = cell/ℓ. ℓ is the along-wall residual correlation length, fitted from the
  autocorrelation of the residuals. This weight **is the N_eff model**: adjacent cells of one wall are not counted as
  independent observations.

So the per-edge information is the Fisher information of that same likelihood, taken with respect to the edge's
(offset, angle) about its midpoint. There are no new constants:

    I_e = (w / σ²) · Σ_{i ∈ cells owned by e}  CS_i · r_i · [ 1    s_i  ]
                                                          [ s_i  s_i² ]

where:
- r_i is the cell's EM inlier responsibility (the term the EM loop already computes);
- s_i is the cell's along-edge coordinate from the midpoint;
- "owned" uses the refiner's own `nearest()` (the nearest edge, `along` true).

The statistical covariance is I_e⁻¹. Where an edge has no evidence, I_e is singular and the edge keeps only its prior,
below.

### Three update rules (one per lifecycle event)

1. **Survey ends / eviction.** The room node carries `delimiting_polygon_cov`, and LTSM stores the room node's
   attributes. The stored statistical part is the information **at that moment**. On a survey that is the refiner's
   information on the final outline; before adoption it is the wall map's information. I'd store the information
   matrix (not the covariance) for the statistical part, so a never-seen edge is an exact zero.
2. **Recall.** The prior information I_e⁰ comes from memory. `room_recall.cpp:80` and `room_proposal.cpp:52` copy
   only x/y today; both need the cov attribute copied too (2 lines each).
3. **Live, on a recalled visit.** The refiner does not edit a recalled room (`recalled_visit_`, 10-18, try54), but its
   evidence still accumulates. Every refine period: I_e = I_e⁰ + I_e(live evidence). The two sets of scans are
   different data, so adding them double-counts nothing. Published covariance = I_e⁻¹ + model term. σ then shrinks
   only for the walls the robot actually sees on this visit.
   - **Edit rule (survey or a future re-refine):** an edge that an adopted edit moves loses its prior. The old
     information was about a wall position the evidence has now rejected. Edges an edit does not touch keep it.

### What changes, where

| file | change |
|---|---|
| layout_refiner.h | `Scorer::edge_information(V) -> vector<Matrix2f>` (the sum above; reuses `nearest`, the EM r_i, w, σ) and `Result::edge_info` |
| room_scene_graph.cpp step_layout_refiner | compute `edge_info` every period. This includes the `recalled_visit_` early return: compute the information, skip only the edit. Hand it to the room as the statistical part. |
| room_concept (derived_wall_cov_) | after adoption, fed from refiner edge_info + recalled prior, instead of cleared |
| room_scene_graph polygon_cov_attr | unchanged; it already combines statistical + model term per edge |
| ltsm_agent room_recall.cpp, room_proposal.cpp | copy `delimiting_polygon_cov` with x/y |
| proposal_adoption | already reads it (f056d691); a proposal then carries the real prior instead of the model term |

Cost: one pass over the surface cells per refine period (5 s), the same order as one `nll()`.

## Open questions for you

1. **Common-mode rotation.** ℓ handles the correlation **along** a wall. Pose error in the shadow-SLAM map also tilts
   all walls of the room together. By the 12-04 gauge argument the localiser absorbs a whole-room rotation, so the
   published φ should exclude it. Two options:
   - (a) project the common rotation out of the stacked per-edge information (a Schur complement on one room-rotation
     variable);
   - (b) leave it in and say so.

   I propose (a): it is the model-level statement, and it is one 1-D Schur complement.
2. **Model term on recall.** Should the 0.02 m model term stay constant, or should LTSM also remember how well this
   room's outline fitted (the refiner's fitted σ)? I propose constant for now; the fitted σ is already inside I_e.
3. **What do we store, information or covariance?** I propose the information matrix (exact zero for an unseen edge);
   the published attribute stays a covariance. That means one new attribute name for the stored form, and a cortex
   reinstall by you, or else a NaN convention inside the existing one.

## How we'd know it works

- Offline, from the refiner tapes (`tmp/refine_input.bin`): replay a recalled visit and check that published σ shrinks
  only for the edges in view.
- Live: the per-edge NEES of the published (offset, angle) against the sealed world truth, the same scorer as
  f056d691's finite-difference check, on the base world first. Then on heldout-1 at the held-out runs, never before.
- Non-regression: the published polygon is unchanged (σ only), so tours and localisation are untouched until a consumer
  reads σ.

## Decisions (owner, 12-05) and build status

Decisions:
- **Rotation:** projected out.
- **Storage:** LTSM stores the raw information matrix in a new attribute, `delimiting_polygon_info`.
- **Model term:** stays constant.
- **Build:** on a branch.

Code:
- **Branch:** feat/live-wall-sigma (worktree active_inference.worktrees/live-wall-sigma, from f056d691). Nothing is
  committed yet.
- **New header, room_concept/src/outline_information.h:** the per-edge information, the projection, pack/unpack, and
  carry-through-edit.
- **LayoutRefiner::edge_information:** fits σ, ε, ℓ exactly as propose() does.
- **RoomSceneGraph:**
  - prior from memory: door re-entry via find_recall, and proposal adoption;
  - live information every refine period, including on recalled visits (only the edit is withheld);
  - writes delimiting_polygon_cov and delimiting_polygon_info.
- **ltsm_agent:** the room_recall (3 sites) and room_proposal copies carry delimiting_polygon_info.
- **cortex:** `REGISTER_TYPE(delimiting_polygon_info, ...)` added to dsr_attr_name.h on the rename-node checkout,
  uncommitted. **The owner must reinstall cortex** before room_concept and ltsm_agent build against /usr/local.

Self-test results (tools/outline_information_test.cpp), NEES/dof, 400 draws:

| case | information with the refiner's ℓ | every cell counted as independent | target |
|---|---|---|---|
| independent noise, rectangle | 0.77 → 1.02 (ℓ fix) | 1.04 | 1 |
| independent noise, L room | 0.75 → 1.01 (ℓ fix) | 1.00 | 1 |
| noise correlated along the wall (0.25 m) | 1.26 | 8.71 | 1 |

- Projection: it matches the full-matrix formula to 8e-8, removes the common angle, and is unchanged by a rigid motion
  of the whole scene.

Findings to decide:
1. **The refiner's ℓ was biased high on independent noise — FIXED (owner, 12-05).** `Scorer::fit` summed max(0,
   autocorrelation) over 11 lags; every positive noise lag added to τ (+0.3 on independent cells, σ 13% too large).
   - Now Geyer's initial positive sequence: 1 + 2τ = −1 + 2 Σ Γ_m, Γ_m = ρ_2m + ρ_2m+1, summed while positive (same
     11-lag window, no new constant; no measurable wall → cells independent, as before).
   - Self-test: independent noise 0.77 / 0.75 → **1.02 / 1.01**; correlated 1.26 (unchanged); 22 / 22 checks pass.
   - Refiner tests (refine_crossing_test, refine_doorway_test) pass old and new. The synthetic wing's margins roughly
     double (A −229 → −438), its cells being independent.
   - Real tapes (`propose()` replayed on 11 tapes, 197 records: dw1205b_explore1–6, cm1205_explore1–2, rs_explore1/4,
     s1b_explore1, without doorways or beam origins): ℓ and every adopted edit identical except one record, ℓ 0.329 →
     0.328 m. Real walls are correlated over the whole window, so both estimators sum the same terms.
   - New observation, not changed: real ℓ is 0.33–0.86 m (p90 0.67 m) while the window ends at lag 11 (0.55 m). The
     correlation is still positive there, so the sum is truncated and ℓ is likely biased LOW on real walls
     (over-confident σ). mc_corr (0.25 m correlation) reads 1.26 for the same reason. Lengthening the window is the fix if
     the live NEES says so.
2. **The warm-start room is not covered.** The tour's first room is configured by SpecificWorker (MapMode=ltsm, start-up
   recall) and does not pass through set_outline_prior.
   - Its recall node now carries the info.
   - Reading it there is a small follow-up, if the refiner runs on that room at all (to check).
3. **The rotation centre is the area centroid.** A rotation about any other point differs by a translation, and
   translation is not projected out. If translation should be absorbed too, projecting all three rigid modes is the same
   code with a 3-column G.

## First live tour, 12-06: lws1206_warm1

- **Setup:** warm tour on the three_rooms_door0 fixture. room_concept and ltsm_agent ran from feat/live-wall-sigma; the
  other agents ran from main.
- **Result:** 4/4 legs and every trace check (S1–S8, L1–L2, C1–C2) OK. The fixture was unchanged.
- **Path through memory:** ltsm's memory carries `delimiting_polygon_info` for room_2 (8 edges) and room_3 (6 edges).
  The stored length matches each ring.
- **Visits add.** Room_2's per-edge I_oo after visit 1 (leg 1) and after visit 2 (leg 3):

  | when | I_oo per edge |
  |---|---|
  | after visit 1 | [150 183 309 294 39 0 0 3] |
  | after visit 2 | [321 308 580 517 39 0 0 3] |

  - The four walls seen on both visits roughly doubled.
  - The two walls never seen stay exactly 0.
  - The two walls seen only on visit 1 kept their value.
- **Statistical σ is large on transit visits:** room_2's walls are at 4–6 cm, because the robot crosses this
  7 × 6.5 m room in 18–31 s per leg. Room_3's near walls are at 0.2–3 cm. Not yet scored against truth.
- **room_1 has no information.** It is the warm-start room (finding 2: SpecificWorker's start-up recall does not use
  set_outline_prior), so this is expected.
- **Logging:** `set_outline_prior`'s log line is qInfo, which is suppressed in every run. "RE-ENTERED" never appears in
  earlier tours either. It should become a qWarning or println.
