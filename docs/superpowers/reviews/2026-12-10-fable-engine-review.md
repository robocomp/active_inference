# Shared Bayesian object engine: independent review (2026-12-10)

Reviewer: Fable (read-only). Checkouts: A = `active_inference.worktrees/int9` (integ/int9 ae343ea0), B = `active_inference.worktrees/of1`
(feat/of1-on-furniture, head 8270965e, plus an UNCOMMITTED working tree: PS1 prior swap in `countable_belief.{h,cpp}`,
`persistent_engine.h`, tests). Evidence: tour5 (`room_concept/estimation_scripts/crossing/tour5_p1`, `tour5w_p2`), `tour5.log`,
`ltom_diag_1209.md`. Nothing under `worlds/heldout/` was read. No code was changed, nothing was run on the robot, nothing built.

Marks: **V** = verified by reading the code or the log line; **I** = inferred (mechanism not traced to the end).
File paths are relative to the checkout named; line numbers are those of that checkout on 12-10.

Not covered (ran out of budget, say so rather than imply): `aff_diag_1209.md`, lifecycle §5-6 conformance table,
`countable_merge_explain.h` internals, `beam_ray.h`, `wall_attachment.h`, `volatility.h`, the LTOM agent's store code,
`grid_planner.cpp` body, `countable_support_stager.cpp` (only its header), a systematic `.value()` sweep.

---

## 0. Summary

The engine core (joint Laplace state, channels, once-only class/wall priors, OU predict, CW1 containment) is sound in design and
its two remaining switches are flagged in the header. The problems are at its edges, and they share one shape: **knowledge that
is not a measurement is entered as a Gaussian pseudo-measurement with a hand-set gain, at a point decided by a hard test on the
current estimate.** The short-height hinge was one instance; there are at least four live siblings. The second cluster is
**existence**: three different models (tracker birth streak, ExistenceBelief, class factor; PMB is present but not live) with
constant detection/clutter rates, evaluated at the belief mean, which let a never-measured hood live at p = 0.95 on someone
else's LiDAR returns and be written to long-term memory. The third is **consumers**: they read a diagonal, rescaled covariance,
the controller ignores pose uncertainty altogether, and the agents' own standpoint check still treats every object as hard.

---

## 1. Double counting: siblings of the short-height hinge

### 1.1 CRITICAL (V) — int9 still re-enters the short-height hinge on every update
`A: countable_concept/src/countable_belief.cpp:996-998`: `b->accumulate_short_height(s, Id, bd, /*fixed_precision*/ true, E)` is
unconditional inside the theta-only `accumulate_extra`, and `persistent_engine.h:1497` (`P_ = joint_cov(P_bar, chans_info(),
theta_only)`) absorbs that channel into P at every update. HP1 (enter once) exists only in B (8270965e).
Scenario: any object whose H iterate is below `HeightPlausibleMin` gets 2000 1/m² of fake H information per update; after 20
updates sigma_H is about 5 mm whatever the data said (B's own test measured ratio 19.9 before the fix).
int9 is the branch "about to go to main"; it ships the bug that of1 already proved (NEES 4.19 -> 1.03).
Fix: cherry-pick HP1 into int9 before the merge; then replace HP1's form too (1.2).

### 1.2 IMPORTANT (V) — HP1's "once" is history-dependent, and PS1 records something different from what was entered
`B: countable_belief.cpp:1000` (`if (not b->first_update_done()) ...`) enters the hinge as a two-sided Gaussian only if the deficit
is positive at the first update's iterate. Two objects with the same data in a different order end with different posteriors.
The uncommitted PS1 code (`B: countable_belief.cpp:1596-1626, 1663-1678`) then records the entry from `state_.H < target` at the
mode AFTER the update, while the engine entered it from the deficit at the iterate DURING the update. When the first update
moves H across the target, the record says "no hinge" for an entered hinge (or the reverse) and the next swap subtracts
information that was never added, or leaves 2000 1/m² that should have left. (I: I did not trace `accumulate_short_height`'s
activation point in the working tree.) Also `hp_entry_.base_m != params_.support_base_m` (`:1641`) is exact float inequality:
the swap runs on every tick the readout moves by one ulp, each time subtracting and adding precisions in double on a float state.
Fix (model): the hinge is prior SUPPORT, not information. State the class height prior as what it is, a density truncated (or
with a soft one-sided tail) at the class minimum, and handle it as CW1 containment already is: in the energy at every update,
never absorbed into P. Then there is nothing to enter once, nothing to record and nothing to swap; a base change only moves the
truncation point. Test: synthetic body of true height below, at, above the minimum, with the truth drawn independently of the prior
mean; check NEES and order-invariance (shuffle the frames).

### 1.3 CRITICAL/IMPORTANT (V) — `accumulate_footprint(anchor=false)`: a class-mean pull at 20000 1/m² inside the camera channel
`A: countable_belief.cpp:986-991`, constant `AI2DepthUnobsPrecision = 20000` in every class config. When an extent is seen from
one side, w or h is pulled to the CLASS MEAN with sigma 7 mm. The comment admits it is "counted once while parked through b_cam";
b_cam is redrawn when the view changes (rho < 1), so every new viewpoint re-enters the class mean. `two_sided_along` is decided
from the state estimate (a hard switch on the estimate).
Scenario: a nightstand 8 cm deeper than the class mean, seen face-on from three standpoints: depth converges to the class mean
with sigma well under 1 cm, three times over, and NEES on depth explodes; the obstacle the controller reads is too shallow.
Fix: delete the pull. An unobserved extent is already governed by Sigma_0 (entered once). What is missing is the opposite-sign
evidence: free space behind the object (rays that pass where a deeper box would be) as a likelihood term. Test: face-on views of
a box whose depth is 2 sigma off the class mean; the posterior sigma on depth must stay near the prior's.

### 1.4 IMPORTANT (V) — `accumulate_top`: the same points used twice, with a fitted precision
`A: countable_belief.cpp:986-991`, `AI2TopNoFloatPrecision = 10000`, margin 0.02. The top is pinned to the p97 of the very points
whose SDF residuals are already in the camera channel: within-frame double use, plus two fitted constants.
Fix: the top face is a face of the SDF; if it is unobserved, a censored observation ("no point above z") is the model term,
entered through the visibility likelihood, with the sensor's own range variance.

### 1.5 IMPORTANT (V) — room-axis yaw knowledge stated twice, and the once-flag ignores convergence
`A: countable_belief.cpp:1393-1407` centres the class prior mean of yaw on the room axis; `:1110-1115` adds `accumulate_axis_prior`
(RoomAxisStdDeg = 3) on top at the first update: the same fact twice. And `:1618-1621` sets `axis_prior_added_ = true` on any
camera-measured update even when the engine update was capped, whereas the wall priors got exactly this fix (N2: only when
absorbed). A capped first update loses the axis prior for ever.
Fix: one statement of the axis (in Sigma_0 and the prior mean, or as the relational factor, not both); set the flag from the
engine's own "absorbed" result, as walls do.

### 1.6 IMPORTANT (V, acknowledged in code) — capped update keeps the mean pull, discards the information
`A: common/ai_belief/persistent_engine.h:1533-1574`. On a capped GN the mean has moved under the theta-only channel but P stays
P_bar (+ d dT); the comment at 1569 says the mean is double-pulled on the next update. Together with 1.3/1.4 (large fixed gains
in that channel) this is where the pull is strongest. `if (converged) P += d_last d_lastT` (1574) is an inflation heuristic
on a switch. Fix: make convergence continuous: report the Laplace covariance at the last iterate with the Marquardt damping kept
in it (P = (J + lambda D)^-1 form), which widens smoothly as the solve fails, instead of a two-branch choice.

### 1.7 MINOR (V) — legacy path
`A: countable_belief.cpp:711-738` (params.persistent = false) adds every class anchor each frame. Dead for the live fleet; a test
or a clone that leaves `persistent` off silently gets the pre-engine double counting. Delete or make it refuse to run.

### 1.8 IMPORTANT (V) — be-still gate and u_cam model the same ego-motion smear
`A: countable_fitter.cpp:697-705, comment :1489`: 959 of 1034 bed rows were gated, and the comment itself says the two count the
smear twice. That is a double DIScount: data thrown away and its variance also inflated. See 2.1.

---

## 2. Hidden thresholds, gates, clamps (file:line, replacement)

Live in the fleet unless marked. A = int9.

1. **Be-still gate** (IMPORTANT, V) `countable_fitter.cpp:697-705`: `ai2_still_lin_mps 0.05`, `ai2_still_ang_radps 0.10`,
   `ai2_still_dotd 0.05`, `ai2_moving_update_center_radius 0.35`. Replace by the interaction-matrix motion variance already in
   R (CLAUDE.md's own example); delete the gate. Consequence today: while driving, updates are LiDAR-only (see 4.3).
2. **Truncation gate** (IMPORTANT, V) `countable_fitter.cpp:716`, `ai2_trunc_gate_frac 0.10`: frame weight zero. Replace by the
   censored-extent likelihood (a mask cut by the image border bounds the extent from below; it does not measure it).
3. **Step guard** (IMPORTANT, V) `countable_fitter.cpp:1602-1634`, `MaxStepM 1.0`: snapshot/restore. It is an outlier test with a
   fixed metre bound; the model term is the per-frame innovation likelihood (chi-square of the step under P_bar + R) feeding the
   clutter mixture weight. Note it does not catch slow drift (4.3).
4. **Birth admission** (IMPORTANT, V) `countable_tracker_core.h` `decide_births`: `burst_plaus < birth_admit_plausibility (0.35)`
   refuses; `tracker_birth_frames 8`, `tracker_birth_min_sep_m 0.6`, `tracker_gate_mahalanobis 9`, `tracker_gate_fallback_m 0.5`,
   `tracker_detection_noise_m 0.35`. `build_detections` multiplies five heuristic factors into `birth_evidence`
   (`birth_fusion_gain 6`, `mass_ref 8`, support, unclaimed, world_fraction, quality). Replace by the PMB that already exists in
   `countable_pmb.h` (measured P_D, clutter intensity, birth intensity): births are Bernoulli components with r from the update,
   no streak.
5. **Existence** (IMPORTANT, V):
   - `countable_existence.cpp:76-81` `absence_range_conf = min(1,(2.5/r)^2)`: fitted range law; P(detect | range) belongs in the
     detector envelope, measured once per class, not per agent.
   - `:118-131` out-of-room `Suppress` adds a constant 1.5 and `continue`s.
   - `:191-192` binary `observed` / `view_untrustworthy`; `~:455-460` `coverage = min(1, n/60)`, `admissible` 0/1,
     `if (observed) {e_free = 0; e_interior = 0}`.
   - constant pd 0.85 / pc 0.05 in `solid_delta`.
   - `common/existence_belief/existence_belief.h:104` tanh `saturate`, `:595-628` `clamp(L, +-L_max)` (the lifecycle doc mandates
     this clamp: the doc itself sanctions a clamp; the model term is a forgetting/hazard rate on E, which bounds L by itself),
     `:818-880` `removal_prob 0.12` + `remove_frames 15` debounce.
   Replace the debounce by the decision-theoretic rule (remove when expected loss of keeping > of removing) or simply publish p and
   let consumers price it, which OX1 now does; a node need not die at 0.12.
6. **Singleton inhibition** (IMPORTANT, V) `countable_class_evidence.h ~:140`, `SingletonInhibition = 1.0` in chair/hood/bed:
   subtracts the sum of p_j over ALL siblings with larger Lambda, at any distance. Not a model: with five real chairs the weakest
   loses up to 4 nats for being a chair among chairs. The model term is a cardinality prior per room (Poisson rate per class) and
   mutual exclusion only between hypotheses that claim the same data (which `merge_decide` already computes).
7. **`same_physical_wall`** (MINOR, V, flagged) `persistent_engine.h:366-402`: 3 sigma chi-square gate (9 / 11.83). Model term:
   soft assignment over wall identities (responsibility-weighted prior), as OF1 does for supports.
8. **Wall seed MAP and pi >= 1 short-cut** (CRITICAL in effect, V) `countable_birth_seed.h:616-657`: see 4.1.
9. **Standpoint room-mask guard** (MINOR, V, flagged) `common/standpoint/standpoint_oracle.h:~256`: 95 % outside => mask
   discarded. Needs a room-validity belief from room_concept; until then keep, it is flagged.
10. **Controller sigma inflation** (MINOR, V) `controller_obstacle_tracker.cpp:613-623`: `min(2 k sigma, 0.30 m)`, and k = 0 in
    `controller/etc/config.toml:775`: see 3.2.
11. **Publish dead-bands** (MINOR, V) `countable_scene_graph.cpp:157-165` (3 mm, 5 mrad): rate control, acceptable, but they should
    be relative to sigma (publish when the change exceeds a fraction of the posterior sd), or a consumer sees a stale mean under
    a fresh covariance.
12. **"STABLE"** (MINOR, V) `specificworker.cpp:~1000`: declared from delta-state < eps over K cycles. hood_30 was "STABLE (F=0.0000)"
    with zero measured updates. Stability must require information (trace or log-det of P against Sigma_0), not absence of motion.
13. Numerical guards that are fine as written: `max(1e-300, sum)` and clutter clamp in `point_energy`
    (`countable_belief.cpp:964-975`), the `existence_information.h` clamps, the OF1 mixture guards (each is commented as numerical).

Constants I could not find a model for at all: `detection_alive_max_frames 40`, `matched_frames_before_aging 5`,
`epistemic_cooldown_cycles 200`, `ghost_evidence_gain 0.15`, `lidar_coverage_n0 60`, `plaus_*`, `link_pi_*`, `recall_pi_move`,
`approach_sigma_k 2` (`countable_config.h:38-576`).

---

## 3. Belief vs consumers

### 3.1 IMPORTANT (V) — consumers get a diagonal, rescaled covariance; size sigma on a different scale
`A: countable_scene_graph.cpp:310-360` writes only the diagonal of the 6x6, times `rt_cov_scale`, plus chain variance; vz is
var_H/4 or var_H. `size_std_m` (`:367`) is the raw sqrt of Sigma, unscaled. For a wall-backed object cy and depth are strongly
anti-correlated (the wall pins the back face): the front face, which is what the robot can hit, is far better known than either
marginal says; a face-on view gives the reverse. A consumer adding position and size variances is wrong in both directions.
Fix: publish the quantity consumers need, in the engine's own terms: either the full theta covariance (one 6x6 attribute) or,
better, per-face position variances (four numbers, each J Sigma JT of a face). One scale.

### 3.2 IMPORTANT (V) — the controller ignores pose uncertainty; P(cell blocked) is p times an indicator
OX1 (`controller_obstacle_tracker.cpp:690-699`) prices a footprint at -log(1-p): good, continuous. But
`ObjectSigmaInflationK = 0.0` (`controller/etc/config.toml:775`), so the footprint is the mean box whatever Sigma is; and when on,
it is `max(var_x, var_y)` isotropic, capped at 0.30 m. tour5: hood_30/31 published sigma of 0.75-1.0 m by 2.5-2.6 m; the controller
planned against a sharp box at the MAP.
Fix: the OX1 formula already has the slot: P(cell blocked) = p * P(cell in footprint | exists), with the second factor the
Gaussian mass of the footprint boundary under the face variances (the exact computation OF1 wrote in
`countable_support_mixture.h` `footprint_prob`, reusable as is). Wide sigma then spreads a fixed total risk thinly instead of
walling the room, which removes the need for the 0.30 cap.

### 3.3 IMPORTANT (V) — the agents' own p_stand still treats every object as hard
`A: countable_concept/src/epistemic_planner.cpp:~185-195` builds `boxes` from all graph obstacles and calls
`stand_oracle_.set_world(room_polygon, {}, boxes, *occupied)`. No `ObjectObstacle` / `object_existence_nats` anywhere under
`countable_concept/` or `common/nbv/` (grep). So an offered standpoint inside a p = 0.02 phantom gets p_stand = 0 from the agent
while the controller would accept it at 0.02 nats. "One oracle" is true of the code, not of its inputs.
Also the visibility model: phantoms occlude sightlines as certain opaque boxes in `viewpoint_score`.
Fix: pass `ObjectObstacle{polygon, -log(1-p)}` from `collect_graph_obstacles_identified` (read `obj_exist_prob` there, once, for
everybody); weight occlusion by p.

### 3.4 IMPORTANT (V) — the look gain promises an update that the existence update does not perform
`common/existence_belief/existence_information.h`: I(E;Y) for a binary "mask arrives" outcome with p_detect from the envelope
and p_false = `ExistenceClutterProb`. The update (`countable_existence.cpp`) runs on silhouette pixel counts, LiDAR occupancy
with constant 0.85/0.05, range confidence, frame correlation 0.477 and a tanh saturation. The promised nats and the delivered
nats are different functions of the same look; in particular the LiDAR confirms existence without any look (4.1), which the gain
does not know. And with `useful = [](float){ return 0; }` (`epistemic_planner.cpp`, owner ruling) the shape part of the bid is
zero for every countable: an object with sigma 26 cm (hood_29, 4.4) or 2.5 m (hood_30) asks for nothing once p is near 0 or 1.
Fix: derive the gain from the update's own likelihood (expected KL of the existence step actually coded), log promised vs
delivered per look (`offers.csv` already has the promise), and revisit the "no sigma*" ruling for classes whose pose a consumer
(the controller, per 3.2) does read.

### 3.5 MINOR (I) — hanging objects as floor obstacles
I saw no vertical-band test in the controller's object loop (`controller_obstacle_tracker.cpp:500-700`; only size checks). If so a
hood at z 1.4-2.0 m blocks the floor under it. `identified_obstacle.h` carries z0/z1; the controller should intersect with the
robot's body band. Not verified beyond those lines.

### 3.6 IMPORTANT (V) — LTOM is given a time-average, not a posterior
`specificworker_lifecycle.cpp:131-155` `remember_own_death`: `log_prior = pooled_log_prior(sum, n)`, the time average of published
p. hood_31 died at p = 0.05 and was stored "worth 0.400". See 4.2.

---

## 4. Identity and lifecycle

### 4.1 CRITICAL (V log + code) — hood_30 / hood_31: born at the prior's MAP, 2.27 m from the data, confirmed by someone else's returns
Log: both born from a cloud near (-2.5, 2.2); both seeded at (-0.27, 2.13). Wall hypotheses were near-equal (MAP p 0.38 / 0.34
among e7/e14/e17/e21); published sigma 0.75-1.0 m by 2.5-2.6 m.
Code: `countable_birth_seed.h:616-657`: `if (p >= 1.0f) return birth_on_priors(...)`. Hood has `WallFlushPrior = 1`, so the XP1
placement mixture never runs and the seed snaps to the MAP wall (`wall_seed_viewed` `:217-376`), which normalises the hypotheses:
the alternative "this cloud is on no wall, it is not a hood" is divided out, never reaching birth evidence.
Then hood_30 never received a measured update (FE 0, delta-state 0, U(Sigma) 4.03 m), was declared STABLE, and held p 0.95-0.98
because LiDAR occupancy at the seed (a cabinet stands there) confirms any solid: the occupancy channel is class-agnostic with
constant clutter 0.05 and is evaluated at the belief MEAN, with pose Sigma entering only as surface sigma. hood_31: L 1.97 -> -2.87
in ONE evaluation (silhouette free = 960), removed after 22 s.
They are "2 cm apart" in LTOM because both sit at a deterministic function of the room and the prior, not at data. Recall cannot
match them to anything because nothing is there.
Fixes (model):
 a. Birth evidence = log marginal likelihood of the cloud under the class placement mixture (including "free-standing" and
    "not this class") minus under clutter. No pi = 1: a prior of exactly 1 removes the alternative from the model; use the
    manifest's honest value and let it be 0.98.
 b. The seed is the mixture's posterior, and if it is multi-modal the birth is too (several Bernoulli components with shared
    mass, PMB style), not the MAP mode with the spread stuffed into pos_cov.
 c. Existence likelihood marginalised over the pose posterior (a 2.5 m sigma belief predicts almost nothing about any given
    cell, so occupancy there carries almost no evidence for it: the term falls out as E_q[log-lik], no threshold).
 d. Occupancy already explained by another node's claim or by residual's map has likelihood ratio 1 (explaining away through
    `rc::exclusion`, which the birth side already uses).
 e. A node that has never had a measured update must not be offered to LTOM (CONCEPT_AGENT_LIFECYCLE: HISTORY stage). In model
    terms its memory worth is its posterior p times the information it holds over the class prior (KL(P || Sigma_0)), which is 0.
Synthetic test: a cloud on no wall, in a room with four walls, class with wall prior 0.98; truth = a box that is not the class.
Expected: no birth, or a birth at the cloud with low p; never a birth at a wall away from the cloud.

### 4.2 IMPORTANT (V) — recall 12/17: every miss is something that should not have been stored
Misses: bed_29 (born at (2.51, -0.56)), chair_326, chair_327 (merged into chair_321 at P(one) 0.75, yet stored, worth 0.274),
hood_30, hood_31. Real objects: 12/12. The store policy records merged-away, absence-killed and never-measured instances, and
LTOM is grow-only (`ltom_diag_1209.md`).
Fix: a merge is a statement that the dead node was the SAME object: its memory entry is the survivor's, so the death must
carry "merged into X" and LTOM must fuse, not add. An absence death carries p_final (3.6), and LTOM needs its own existence
update on entries (a recall failure at high P(detect) is evidence against the entry: the Beta permanence branch
`feat/ltom-permanence` is the place). The 12/17 figure should be reported as 12/12 recall plus 5 false memories: two different
errors with different fixes.

### 4.3 IMPORTANT (V log, I cause) — a real chair walks 1.4 m and is merged into its neighbour
tour5w pass 2: chair_321 resurrected at (-1.36, -2.05), drifted to (-1.73, -3.38); chair_328 born at (-1.38, -2.16) (the real one
again); then "MERGE chair_321 into chair_322 (P(one) 0.88)". Probable mechanism: camera gated while driving (2.1), LiDAR-only
updates with beam association to the nearest surface, each step below `MaxStepM`; the OU predict has no mean reversion
(`persistent_engine.h:2138`, flagged) so nothing pulls back. One real chair lost, one duplicate born, one false memory.
Fix: remove the be-still gate (2.1) so the camera keeps identity; make LiDAR association probabilistic over the neighbouring
claims (a beam that a sibling's belief explains better is the sibling's); merge decision should require that the pair was never
co-observed as two (two simultaneous masks in one frame is near-decisive evidence for two; a time-series of one belief sliding
onto another is not evidence for one).
I could not confirm the mechanism: there are no per-object ai2 CSVs for tour5. Turn `log_ai2_csv` on for the next tour.

### 4.4 IMPORTANT (V log, I cause) — hood_29's sigma grows 3 -> 26 cm in 4.5 s unobserved
Log 1796867568.7-573.1, sigma_x 3.0 -> 26 cm, sigma_z 1.6 -> 19 cm. Manifest: move_rate 0.000196/day, scale 0.05 m (q0 about 6e-13).
`persistent_engine.h:2050-2105` `learn_volatility`: Q = (n0 q0 + S)/(n0 + n) with n0 = 1/sigma_omega^2 = 0.25 pseudo-observations
(`AI2VolatilitySigma = 2.0`): one surprising step outweighs the class prior four to one; an unobserved DOF receives the full
slab variance under "moved"; the learnt Q is then applied at every predict while unobserved, without decaying toward q0.
And `countable_belief.cpp:1346-1378` gives (H, w, h) a jump variance equal to the class size prior ("a different instance in
the slot"): size acquires process noise.
Fix: the hyperprior on volatility is the class's permanence (a hood: n0 in the thousands, not 0.25); the "moved" verdict should
be a posterior probability mixing the two predicts (moment-matched), not a learnt constant Q; "a different instance" is an
identity hypothesis that belongs in the existence/association layer, not as size diffusion of this instance.

### 4.5 IMPORTANT (V) — recall and association compare a cloud centroid with a body centre
`countable_tracker_core.h` `choose_recall(c, detection_noise_m, ...)`: centroid of visible surface points vs remembered box centre
at isotropic 0.35 m. The centroid is biased toward the camera by up to half the depth (1 m for a bed) and the bias changes sign
with the side of approach. Fix: compare in measurement space: likelihood of the cloud under the remembered belief's rendered
surface (the engine's own point energy, `mean_energy` vs `mean_energy_no_box`, already exists) with the remembered Sigma.

### 4.6 MINOR (V) — first-update flag set only on convergence (`persistent_engine.h:1680`)
Correct for not losing the prior, but a belief whose first updates are all capped keeps re-entering the first-update path
(four-face resolve, seed logic). Count it; if a node needs more than a few, that is itself evidence against the birth.

---

## 5. The published `free_energy`

Facts (V): written at `countable_scene_graph.cpp:180`; computed at `countable_fitter.cpp:1845` as
`mean_energy(frame.points, state, R)`: mean per-point negative log mixture likelihood of the CAMERA points at the posterior mean,
for the last accepted camera frame; held on gated / LiDAR-only / rejected cycles (`:1405, 1515, 1631, 1690`); 0 before the first
camera update. No C++ code reads `free_energy_att` anywhere (grep over both checkouts: writers in 11 scene-graph files, one
dashboard plot by name). Internally `fe_baseline` / `fe_surprise` are maintained (`:1849-1858`) and copied to diagnostics
(`specificworker.cpp:896-897`); I found no decision reading them. `plaus_fe_ref/scale` are still plumbed but the `fit_ok` term was
dropped (`countable_belief.cpp:2092`). So today **no decision uses it**; the only behavioural use of the number is the "STABLE"
print. `fe_total.csv` sums it over nodes.

Is it the right quantity for a global monitor? No, for four reasons:
1. It is an accuracy term only (no complexity): a belief that explains its points by drifting anywhere scores well.
2. Per-point mean: a 40-point glimpse and a 4000-point view weigh the same; the sum over objects adds incomparable intensive
   quantities and moves with the object COUNT (a phantom birth changes the total by its own mean, a held value from minutes ago).
3. Camera only; LiDAR beams, wall priors, containment, existence, births and deaths contribute nothing. hood_30 contributed
   exactly 0 for its whole life: the worst belief in the room was the monitor's best.
4. It is a density in metres^-3 units through R: not comparable across classes with different sigma_base.

What to publish instead (all quantities the engine already has at the mode):
- per update, per object, in nats: F = J(x*) + 1/2 log det(P_bar) - 1/2 log det(P) (Laplace: accuracy + complexity), with J the
  full objective over ALL channels including the prior term (x* - x_bar)T P_bar^-1 (x* - x_bar). `half_logdet_theta` exists (guard
  its NaN on a non-positive pivot).
- plus the discrete parts: existence surprise -log P(y_t | history) from the existence step, and birth/death/merge as model
  changes with their log evidence.
- a global monitor is then the SUM (extensive, in nats per second of sensor data), and its useful derivative is the per-look
  predictive surprise versus the surprise the look gain predicted (promise vs delivery, 3.4).
- objects with no update in the window should contribute their expected surprise (entropy of the predictive), not a held value
  or 0: that is what makes an unobserved 2.5 m sigma belief visible to the monitor.
Keep the per-point mean as a named diagnostic (`fit_nll_per_point`), not under the name `free_energy`.

---

## 6. Numerical robustness

- MINOR (V) `common/ai_belief/recursive_laplace.h`: `Sigma.inverse()` in float, no finite or symmetry check (legacy path).
- MINOR (V) `persistent_engine.h` `half_logdet_theta` returns NaN on a non-positive pivot; any new consumer (section 5) must check.
- MINOR (V) `countable_belief.cpp:1537` / `persistent_engine.h:1781`: `set_proportions` through `const_cast`; safe single-threaded
  only. One more reason no worker thread should touch a belief.
- MINOR (V) `first_update_cov_info` PSD projection and the `kept_move` fallback silently repair an indefinite matrix; count and
  log each repair, they are symptoms (usually of 1.3/1.4's huge gains next to weak data: condition number about 1e7 in float).
- IMPORTANT (V, of1 working tree) `enter_height_prior` subtracts precisions (`lam_g - old.lam_g - old.lam_h`); the second
  `add_theta_information` call's result is ignored (`:1617`), and on a `false` from the first the function returns with the engine
  untouched but the staged base already changed in `params_`: prior and span disagree until the next swap.
- Float state / double solve: theta is stored as float and round-tripped each cycle (`state_ = from_vec(th.cast<float>())`); with
  the 3 mm publish dead-band that is harmless, but the exact `!=` on float bases (1.2) is not.
- Build flags (V): `countable_concept/src/CMakeLists.txt:51` and tests correctly avoid `-march=native` / `EIGEN_MAX_ALIGN_BYTES`.
- Optionals: every `get_transformation_matrix` I read in `graph_obstacles.h` and the controller tracker is checked. Not swept
  fleet-wide.

---

## 7. OF1 (on-furniture support), branch B

What is right (V): the support posterior is a READOUT of cumulative beliefs, not a recursion (`countable_support_mixture.h`
`readout`), with the reason stated; the 1/A Occam term; a truncated own-height likelihood instead of a cut; prior-only base for
the class factor (I2) and for birth; `step()` kept but unwired. This is the best-argued module in the engine and its
`footprint_prob` should be reused by the controller (3.2).

### 7.1 IMPORTANT (V) — the moment-matched base is a base no hypothesis wants
`moment_match` collapses {floor 0, table 0.75} at r = 0.5/0.5 to b = 0.375, var 0.14, and `VerticalSpan::z0` uses that mean as THE
underside: SDF, silhouette, beam part, published RT z all describe a cup whose bottom is 37 cm up in the air under a table top.
The team found the same flaw for the standoff ("midway pose wanted by no hypothesis", progress.md Task 9 ruling) and parked
per-hypothesis offers; the engine has the identical problem and case 3 (+24.6 sigma) is its symptom, which PS1's prior swap
treats after the fact.
Fix (model): keep one engine per support hypothesis with non-negligible r (two or three Gaussians: a multiple-model filter), each
with its own base, hinge point and height prior entered once and never swapped; r_k is then updated by each engine's own
evidence (which replaces the separate height likelihood, removing the "data-only H" extraction), and the published belief is the
mixture (or its MAP component with r stated). Cost is 2-3 small solves for the few resting objects. This removes PS1, the float
equality, and the standoff problem in one move.

### 7.2 IMPORTANT (V) — prior entered once at a prior-only base, then swapped (PS1, uncommitted)
See 1.2 and 6. In addition the hinge after a swap is "decided at the mean without it" (`th(kH) < target`): a hard switch on the
estimate that flips as b moves through H - min; near the boundary successive ticks add and remove 2000 1/m².

### 7.3 MINOR (V) — smaller items
- `footprint_prob` drops the cross-covariance in the support frame (stated in the comment); fine for axis-aligned sigma, biased
  for a diagonal elongated belief near a corner. A 2-D Gauss-Hermite 5x5 would be exact enough.
- Support candidates are found by node-name prefix (`<class>_`); with given names (`names` claims) arriving, class must come
  from `object_subtype`, not the name.
- `plaus_height_min` default 1.20 must be hand-set near 0 for small resting classes (progress.md note): a default that is wrong
  for a whole kind of class should not be a default; make the manifest key mandatory for rests_on.
- `on_class_prior / n_c` splits equally over instances regardless of area; "on some table" should split by top area (uniform
  contact point over the union), which the 1/A term then cancels correctly.
- The published height sigma ruling (own-height marginal; readers over-state top variance by -2cov(b,h)) is another instance of
  3.1: publish what the reader needs (top variance) rather than two marginals to be summed.

---

## 8. Architecture and testability

1. IMPORTANT — three existence models. The PMB in `countable_pmb.h` is the principled one and is off (`BirthModel = "base"`).
   Decide: either make PMB the single birth-and-existence model and delete the streak plus the multiplicative `birth_evidence`,
   or delete the PMB. Two half-live models is the worst state.
2. IMPORTANT — the config is the model. `countable_config.h` carries about 150 live constants; several replicate per class with
   identical values (20000, 10000, 2000). Every gain that multiplies an information matrix should be derivable from a sensor
   variance or a manifest prior, and the config loader should refuse a key that has no such derivation recorded.
3. IMPORTANT — acceptance tests. Many fixes are pinned by replays of recorded runs (goldens "unchanged"). A golden proves no
   change, not correctness. The tests that caught real errors here are the synthetic NEES ones (of1 1b, short_height_once). Add
   NEES/NIS tests per channel with truth drawn off the prior mean: one-sided depth (1.3), top (1.4), yaw near a room axis (1.5),
   volatility unobserved (4.4), birth off-wall (4.1).
4. MINOR — comments that contradict code: CLAUDE.md now says the ts == 0 cache is mutex-guarded, `graph_obstacles.h` still says
   "the InnerEigenAPI ts==0 cache is unlocked" (twice); `specificworker.cpp:1000` prints "STABLE (F=...)" for a number that is not
   F; `countable_fitter.cpp:1843` calls the per-point mean "the TRUE free energy".
5. MINOR — dead or half-dead: legacy `accumulate_extra`, `accumulate_no_cross`, `plaus_fe_*`, `support::step`, `fe_baseline`
   /`fe_surprise` (maintained, unread).
6. MINOR — observability: no per-object update log was on in tour5, so 4.3 and 4.4 stay inferred. Make the ai2 CSV default-on at
   a low rate for tours (CLAUDE memory: "instrument to per-run files").

---

## 9. Suggested order

1. Cherry-pick HP1 into int9 before it reaches main (1.1). One commit, already tested.
2. Birth of wall-flush classes: no pi = 1, cloud-vs-wall evidence into birth (4.1 a, b) + never store an unmeasured node (4.1 e).
   This removes hood_30/31 and most false memories.
3. Remove the footprint class-mean pull and the top pin (1.3, 1.4), with the NEES tests.
4. Existence marginalised over pose + explained-away occupancy (4.1 c, d); pass p into the agents' own oracle (3.3).
5. Merge/death records to LTOM carry the survivor and p_final (4.2, 3.6).
6. Volatility hyperprior from permanence (4.4).
7. OF1: per-hypothesis engines instead of the prior swap (7.1) before merging PS1.
8. Free-energy publication (5) once 1-4 are in, since they change what it would report.
