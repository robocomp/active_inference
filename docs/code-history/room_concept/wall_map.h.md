# Code comment history: `room_concept/src/wall_map.h`

Historical comments removed verbatim from `room_concept/src/wall_map.h` (base commit `b56383ace917`).

## `File header`

Original line 2:

```cpp
 *  wall_map.h — the room as a CLOSED POLYGON MODEL: a cyclic order of wall landmarks, refined by
 *  evidence and changed only by splice JUMPS (model-first redesign, 2026-08-31).
```

Original line 5:

```cpp
 *  WHAT THE MODEL IS
 *  -----------------
 *  Not a bag of walls. The state is an ordered CCW cycle of wall landmarks — Hesse lines
 *  n(φ)·p = d, the 2-D analogue of S-Graphs+ plane landmarks (Bavle et al., arXiv 2212.11770) —
 *  whose consecutive intersections ARE the polygon. Closure, contiguity and simplicity are
 *  properties of the state space, not tests applied afterwards. The first version kept a free wall
 *  set and derived the polygon from adjacency votes; live it grew hundreds of junk landmarks,
 *  because a free-floating wall costs nothing and the structural constraints never pushed back on
 *  the evidence. Here there is nowhere to put junk: every wall is an edge of the room.
```

Original line 15:

```cpp
 *  INITIALISATION IS A PRIOR ON SHAPE AND SIZE
 *  -------------------------------------------
 *  The first scan's oriented bounding box seeds a RECTANGLE (initialize_rect): four walls, cyclic
 *  order, θ₀ from the box. rect_prior_sigma_* is that prior's strength — strong enough to anchor
 *  the yaw from frame 1 (with nothing absolute, odometry yaw drift re-bred rotated copies of every
 *  wall: the hairball), weak enough that the data moves every side.
```

Original line 22:

```cpp
 *  EVIDENCE, LIKELIHOOD, PRIOR — as in every concept agent
 *  ------------------------------------------------------
 *  Segments (wall_segmenter) associate to the model's edges by a Mahalanobis test on (φ, d) that
 *  includes segment noise, edge uncertainty, pose uncertainty and a model-error term (map_sigma —
 *  the corner detector's lesson: without it a converged edge refuses its own re-observations and
 *  twins are born). Associated points become the solver's wall factors; the hierarchical Manhattan
 *  prior (θ₀ + per-edge class) constrains angles softly — a chamfer keeps k = −1 and no factor.
```

Original line 30:

```cpp
 *  STRUCTURE CHANGES ARE JUMPS, NOT BIRTHS
 *  ---------------------------------------
 *  Unexplained segments accumulate as CANDIDATES; a candidate that earns a decisive ΔF (clutter
 *  comparison + Occam + class cost, > birth_nats, seen from ≥2 poses) proposes a SPLICE:
 *    - notch/extension on a host edge E: [E, jog, C, jog, E] (E appears twice; the room grows an
 *      alcove, gains the second SPACE seen through a wide opening, or loses a pillar-sized bite);
 *    - corner cut with a neighbour: [E, jog, C, N] or [P, C, jog, E] — how an OBB rectangle becomes
 *      the L-shaped truth — and obliquely without the jog: [E, C, N] (a chamfer, k = −1).
 *  A variant commits only if the resulting cycle builds a simple CCW polygon. No valid splice ⇒ no
 *  change, counted in splice_rejected — a refusal must never be mistaken for "never asked".
```

Original line 41:

```cpp
 *  THE STEP-BACK OPERATOR (existence, per extent bin)
 *  --------------------------------------------------
 *  Every beam crossing an edge's extent testifies about the BIN it crossed: ON supports, BEYOND
 *  refutes (×P(detect)), SHORT is occlusion and holds. Dead end bins shrink the extent; an edge
 *  whose testable span is gone dies at −birth_nats — symmetric with birth, never a timer — and is
 *  spliced OUT, the cycle healing by collapsing parallel neighbours. (Whole-wall odds once killed a
 *  real wall that had merely lost a stretch: the residual layer's per-bin lesson, one level up.)
```

Original line 49:

```cpp
 *  `information` is the carried (φ, d) precision the solver applies as a prior each solve. It grows
 *  only when a window slot is DROPPED (gn::absorb_wall_observations) — the live window's factors
 *  already enter the solve, so carrying them too would count them twice.
```

## `Params::gauge_on_theta0`

Original line 72:

```cpp
        // ── MODEL error of an edge estimate between VIEWS (multi-ring spread, band mixing heights,
        // residual calibration). Without it the innovation holds only white noise, and once an edge's
        // carried precision reaches millimetres every re-observation fails the gate (measured live:
        // 490 walls from six, all twins). The corner detector's map_sigma lesson. Enters association,
        // candidate matching and the merge — never the solver factors.
        // Hold the map frame's absolute orientation to the reference θ₀ was born with, at gauge
        // precision, instead of damping θ₀ toward its own current value.
        // ⚠ DEFAULT OFF: MEASURED WORSE, 2026-09-18. The reasoning was sound — absolute orientation
        // is a null direction of every data term, the slot-0 pin is dropped at the first window
        // slide, and the gauge never enters marginalize_oldest — but the bench refuted the cure on a
        // 48 m driven tour with clean odometry: IoU 0.988 -> 0.611 and pose rmse 0.015 -> 1.097 m.
        // Welding θ₀ to a reference derived from ONE first scan forces every later pose to agree
        // with that scan's error, and the boundary prior (which already constrains slot 0) fights
        // it. Keeping both anchors was worse still: IoU 0.000. Kept as an A/B switch, not a fix.
        // The negative result matters on its own: an unanchored gauge is NOT sufficient to make the
        // map spin, because this bench has no rotational anchor either and sits at 0.988.
```

## `Params::span_kill_respects_support`

Original line 89:

```cpp
        // ── LINE-TO-LINE WALL FACTOR (S-Graphs+ Eq. 6 in 2-D) ───────────────────────────────────
        // On: one residual per (slot, wall) carrying the segment fit's own information, instead of a
        // per-point sum divided by the slot's point count. The per-point form was measured to carry
        // 1/5000 of the returns' physical information (the publish path's own k rescale says so), so
        // the scan could never out-vote the 2 deg Manhattan prior.
        // ── ABSORB: SCHUR-COMPLEMENT THE POSE INSTEAD OF ASSUMING IT KNOWN ──────────────────────
        // absorb_wall_observations kept the 2x2 wall block of the dropped slot's Hessian, which
        // treats that slot's POSE as exact. The header called the exact Schur complement "the
        // planned follow-up (it can only LOOSEN these numbers)" — and loosening is precisely what
        // is needed: while the robot moves the pose is NOT known, so every window slide wrote a
        // pose error into the wall at full confidence, and `information` only ever grows. The wall
        // hardens around a wrong value, the association gate shuts against it permanently, and it
        // starves until existence kills it. Measured 2026-09-18: association runs at 100% for a
        // third of a run, collapses to 0% and NEVER recovers; the published rectangle ends up a
        // TRIANGLE with the robot outside it. A nearly-parked run survives because it slides rarely
        // and hardens while the pose is genuinely good.
        // Keep a wall's class PARTNER (the opposite side of the same width) as a solver variable
        // even when nothing associated to it this window — see the comment at make_layout.
        // Stop `information` (the association gate's currency) accumulating. Diagnostic A/B.
        // Add a fused twin candidate's information to the wall (the long-standing behaviour).
        // OFF mixes currencies less but starves a notched room's wall — see the note at the call.
        // A wall whose testable span falls below 2 bins is killed outright. ON spares one whose
        // surviving bins still hold POSITIVE evidence — see the note at update_existence.
        // ⚠ DEFAULT OFF after a LIVE REGRESSION, 2026-09-19. Sparing a short wall from the span
        // kill let a near-parallel pair survive in the cycle; their intersection ran away and the
        // published layout became a 3-vertex polygon with a corner at (-11752, -14336) m and a
        // corner sigma of 441051 — nothing renders. The span kill was, among other things, the
        // thing that removed walls before they could form a degenerate corner. Fixing it needs the
        // near-parallel case handled on its own terms (a corner whose sigma diverges is not a
        // corner), not merely the kill relaxed.
```

## `Params::common_mode_gate`

Original line 122:

```cpp
        // ── SATURATE THE CARRIED WALL INFORMATION ───────────────────────────────────────────────
        // `information` accumulates one conditional block per absorbed slot and never decays, so a
        // wall re-observed at 10-20 Hz from nearly one pose is credited with N INDEPENDENT looks and
        // its sigma collapses as 1/sqrt(N). The association gate divides by that sigma, so the gate
        // RATCHETS SHUT over a run while the pose error does not shrink — measured 2026-09-18:
        // carried sigma_d 0.50 -> 0.087 m by the decile where association went 100% -> 0% and never
        // recovered, with the published rectangle decaying to a triangle. Suppressing the
        // accumulation entirely (no_gate_ratchet) gives 100% association and ZERO births on both
        // recordings — a merely-wider gate would have RAISED births — but leaves the corner sigma
        // pinned at the birth prior so nothing is ever publishable.
        // The honest statement is that a wall's observations share a common mode (its own flatness,
        // range bias, registration) which no number of looks averages away, so in covariance form
        //     Sigma_carried = Lambda_accum^-1 + diag(sigma_sat_phi^2, sigma_sat_d^2)
        // and the information saturates at the common mode instead of diverging. Same Woodbury
        // argument CLAUDE.md prescribes for correlated points, applied ACROSS frames rather than
        // within one. 0 = off (the raw accumulation).
        // Test each segment against the residual AFTER the shared pose error the OTHER segments
        // agree on (leave-one-out), instead of against a gate inflated to cover that error. See the
        // block at the association site in wall_map.cpp.
```

## `Params::cmode_prior_sigma_xy`

Original line 142:

```cpp
        // Weak prior on the shared correction, present only to keep the 3x3 invertible in directions
        // the scan cannot observe. NOT the pose covariance — see the note at the estimator.
```

## `Params::death_floor`

Original line 149:

```cpp
        // Refuse an existence death that would take the cycle below a rectangle — the same floor
        // try_down_jumps already asserts ("never below the rectangle") and which the existence
        // channel bypassed entirely.
```

## `Params::absorb_schur`

Original line 153:

```cpp
        // ⚠ DEFAULT OFF: MEASURED WORSE, 2026-09-18, on the synthetic driven tour — IoU 0.987 ->
        // 0.886, pose rmse 0.015 -> 0.262 m, map-frame rotation 1.80 -> 7.37 deg. The reasoning is
        // sound (absorb keeps the wall block of the dropped slot's Hessian, which treats that slot's
        // POSE as exact, and the header has always named the exact Schur complement as the planned
        // follow-up) and on the real recordings it lifts association 71% -> 87%. But it also removes
        // carried information the CORNER SIGMA reads, so the layout stops being publishable, and on
        // the tour it costs pose accuracy outright. Kept as an A/B switch, not a default.
```

## `Params::scan_timing_sigma_s`

Original line 162:

```cpp
        // The COMMON MODE a segment's returns share — range bias, the wall's own flatness,
        // registration — which no amount of points can average away. Added to the fit covariance, it
        // is what stops sigma collapsing as 1/sqrt(N) and keeps the association gate open; it is the
        // Woodbury common-mode term CLAUDE.md prescribes for correlated points, not a sigma floor
        // bolted on afterwards. Independent per-point noise still dominates for SHORT segments,
        // which is the behaviour we want: a small gather stays uncertain.
        // A SCAN IS NOT INSTANTANEOUS, AND THE GATE MUST KNOW. The association test compares a
        // segment with a wall under the segment's fit covariance, the wall's carried covariance, the
        // pose covariance and sys_cov. None of those grows when the robot TURNS — yet the scan is
        // stamped with one pose while the sweep happens over a finite interval, so the heading that
        // relates them is uncertain by ~omega*sigma_t. Measured live: association falls 73.8% when
        // stationary to ~14% at 20-45 deg/s, and at this room's p99 of 275 deg/s a 50 ms mismatch is
        // 13.75 deg. This is the covariate-driven precision CLAUDE.md asks for instead of a gate:
        // the term vanishes when still and opens exactly as fast as the robot turns.
        // ⚠ DEFAULT 0 (INERT): MEASURED, NO BENEFIT. On the 293 s recording it moved association
        // 89% -> 90% but took births from 102 to 348 — opening the gate admits more marginal
        // matches AND lets more segments reach the candidate stage. The reasoning stands and the
        // term is kept for a future attempt; it is simply not what is wrong. Set >0 to re-enable.
```

## `Params::corner_model_sigma`

Original line 204:

```cpp
        // ── The corner's IRREDUCIBLE error, the part more looking cannot remove ─────────────────
        // intersect_walls propagates only the two walls' STATISTICAL uncertainty, which averages
        // down with the returns behind them — so a well-seen corner's σ slides toward zero. The
        // truth does not follow it down. Measured against the MatterportLayout ground truth (594
        // rooms, 4350 Hungarian-matched corners): the true error is FLAT at ~2 cm across every σ
        // band, so a corner claiming 1 cm is no more accurate than one claiming 5 cm, and only
        // 59.8% of the tightest band fell within 2σ where ~90% should. What is left when the
        // statistics are exhausted is systematic — grid resolution, returns landing inside the
        // surface, a small pose bias — and it biases a wall the same way on every look.
        //     σ_eff² = σ_statistical² + corner_model_sigma²
        // Irrelevant where the corner is poorly seen (0.5 m does not notice 2 cm) and decisive
        // where it was overclaiming. Measured floor 0.019 m against a harness sensor of 0.020 m per
        // return; ⚠ RE-MEASURE IT on real data (MP3D-FPE) rather than carrying this value over.
        // Coverage on those 594 rooms, ≤1σ/≤2σ/≤3σ:
        //     0.000 m   46.7% / 70.5% / 81.2%      publishable 89.0%
        //     0.020 m   64.9% / 85.3% / 91.1%      publishable 88.4%   ← honest at almost no cost
        //     0.030 m   74.8% / 89.6% / 94.0%      publishable 87.1%
        // Not a threshold: a variance term in the generative model, the same role base_sigma plays
        // in CornerDetector, which this channel simply never had.
```

## `Params::rect_prior_sigma_d`

Original line 224:

```cpp
        // ── Model-first initialisation: the OBB rectangle prior on shape and size ────────────────
        // HONEST about what an OBB knows: on a non-convex cloud (an L) PCA tilts the box by 15-20°,
        // and a 5° prior then REFUSED the true walls' segments at the gate — the sides never rotated
        // onto the truth and the real walls were spliced in as extra edges instead (harness-caught).
```

## `Params::replace_code_edges`

Original line 246:

```cpp
        // ── ORDER-QUANTIZED GROWTH (user design 2026-09-01), PRICED BY CODE LENGTH (2026-09-02) ──
        // The map starts as the minimal Manhattan polygon (the rectangle) and grows in EVEN order
        // jumps (+2 corner-cut/direct, +4 notch/spur-wrap). Each jump pays the DESCRIPTION LENGTH
        // of the lines it names (Rissanen 1978, two-part code; the model-complexity term of
        // Floor-SP): a Manhattan edge costs ln(4) for its class plus ln(2·sensor_range / cell) for
        // its offset at the resolution the data are encoded at (the grid cell) — 7.3 nats at 15 m
        // and 8 cm, i.e. 14.6 per +2 edges where the bench had settled on a hand-tuned 15. An
        // off-class edge (an odd, chamfer jump) also names its angle at the same resolution,
        // ln(2π·sensor_range / cell), instead of ln 4. The jump is accepted only when the evidence
        // it NEWLY EXPLAINS over the region where the two polygons disagree (jump_delta_nats)
        // exceeds that length. See WallMap::edge_code_nats(). What the code length cannot derive
        // is how many NEW lines a move names: a replacement swaps one line for another (1, the
        // noise floor the free version lacked: measured 0.865 → 0.460 with 0); a spur wrap names
        // its tip cap and its mirror (2; the mirror's offset is the wall thickness). ⚠ structural
        // counts, swept on the bench.
```

## `Params::enable_level2`

Original line 263:

```cpp
        // ── LEVEL 2 — the RESIDUAL PASS (user design 2026-09-02). The coarse cycle above estimates
        // the room's main lines and lawfully leaves small features whole: a pillar on a wall, an
        // alcove. On the PUBLISHED COPY only (never in the live map — level 1 stays soft and local),
        // the residual zones — connected matter INSIDE the polygon, connected free space OUTSIDE
        // it, each attached to one edge — propose a rectangular step of that edge, priced by the
        // code length of the edges it adds and paid by the same grid evidence as a level-1 jump.
        // Recomputed at every publish, so a level-1 correction simply moves the zones under it.
```

## `Params::level2_fit`

Original line 271:

```cpp
        // The cluster's cell bounding box only LOCATES the feature; its three degrees of freedom —
        // the two ends along the wall and the depth — are then fitted to the returns themselves.
        // For an axis-aligned step the three decouple into three one-dimensional robust fits (the
        // median of the returns owned by each of the three faces), so no joint optimisation is
        // needed. Without this the rectangle is quantised to the 8 cm cell and padded half a cell
        // beyond it: measured, a 0.60 x 0.38 m pillar came out 0.88 x 0.53.
```

## `Params::level2_min_m`

Original line 278:

```cpp
        // The smallest feature level 2 will keep, in METRES rather than cells. It used to be two
        // cells (16 cm) applied AFTER the fit, which threw away every spur the fit had just measured
        // correctly at 10-16 cm — the population test found 2 spurs in 100. The floor is physical:
        // nothing thinner than the thinnest wall the model represents.
```

## `Params::level2_clear_cells`

Original line 283:

```cpp
        // How far a residual cell must lie from every published edge before it counts. Measured at
        // 1.0 and 1.5 cells: 1.0 lets more of a shallow feature through but also lets a clean wall's
        // own surface noise form clusters — three synthetic rooms grew spurious steps (notch
        // Hausdorff 0.020 -> 0.141 m). 1.5 stands; the size floor above is what unlocked the small
        // features, not the clearance.
```

## `Params::forward_referee`

Original line 289:

```cpp
        // ── FORWARD-MODEL REFEREE (Thrun 2003, "Learning occupancy grid maps with forward sensor
        // models"; built 2026-09-03 as a REFEREE, deciding nothing yet). Every stored beam is
        // scored against a polygon by the likelihood of its measured range given the range the
        // polygon predicts along its ray (first edge hit): a mixture of a hit near the prediction,
        // an unexpected short return, and a random return. Every judge site logs, next to its own
        // verdict, the Δ log-likelihood the forward model assigns the same trial; the bench scores
        // both against the truth. ⚠ mixture weights and σ are the model's parameters — to be
        // LEARNED by EM from the robot's own data, as in the paper; hand values until then.
// store beams (cheap: ~20 B each)
// ALSO score every judged decision (minutes per seed under churn)
```

## `Params::beam_store_max`

Original line 302:

```cpp
// ring: ~1100 frames × 720 rays on the bench
        // Standing structure pays RENT: a down-jump is accepted when the evidence AGAINST removal
        // (grid delta plus the removed walls' net existence-bin nats) is smaller than the code
        // length it refunds — Occam pushes the polygon down through evidence-neutral structure (a
        // pocket over unobserved space). The two-part code refunds the FULL length (1.0); a
        // fraction below 1 is a switching cost — the [keep·cost, cost] hysteresis band that once
        // stopped commit/death flapping (~1000 cycles per run in the pre-existence-bin era). It
        // measured INERT on the bench at 0.5 / 0.7 / 0.85 / 1.0 (2026-09-02), so the principled
        // value stands; lower it only against measured flapping.
```

## `Params::adopt_surrender_nats`

Original line 312:

```cpp
        // SURRENDER RULE INSIDE ADOPTION (user design 2026-09-01): a wall backed by OBSERVED
        // existence support (bins above the birth seed) may not be dropped by a contour adoption
        // for free. This is a VETO, not a price — a global trade cannot protect a small structure
        // inside a big-gain adoption (measured: a 26-bin wrapped face ≈ 120 nats against
        // thousands of area nats). ⚠ threshold ≈ two fully-observed bins.
```

## `Params::splice_surrender`

Original line 318:

```cpp
        // A splice pays the code length of the lines it names. It does NOT yet pay for the
        // observed existence support it ERASES when its new cycle drops a wall the old one held —
        // the term the re-derivation judge has carried since 2026-09-03. Measured consequence:
        // on the apartamento a +2 splice bought 217 free cells for 866 nats and swallowed 61
        // matter cells of the flat's long partition for 237, and the partition was three metres
        // shorter for ever after. See WallMap::try_splice.
        // MEASURED HARMFUL, default OFF: charging a splice the full existence evidence of a wall
        // its new cycle drops makes legitimate REPLACEMENTS unaffordable — a replacement erases the
        // wall it replaces by construction, and the line-proximity test that lets the re-derivation
        // judge recognise "the new cycle still holds this line" is too tight for a splice that
        // rebuilds the line a little further out. Paired on 7 random rooms: IoU 0.957 -> 0.819 with
        // polygons that no longer close at all. Kept because the ASYMMETRY is real and worth
        // revisiting with a looser held-test; the term itself, as written, is not affordable.
// FIX-S: a jump pays the existence support it erases (model term; was off)
        // Charge the re-derivation for support on the EXTENT it drops, not only for lines it makes
        // vanish entirely. MEASURED HARMFUL, default OFF, and it is the third result of this exact
        // shape: room 32 falls 0.954 -> 0.349, because a corrective cycle necessarily throws away a
        // great deal of wrongly-placed support and charging full price for it makes the correction
        // unaffordable. The observation behind it is still true — a cycle that keeps one metre of a
        // four-metre partition passes the line test cleanly, which is how the flat lost three metres
        // of its dividing wall at no charge — but the price cannot be levied on the erased stretch
        // alone. What is missing is the distinction between support dropped because the wall was in
        // the WRONG PLACE and support dropped because the wall is simply gone, and neither the line
        // test nor the extent test can tell those apart.
```

## `Params::adopt_judge`

Original line 343:

```cpp
        // ADOPTION JUDGE (measured 2026-09-03, IoU seed 7/1001/424242): 0 = grid-IoU margin 0.02 +
        // health waiver + surrender veto (the incumbent, 0.951/0.969/0.943); 1 = the one energy
        // (grid + support in − surrender − code length, 0.926/0.969/0.918). adopt_repair splices
        // self-crossings out of the re-derived cycle before judging it: 0.936/0.928/0.582 under the
        // incumbent, 0.940/0.793/0.919 under the energy. Both agree BETTER with the single-step
        // truth (does this step raise IoU?) and produce WORSE maps: a repaired or +0.01 cycle that
        // creates thinly supported walls is adopted, they die, the cycle flaps. The margin and the
        // veto are hysteresis; a self-crossing is a symptom of a wrong contour, not a defect to
        // patch. Kept switchable for the bench (WS_ADOPT_JUDGE, WS_ADOPT_REPAIR).
        // 2 = adopt ANY closed cycle (bench only: what the free-space contour itself contains,
        // with no judge in the way — the batch-at-saturation experiment).
        //
        // RE-MEASURED 2026-09-04 on the full 50 random rooms, paired, and the 3-seed reading above
        // was hiding the shape of it. Mean IoU 0.9219 -> 0.9279, MEDIAN 0.9565 -> 0.9510, 20 rooms
        // better against 21 worse — a wash, until you split by how healthy the incumbent was:
        //     baseline below 0.90 (9 rooms):  0.756 -> 0.841   (+0.085)
        //     baseline 0.95 and up (31):      0.967 -> 0.948   (−0.020)
        // The energy judge RESCUES THE TAIL and TAXES THE HEALTHY. Room 32 — which finished 36.5°
        // out with 99% of itself observed — goes 0.517 -> 0.956, Hausdorff 3.607 -> 0.379 m; so
        // that whole-room tilt was this judge refusing the correction, not the direction estimator
        // (see Params::theta0_posterior). Rooms 38, 45 and 22 follow it. Against that, room 28 goes
        // 0.879 -> 0.561, and the apartamento — healthy on all three seeds — goes 0.908/0.975/0.945
        // to 0.817/0.975/0.899 with deaths exploding 17 -> 119 on seed 7.
        //
        // WHY it is wrong on a healthy map: the grid is not the truth. Grazing beams carve real
        // surfaces fresh-free, so a cycle that explains the GRID better can be worse than the room,
        // and the 0.02 IoU margin is hysteresis against exactly that. The energy judge has no such
        // floor and keeps swapping marginally-better cycles. Neither is right: the margin should be
        // in NATS, scaled to what the accumulated per-cell log-odds error can explain, rather than
        // a fixed slice of an IoU that cannot see a 0.13 m partition. That variance is not tracked
        // today; it is the next piece of work here.
        // 3 = the energy, with a margin sized to the GRID'S OWN ERROR: adopt iff dE exceeds
        // adopt_sigma_k standard deviations of dE. Judge 0's margin is a fixed slice of an overlap
        // that cannot see a thin wall; judge 1 has no margin at all over a grid that lies. This one
        // asks the only question that survives both objections — is the improvement larger than the
        // grid's own uncertainty can explain?
```

## `Params::adopt_sigma_k`

Original line 380:

```cpp
        // Confidence level of that margin, in standard deviations. Not a magic cutoff: the same
        // convention as the segmenter's chi2 levels, and the quantity it multiplies is measured
        // from the grid rather than chosen.
        //
        // MEASURED 2026-09-04 on the 50 rooms, and judge 3 LOSES to both of the others: mean IoU
        // 0.9154 against 0.9219 (judge 0) and 0.9279 (judge 1), 15 rooms better and 28 worse, floor
        // 0.349. It gets the worst of both — it does not protect a healthy map as well as judge 0
        // (0.953 vs 0.967 over 31 rooms) and does not rescue a sick one as well as judge 1 (0.761
        // vs 0.841 over 9).
        //
        // WHY, and this is the useful part. Room 32 finishes 0.956 under judge 1 and 0.349 under
        // judge 3, and the two runs are identical for thirteen decisions. The fourteenth is
        //     dE = 2.5 nats, sigma = 33.4, IoU 0.467 -> 0.745, ADOPT (judge 1)
        // — a step worth two and a half nats against a thirty-three nat standard deviation, i.e.
        // statistically indistinguishable from noise, which raises the overlap by 0.28 and unlocks
        // the next one (dE = 22719, IoU 0.035 -> 0.860). Judge 3 refuses it, precisely because the
        // margin is doing its job, and the room never escapes.
        //
        // So the margin is right about the statistics and wrong about the policy, for a reason that
        // is now nameable: ESCAPING A WRONG TOPOLOGY TAKES A SEQUENCE OF STEPS, SOME OF WHICH ARE
        // INDIVIDUALLY WORTHLESS. A per-step significance test forbids exactly that, and no
        // single-step judge — however well calibrated — can fix room 32; judge 1 only manages it by
        // being permissive enough to random-walk there. (The same run also shows the grid energy
        // scoring the RIGHT cycle at −777 nats while it raised IoU 0.458 -> 0.748, so the energy is
        // not a reliable single-step guide here either.) What this points at is a judge over
        // SEQUENCES rather than steps — a trial adoption kept only if it survives — which is the
        // reversible-jump proposal from the literature review, or the batch pass at saturation.
```

## `Params::trial_adoption`

Original line 408:

```cpp
        // THE SEQUENCE JUDGE. A cycle the incumbent judge refuses, but which is closed and explains
        // more grid than it costs, is adopted ON TRIAL: the refused-from state is snapshotted, the
        // challenger runs the map for trial_frames, and it is kept only if it still explains the
        // grid better THEN — on evidence that did not exist when it was proposed. Otherwise the
        // snapshot is restored. This is the only form of judge that can pass a step which is
        // individually worthless: room 32 escapes through one worth 2.5 nats against a 33-nat
        // standard deviation, which no per-step test can distinguish from noise.
        //
        // MEASURED 2026-09-04, 50 random rooms paired, against the three step judges:
        //                        IoU mean  median   min  | Hausdorff med  mean
        //   j0 incumbent           0.9219  0.9565  0.517 |     0.767     1.084
        //   j1 energy              0.9279  0.9510  0.561 |     1.054     1.027
        //   j3 nats margin         0.9154  0.9485  0.349 |     1.074     1.148
        //   TRIAL                  0.9333  0.9535  0.554 |     0.770     0.996
        // and split by how healthy the incumbent map was — which is where the step judges each gave
        // one end away:
        //   sick (<0.90, n=9)      0.756   0.841   0.761  |  0.845   <- as good as the permissive one
        //   healthy (0.95+, n=31)  0.967   0.948   0.953  |  0.960   <- nearly as good as the strict one
        // It is the first judge to take both ends. It also does not pay j1's shape price: j1 rescues
        // the tail but pushes the median Hausdorff 0.767 -> 1.054 m, while the trial leaves it at
        // 0.770 and lowers the mean to 0.996. Room 32 goes 0.517 -> 0.954 and the apartamento's
        // three seeds go 0.908/0.975/0.945 -> 0.968/0.964/0.977, mean 0.943 -> 0.970. In the bench
        // the long-standing "estimate within 20 cm of the real layout" check passes for the first
        // time, 0.325 -> 0.177 m.
        // The wins are large and the losses small: +0.437 and +0.223 on the two worst rooms against
        // a worst regression of −0.051. 18 rooms better, 19 worse.
```

## `Params::trial_frames`

Original line 435:

```cpp
        // How long the challenger has to prove itself. Its scale is set by how long it takes the
        // robot to re-observe the region the two cycles disagree about, which at these speeds and
        // this sensor range is tens of frames, not hundreds.
```

## `Params::adopt_waiver_priced`

Original line 439:

```cpp
        // The health waiver (see the re-derivation judge) lets a challenger past the IoU margin
        // when the incumbent's own corners are too blunt to publish. Priced: the corner sharpness
        // it buys must beat the code length of the edges it adds, both in nats. Unpriced, ANY
        // improvement in the last decimal licensed the adoption and the map churned.
```

## `Params::manhattan_strict`

Original line 445:

```cpp
        // ── STRICT MANHATTAN (user directive 2026-09-01): this stage estimates the room's MAIN
        // LINES only. Every polygon wall carries a Manhattan class; an off-axis candidate (chamfer,
        // oblique clutter line) may never splice into the cycle — it stays in the candidate bank as
        // the input of a later chamfer-refinement postprocessing stage. Small details are already
        // priced out by the order-jump economy. ⚠ gate: how far off the nearest Manhattan direction
        // a candidate may lie and still count as structural (measured oblique junk sits 17° off).
```

## `Params::manhattan_gain`

Original line 453:

```cpp
// bench-only scale on the in-loop Manhattan factor (review #4 test)
        // theta0 from a global mixture search over every observed direction, instead of the first
        // scan's bounding box refined by a mean inside the current class assignment. See
        // WallMap::update_theta0 for the model. OFF by default and this is the measured reason:
        // it does estimate the direction better and sooner — five frames instead of six, and it
        // cannot be trapped half a class out — but arriving sooner lets STRUCTURE changes in on
        // frame 1, before there is enough evidence to judge them, and the structure machinery is
        // what actually sets the score. Paired on the random rooms it lost 0.034 IoU, 7 rooms of
        // the 8 compared. The tilted bounding box was accidentally acting as a delay. Keep the
        // estimator; the thing to fix first is upstream of it.
```

## `Params::enable_rederive`

Original line 465:

```cpp
        // ── GLOBAL re-derivation cadence (re_derive): the escape hatch from a wrong local topology
        // runs on a slow clock, or sooner when local jumps are visibly stuck (rejections pile up).
        // Shared by the bench and the live agent so the bench grades what the agent executes.
        // ⚠ cadence constants — chosen on the bench, not derived.
```

## `Params`

Original line 475:

```cpp
        // ── ONE CURRENCY FOR LINE CLAIMS (review #10, 2026-09-02). Every claim about MATTER ON A
        // LINE — a stub face entering the cycle, a spur wrap's overshoot, the support a down-jump
        // or a contour adoption surrenders — is priced in the SAME nats: per extent bin, at most one
        // nat per frame (one frame = one observation), net of the birth seed, saturating at
        // birth_nats of evidence. Candidates accrue it in Candidate::bins; a wall born from a
        // candidate inherits it. The per-point gain (56k nats for one 12k-point candidate) decides
        // BIRTH only and buys nothing. AREA claims — every boundary splice — keep paying in the
        // grid's cell log-odds, which already reward an edge placed on matter (matter released to
        // the exterior). MEASURED (12 variants, 3 seeds): folding the two into one scalar loses
        // 0.02-0.15 IoU every way it was tried — adding the line term to boundary splices double
        // counts the grid's matter reward, excluding on-line matter from the grid removes it, and a
        // per-frame grid rule starves adoption — so the split is by CLAIM TYPE, not by operator.
        // ⚠ The 15-nat toll stays a bench-calibrated constant (≈ 3 confirmed bins of line per +2
        // edges); an MDL description-length cost is the principled replacement (review #10).
```

## `WallLandmark::prior_info`

Original line 497:

```cpp
        // THE PRIOR (review #5, 2026-09-03), in information form (Λ, μ): what the DROPPED slots
        // said the wall is. Zero at birth — the birth-time `information` above is the candidate's
        // line-fit precision from points still in the live window, and a prior built from it
        // anchors the wall at its birth estimate (measured: joint-solve loss 0.03 → 39, IoU
        // 0.969 → 0.889). `information` keeps its gating and corner-sigma roles; only prior_info
        // enters the solver, and only from gn::absorb_wall_observations. Until now the prior was
        // re-centred on the wall's current estimate every solve — damping, not a prior. Fused at
        // merges and transformed at re-anchor like the wall itself.
```

## `WallAssoc::resid_med`

Original line 554:

```cpp
        // Median SIGNED perpendicular residual of this segment's returns about the wall they were
        // associated to, in metres, map frame: n·(R p + t) − d. Positive = the returns sit on the
        // ROOM side of the fitted wall, i.e. they fall SHORT of it. This is the systematic term the
        // corner floor exists to represent, and until now it was only measurable offline — the
        // harness's forward referee prints it per wall, the live agent had nothing.
        // ⚠ THIS IS A POST-FIT RESIDUAL AND CANNOT MEASURE ACCURACY. The wall was fitted to these
        // same returns, so the solver's job was to make this small; a small value is close to
        // circular. It is a FIT-HEALTH instrument: it says whether a wall is still being fitted at
        // all, and would have exposed the 657 s in Webots room 2 where five segments associated per
        // frame and the walls absorbed nothing. Accuracy needs ground truth — there, recovered width
        // 5.994 m against a true 6.000 m from the world's wall solids, with no optimiser on the
        // truth side. The same objection applies to the SDF prediction error, which is likewise
        // measured after the pose was optimised against the points it is scored on.
```

## `WallMap::cycle_manhattan_converged`

Original line 664:

```cpp
        /// Is every wall carrying an edge of this cycle BETTER EXPLAINED BY ITS MANHATTAN CLASS than
        /// by no class at all? classify() already computes both sides: cost = ½·eps²/var, the wall's
        /// disagreement with its class in nats, against off_cost = −log(manhattan_off_prior), the
        /// price of the class-less component. No new constant, and nothing to tune.
        ///
        /// It exists because corner sigma cannot see this. With manhattan_strict a wall keeps its
        /// nearest class however far off it is — deliberately, so a tilted side ANNEALS onto its
        /// class as data rotates it instead of being yanked — and a wall still annealing can sit
        /// many degrees out while all four corners are individually sharp. Measured live: wall w988
        /// held class 2 at phi = 168.5 deg with theta0 = 0, i.e. 11.5 deg off, on 3673 points against
        /// 74316 on the wall opposite. Corner sigma was 0.059 and the layout published. That one wall
        /// made the long dimension 6.14 m against a true 6.000 and put the median |SDF| at 0.116 m,
        /// because across a 4 m extent 11.5 deg sweeps +-0.4 m.
        /// `worst_nats` returns the largest disagreement found, for the caller to report.
```

## `WallMap::theta0_gauge`

Original line 743:

```cpp
        // ── THE ROTATIONAL GAUGE ────────────────────────────────────────────────────────────────
        // Absolute orientation is a NULL DIRECTION of every data term: rotating all poses, θ₀ and
        // all wall φ together leaves n·(Rp+t) − d unchanged, MotionFactor is relative, and
        // RoomWallFactor is relative to θ₀ which is itself a variable. So it is fixed by CONVENTION,
        // and the convention has to PERSIST. It did not: the slot-0 factor pinned θ at 1 mrad but is
        // dropped the moment a boundary prior exists (room_gn_solver.cpp, "Gauge:"), the gauge never
        // enters marginalize_oldest, and Theta0PriorFactor pulled toward θ₀'s OWN CURRENT VALUE —
        // the "carried information is mere damping (#5)" defect the walls' prior_mu already fixed.
        // Nothing then referenced anything fixed, and the map frame random-walked: measured live
        // 2026-09-18, all four walls of a rectangle rotating TOGETHER (spread 0.01°) by −3.1° in a
        // clean window and −81° over a minute, with the room's SHAPE intact the whole time, while
        // the raw odometry measured 1.017x truth and the pose 0.952x against a LiDAR witness.
        // This is that fixed reference: set once when θ₀ is born, re-set by the one-shot reanchor,
        // never by a solve.
```

## `WallMap::FreeGrid::cell`

Original line 806:

```cpp
            // 8 cm: a cell must be smaller than the thinnest wall the model must keep, or grazing
            // traversals through partially-occupied cells outvote endpoint hits and the beams CARVE
            // THROUGH thin interior walls (measured: 38 of 42 spur-face cells marked free at 15 cm).
```

## `WallMap::re_derive`

Original line 857:

```cpp
        /// GLOBAL re-derivation: trace the free region's contour, snap its runs to the evidence
        /// lines (walls ∪ candidates, Manhattan preferred), and ADOPT the resulting cycle iff it
        /// explains the observed free space better than the current one. The escape hatch from a
        /// wrong local topology that greedy jumps cannot leave (measured: a 107k-point wall homeless
        /// through 5140 rejections). Returns true when the cycle was swapped.
```

## `WallMap::theta0_sigma`

Original line 939:

```cpp
        /// gate and the class cost widen by this, so an unconfirmed tilted θ0 cannot lock the
        /// true walls out (the tilted-prior lesson, measured a second time).
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 615 (at `7da09da1`):

```cpp
        /// Honest uncertainty of θ0: the worst class disagreement among CONFIRMED order walls
        /// (≥500 points), or the OBB prior's 15° while nothing is confirmed. The strict-Manhattan
        /// gate and the class cost widen by this, so an unconfirmed tilted θ0 cannot lock out
        /// true walls.
```

