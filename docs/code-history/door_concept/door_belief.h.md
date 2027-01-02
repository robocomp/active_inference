# Code comment history: `door_concept/src/door_belief.h`

Historical comments removed verbatim from `door_concept/src/door_belief.h` (base commit `b56383ace917`).

## `File header`

Original line 37:

```cpp
// rc::ai::volatility — inferred Q from the class permanence prior (DU1)
```

## `DoorBeliefState::d`

Original line 52:

```cpp
    // ★Task 5b fix round 1: the LEAF PLANE's depth beyond the wall line (m, positive = OUT of the room, i.e. along
    // −across_u, which associate_wall points INTO the room). A per-door state, estimated with s, w, h; see
    // DoorBeliefParams::recess_prior_m for its prior and door::Aperture::depth for who renders it.
```

## `DoorBeliefParams::tpl_w`

Original line 95:

```cpp
    // FIXED template anchor: a genuine non-drifting Gaussian prior N(tpl_w,prior_w_std²) / N(tpl_h,prior_h_std²)
    // applied EVERY frame via accumulate_extra. The shared engine's prior is TEMPORAL (it pulls toward the
    // previous state), so w,h have no fixed anchor and a persistently over-/under-segmented mask can slowly
    // random-walk them away from a standard leaf (observed live: w → 1.12 m). This factor pins them to the
    // template — it costs free energy to move w,h, and only sustained, precise evidence pays for it. No gate.
```

## `DoorBeliefParams::wall_len`

Original line 103:

```cpp
    // Associated wall segment length (m), authored by the fitter. The panel must lie WITHIN its wall, so
    // Length of the associated wall run (informational). s is NOT clamped to it: see apply_constraints.
```

## `DoorBeliefParams::move_rate_per_day`

Original line 107:

```cpp
    // ★NO CONSTANT PROCESS NOISE (DU1, owner 2026-12-08; CONCEPT_AGENT_LIFECYCLE.md §4.1, MODEL_HISTORY.md §3). A doorway does
    // not migrate along its wall, resize itself, or re-hang its leaf deeper in the wall — but it is not LOCKED either: a wall is
    // rebuilt now and then. That is the door's PERMANENCE (door.concept.toml [prior.permanence]): moves are a Poisson process of
    // rate move_rate_per_day, each a step v ~ N(0, M) on [s, w, h, d] with M = [move_scale_m², prior_w_std², prior_h_std²,
    // recess prior σ²] (position by the manifest's move scale; the shape DOFs by the class prior — a rebuilt doorway is a
    // different door in the slot, the countable classes' recipe). Q per predict period is INFERRED around q₀ = r·T₀·M by the
    // shared spike-and-slab model (common/ai_belief/volatility.h): precision accumulates while observed, is retained while
    // unobserved, and a real move is read from the data's Bayes factor, not injected as noise.
    // ★WHAT THIS REPLACES. process_std_s here was documented as ZERO ("a doorway does not migrate along its wall"), but
    // DoorFit::make_belief_params set it to AI2ProcessStdM = 0.005 m per update (and w, h to AI2ProcessStdSize = 0.0005): σ_s
    // sat at the (q/i)^¼ floor while observed (13 mm on the synthetic test, for ever) and reached its prior again after
    // minutes unseen. d had Q = 0: the absorbing lock (test_door_volatility (c): a re-hung leaf was never recovered).
    // Defaults = door.concept.toml's values (DoorFit loads the manifest; these are for tests that build a belief by hand).
```

## `DoorBeliefParams::predict_period_s`

Original line 122:

```cpp
// T₀: the unit an elapsed time is counted in (the countable classes' 10 Hz)
// σ_ω, the engine's value
// λ per period, the engine's value (⚠ unmeasured there too)
```

## `DoorBeliefParams::common_mode_wh_std`

Original line 129:

```cpp
    // A mask's WIDTH/HEIGHT carries a large per-frame SHARED error (the segmentation includes/excludes the
    // frame, jamb, or a neighbour consistently across all its points), so a single frame must not be able to
    // out-vote the template anchor. Keep this wide (cap 1/std² BELOW the anchor precision 1/prior_{w,h}_std²)
    // so one over-segmented mask only nudges w,h — the fix for the live w→1.12 m drift. Continuous, no gate.
```

## `DoorBeliefParams::recess_prior_m`

Original line 135:

```cpp
    // ★THE LEAF PLANE'S DEPTH IS A STATE OF THE DOOR (Task 5b, D1 + D2; fix round 1). The model used to draw the leaf ON
    // the room polygon's wall line. On both recorded tours the shut DOOR_0 leaf's mask points sit 0.10-0.15 m off that
    // line — on the ROOM side of it (associate_wall's normal points into the room; the camera sat at +2.7 m along it).
    // No DOF of [s, w, h] explains a shared across-wall offset, and Gauss-Newton turned it into motion along whatever DOF
    // had the faintest lever on it: w through −sin φ at φ = 0.03 (tourR2 door_2: w 1.01 → 2.51 m in one frame, 36 σ, then
    // removed for a silhouette 2.5 m wide), s through float noise in the finite-difference Jacobian (tourR1 door_4: a
    // 3.66 m first update that explained none of its own points). The leaf hangs at ONE depth: d is the fourth DOF of
    // the belief, estimated by the same Gauss-Newton as s, w, h, with no constant process noise (a doorway does not move in its
    // wall: DU1 infers its Q around the door's permanence, as for s, w, h); a frame's shared across error is the SAME common mode its s already carries (pose chain + range + motion,
    // plus the leaf angle's lever, common_mode_inv_diag). Every consumer renders the leaf on that plane (Aperture::depth).
    // ★THE PRIOR IS N(0, T²/12 + σ_b²) — GAUSSIAN, UNBOUNDED, CENTRED ON THE LINE — not a [0, T] support, and the data say why.
    //   · Centred on the line: room_concept traces the polygon from FREE SPACE, and at a shut doorway the first thing free
    //     space meets is the leaf, so the line passes through the leaf, not in front of a recess. Measured: tourR1/R2 DOOR_0
    //     −0.10..−0.15 m (room side), the synthetic fixtures ≈ 0. A T/2 mean (the leaf mid-wall behind the face) was tried
    //     and is 2 σ from DOOR_0; started there, the low LiDAR's leaf angle took the offset as a swing (φ 0.20 on a shut
    //     door in test_door_core_fit) before the masks could move d.
    //   · The spread: where in the wall's thickness T the leaf hangs relative to the wall beside it (uniform: T²/12) plus the
    //     polygon's own registration error σ_b (Existence.BoundarySigmaM, 0.10 m) — the same T and σ_b as the wall band.
    //   · Unbounded: d is measured from a line that carries registration error, so no physical bound applies to it; a bounded
    //     parameter would pin at its bound and leave the rest of the offset to the levers again — D1 re-created.
    // Authored by DoorFit::make_belief_params.
```

## `DoorBeliefParams::recess_prior_std`

Original line 157:

```cpp
// prior σ of d (m); 0 ⇒ d is pinned at its prior (the pre-5b leaf on the line)
```

## `MaskBearings`

Original line 164:

```cpp
// One fitted frame's evidence (room-frame points + per-point measurement variance R). chain_cov_s carries
// the SHARED pose-chain + static-range variance the fitter computes for the along-wall position (added to
// the s common-mode). Dimensions (w,h) have no localisation-chain term.
// ★Task D-C review C1: WHERE THE MASK'S SIDES ARE. The ZED mask's support points carry the depth map's range error along the
// viewing ray; from an oblique view that error moves s and the leaf plane d TOGETHER, and the fit slid DOOR_0's aperture
// 0.35-0.4 m along its wall (rtD1i) — the frame channel then read the misplacement as absence and removed a door YOLO was
// detecting. The mask's leftmost / rightmost image COLUMNS are a DEPTH-FREE observation of the outermost parts of the door.
// ★Task D-C round 2: PREDICTED IN THE IMAGE, through the camera that took it. The door's outline — each jamb's visible
// vertical edge from the floor to the head, and the believed leaf's free-edge corners — is projected with the CameraAPI
// pinhole (u = fx·X/Y + cx, cx = width/2 as DSR::CameraAPI stores it: core/door_existence.h camera_project) and its
// extreme columns are compared with the mask's. A pitched or rolled camera, an off-centre door, a door taller than the
// image is high all come out of the projection; fix round 1 took a column as a horizontal bearing through cx and pitch 0.
// The jambs' visible corners stand on the WALL'S ROOM-SIDE FACE — the polygon line moved by the wall's own registered
// offset (DoorFitState::wall_reg.depth, the LiDAR's measurement of where that face is), not on the polygon line itself.
// Censored (NaN) where the mask touches the image border. Variance per side in px²: the per-point position noise at the
// door's range (var, independent between sides) plus the pose chain's error perpendicular to the ray (var_common, one
// error moving both sides together — the midpoint does not average it away).
```

## `DoorFrame::chain_cov_n`

Original line 195:

```cpp
    // Task D-C round 2: the same pose chain projected ACROSS the wall — the common mode of d. It used to reuse chain_cov_s
    // (the along projection), which at a head-on view is the small one: the leaf plane's depth then read ±4 mm while two
    // pose epochs of rtD1i put the same leaf 0.30 m apart across the wall.
    // ★Task D-C round 2: ONE VIEW, ONE OBSERVATION. The frame's whole information is multiplied by this (its points'
    // R and its common mode are divided by it): the novelty of the view it was taken from against the last credited view
    // (door_view_pool.h's similarity). A parked camera re-reads the same mask with the same pose error every frame; rtD1i
    // counted ~40 frames of one parked view whose pose was 8.7° wrong (room_concept published ~1°) as 40 independent
    // observations, and the aperture s settled 0.46 m off at σ 0.067 (7σ) and never recovered (Σ_ss has no process noise).
```

## `DoorFrame::bearings`

Original line 205:

```cpp
// Task D-C: the mask's sides (empty = not measured)
```

## `DoorBelief::N`

Original line 211:

```cpp
// [s, w, h, d] — d the leaf plane's depth (Task 5b)
    // ★WHAT THE BELIEF REPORTS is [s, w, h] — the aperture. d is the belief's own nuisance-like state (recess(),
    // recess_sd()). Every consumer of a reported matrix (Σ, the NBV information, the DOF table, the dashboard, the RT
    // covariance) is sized by THIS, never by N: a DOF table sized N indexed the 3×3 Σ at (3,3) and killed the agent live
    // (rtD1g, 2026-10-21, EpistemicPlanner::compute → adequacy_gap_nats).
```

## `DoorBelief::set_placement_sd`

Original line 231:

```cpp
    // Task D-C round 2: the along-wall placement's prior σ when the belief is seeded from something better than the birth
    // seed (a remembered place): Σ_ss = sd², s uncorrelated with the rest.
```

## `DoorBelief::reframe_onto_line`

Original line 249:

```cpp
    // ★THE APERTURE'S PLANE ON ITS WALL'S LINE (2026-11-12, clean58 door_3; door_fit.cpp refresh_geometry has the model). The
    // frame is moved onto the line through O_line along u_line (u_line within ±π/2 of wall_u: the caller picks the sign): the
    // centre goes to its foot on the line, the frame turns about it, and s is kept (the centre's along position is unchanged, so
    // the along-wall support factor, the registration offset and Σ stay in the coordinates they were built in).
    // THE LEAF'S DEPTH d IS RE-EXPRESSED, NOT CARRIED: d's prior N(0, recess_prior_std²) is a statement RELATIVE TO THE WALL LINE,
    // the rest of what Σ knows about d came from data and is ABSOLUTE. Moving the line by `off` (the centre's across distance)
    // therefore shifts only the data's part: d ← d − off·(1 − Σ_dd/σ_r²) — exact for d's Gaussian marginal (the data mean moves
    // by −off in the new coordinates, the prior does not). A d known only from its prior stays at 0 on the new line; a d pinned by
    // many frames keeps the leaf where it was seen. The data's share 1 − Σ_dd/σ_r² is floored at 0 where ageing (inflate_for_age)
    // has widened Σ_dd past the prior: a numerical domain guard (negative information), not a model cutoff.
    // Returns {off, rotation applied (rad)}.
    // frac (★fix 3): the door's membership of the line's wall (wall_membership). The factor holds with that probability, so the
    // posterior mean of (e, ψ) moves that fraction of the way: the centre by frac·off across, the frame turned by frac·rot (1 = the
    // whole move, as before; 0 = nothing).
```

## `DoorBelief::recess`

Original line 312:

```cpp
    // The leaf plane's depth beyond the wall line (m) and its posterior σ (Task 5b).
```

## `DoorBelief::set_leaf_phi`

Original line 318:

```cpp
    // ★M1: phi is no longer a pinned construction constant. It is estimated per cycle (DoorFitter::
    // estimate_phi) from silhouette agreement, with the robot's OWN actuation command as its prior —
    // so a door the robot asked to be opened is ANTICIPATED rather than experienced as the object
    // disappearing. It stays outside theta: the belief is [s, w, h, d] (d since Task 5b) and the shared inference
    // engine is untouched, exactly as door_geometry.h's header anticipated.
```

## `DoorBelief::set_leaf_swing`

Original line 325:

```cpp
// Task 12 fix D: the MAP swing side (±1)
    // Task 15: fuse a Gaussian observation of the aperture's slide along the wall, innovation `ds` (m, relative to the
    // current s) with variance `var` — a 1-D Kalman update on [s, w, h] through Σ's first column (w and h follow their
    // correlation with s). var ≤ 0 or non-finite ⇒ nothing.
```

## `DoorBelief::fuse_along_wall`

Original line 345:

```cpp
    // try96 (door_opening_edges.h): the LiDAR's along-wall measurement observes s PLUS the scan's registration offset b,
    // a state the caller carries (mean `bias`, variance `Pb`, cross-covariance `c` with [s, w, h]). A probabilistic-data-
    // association update of the augmented [s, w, h, b] with H = [1 0 0 1], innovation `nu`, measurement variance `R` and
    // association weight `beta` ∈ [0, 1] (the PDA covariance: shrunk by β·KSKᵀ, re-grown by β(1−β)·Kν²Kᵀ). Writes Σ,
    // the state, and the caller's bias / Pb / c back.
```

Original line 374:

```cpp
        // DU1 round 2: the volatility weighs the LiDAR's along-wall evidence JOINTLY with the offset b. z = s + b, and b is
        // correlated with θ (c), so the measurement's factor on θ is the joint's marginal: conditioning b on θ,
        //   E[b | θ] = b̄ + gᵀ(θ − θ̄), g = Σ⁻¹c,   Var[b | θ] = Pb − cᵀΣ⁻¹c,
        // hence z | θ ~ N(z̄ + hᵀ(θ − θ̄), V), h = e_s + g, V = R + Pb − cᵀΣ⁻¹c, and the factor is (β·hhᵀ/V, β·h·ν/V)
        // (β the PDA's association weight as a power likelihood). Marginalising b at its prior instead (the round-0 form, V = R +
        // Pb, h = e_s) ignored that part of the innovation is b's, already shared with θ through c.
        // ⚑ Second-order caveats (DU1 round 3 review): (i) h = e_s + Σ⁻¹c is derived under the "stayed" prior; the volatility
        //   window reuses this factor in its "moved at j" branches, whose θ–b relation (c) differs after a move. (ii) The PDA's
        //   β(1 − β)ν² spread term (re-grown above) is outside the factor: the factor is the power-likelihood approximation.
```

## `DoorBelief::apply_wall_support`

Original line 399:

```cpp
    // ★THE APERTURE LIES INSIDE ITS WALL (2026-11-11, clean50 door_3; door_wall_support.h has the model). A STATIC prior factor
    // P(s, w | wall) ∝ Φ((s − a)/σ)·Φ((b − s − w)/σ), carried as a Laplace factor and REPLACED each call, never accumulated (a
    // prior entered per cycle is a fake sensor): the factor entered last time is taken out of the posterior in information form
    // (Λ −= H_old, η −= η_old — exact for every additive update since, which all of this belief's updates are), the new one is
    // put in at the joint MAP (Newton on a log-concave objective), and what was put in is banked for the next call. An inactive
    // support (no polygon, a proto room's frontier) only takes the old factor out. When the along-wall registration offset b is
    // carried (Pb > 0), the replacement runs on the augmented [s, w, h, d, b] so b and its cross-covariance c move with s.
    // A door deep inside its wall gets a factor ≈ 0 (log Φ → 0): its mean and Σ are unchanged to float round-off.
    // Returns the support's log value at the new mean (diagnostic).
    // member (★fix 3, owner 12-13): the door's membership of the wall that gives ws (wall_membership). The factor now in the belief is
    // the new support tempered by it, plus the OLD factor (the along-wall posterior it last left) carried at 1 − member: as the
    // membership falls the along-wall coordinate keeps the information it had instead of coming loose (tourDM door_24's runaway).
    // member = 1 is the replacement it always was; an inactive ws at member 1 takes the factor out.
```

## `DoorBelief::update_sharing_offset`

Original line 508:

```cpp
    // ★try96: THE MASK SEES THE SAME REGISTRATION OFFSET. Camera and LiDAR are registered to the room by ONE pose, so a mask
    // frame observes s + b exactly as the LiDAR's opening does (door_opening_edges.h). This runs the engine's update (the
    // GN-Laplace mask fit, unchanged) and then re-expresses what it learned — its information J = Σ₁⁻¹ − Σ₀⁻¹ and the
    // matching information vector — as a measurement of [s + b, w, h] on the augmented [s, w, h, b], so b, its variance Pb
    // and its cross-covariance c with [s, w, h] are updated with it. Without this a persistent mask-vs-LiDAR conflict (a
    // wrong leaf model, which is not a pose error) would be absorbed into b and the LiDAR would lose every argument to the
    // mask (test_door_phi_stability (g)). The caller removes the pose chain from the frame's common mode: b carries it.
```

## `DoorBelief::phi_free_energy`

Original line 563:

```cpp
    // ── THE HINGE BRANCH: free energy as a function of the leaf angle alone ──────────────────────
    // ★THIS IS THE SAME MINIMISATION THE AGENT ALREADY DOES, RESTRICTED TO ONE COORDINATE. Nothing new
    // is being introduced: the model has a hinge, phi is the coordinate of that hinge, and this is the
    // surface term of the same free energy evaluated along it with [s, w, h] held. The aperture is a
    // hole in a wall and cannot move, so holding it is not an approximation — it is the statement that
    // only one thing in this object is articulated.
    // ★AND IT IS THE CURE FOR THE DEGENERACY, structurally. `s` and phi explain the same observations:
    // the fit slides the aperture along the wall to keep a swung leaf on the mask (measured r = -1.000,
    // 34 cm of slide against 41 deg of swing). Optimising them jointly lets the pair wander that valley;
    // optimising phi with `s` held leaves the swing nowhere to go but into the parameter that swings.
    // Returns 0.5 * SUM d^2 / (sigma^2 + R_i) — the Gaussian surface term, in nats, comparable across
    // angles for the SAME frame. Points are room-frame; `R` is per-point measurement variance.
    // ⚠It can only answer about points the leaf could explain. A cloud with nothing on the leaf yields a
    // flat curve, which is the honest output of a measurement that was not taken — not a vote for phi = 0.
```

## `DoorBelief::phi_ray_free_energy`

Original line 579:

```cpp
    // ★THE RAY VERSION, AND IT IS THE ONE THAT CAN SEE A DOORWAY. An aperture is a HOLE: a closed leaf
    // stops the ray at the wall plane; an open one lets it fly through into the next room. That is a fact
    // about WHERE RAYS STOP, including the ones that do not, and no cost built from return points can
    // express it — the through-rays' endpoints are in the next room, so a point-based selection discards
    // exactly the evidence that distinguishes open from closed. Uses the sensor ORIGIN, which a point
    // cloud does not carry.
```

## `DoorBelief::RayExplain`

Original line 587:

```cpp
    // ── THE MEASUREMENT BEFORE THE MODEL CHANGE ──────────────────────────────────────────────────
    // ★HOW MANY OF THESE RAYS DOES THE MODEL ACTUALLY EXPLAIN, at a given angle? With a leaf-only model
    // a CLOSED door should already be decisive: nearly every ray in the aperture column should stop ON
    // the leaf, giving a large free-energy gap against any open hypothesis. Measured 2026-09-13 it was
    // flat instead — which means the selected rays are NOT stopping on the modelled leaf, and that is a
    // selection or geometry fault that no change to the likelihood can repair. Suspects, unverified: the
    // bpearl is a DOWNWARD DOME (ROBOT_GEOMETRY.md), so most of its rays toward a door 2-3 m away may hit
    // the floor first; the aperture's s or floor_z may be out by more than sigma; the real doorway may
    // have a step. `helios`, the plane that sees the leaf at mid-height where the lever arm from the
    // hinge is the full width, is not used for phi at all.
    // ★`mean_signed` says WHERE they stop instead: negative ⇒ the return is SHORTER than the model
    // predicts (something in front — floor, step, frame), positive ⇒ the ray flew PAST the leaf. Those
    // are different faults with different fixes, and a count alone cannot tell them apart.
```

## `DoorBelief::FieldNuisance`

Original line 605:

```cpp
    // ── THE FULL-FIELD RESPONSE (2026-09-16) — what phi_ray_likelihood could not do ───────────────
    // ★THE BEAM MODEL ABOVE CANNOT SEE AN OPEN DOOR, and this is a property of the MODEL, not a tuning
    // fault. Its only surface is the leaf (n_prims()==1, there is no wall). So a ray crossing an open
    // doorway scores w_u*U under "open" (no predicted surface) and w_u*U under "shut" as well once the
    // return lands beyond the predicted leaf — identical terms, hence a FLAT curve. Measured live
    // 2026-09-16 with the door standing open and the robot in the doorway: cv = 0.038 across 25
    // hypotheses (1/25 is exactly flat) and w_sdf = 0.0393, inside the 0.038..0.047 band the synthetic
    // predicted. phi then carried nothing but our own actuation command.
    //
    // The cure is to model the FIELD the sensor actually reports — every ray in the doorway, whether it
    // stops or flies through — against a wall WITH AN OPENING plus the leaf:
    //   · ray meets a modelled surface at t : (1 - w_u - eps) N(rho; t, sigma) + w_u U[0,t) + eps U(t,cap]
    //   · ray leaves through the opening    : (1 - w_u) U(t_ap, cap] + w_u U[0, t_ap)
    // Now "shut" PREDICTS a return at the leaf and is REFUTED by a ray that flew 2 m past it, which the
    // leaf-only model had no way to express.
    //
    // ★SUMMED, NOT AVERAGED — and that is only safe WITH the nuisance below. Summing is what lets
    // evidence accumulate (the per-ray mean is why sigma_phi GREW from 0.199 to 0.647 rad as the ray
    // count rose 71 -> 918: inert rays diluted the informative ones, so more evidence FLATTENED the
    // curve). But a sum turns any unmodelled structure into certainty: the synthetic picked the wrong
    // angle by 38 nats until the nuisance was added.
    //
    // ★THE NUISANCE IS MEASURED, NOT ASSUMED. The live residual against the modelled leaf is a tight
    // +0.112 m (n=618 shut-consistent rows, sd 0.031, p25..p95 = +0.110..+0.118) — the returns stop
    // ~11 cm NEARER than the model, consistent with a leaf modelled 5 cm thick sitting mid-wall in a
    // ~22 cm wall. The prototype's {0, 3, 6} cm grid could not reach it. `depth` spans that offset and
    // is marginalised out; `lat` does the same for the aperture's along-wall placement.
```

## `DoorBelief::FieldNuisance::ray_icc`

Original line 641:

```cpp
// phi_field_loglik only: < 0 ⇒ derived from the nuisance grid (see there)
        // phi_field_loglik only: the PRIOR over the slide — N(0, lat_sigma²), the aperture placement's own posterior
        // width. <= 0 ⇒ uniform over the grid (the old behaviour). Uniform let a SHUT leaf slide half a door-width onto
        // the solid wall beside the doorway and explain it perfectly (try44: every phi collapse had lat = -0.55 m).
```

## `DoorBelief::FieldNuisance::other_hinge`

Original line 646:

```cpp
        // phi_field_loglik only (Task 11): ALSO score the leaf hung from the OTHER jamb (FieldResult::loglik_other).
        // The hinge is a discrete hidden variable of the generative model, not a config fact: DOOR_1's real hinge is
        // on the jamb the config pin (Near) does not name, and with only one hinge in the model the open leaf could be
        // explained only by sliding the aperture one width along the wall (try69: 0.88 m) or by over-swinging it
        // (118 deg for a leaf at 90). The two hypotheses share the frame's nuisances and its tempering.
```

## `DoorBelief::FieldNuisance::other_swing`

Original line 652:

```cpp
        // phi_field_loglik only (Task 20): ALSO score the leaf swung to the OTHER side of the wall (FieldResult::loglik_swing,
        // and loglik_both with other_hinge). The swing is a discrete hidden variable exactly as the hinge is: DOOR_1 opens
        // into room_1 while the config pin (Openable.SwingDir) put it into room_2, and with one swing in the model an open
        // leaf on the far side can only be "explained" by over-swinging it behind the wall (room_1: 117 deg for 90) or by a
        // half-shut leaf (try87 room_2: 60 deg, P(passable) 0 for an open door ⇒ `open` re-offered and timed out 22 times).
```

## `DoorBelief::FieldNuisance::room_walls`

Original line 658:

```cpp
        // ★ THE ROOM THE SENSOR IS IN IS PART OF THE SCENE (try97, 2026-10-19). Vertical wall segments (room frame, from
        //   the floor up) — the room polygon's edges other than the door's own wall (rc::door::room_walls_beside) — are a
        //   modelled surface under EVERY leaf hypothesis: a return on them is the wall's, so a leaf swung toward the sensor
        //   is credited only with returns the room cannot explain, and is refuted by any ray that flew past where it would
        //   stand. Before this the field had no background structure, so returns short of the doorway plane were DROPPED by
        //   the selection (select_doorway_rays, 2026-10-18: the corridor wall beside DOOR_1 read as a leaf at 97° on a shut
        //   door) — which blinded the model to every leaf on the sensor's side and biased the swing AWAY from the observer
        //   (try97: +2309 nats for the wrong swing from room_1, carried to room_2, phi 73°/49° for a leaf at 90°).
        //   Empty ⇒ no background (the field as before, used by the synthetic harnesses).
```

## `DoorBelief::FieldNuisance::room_wall_sigma`

Original line 668:

```cpp
        // phi_field_loglik only (Task D-C, rtD1i door_5): ★THE ROOM'S WALLS ARE PLACED WITH THE SAME UNCERTAINTY AS THE
        //   DOOR'S OWN WALL. Each room wall carries a per-frame offset along its normal, a COMMON MODE shared by every return
        //   on it, prior N(0, room_wall_sigma²) — the room polygon's face uncertainty (Existence.BoundarySigmaM, the σ the
        //   wall-band prior already reads) — marginalised on the door wall's own depth grid [depth_lo, depth_hi] × depth_n.
        //   Before this the door's leaf had two placement nuisances (depth, slide) and the room walls had none: a partition
        //   wall 2.7 cm off its polygon edge, seen from the far side of a SHUT DOOR_0 with the doorway itself occluded, was
        //   fitted better by a leaf at 90° slid 0.17 m onto that wall than by the wall it is (17-35 rays, +2..+10 nats a
        //   frame ⇒ phi 0.18 → 1.55 in 0.8 s, then the image channels refuted the "open" leaf: L +4 → −4). One side was
        //   scored at its optimum. <= 0 ⇒ rigid room walls (the old field, exactly).
```

## `DoorBelief::FieldNuisance::wall_seg_lo`

Original line 678:

```cpp
        // phi_field_loglik only (Task D-C): ★THE APERTURE LIES ON ITS OWN WALL. The along-wall extent [wall_seg_lo,
        //   wall_seg_hi] (m from Aperture::wall_O along wall_u) of the polygon edge(s) the doorway is cut in, placed with the
        //   same polygon-face σ (room_wall_sigma). The slide's prior gains log Φ((s+lat − lo)/σ) + log Φ((hi − s−lat−w)/σ):
        //   an aperture slid past the end of its wall — into the perpendicular wall at that corner — is improbable in
        //   proportion to how far past it is. rtD1i door_5: the 90° leaf won by sliding the aperture +0.20 m (3.3σ of the
        //   placement) until the leaf lay on the partition wall that meets DOOR_0's wall 7 cm from its jamb, i.e. with the
        //   hinge 0.2 m inside that partition. Non-finite ⇒ unbounded (the old prior).
```

## `DoorBelief::FieldNuisance::leaf_depth_sd`

Original line 686:

```cpp
        // phi_field_loglik only (DR1, toiletpilot1_D01 door_16): ★THE LEAF PLANE'S DEPTH d IS A NUISANCE OF THE LEAF ANGLE, NOT A
        //   GIVEN. d is a state of the belief with a posterior (recess(), recess_sd()); the field used to score every angle at its
        //   point estimate d̂, and its depth axis moved the wall WITH the leaf, so the wall's own returns pinned it. A shut leaf that
        //   hangs 0.215 m beyond the wall line (Webots' Door PROTO seen from the face it does not sit on) under a prior d̂ = 0 left one
        //   way to put a leaf where the returns are: open it (phi 0.44-0.61 rad, σ 0.003, on a shut DOOR_2). The masks, fitted under
        //   that open leaf, then pulled d̂ the wrong way and the two conditionals held each other. > 0 (the posterior σ of d, m): the
        //   depth cells are the leaf's offset ν from d̂, and the wall moves with it only as far as its OWN uncertainty lets it:
        //   leaf = wall + d, wall ~ N(0, wall_depth_sd²), d ~ N(d̂, leaf_depth_sd²) ⇒ ν ~ N(0, σ_d² + σ_w²) and E[wall | ν] = k·ν,
        //   k = σ_w² / (σ_w² + σ_d²) (the wall's conditional spread given ν, σ_w²σ_d²/(σ_w²+σ_d²) ≤ min of the two, is not
        //   marginalised: one axis, not two). σ_w → 0 (a wall registered by the sweep): the leaf moves alone; σ_w ≫ σ_d (a wall
        //   whose place is unknown): wall and leaf move together, the old common mode. No switch between them.
        //   leaf_depth_sd 0: the common wall + leaf offset, uniform (the old field, exactly).
```

## `DoorBelief::FieldNuisance::wall_depth_sd`

Original line 699:

```cpp
// σ_w (m): the door's wall's offset uncertainty in the sweep's frame (with leaf_depth_sd > 0)
        // phi_field_loglik only, TESTS ONLY (PF3): the reference evaluation — every ray slab-tested against every leaf cell and
        //   every room wall's offset marginal recomputed per (hypothesis, cell), i.e. without the two exact shortcuts (the reach
        //   prefilter with its regrouped sum, and the per-cell wall-marginal cache). tests/test_door_phi_field_reach.cpp holds the two
        //   equal: the per-ray counts bit for bit, the curves up to the order of the double additions. Kept (review M3) because
        //   two checks need the reference path: that test (which also reads FieldResult::n_reach_violations, computed only
        //   here) and tools/pf3_replay_identity.sh (door_replay --phi-exhaustive, DoorConfig::replay_phi_exhaustive).
```

## `DoorBelief::FieldResult`

Original line 712:

```cpp
    // ── THE SAME FIELD MODEL, TEMPERED BY WHAT THE FRAME ACTUALLY OBSERVES (2026-10-13) ───────────
    // ★WHY phi_field_likelihood ALONE FLIPPED THE CROSS AFFORDANCE. Its per-ray log densities are SUMMED
    // over every selected ray as if each were an independent observation. They are not: every ray in a
    // doorway shares the same structural model error (the aperture's placement, the wall's thickness,
    // the reveal and casing the model does not have), so a misfit common to all of them is counted
    // hundreds of times. Live (try36-try40, the crossed door carried into room_2 with its leaf at ~95 deg
    // OUT of that room) the curve came out as a DELTA every frame — dbg_phi_cv = 4.90 = sqrt(24), all of
    // the weight on ONE of 25 hypotheses — on a viewpoint-dependent angle, so P(passable) went 1 -> 0 -> 1.
    // Two changes, both in the generative model:
    //  1. ★THE APERTURE'S PLACEMENT IS A NUISANCE OVER ITS HONEST SUPPORT, NOT +-6 cm. The carried mirror
    //     sat 0.23-0.40 m along the wall from the real doorway (actuator log, "nearest by place", every
    //     room_2 request). With +-6 cm the model had NO hypothesis that fits the frame, so whichever
    //     angle best covered the real wall inside the misplaced opening won by hundreds of nats. The
    //     caller now sets lat_lo/lat_hi to +-w/2 (a doorway misplaced by more than half its own width is a
    //     different doorway); the jamb rays pin the offset, so a right aperture is unaffected.
    //  2. ★THE FRAME'S EVIDENCE COUNTS WHAT IT DISCRIMINATES, ONCE PER INDEPENDENT ERROR. A ray's density
    //     that does not change with phi (it hits the wall beside the doorway, it cannot reach the leaf under
    //     ANY hypothesis) is no observation of the leaf: n_inf = sum_i (1 - exp(-D_i)), D_i = the spread of
    //     ray i's log density across the phi grid at the MAP nuisance — 0 for a ray no hypothesis can tell
    //     apart, -> 1 for one that separates them by nats. And n_inf rays sharing a common-mode error of
    //     intraclass correlation rho carry n_eff = n_inf / (1 + (n_inf - 1) rho) independent observations
    //     (Kish's design effect; the Woodbury common mode this codebase already uses on mask points). The
    //     joint log-likelihood is raised to beta = n_eff / n_inf before the nuisances are marginalised —
    //     a power likelihood, continuous in both counts, no gate. A frame that sees a sliver of the leaf
    //     carries a sliver of evidence; a frame that sees it whole is decisive, but saturates at 1/rho
    //     observations instead of growing without bound with the ray count.
    //     rho is NOT tuned: the nuisances are marginalised on a GRID, so every ray carries the same
    //     residual offset of up to half a grid step, variance step^2/12 per nuisance axis — the minimum
    //     common mode the model itself guarantees: rho = s_c^2 / (s_c^2 + sigma^2), sigma = range noise.
    //     (FieldNuisance::ray_icc >= 0 overrides it.)
```

## `DoorBelief::FieldResult::n_cells`

Original line 751:

```cpp
// DU1 diagnostic: nuisance cells scored (depth × slide); 0 when no ray was scored
// DU1 diagnostic: depth cells (dn) of that grid
        // FieldNuisance::exhaustive_leaf only (tests): (hypothesis, cell, ray) slab hits, and those the PF3 reach bound
        // had excluded — the prefilter is exact iff violations == 0. Both 0 on the production path.
```

## `DoorBelief::FieldResult::loglik_other`

Original line 756:

```cpp
        // FieldNuisance::other_hinge only: the same curve with the leaf on the OTHER jamb, on the SAME scale as
        // `loglik` (their joint max is 0, so log Σ exp of each is that hinge's marginal evidence up to one constant).
        // Empty when not asked for; then `loglik` alone has max 0, as before.
```

## `DoorBelief::FieldResult::loglik_swing`

Original line 760:

```cpp
        // FieldNuisance::other_swing only (Task 20), same scale: the believed hinge with the leaf on the OTHER side of the
        // wall, and (with other_hinge too) both flipped. Empty when not asked for.
```

## `DoorBelief::FieldResult::lat_loglik`

Original line 763:

```cpp
        // Task 15: the SLIDE's own evidence — per slide cell (offset from the belief's s, m), the tempered log-likelihood
        // marginalised over the leaf (every angle, both hinges when scored) and the depth, with the slide's prior NOT
        // included. Where the WALL'S HOLE is, from the wall's ends and the beams through it, whatever the leaf is doing.
```

## `DoorBelief::inflate_for_age`

Original line 806:

```cpp
    // Age the belief with NO measurement: Σ ← Σ + k·Q, k = dt / T₀, mean held. T₀ = dt_nominal_s when > 0, else the belief's
    // predict_period_s. With the inferred Q a door that was tracked keeps what it earned (test_door_volatility (a)).
```

## `DoorBelief::hyperprior`

Original line 814:

```cpp
    // ── The inferred volatility (DU1) ──
```

## `DoorBelief::process_noise_step`

Original line 816:

```cpp
// Q per predict period: e^ω (q₀ before the first update learns)
```

## `DoorBelief::process_noise_prior`

Original line 818:

```cpp
// the class q₀ = r·T₀·M
```

## `DoorBelief::last_jump_p`

Original line 821:

```cpp
// P(moved | data) of the last update the volatility learned from
```

## `DoorBelief::predicted_information`

Original line 823:

```cpp
    // The Fisher information on [s, w, h] that observing `pts` would add, with d MARGINALISED: the Schur complement of the
    // 4×4 information, d regularised by its own current posterior (Σ_dd). Not the raw top-left block — that books, as
    // information on [s, w, h], every lever the view shares with d, which it cannot tell from d (the NBV would overrate
    // exactly the views D1/D2 were made of).
```

## `DoorBelief::hull_mismatch_var`

Original line 846:

```cpp
    // Task W: the variance (px²) the mask-sides MIDPOINT must carry because a mask is a contiguous PART of the hull, not
    // necessarily all of it — (hull width − mask width)²/12 at the CURRENT mean (uniform position of the part within the
    // hull). 0 when a side is censored / the hull is off the camera. Called once per frame, before the Gauss-Newton loop.
```

## `DoorBelief::clutter_fraction_leaf_marginal`

Original line 863:

```cpp
    // The same share with the LEAF ANGLE MARGINALISED over `phi_curve` (phi rad, unnormalised posterior weight — the
    // DoorFitState::phi_curve estimate_phi leaves): a point is the door's when a leaf at SOME believed angle explains it, each
    // angle at its posterior weight (hinge marginal as clutter_fraction). The question existence asks of a fit is whether a
    // door at this place explains its support, and the leaf's angle is a nuisance of that question: conditioning on the
    // point estimate of a 25° wide posterior turned an angle error into an existence verdict (chat_e2e13 door_22, the
    // existence channel `sup`, door_existence.cpp). A sharp posterior reduces to clutter_fraction at its mode; an empty or
    // weightless curve IS clutter_fraction (no other angle is believed).
```

## `DoorBelief::LeafMixture`

Original line 873:

```cpp
    // ★One-model (spec §3.2, §3.6): the leaf marginalised over ALL FOUR hypotheses of the leaf channel — hinge × swing, each with its
    // OWN phi filter (door_leaf_channel.h LeafChannel::phi), weighted by the hinge and swing beliefs (LeafChannel::hinge/swing llr).
    // clutter_fraction_leaf_marginal above uses ONE swing side (the believed one): a leaf seen side-on whose swing belief is on the
    // wrong side is then all clutter, however sure the phi posterior (chat_e2e18: sup x = 1.00 on an open restored door).
    // `ok` is false when the channel has no phi filter yet (never stepped): the caller falls back to the single-swing marginal.
```

## `DoorBelief::covariance_reported`

Original line 900:

```cpp
    // The wall fixes yaw, so there is no discrete-orientation ambiguity to report: the reported covariance
    // IS the 3×3 posterior Σ over [s,w,h]. Kept as a named accessor so publish/log call sites read cleanly.
    // ★Task E — HONEST UNCERTAINTY. The reported Σ is the posterior PLUS the model's own admitted error (model_error_var):
    // an estimate whose observations disagree with it must LOOK uncertain to whoever prices an action on it (the approach
    // offer's P(complete)). The error is EVIDENCE-DRIVEN (note_model_error): it is the move the last mask frame's residual
    // would make to [s, w] if trusted, so it falls to 0 as soon as the masks agree with the belief — nothing fixed.
```

## `DoorBelief::WidthErrorDiag`

Original line 926:

```cpp
    /// Step 0 of the door-passable spec (2026-11-05): the last mask frame's WIDTH error inputs, for the log. r_w = hull width −
    /// mask width (px) as note_model_error used it; r_w_jambs = the same with the hull over the two jambs only (no leaf corners);
    /// J_w (px/m), R_w (px²); var_model_w = model_var_w_; var_post_w = the posterior Σ_ww the frame was judged against.
```

## `DoorBelief::last_mask_assoc`

Original line 937:

```cpp
    /// The share of the last mask frame's points the door model explains (1 − mean clutter responsibility): the weight its
    /// mask-sides factor was given (explore_tour8). 1 when the frame had no points or no usable mask.
```

## `DoorBelief::n_prims`

Original line 945:

```cpp
    // Task 15: TWO panel primitives — the leaf hung from the believed jamb, and from the other (weight P(believed hinge),
    // set_hinge_prob) — so the mask's points are explained under the HINGE MARGINAL, never by sliding the aperture a width
    // to make the believed hinge fit (try75). P = 1 ⇒ the other leaf has no weight and no surface: the old model, exactly.
```

## `DoorBelief::set_leaf_phi_sigma`

Original line 950:

```cpp
    // Task 15: the leaf ANGLE's posterior σ (rad). The mask places the aperture only THROUGH the leaf panel at the believed φ,
    // so an error δφ moves the s that explains it by ≈ (w/2)·|sin φ|·δφ: that is added to the frame's along-wall common mode
    // (common_mode_inv_diag), and a mask frame can no longer move s further than the leaf's own uncertainty lets it say
    // where the hole is. 0 (default) ⇒ the old frame weight.
```

## `DoorBelief::update_core`

Original line 967:

```cpp
// Task E: BEFORE the fit moves the mean — the disagreement is with what the belief believed
```

## `DoorBelief::note_model_error`

Original line 989:

```cpp
    // Task E: the model error of the last mask frame, as variances on s and w (m^2), IN INFORMATION FORM. The frame's residuals
    // (hull width - mask width, px; predicted - measured midpoint, px) have predicted variance S = J^2 Sigma + R; trusting
    // them would move the coordinate by  d = Sigma J r / S  (the Kalman gain times the residual) and the error is d^2. A
    // frame with no lever on the coordinate (J -> 0: oblique, edge-on) gives d -> 0 — no information, no blow-up, no clamp;
    // a frame that agrees (r -> 0) gives 0, so the error decays with every agreeing view. It never moves the mean and is
    // REPLACED each mask frame (not accumulated).
```

## `DoorBelief::p_hinge_`

Original line 1004:

```cpp
// Task 15: P(the believed hinge); 1 = the single-hinge model
// Task 15: the leaf angle's σ (rad), for the mask frame's along-wall common mode
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 9 (at `7da09da1`):

```cpp
 *   State θ = [s, w, h]   (3 DOF)
```

Line 19 (at `7da09da1`):

```cpp
 * ONE panel primitive ⇒ n_prims()=1, responsibilities → [panel, clutter]. There is NO orientation
 * ambiguity (the wall fixes yaw), so the chair's 4-way resolve_orientation / flip accumulator / mode
 * posterior are GONE. Inference is the shared recursive variational-Laplace filter (3×3 Σ). Pure Eigen,
```

Line 71 (at `7da09da1`):

```cpp
    // ── Leaf articulation (openable door, M0) ────────────────────────────────────────────────────
    // The hinged panel's opening angle + which aperture edge it hangs from. NOT part of theta (theta is [s, w, h, d]; d, the leaf plane's depth, since Task 5b)
    // and the shared inference engine is untouched. M0 pins phi = 0 (leaf flush in the aperture, so every
    // geometry consumer reduces exactly to the old wall-plane behaviour); phi becomes a fitted DOF in M1
    // and hinge/swing become discrete hypotheses in M2. Authored by DoorFitter::make_belief_params.
```

Line 83 (at `7da09da1`):

```cpp
    // ── Priors (seed Σ diagonal). s is the localised DOF (BROAD); w,h are STRONG template priors. Because
    //    the shared engine's prior is TEMPORAL (it pulls each frame toward the PREVIOUS state, not a fixed
    //    template), a strong w/h prior is realised as a tight seed Σ + tiny process noise: Σ_ww/Σ_hh stay
    //    small so the per-frame prior keeps re-anchoring w,h near their seeded 0.70/2.00, and only sustained
    //    consistent evidence moves them. The per-frame common-mode on w,h (below) caps how far any single
    //    mask can push them. No gate — the arbitration is a covariance ratio. ──
```

Line 249 (at `7da09da1`):

```cpp
    // Estimated per cycle (DoorFitter::estimate_phi) from silhouette agreement with actuation prior;
```

Line 255 (at `7da09da1`):

```cpp
    // 1-D Kalman update on [s, w, h] through Σ's first column. No-op if var <= 0 or non-finite.
```

Line 272 (at `7da09da1`):

```cpp
    // PDA update of augmented [s, w, h, b] observing z = s + b (H = [1 0 0 1]) with innovation nu,
```

Line 422 (at `7da09da1`):

```cpp
    // [s + b, w, h] on augmented [s, w, h, b]. Caller removes pose chain from frame common mode since b carries it.
```

Line 752 (at `7da09da1`):

```cpp
    // Unnormalized mixture terms [panel, clutter] at p (likelihood×prior). Shared by responsibilities()
    // (normalizes) and association_nll() (sums).
```

