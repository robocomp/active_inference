# Code history: `door_concept/src/core/door_fit.cpp`

Comments moved verbatim from `door_concept/src/core/door_fit.cpp` (base `b56383ace917`).

## `File scope`

<!-- original line 1 -->
> door_fit.cpp — see door_fit.h. MOVED from door_fitter.cpp (e902bf7f) with its comments: ensure_instance's DSR-free
> half, observe, run_inference, estimate_phi, refresh_geometry, associate_wall, seed_bearing_hypothesis,
> compute_projected_roi, compute_chain_cov, the two CSV rows, confirm_only / motion_magnitude / periphery_penalty.

<!-- original line 6 -->
> point_in_polygon — the containment rule, shared with the birth test
> DU1: the leaf field's slide prior, var(s + b)

<!-- original line 9 -->
> Task C: the robot body in the aperture as evidence about the leaf
> the phi channel as pure functions (tested offline)
> try96: wall registration, the opening's through-span, the registration offset
> rc::support_bank:: adapter (SHARED bank)
> the leaf side as a remembered probability

## `credit_view`

<!-- original line 29 -->
> ★ONE VIEW, ONE OBSERVATION (Task D-C round 2; door_view_pool.h's similarity): the credit of a look from `cam` at the aperture —
> its NOVELTY 1 − sim against the last credited view (bearing from the door in units of its angular half-size, range in units
> of its half-diagonal), less what was already credited since that anchor view, so a slow drift adds up to one observation per
> door-size of motion and a still sensor adds nothing. Once the view is wholly new the anchor moves there. Shared by the mask
> frame (bearing_view_*) and the low LiDAR's along-wall span (along_view_*).

## `resign_leaf_llrs`

<!-- original line 56 -->
> Fix round 1 (M-1): the hinge / swing log-odds are relative to the belief's leaf; a (re-)created belief may hang it the other
> way, and then the same evidence reads with the opposite sign.

## `DoorFit::make_belief_params`

<!-- original line 195 -->
> DU1: no constant process noise — Q is inferred around the door's permanence prior (door.concept.toml, door_permanence.h).

<!-- original line 209 -->
> Task 5b: the leaf plane's depth d beyond the wall line: mean 0 (the free-space polygon closes ON a shut leaf), variance
> T²/12 + σ_b² (where in the wall's thickness T the leaf hangs relative to the wall beside it, plus the polygon's
> registration error σ_b — the same T and σ_b as the wall band). See DoorBeliefParams::recess_prior_m.

## `DoorFit::refresh_geometry`

<!-- original line 244 -->
> ★THE APERTURE'S PLANE IS ITS WALL'S LINE (2026-11-12, clean58 door_3). Owner: "doors have to be aligned with walls".
>  clean58: door_3 (the bathroom's DOOR_0) was born while the bathroom was provisional, and its wall frame was authored on the
>  proto outline's FRONTIER edge across the mouth of the unseen west alcove — perpendicular to the south wall the doorway is cut
>  in. Nothing re-authored it after promotion (the frame was set once, in run_inference), so the published door stood across the
>  wall: centre 4 cm from the wall line, yaw 89° off it, half in the room and half out.
>  THE MODEL. The aperture is a hole IN its wall, so its plane offset e (across) and yaw ψ ARE the carrying wall's line. In this
>  belief nothing else observes them: the masks and the LiDAR observe the LEAF, whose depth from the wall line is the DOF d (prior
>  σ_r² = T²/12 + σ_b², where σ_b, the outline's registration, is this line's σ). The wall line enters as a Gaussian factor on
>  (e, ψ): N(e; line, σ_e²), σ_e = Existence.BoundarySigmaM (the outline's positional σ, the σ the along-wall support and the wall
>  band read); N(ψ; line's direction mod π, σ_ψ²), σ_ψ = √2·σ_e / L — the direction of a line through two corners L apart, each
>  placed to σ_e. Because the data-only information on (e, ψ) is zero, the posterior IS that factor: its mean is the line, which
>  is where the frame is put (DoorBelief::reframe_onto_line), and d is re-expressed so the leaf's DATA stays where it was seen
>  while d's prior (relative to the wall) follows the line. The factor is REPLACED each cycle, never accumulated — the frame is
>  recomputed from THIS cycle's outline, so it follows room_concept when it moves a wall. ψ is mod π (u is taken within ±π/2 of
>  the frame's, so either face works and the hinge/swing labels keep their meaning).
>  WHICH WALL: rc::door::door_carrying_run — the existing in-band rule (the field's own-wall depth band, the run carrying the centre,
>  no nearest-wall fallback) asked from each wall's side, so a frame skewed off its wall (door_3) can still find it. No wall
>  carries the door ⇒ no term (the frame stays as it is), logged on the change. A PROTO room's outline is a frontier, not walls:
>  no term — a proto-born door gets it on the first cycle after promotion. The along-wall support (below) and the existence
>  prior (existence_update.cpp prior_of) read door_carrying_wall, built on the same door_carrying_run: one definition.
>  ⚑ σ_ψ and σ_e do not move the mean (the factor is the whole posterior); they are logged, and they become weights the moment
>  anything else observes the aperture's plane.
>  ★SOFT MEMBERSHIP (fix 3, owner 12-13, tourDM door_24). The band switch is gone: every wall is a candidate (door_carrying_run
>  any_offset, the least move wins) and the door's membership of it is the existence prior's own band likelihood of the centre's
>  offset (wall_membership: 1 within the wall's thickness, a Gaussian tail beyond, under σ_e ⊕ the aperture's across sd). The frame takes the posterior's mode, and the along-wall support enters
>  tempered by ω with the old support factor carried at 1 − ω (DoorBelief::apply_wall_support): a door drifting off its wall
>  keeps the along-wall posterior it had instead of coming loose (door_24, the wardrobe front 0.5 m inside the room, ran to
>  σ_s 5.5 m when its factor was dropped).

<!-- original line 293 -->
> the FRAME is a point estimate of a two-mode posterior (on the line with ω, where it is with 1 − ω): it takes the mode —
> the mean of the two would put the door on neither (a 2.7° skew on clean58 door_3's promotion). ⚑ argmax at ω = ½, a
> decision rule over the posterior, not a tuned level; the INFORMATION (the support below) is weighted by ω itself.

<!-- original line 328 -->
> ★THE APERTURE LIES INSIDE ITS WALL (2026-11-11, clean50 door_3 — door_wall_support.h): the wall segment that carries the
>  doorway, from the room outline (door_carrying_wall: along_wall_update's extent, when the door's centre lies on it), with the
>  outline's σ (Existence.BoundarySigmaM), enters the fit as a static factor REPLACED each cycle. A proto room's outline is a
>  free-space frontier, not walls: no evidence of where a wall ends, so no support (the old factor is taken out).

## `DoorFit::associate_wall`

<!-- original line 377 -->
> Associate the door to the room-polygon wall that holds its aperture: rc::door::associate_wall (door_standpoint.h)
> — one vote per observed point for the wall its sightline from the camera leaves the room through (or, with no
> usable camera, for its nearest wall), collinear-merged into the logical wall, normal INTO the room whatever the
> polygon's winding. ★Why sightlines and not the centroid (2026-10-12): an open leaf at a corner lies in the line
> of the PERPENDICULAR wall, so the centroid's nearest edge is that wall and the door is fitted as a closed one
> in it (door_24: a swung leaf behind room_1's partition became a phantom door in the partition, and its
> approach standpoint landed outside the room). See the header of door_standpoint.h.

## `DoorFit::observe`

<!-- original line 543 -->
> Task D-C: the age of what the identity row will remember

<!-- original line 553 -->
> MINIMUM-HEIGHT evidence: the top of the observed support (room frame; floor = 0).
> 
> ★A MASK'S TOP IS A LOWER BOUND ON THE DOOR'S TOP, AND THE ESTIMATOR MUST BE ONE-SIDED.
> Every way of seeing less than the whole object — border clipping, occlusion, and (the one
> that bit us) the segmenter returning the door in PIECES — pushes the observed top DOWN.
> Nothing pushes it up: you cannot see more door than there is. So a low reading is evidence
> about the view, never about the door, and it must not move the estimate.
> 
> The comment here already said "never let it drag obs_top_z down" — the symmetric EWMA
> below did exactly that, and it is what killed door_17 on 2026-09-09. YOLO-sem split the
> door into two masks; the assigned slice was the LOWER piece, topping out at ~1.27 m;
> obs_top_z decayed 2.09 -> 2.03 -> 1.91 -> 1.78 -> ... -> 1.47, crossed MinHeightM 1.80,
> and the min-height prior then removed a door in plain view at exactly -1.5 nats/cycle
> (exist_short_gain) — while the silhouette channel was charging ZERO absence
> (free_eff 0.00) and the RGB contour channel was affirming it at +2.83 every cycle. Only
> trunc_frac was guarded, and a fragment is not border-clipped: it is complete and small.
> 
> ⚠THE TRADE, stated: a one-sided estimator cannot come back down, so a single spurious
> tall mask pins the door tall for ever and this prior can no longer fire on it. That is
> the correct direction to fail — the prior exists to reject things DEMONSTRABLY too short
> to walk through, and shortness can only be demonstrated by seeing the whole object.
> Believing a fragment about the top is how it deletes real doors.

<!-- original line 584 -->
> The best lower bound is the tallest one seen: a running MAX. ★It used to EWMA UP from
> the first reading (a = 0.05), and that is the same bug as door_17 entering from the other
> end: a door first seen in a fragment starts LOW and crawls up more slowly than the
> confidence below accrues. try46 (2026-10-17), door_1 re-seen from room_2 after a crossing:
> seeded at 0.85 m, had crawled to only 1.40 m when conf reached MinHeightConf 0.30, and the
> min-height prior deleted an open door the robot had just driven through.

<!-- original line 592 -->
> Confidence still accumulates on EVERY untruncated look: we did examine the door,
> whatever the piece showed. Otherwise a run of fragments would leave the prior
> unable to act at all, which is a different failure from the one being fixed.

<!-- original line 598 -->
> Task D-C review C1: the mask's sides (DoorObservation::mask_cols)

<!-- original line 621 -->
> ★A POINT ANOTHER OBJECT ALREADY EXPLAINS IS NOT EVIDENCE FOR THIS ONE (SHARED, common/exclusion).
> Occam, stated locally: growing this object's extent to cover it buys no likelihood and costs
> complexity, so the fit stops there of its own accord — no clamp, no arbitration, and an ABUTTING
> neighbour pays nothing because it does not overlap. The point's z is part of the question: a claim
> is a VOLUME, so a hood over a worktop shares its footprint without sharing its space.
> Measured 2026-08-17: bottle_2 walked its radius to 4.51 m, converging on a flat disc at worktop
> height — the worktop's own returns, admitted as evidence of bottle.
> ★The claim set is the DoorCore's ONE per cycle (Task 4b: the worker's second graph walk is gone).

<!-- original line 638 -->
> Same SDF the belief fits with (door_geometry.h), evaluated at the cached leaf pose —
> there is no longer a second, independently-derived panel SDF that could disagree.

<!-- original line 669 -->
> (Was: a fallback reading candidate/residual points written directly on the door node — last_sensing_frame_att,
> candidate_pts_att. No agent writes them on a door node, so `last_frame > last_frame_seen` was always -1 > -1:
> no fresh data. That is what this returns.)

## `DoorFit::run_inference`

<!-- original line 687 -->
> ★A FRAME AUTHORED IN A PROVISIONAL ROOM IS PROVISIONAL (2026-11-12, clean58 door_3 / clean51 door_3): it came from the door's
>  own evidence (frame_from_evidence below), and for a doorway seen THROUGH (the depth under the mask is the next room's far
>  wall) that evidence places the centre beyond the wall by the depth of the room behind it. Once the room is promoted its
>  outline IS walls, and the first mask that arrives associates the door exactly as a door born in a promoted room
>  (associate_wall: each point votes for the wall its sightline leaves the room by) — the belief is re-seeded from it, with this
>  cycle's mask when there is one, else with the points and camera it was framed from (kept for exactly this: after promotion a
>  seen-through door's masks are read at the wall, its centre is beyond it, and nothing would associate). The leaf's
>  articulation (hinge, swing) is carried over, relabelled if the new wall direction is reversed.

<!-- original line 726 -->
> The camera the points were seen from (room frame, current pose; ALWAYS check the optional). Without
> it every point votes for its nearest wall — the old rule, which is what a missing pose can support.
> ★Task D-C (rtD1i door_5): ONLY POINTS THAT WERE SEEN VOTE BY THEIR SIGHTLINE. With no mask points (a door RESTORED
>  from memory, a carried door) the "point" is the remembered place, and a ray from wherever the camera stands now
>  to it is not a sightline anything was seen along: re-entering room_1 behind the partition, that ray crossed the
>  partition first and every restore of DOOR_0 was initialised IN THE PARTITION (yaw 1.547 for a remembered −3.20),
>  which room_concept then reused as its aperture. With no observation the place is the only evidence: the door
>  belongs to the wall it lies on (the nearest-wall rule).

<!-- original line 756 -->
> ★A PROVISIONAL ROOM'S OUTLINE IS A FRONTIER, NOT WALLS (2026-11-12, clean58 door_3): associate_wall framed door_3 on the
>  frontier across the unseen alcove's mouth — perpendicular to the wall its doorway is cut in — and the line below then
>  projected the detection 2.33 m along it. The frame and the centre come from the door's OWN evidence instead
>  (door::frame_from_evidence: the detection's centre, the orientation from the points' depth gradient, or facing the
>  camera with a uniform yaw when the detection carries none; a remembered pose keeps its yaw). After promotion the
>  wall-line factor (refresh_geometry) puts the plane on the wall that carries it.

<!-- original line 787 -->
> review M-1: a remembered door's pose (place AND yaw) picks its wall

<!-- original line 795 -->
> ★WHERE ALONG THE WALL: where the mask's sightlines MEET it (associate_wall's seen_at), not the perpendicular foot of
>  the points' centroid. The two agree for a leaf on the wall; for depth that is not on the wall — the next room
>  seen through the opening, or an occluder in front of the door — the foot of the perpendicular is off by
>  (depth off the wall) × tan(view obliquity), while the ray meets the wall where the door was seen (chat_e2e13
>  door_24: centroid 2.8 m short of its wall). No camera / no sightline: the centroid, as before.

<!-- original line 863 -->
> ★Task D-C round 2 (tour3C): A REMEMBERED PLACE IS NOT A BIRTH SEED. A door restored from memory came back with the
>  birth seed's σ_s = Door.PriorAlongWallStd 0.6 m although its place had been fitted to a few cm before the room was
>  left; at that width the LiDAR's along-wall association took the open stretch past its wall's end, 1.2-1.5 m away,
>  for its opening and slid it there (tour3C DOOR_0, then removed by the wall-band prior). The memory's own precision
>  (IdentityRow::place_sd) plus the room polygon's registration on re-entry (Existence.BoundarySigmaM, the σ the band
>  prior and the recess prior read) is what the remembered place is known to. A row without the column keeps 0.6.
> (Review M3) place_sd is the σ of the aperture CENTRE (s + w/2); it seeds σ_s with zero cross terms to w — the
>  centre's σ is the larger of the two placements a restored door can be off by, so this errs wide (conservative).

<!-- original line 878 -->
> M-1

<!-- original line 890 -->
> ★the cycle's clock (door_fit.h): was steady_clock::now(), read here mid-cycle

<!-- original line 892 -->
> DU1: the time since the belief's last predict, integrated by the next predict on the INFERRED Q (k = dt / T₀ periods).
> Unknown (the instance's first touch) ⇒ one period.

<!-- original line 896 -->
> stale: age on the agent clock (DU1: always — the inferred Q, not a freeze switch)

<!-- original line 902 -->
> ★THE LEAF ANGLE IS A LIDAR QUANTITY; A MISSING CAMERA MASK MUST NOT FREEZE IT (2026-10-12).
> estimate_phi() has had no camera precondition since 2026-09-14, but it is only reached through
> refresh_geometry(), and this early return skipped that — so a door the detector stopped labelling
> kept its last phi, and its last phi_curve, for ever. Live try15: the crossed door's mirror door_29
> lost its mask at 10:23:59, sat at phi = 2.09 rad through a manual CLOSE and a re-OPEN, and published
> door_open_prob = 0 from a curve nobody had refreshed. The aperture belief still ages (above) and is
> not re-fitted; only the articulated coordinate is re-estimated, from where the rays stop.

<!-- original line 913 -->
> Fresh path: update()/predict() below integrate the inferred Q over the time since the last touch (DU1).

<!-- original line 948 -->
> ★Task D-C round 2: ONE VIEW, ONE OBSERVATION — FOR THE WHOLE FRAME (DoorFrame::weight). The mask of a parked camera
>  is the same mask every frame (the sim tapes: its midpoint column varies by 0.00-0.10 px while parked), seen through
>  the same pose error, so re-adding it each frame is the same observation counted hundreds of times. Fix round 1
>  credited only the mask's SIDES by novelty and still added every frame's POINTS at full weight: rtD1i counted ~40
>  frames of one parked view taken while room_concept's heading was 8.7° wrong (it published ~1°) as 40 independent
>  looks — s settled 0.46 m off at σ 0.067 and, with no process noise on s, never recovered; the later right views'
>  evidence went into the registration offset b instead. Each frame is credited by its NOVELTY 1 − sim against the
>  last credited view, sim the view similarity door_view_pool.h uses (bearing from the door in units of its angular
>  half-size, range in units of its half-diagonal): a still camera adds nothing, a camera that moved by a door's
>  half-size adds a full observation. A frame without a camera pose cannot be placed in a view and counts once.

<!-- original line 975 -->
> Task D-C review C1 / round 2: the mask's sides (DoorFrame::bearings, rc::MaskBearings) — the ZED pinhole and the
> cycle's camera pose. A side within one mask cell (6 px, door_existence.cpp MaskCells::CELL) of the image border
> is CENSORED — the door may continue past it. Variance per side (px²): the per-point position noise R at the door's
> range, carried to the image (fx²·R/r²), plus the column's own quantisation (1/12 px²), independent between the
> two sides; and the pose chain at the door perpendicular to the ray (fx²·σ⊥²/r²), ONE error moving both sides — the
> fix-round-1 variance had no pose term at all. Both scaled by the frame's view credit, as everything it says is.

<!-- original line 1002 -->
> ★THE MIDPOINT PINS PLACEMENT; IT MUST NOT BUY A WIDTH WITH A MASK THAT IS NOT THE PREDICTED HULL (task W). The
>  predicted extent is the hull of the jambs AND the believed leaf's free edge; the detector's mask of a FAR,
>  half-open door covers a part of it (ab7_A1 / ab7_C1: 116 px of mask against 200 px predicted at 2.8 m, midpoints
>  124 px apart = 14 σ of the sides' pixel noise). Every other channel pins s; the only free coordinate left to
>  absorb a 14 σ residual was w, and one 709-px frame took w 1.00 → 0.75 against a 0.06 prior. The generative
>  model of a mask is "a contiguous part of the hull, plus pixel noise": the midpoint of that part sits anywhere
>  within the hull, so the width the hull and the mask disagree by (ΔW) is the midpoint's own variance, ΔW²/12
>  (uniform), shared by both sides. A mask that IS the hull (ΔW → 0) keeps its full precision — no gate.
>  Evaluated at the pre-update mean (not inside the GN loop): a state that narrows its hull to match the mask must
>  not also earn a tighter likelihood for it.
> Task E: only a replay probe turns the term off

<!-- original line 1028 -->
> Task D-C round 2: the across-wall projection for d (DoorFrame::chain_cov_n).

<!-- original line 1033 -->
> try96: the mask is displaced by the same registration offset b as the LiDAR (one pose registers both): the pose
> chain + range term is b's (door_opening_edges.h), so the frame keeps only its own motion smear, and the fit is
> re-expressed as a measurement of s + b (DoorBelief::update_sharing_offset).

<!-- original line 1038 -->
> (b is ALONG the wall only: the across common mode keeps the chain)
> ★NO FREEZE SWITCH HERE. What used to gate this update is now stated in the generative model
> instead: the aperture carries no constant process noise (DU1: Q inferred around its permanence, door_belief.h), so its
> precision grows with evidence and its mean stops being dragged by a swinging leaf without any
> moment at which the code changes behaviour. A boolean freeze also had a defect this does not:
> it keyed on model_stable, whose convergence test INCLUDES phi, so the aperture unfroze exactly
> when the leaf started moving — the one time it most needed to hold still.
> Task 15: the mask is explained under the HINGE MARGINAL — the leaf from the believed jamb with P = σ(hinge_llr), and
> from the other — so a wrong hinge cannot slide the aperture a width to make its leaf fit (try75 leg 1).
> ★ clean60 2026-11-13 (door_3 s 0.23→0.42 m in ONE mask frame, +0.2 m from truth, after 10 s unobserved): this update
>   used to weight the mask's s-evidence with the hinge P and φ σ left by the PREVIOUS cycle's leaf channel, then the same
>   frame's leaf evidence (−2.8 nats) flipped the hinge — the frame that changes the hinge belief did not weigh its own
>   evidence with it. The leaf channel (LiDAR only, no dependence on this mask) now steps FIRST, on the aperture as
>   believed before this frame, so P(hinge) and σ_φ handed below are the posterior AFTER this frame's leaf evidence
>   (phi_sigma is the four-filter mixture's width, not the MAP's). The marginalisation over the two jambs is the
>   belief's own (p_hinge_ weights both leaf primitives). A first frame (aperture just authored) keeps the old order.
> ⚑ DU1 (volatility): estimate_phi's along-wall fuse (fuse_along_wall) therefore runs BEFORE this cycle's predict. It
>   learns against the un-predicted belief with a ZERO interval (elapse() above only announced dt; the predict inside the
>   mask update below integrates it), so volatility.h adds its factor to the PREVIOUS interval's window entry: its data
>   count as evidence for a move in any earlier interval, but not for one inside this cycle's dt — that interval opens
>   with the mask update after it. Known mis-attribution of one cycle (≈ 0.1-0.3 s); the move is then picked up by the
>   next cycle's fuse. Not reordered here: the leaf channel must step first (above).

<!-- original line 1104 -->
> ★THE EXISTENCE CHANNEL SCORES THE PLACE, NOT THE LEAF'S POINT ESTIMATE (2026-11-12, chat_e2e13 door_22): `sup`'s x is the
>  share of the support no door AT THIS PLACE explains, so the leaf angle — a nuisance of that question — is marginalised over
>  its posterior (this cycle's phi_curve, estimate_phi ran first). door_22, restored closed DOOR_0, carried phi 81° σ 25°
>  from LiDAR alone; its first mask in 25 min lay on the closed leaf plane, x = 1.00 at the 81° point estimate, and that one
>  frame removed the real door (sup dl −1.95). The fit's own clutter share (last_clutter_frac, logged) keeps its meaning:
>  how well THIS state explains the mask.
> ONE-MODEL: x under ALL FOUR hinge × swing hypotheses of the leaf channel (DoorBelief::leaf_mixture); the single-swing marginal
> calls a leaf seen side-on on the swing side the belief gave 0.1 all clutter (chat_e2e18). Not initialised yet: the old marginal.

## `DoorFit::log_phi_csv`

<!-- original line 1177 -->
> One row per estimate_phi() call — EVERY call, mask or not. The ai2 row above is written only on the mask
> path, so the LiDAR-only cycles (no detection: exactly the ones where the leaf angle collapsed in try42)
> left no trace. Path = the ai2 path with "_phi" before the extension; off when that is off.

<!-- original line 1189 -->
> t_ms: the cycle's wall clock (the input's t_wall_ms) — was system_clock::now() read here (diagnostic column).

## `DoorFit::estimate_phi`

<!-- original line 1272 -->
> ★NO CAMERA PRECONDITION. This used to return when the camera, its pose or the mask stream was
> missing — so a door out of the camera's view could not have its leaf angle estimated at all, even
> with LiDAR rays passing straight through its aperture. The leaf angle is a LiDAR quantity now.

<!-- original line 1276 -->
> Where the command says the leaf should be right now. Pure prediction from our own request.
> ★the cycle's clock (door_fit.h): was steady_clock::now(), read here mid-cycle

<!-- original line 1280 -->
> ★HOW FAR COULD THE LEAF HAVE SWUNG SINCE WE LAST LOOKED? That, and nothing else, is the width of
> the prior. A door is a passive object: between two frames it moves by at most (its own maximum
> rate) x (the elapsed time), whether the mover is our actuator or a person. So sigma comes from the
> rate the provider advertised — or the same generic 2 rad/s the step limiter below already uses —
> times a MEASURED interval, not a per-cycle constant. Long gap, wide prior; fast loop, tight one;
> first ever look, no prior at all.
> ★ try102 (2026-10-19): THAT WIDTH IS NOW ONLY THE COMMANDED SWING'S. Without a command the leaf is HELD and moved at
>   an inferred hazard (rc::door::leaf_channel_step): the generic 2 rad/s diffusion that stood here widened σ by
>   0.2 rad per unmeasured cycle, so a parked robot 5.5 m out forgot an open door in ~1.5 s — phi read the uniform's
>   mean 60° and P(passable) its mass above 72.5° (0.33-0.37) for 40 s, twice (ai2_log_phi.csv rows 4264-4301).
> the COMMANDED motion's rate

<!-- original line 1295 -->
> While our own command runs: the commanded trajectory, its width compounding with the swing it could have made in dt
> (never tighter than the grid resolves, never wider than the range — rc::door::phi_prior_sigma, 2026-09-13).

<!-- original line 1314 -->
> ★ A FACE BACKED BY A CROSSING KEEPS ITS LEAF (FACT_HOLD, spec 2026-10-29 Rev 3). The body went through: that is the
>   observation of the leaf, and views from in or near the doorway cannot outweigh it (pingpong2: door_1's leaf re-judged
>   from inside the doorway, the entry face inherited "shut"). Our own command still moves it (close-behind).
>   ★ 2026-10-31 (user: "hold both"): held WHATEVER the prior — pingpong13 door_6, the entry mirror, carried the
>   remembered 85 deg as a prior, so the old `and not have_prior` let it be re-estimated from inside room_1: 85 -> 66.6
>   deg, P(passable) 0.045, RETRACTED, `open` on an open door, door_wont_open. Only our own swing moves a backed leaf.

<!-- original line 1323 -->
> ─── THE CAMERA DOES NOT SCORE THE LEAF ANGLE (removed 2026-09-14) ─────────────────────────────
> ★The semantic "door" mask labels the doorway FRAME, not the leaf. Once the leaf swings out of the
> aperture the mask still covers the opening, so mask overlap kept voting "shut" on an open door.
> Measured live 2026-09-14, door_19, robot driven through it: at the chosen angle the mask supplied
> 0.166 of the weight against the LiDAR's 0.038, phi parked at 5 deg, door_open_prob fell to 8e-27,
> and room_concept could not register the crossing. The contour channel meant to rescue it
> contributed 0.000 over the whole run.
> ★AND THE MASK WAS A PRECONDITION: with no door pixels every hypothesis was skipped, the curve came
> out empty, and the LiDAR likelihood below was never consulted. The camera stays what it is good at:
> EXISTENCE evidence (the geometry channel of existence_update.h). The leaf angle comes from where rays stop.
> ─── THE HINGE BRANCH: free energy over phi alone, against LiDAR points on the leaf ──────────
> ★THE SAME MINIMISATION THE AGENT ALREADY RUNS, RESTRICTED TO THE ONE ARTICULATED COORDINATE. The
> aperture is held because a hole in a wall cannot move, so the swing has nowhere to go but into the
> parameter that swings — which is what breaks the s<->phi degeneracy rather than arbitrating it.
> ★SELECTION IS BY THE MODEL, NOT BY A RADIUS. A leaf swung 90 deg reaches a full aperture-width out
> from the wall, so the agent's 0.5 m ownership circle about the aperture excludes exactly the points
> that carry the angle. What belongs to this door is what the LEAF COULD REACH: the swept disc of the
> hinge, plus a band for thickness and range noise. That is a statement about the kinematics, not a
> tuned neighbourhood.
> ─── RAYS THAT INTERROGATE THIS DOORWAY ───────────────────────────────────────────────────────
> ★SELECT BY THE PATH, NOT BY THE ENDPOINT. The rays that matter most are the ones that went THROUGH:
> their endpoints are in the next room, metres from the door, so any endpoint-proximity test discards
> precisely the evidence that an aperture is open. A ray belongs to this doorway if its SEGMENT
> passes through the cylinder the leaf can sweep — whether it stopped there or flew on.
> The search grid. ★RANGE AND RESOLUTION BOTH DECLARED; the step COUNT is derived from them.
> (Task 11 fix round 1: one definition, rc::door::phi_grid, shared with the passage anchor's φ curve.)

<!-- original line 1359 -->
> ★THE ALONG-WALL SLIDE IS A NUISANCE OVER ITS HONEST SUPPORT (+-w/2), and the ray selection follows it
> (door_phi_posterior.h has the why: a carried mirror sat 0.23-0.40 m from the real doorway).

<!-- original line 1362 -->
> PF3: replay-only reference path (false in the agent)
> ★THE SLIDE'S PRIOR IS WHERE THE BELIEF PUTS THE APERTURE (2026-10-13): N(0, var_s) from the aperture's own
> posterior. A fitted door (σ_s ≈ 6-11 cm) cannot be "explained" by a shut leaf slid 0.55 m onto the wall beside it
> (try44: every collapse to phi≈0 had lat = -0.55); a freshly carried mirror, whose placement IS uncertain, keeps
> the wide support that ±w/2 was introduced for.
> DU1 round 1: the sweep sees the aperture at s + b (b = the scan's along-wall registration offset), so the slide's prior
> is the variance of s + b (rc::door::sweep_slide_var), not Σ_ss alone — the constant Q DU1 removed was standing in for Pb.

<!-- original line 1373 -->
> try97: the room the sensor stands in is part of the scene — its walls, less the door's own (rc::door::room_walls_beside).
> The field explains returns on them under every leaf hypothesis (so the selection keeps returns short of the doorway
> plane: a leaf swung toward the sensor is seen, and a corridor wall is not taken for one), and the registration
> attributes them to their own wall instead of the door's.

<!-- original line 1380 -->
> Task D-C: the room walls are placed with the polygon face's own uncertainty (Existence.BoundarySigmaM — the σ the
> wall-band prior reads), a common-mode offset per wall marginalised in the field, as the door's own wall's depth is.

<!-- original line 1386 -->
> ★try96: THE SWEEP IS REGISTERED TO THE WALL IT SEES before any doorway likelihood (door_opening_edges.h). A heading /
>   across-wall error of the room's pose misregisters the cloud in the room frame (try96: 14-20°, 0.3-0.45 m for ~30 s ⇒
>   the hole appeared 1.4 m along the wall); the rotation and the across offset are measured from the wall's own
>   returns beside the opening and undone about the sensor. Unregistrable (few wall returns) ⇒ the sweep as given.

<!-- original line 1396 -->
> The model's copy (M-6) holds the last registration while nothing contradicts it — and is RESET when a sweep of
> this door arrived, its field of view COVERED the wall window beside the aperture, and the wall did NOT register
> (fix round 2): the wall stopped being registrable, so an old offset is no longer evidence. ★ A sweep that does not
> cover the window (robot turned away) looked at nothing about it ⇒ held, like no sweep at all.

<!-- original line 1403 -->
> ★Task 5b: THE FIELD RUNS IN THE WALL-REGISTERED FRAME, the leaf plane's depth d in the ROOM frame. Registration moved
> the sweep by reg.depth along across_u so the wall it sees lies on the polygon line; d is measured from that line in
> the room frame (the mask's frame), so the part of d that is the wall's own registration offset is already undone in
> the sweep. In the registered frame the leaf stands d + reg.depth beyond the wall line (reg.depth > 0 is INTO the
> room, d > 0 out of it). One plane, expressed in the frame each sensor is in — not a second estimate.

<!-- original line 1417 -->
> ★SELECT BY THE PATH, NOT BY THE ENDPOINT — a slab through the aperture plus the jamb band; see
> rc::door::select_doorway_rays (the selection used to live here, unchanged but for the slide).

<!-- original line 1441 -->
> ─── THE CURVE: LiDAR likelihood × the swing prior ─────────────────────────────────────────────
> ★THE FULL-FIELD RESPONSE (2026-09-16), NOW TEMPERED BY WHAT THE FRAME DISCRIMINATES (2026-10-13).
> DoorBelief::phi_field_loglik: same per-ray density as phi_field_likelihood, the slide marginalised over
> +-w/2, and the joint log-likelihood raised to n_eff/n_inf — a frame that sees a sliver of the leaf
> carries a sliver of evidence instead of a delta.
> ★THE HINGE IS MARGINALISED (Task 11, try69): the leaf is also scored hung from the OTHER jamb, the curve below is
> the hinge mixture, and the hinge's own log-odds accumulates — see rc::door::phi_hinge_marginal for why one config-
> pinned hinge made an open door read shut from room_2. The geometry then hangs from the MAP hinge.
> ⚑ Fix round 1 (cost): the second jamb doubles phi_field_loglik, so it is scored every cycle only while the hinge
> MATTERS (hinge_question_live: the passage anchor serves this door, or one of its affordances is claimed) and on a
> stride of kHingeStride cycles otherwise — a compute budget, not a model level. The log-odds accumulates, so a
> stride only slows learning the hinge for a door nobody is about to use.

<!-- original line 1455 -->
> Task 20: the SWING is marginalised the same way and on the same budget (rc::door::phi_leaf_marginal) — 4 hypotheses
> when both are scored. ⚑ Compute budget, as above: same stride, not a model level.

<!-- original line 1458 -->
> DR1: the leaf's depth is marginalised over the belief's posterior (FieldNuisance::leaf_depth_sd), never conditioned on its point
> estimate, and the wall moves with it only as far as the wall's OWN offset is uncertain in this frame (wall_depth_sd): the
> registration's measured variance when the sweep registered to the wall, else the polygon face's placement σ (Existence.
> BoundarySigmaM, the σ the room walls' common mode uses), else — no polygon — the old depth grid's own spread (uniform on
> [depth_lo, depth_hi]: (hi − lo)/√12). Which σ is the one the wall HAS, not a switch: the field's form is the same in all three.

<!-- original line 1471 -->
> DU1 diagnostic: this cycle's grid (0 = the field was not scored)

<!-- original line 1482 -->
> ★try96: the field's slide marginal is NO LONGER fused into s. Task 15 fused it every cycle as an independent
>   measurement in the room frame; under a 30-s localisation error the frames of that stretch, sharing ONE pose
>   error, were counted as hundreds of observations and dragged the aperture 1.1 m along its wall (and, past
>   ±w/2, out of reach of the true hole for ever). It also integrates every leaf hypothesis uniformly — the
>   other-hinge / other-swing mirrors that "fit at many offsets". s now takes its LiDAR evidence from the opening's
>   through-span with a persistent registration offset (below, after the leaf posterior). fr.lat_loglik stays a
>   nuisance of the φ curve only.

<!-- original line 1499 -->
> ★ Fix round 1: THE PASSAGE ANCHOR'S BEAMS, as a φ likelihood on this same grid (door_anchor_open.h), ADDED — never
>   fused into P(passable): the passability marginalisation stays passable_logit's, over the joint posterior. Each
>   anchor frame is consumed once. Its hinge axis is the one it was computed under; swapped if the MAP jamb flipped.

<!-- original line 1510 -->
> Task 20: the anchor frame scores the swing through its own log-odds (below), not through these curves; the
> field's other-swing curves lack its evidence, so this frame's swing mixture is left to the anchor's log-odds.

<!-- original line 1532 -->
> ★ Task C: THE ROBOT'S OWN BODY IN THE APERTURE (door_body_evidence.h). Passing a blocked leaf is impossible without
>   contact, so a body centre inside the opening is evidence for the φ where the leaf leaves room for it. The same curve
>   for all four (hinge x swing) hypotheses — the body does not care which jamb or side — ADDED to this frame's φ
>   likelihood, hence ε-contaminated per frame and pooled per viewpoint by the leaf channel like every other term.
>   No change (an empty curve) when the pose says the body is not in the opening.

<!-- original line 1558 -->
> ★ Task 12 fix D: the swing's evidence from the anchor's beams (the only channel that scores both swings), consumed once;
>   its sign is relative to the swing it was computed under. ★ try102: it is THIS FRAME's swing evidence, added to the
>   field's own for the same frame and contaminated ONCE with it (the anchor and the field read the same sweep), never
>   accumulated on its own.

<!-- original line 1569 -->
> ─── THE LEAF CHANNEL (try102, rc::door::leaf_channel_step): hinge × swing × φ for this frame ─────────────────────
>   ε-contaminated frames, evidence pooled per VIEWPOINT (a parked robot adds to one bounded term), and φ HELD unless
>   moved (inferred hazard) or commanded. The geometry hangs from the MAP hinge and swings to the MAP side (⚑ P = ½, the
>   MAP of a binary posterior — a decision level, as before).

<!-- original line 1584 -->
> ★ DS1 (b): the across-wall geometry every view of this door shares — the leaf plane's depth and the wall's registration, the
>   field's own two nuisances (above) — so the leaf channel pools the views' swing evidence with that common mode marginalised.

<!-- original line 1587 -->
> ★ DS1 (c): how much of the hypothesised leaf the walls hide from the sensor, under each swing, at the angle carried into this
>   frame (the believed jamb): a frame that can see neither swing's leaf has a swing likelihood ratio of 1.

<!-- original line 1600 -->
> ★ONE-MODEL: A SWEEP IS SCORED UNDER THE BELIEF THAT PRECEDES IT (final review 4). The existence term of this sweep's opening is a predictive
>  likelihood, so P(open) is the door's four-branch share E[1 - cos phi] BEFORE this sweep's returns formed the posterior (the same quantity the
>  camera's p_D reads, DoorBelief::leaf_p_open), the birth prior when no leaf belief exists yet. Scoring it under the posterior it just made
>  was positive feedback: the through bins first opened phi, then earned a higher P(through | door).

<!-- original line 1616 -->
> ★ DS1 (2026-12-09): ONE ROW PER VIEW-FRAME OF THE SWING'S EVIDENCE — what pulled it, from where. tour1w_p2 door_21: 42
>   correlated approach views pooled the swing from +26.9 to -0.2 nats and no log said which term or which geometry did it.
>   side = the sensor's signed distance from the wall line along across_u (> 0: the side swing +1 opens to); occ_plus /
>   occ_minus = the fraction of the leaf hung from the believed jamb at phi_est that the walls hide from the sensor under
>   swing +1 / -1 (door_leaf_channel.h leaf_wall_occlusion); lam/g = the current viewpoint's pooled λ and bounded g(λ).

<!-- original line 1642 -->
> ★ Task 11: the POOLED evidence in its absolute frame (log-odds of "along the normal") and this frame's own: a flip is
>   the pooled number changing sign, never a relabelling of it.

<!-- original line 1650 -->
> ★ The live check (fix round 1): this line must come BEFORE the aperture's σ_s collapses (σ_s printed here).

<!-- original line 1664 -->
> ─── THE CARRIED BELIEF: the channel wrote phi_est / phi_sigma — the posterior's MEAN and WIDTH, never an argmax (the
> argmax of a nearly-flat curve is noise; chasing it slid the aperture along the wall, r = -1.000, 34 cm against 41 deg),
> never a clamped mean (2026-10-13: a rate-limited mean fought its own posterior, P(passable) 1.00 -> 0.10 -> 1.00).

<!-- original line 1669 -->
> the belief's leaf looks (owner 12-14, core/open_attempt.h): when, and the interval since the last — its update latency

<!-- original line 1675 -->
> ─── WHERE ALONG THE WALL: the opening's edges, with the registration offset the frames share (try96) ────────────
> rc::door::along_wall_update (door_opening_edges.h): the through-span of the REGISTERED sweep is a measurement of
> s (the aperture contains it), associated against clutter with P(the door shows a span) = E[1 − cos φ] under the
> posterior just formed, and fused with the scan's along-wall registration offset b as a persistent state.
> σ0² = the pose chain's along-wall variance + the static range term — the common mode the mask frames carry.

<!-- original line 1712 -->
> Task D-C round 2 (tour3C): the aperture stays in its own wall — the extent the polygon gives it.
> ★ pingpong1 (2026-10-30): ONLY WHEN THE POLYGON'S EDGES ARE WALLS. A provisional room's polygon is room_concept's
>   free-space ring, and at the doorway the robot entered through it runs ACROSS the hole, as wide as the free space
>   seen in it — room_2's edge there was 0.60 m (x −0.33..+0.27) for a 1.00 m door. Read as "the wall this doorway
>   is cut in" it says the aperture must fit in 0.60 m, which nothing can satisfy; the Φ factors then favour the span
>   that sits furthest along that edge (a 1-bin through-sliver at its +x end over the true 0.53 m span), and the
>   entry mirror door_2 slid +0.28 m off the hole in 10 cycles (σ_s 0.5 → 0.1), its hinge flipped to the wrong jamb
>   seconds later, and room_concept saw the way back cross 0.20-0.26 m off the published opening (p_cross 0.914,
>   the leg failed). A frontier is no evidence of where a wall ENDS, so the extent of this door's wall is unknown:
>   the term is absent, exactly as with no polygon. It returns with the promoted layout (walls).

<!-- original line 1725 -->
> ★ONE VIEW, ONE OBSERVATION for the span too (2026-11-11, clean50 door_3): the sweep from a parked base is the same
>  span, with the same slack, every sweep — credited by the novelty of the sensor's standpoint (credit_view), as the
>  mask frame is. A span seen only from the standpoint already credited moves nothing.
>  A sweep that measured no span looked at no span: it consumes no credit.

## `DoorFit::compute_projected_roi`

<!-- original line 1765 -->
> Project the LEAF box into the image (door_geometry.h — the ROI must frame the panel the camera actually
> sees, so this follows the leaf, not the aperture). Camera convention matches the producer:
> X=right, Y=forward(depth), Z=up ⇒ col=cx+X/Y·fx, row=cy−Z/Y·fy.
> ★ CLIPPED, NOT SKIPPED (2026-10-18). Corners behind a near plane used to be dropped, and with ≥ 4 left
>   the bbox of the survivors was used: a corner just in front of the plane has X/Y exploding, so a leaf
>   swung toward the camera read roi_fill ≈ 3-4 image widths, the detector envelope gave p_detect ≈ 1e-20,
>   and NO absence was ever charged — misplaced doors after a pose flip (live 10-18: door_2 condemned at
>   p 0.018 for ever, debounce streak 0). With fewer than 4 the function returned and roi_fill kept a
>   stale value. Now each of the 12 box edges is clipped to the near plane (and fill is measured
>   in a camera aimed at the door, see below); nothing in front ⇒ fill 0.

<!-- original line 1813 -->
> ★ FILL IS THE DOOR'S APPARENT SIZE, NOT ITS FOOTPRINT IN WHATEVER THE ZED HAPPENS TO FACE (2026-10-18).
>   The detector envelope asks "is this door big enough, and not too big, to be segmented at this range?"
>   — a property of the door and its distance. Read off the live ZED frame it was a property of the GAZE:
>   live, door_3 (a phantom beside the robot) projected entirely off the image, roi_fill came out 1
>   (fill_h 0, fill_v 1), p_env 0.0013, and in 21000 cycles its removal streak reached 0.6 while the
>   panoramic silhouette — the channel that charges the absence, with its own field of view in
>   in_fov_frac — had 403 of 420 samples on it. So the leaf box is projected into a VIRTUAL camera with
>   the ZED's intrinsics, aimed at the box centre: the size it would have if looked at.
> ★ THE DOOR THE DETECTOR SEES IS THE APERTURE, NOT THE LEAF (2026-11-01, warm10's detect probe). The detector fires
>   on the doorway and its frame; the leaf box was projected here, and an OPEN leaf stands edge-on to a robot in front
>   of the opening: door_1's fill_h read 0.03 on all 128 viewpoints (2.5 m median range) while the detector fired on
>   a third of them, and the implied FOV of the logged fills ranged 30-1400 deg. The aperture box (w x h in the wall
>   plane, its thickness across, on the floor datum) gives fills that follow the range. The ROI centring above keeps
>   the leaf box: it frames the panel the servo turns to.


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 215 (at `7da09da1`):

```cpp
    // ── Leaf articulation (openable door, M0) ──
    // The ONE place the leaf state is authored, so the M0 pin cannot drift. With Openable.Enabled false
    // phi is the literal 0.0f, which makes every geometry consumer reduce EXACTLY to the wall-plane
    // behaviour (see door_geometry.h). phi becomes a fitted DOF in M1; hinge/swing hypotheses are M2.
```

Line 901 (at `7da09da1`):

```cpp
        // AIF "be-still-to-update" as CONTINUOUS PRECISION: a frame's authority to MOVE the mean is capped via the
        // per-frame common-mode (NOT per-point R), by a variance that grows with MOTION × OFF-AXIS position. Still
        // (motion→0) OR well-centred (periphery→0) ⇒ ~0 common-mode ⇒ full authority; moving AND peripheral ⇒ large
        // common-mode ⇒ the frame can only CONFIRM. No gate — "confirmation-only" is the precision→0 limit. The
        // periphery factor is why a centred mask stays trustworthy while moving (the user's exception, emergent).
        // The along-wall position uncertainty is the pose-chain XY variance projected onto u, plus range/motion.
```

Line 1103 (at `7da09da1`):

```cpp
// ─── M1: PHI AS A FITTED DOF ─────────────────────────────────────────────────────────────────────
```

Line 1105 (at `7da09da1`):

```cpp
// Score candidate leaf angles against the door mask that is actually in the image, and take the best.
// Three things make this honest rather than a way of believing whatever we commanded:
//
//  1. ★THE COMMAND IS A PRIOR, NOT AN ANSWER. While a swing we requested is in flight, the expected
//     angle is known exactly — start, target and the provider's advertised rate — so it centres the
//     search and wins ties. But every candidate is still scored against the image, and if the door did
//     not move the evidence says so and the estimate stays put. That is the difference between
//     anticipating a change you caused and asserting it.
//
//  2. ★NO EVIDENCE ⇒ NO MOVEMENT OF THE ESTIMATE. With no door mask in the frame every candidate
//     scores 0 and the search is uninformative; the estimate then follows the command prior if one is
//     live, and otherwise holds. It must never drift on an empty scoreboard — a flat likelihood is not
//     a measurement.
//
//  3. ★RATE-LIMITED. A leaf is a rigid body on a hinge: it cannot jump 90 degrees between frames. The
//     step cap is the provider's own swing rate (or a generic bound when nobody is actuating), so a
//     single bad frame cannot teleport the model onto a spurious match.
```

