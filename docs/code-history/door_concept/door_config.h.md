# Code comment history: `door_concept/src/door_config.h`

Historical comments removed verbatim from `door_concept/src/door_config.h` (base commit `b56383ace917`).

## `DoorPragmaticCfg::actuation_reach_m`

Original line 31:

```cpp
    // ⚠ApproachStandoffM IS GONE, not renamed. Where to stand is no longer a configured distance: it is
    // the MIDDLE of the actuation band, whose near edge is derived from this door's own width (the leaf's
    // swept arc) and this robot's body. A fixed 1.00 m was inside the arc of a 1.00 m leaf — the robot
    // would have been struck by the door it asked to be opened — and no single number can be right for
    // the next door of a different width. A key that is read and ignored looks exactly like one that
    // works, so it is deleted rather than left inert.
    // FAR edge of the actuation band, from the aperture plane. The NEAR edge is derived (safe_standoff).
```

## `DoorPragmaticCfg::cross_target_m`

Original line 40:

```cpp
    // ★THE CROSS TARGET IS "JUST ON THE OTHER SIDE" (2026-10-24, user): the controller's door route ends there and the room
    // switch completes the passage. > 0 ⇒ the published cross target sits this far past the aperture plane on the axis;
    // ≤ 0 ⇒ the old through-pose depth (max(CrossStandoffM, past the leaf's swept radius), door_approach_pose.h cross_target_depth). The
    // leaf can still stand in that spot: the controller slides the target outward along the axis until its footprint is
    // free on its grid (controller door_route.h) — it never moves sideways.
```

## `DoorPragmaticCfg::actuation_swing_rate`

Original line 71:

```cpp
    // ★THE PROVIDER'S SWING RATE, rad/s — and it is DUPLICATED, which is a defect this comment exists to
    // make visible rather than hide. When this agent asks for a door to be opened it predicts the leaf
    // angle as (rate x elapsed) so it is not surprised by its own action; if that prediction is FASTER
    // than the real hinge, the agent believes the door open while it is still swinging. It used to be a
    // literal 1.2f in request_door_actuation with a comment saying "matches the bridge's SwingRate" —
    // which is a coupling held together by somebody remembering.
    // ⚠MUST MATCH webots-bridge [DoorControl] SwingRate. The real fix is for the provider to ADVERTISE it:
    // DoorControl.idsl's Capabilities carries typicalLatencySec and nothing about rate, so there is
    // currently nothing to read. Extending the interface means regenerating the Ice stubs on both sides.
```

## `DoorPragmaticCfg::actuation_open_rad`

Original line 81:

```cpp
    // How far an OPEN request swings the leaf (rad; the request's apertureHint, and the anticipated swing's end). 2026-11-01
    // (user): 120 deg — 30 deg past the old 90, to set the leaf-on-the-left problem aside for now. ⚠ DoorModel.PhiMaxRad
    // (the leaf estimator's range, 120 deg) must be >= this.
```

## `DoorPragmaticCfg::phi_sigma_rad`

Original line 85:

```cpp
    // ★THE WIDTH OF THE LEAF-ANGLE BELIEF WHEN THE IMAGE IS NOT RESOLVING IT. estimate_phi() refills
    // phi_curve only from a fresh mask, and this agent's own [DoorConcept] notes record that the ADE20K
    // posterior over a plainly visible closed door collapses 0.995 → 0.048 as the robot CLOSES on it —
    // so the curve is typically absent at exactly the range from which `open` has to be taken. On those
    // cycles P(passable) is marginalised over N(phi_est, this) instead of over the curve: same question,
    // same absence of any angle threshold, weights from the belief rather than from the image. It is a
    // PRIOR WIDTH, not a measurement — 0 disables the fallback and `open`/`cross` then appear only while
    // the door is actively segmented. Published as door_open_prob_from_curve so the two never blur.
```

## `DoorPragmaticCfg::value_approach`

Original line 95:

```cpp
    // ── VALUE: what the consumer ranks these on. POLICY PLACEHOLDERS, and deliberately LOW. ────────
    // ★An epistemic gain is a measured entropy reduction in nats. A pragmatic value is the expected free
    // energy reduction from reaching a GOAL STATE — and nothing in this system currently wants to be on
    // the other side of a door. So the honest value of "cross" is near zero until a mission layer asks,
    // and these are set low on purpose: the door's offers stay VISIBLE and selectable when nothing else
    // bids, without out-bidding the fleet's exploration. When a mission layer arrives it should WRITE
    // these, and they should stop being config.
    //
    // ★★★WHOEVER REPLACES THESE: DO NOT MAKE THE PRICE A FUNCTION OF THE MEAN ALONE. IT LATCHES.
    // The intended source is the passage history ltsm_agent accumulates per doorway — a Beta posterior
    // over p(get through | I ask), folded from claimed crossings. That belief then GOVERNS ITS OWN
    // SAMPLING: the price decides whether the controller claims `cross`, and a claim is the only thing
    // that produces evidence. So a run of bad luck — two Timeouts from a door that happened to be shut —
    // drops the price, claims stop, and NO EVIDENCE CAN EVER ARRIVE TO CORRECT IT. The belief freezes
    // pessimistic with every instrument reading healthy, and the only cure is a human with a config
    // override. It is the bootstrap problem again, in the form that appears AFTER everything works.
    // The escape is the term a mean cannot express: a WIDE Beta means an uncertain doorway, and an
    // uncertain doorway is worth trying precisely BECAUSE trying it resolves the uncertainty. Price it
    // with the expected information gain alongside the pragmatic value — the same machinery as
    // room_concept's information-gain explorer and the controller's epistemic planner. This is also why
    // the history channel publishes a likelihood ratio and a conjugate posterior rather than a bare
    // ratio: the VARIANCE is not decoration beside the mean, it is the quantity the epistemic term
    // consumes, and a channel that published only a point estimate could not have an escape at all.
    // (Second, weaker answer: an inferred-volatility forgetting factor — MODEL_HISTORY §3 — decays an
    // old pessimistic posterior back toward the prior, so willingness to retry returns with time. Which
    // is also the truth about doors: one that was shut last month says little about today. α and β are
    // floats precisely so that slots in with no schema change.)
    // Agreed with ltsm_agent 2026-09-12; see [[door-pragmatic-affordances]].
    // ★Task E: NATS, on the SAME scale as the epistemic look's gain, because a door passage now weighs the two
    // (controller_door_passage.h choose_look_or_step). The approach's preference = ONE nat (a flagged unit choice, the only
    // free constant of that comparison): ~1 nat of information about the door is worth about one approach.
```

## `DoorPragmaticCfg::approach_refusal_memory_s`

Original line 131:

```cpp
    // D-A: τ of a hand-back's evidence that its standpoint is blocked (door_approach_pose.h). How long what blocks a
    // standpoint (a chair, a person, the robot's own map catching up) is expected to stay there — a model parameter, not
    // a gate: the evidence fades continuously.
```

## `DoorPragmaticCfg::actuation_provider_id`

Original line 169:

```cpp
    // ★FALLBACK ONLY (2026-10-12). The provider door is chosen PER DOOR: nearest advertised door to our
    // aperture in the provider's world frame (sim witness robot_gt_*, else this room's learned
    // registration). This id is used only when NO such frame resolves, and the request log says so. It
    // used to be passed as if an operator had picked it, which sent every door's request to one id.
```

## `DoorPragmaticCfg::actuation_open_limits_deg`

Original line 174:

```cpp
    // Per-provider-door travel limits, "DOOR_0:90,DOOR_2:110" (degrees): a wall behind a leaf stops it short of
    // actuation_open_rad (user 2026-11-01: DOOR_0 has a wall behind it at 90 deg). Empty = no limits.
```

## `DoorConfig::detect_min_fill`

Original line 210:

```cpp
    // ── DETECTOR ENVELOPE (common/detectability) — the YOLO inverse model ─────────────────────────
    // ONE model, two consumers: the epistemic planner puts the stand-off at its argmax, and the removal
    // channel weights absence by it, so a missing mask from a pose the detector could never fire from
    // reads as EXPECTED rather than as evidence the object is gone. Defaults are the fleet PRIOR, not a
    // measurement, so behaviour is unchanged until etc/config.toml sets them. The envelope is genuinely
    // object-dependent — measured max_fill 1.32 (refrigerator) vs 0.677 (table) — so every agent needs
    // its own, fitted from its ai2_log with common/detectability/tools/fit_envelope (--label fresh).
```

## `DoorConfig::ai2_clutter_structure_gain`

Original line 222:

```cpp
// density-aware clutter: shrink the clutter prior for seat-coplanar points (closes the escape valve → fixes seat_d collapse + its overconfidence). 0 → flat clutter
```

## `DoorConfig::door_move_rate_per_day`

Original line 224:

```cpp
    // DU1: NO constant process noise (AI2ProcessStdM / Yaw / Size retired: door_config_retired.h). The door's Q is inferred
    // around its class PERMANENCE prior, door.concept.toml [prior.permanence] (door_permanence.h loads it into these two):
// moves per day (= DoorBeliefParams' default; the manifest is the source)
// a move's step σ along the wall (m)
// the manifest's `source` (empty: not loaded, the compiled-in defaults ran)
    // The predict period T₀ (s) an elapsed time is counted in for the inferred Q. Σ ages on the agent's own clock EVERY cycle a
    // door is unseen (DU1: the old <=0 "freeze on stale" switch is gone — with the inferred Q a tracked door keeps the
    // precision it earned, so ageing is honest and cheap). DoorModel.VolatilityPeriodS, 0.1 s (the countable classes' 10 Hz);
    // it replaced DoorModel.AI2AgeNominalDtS, whose 0 meant "freeze on stale" — that key is RETIRED (a config carrying it is
    // refused), and a period <= 0 is refused at load (door_config.cpp): it has no meaning under an inferred Q.
```

## `DoorConfig::motion_cm_pos_gain`

Original line 245:

```cpp
    // Ego-motion "be-still-to-update" fixation (ported from table_concept motion_cm_*_gain; CONCEPT_AGENT_RECIPE
    // §"Belief invariants" → ego-motion common-mode). A moving frame's mask is ONE shared smear, so route it into
    // the per-frame COMMON-MODE (frame.chain_cov_*), NOT per-point R — per-point R averages the shared error away,
    // whereas the common-mode caps the frame's authority to MOVE the mean. Effect: geometry updates concentrate at
    // stillness; a frame captured while the robot moves only CONFIRMS. Continuous, no gate (0 at stillness).
    // Door is pose-only N=3 [cx,cy,yaw] → no size gain. std growth per m/s of motion_dotd; 0 disables.
// position (cx,cy) shared-error std per m/s — anti-DRIFT  (0.10→0.30)
    // yaw is the one that BIT: "passing by the door rotated it". This term is 0 at stillness, so a large gain has
    // NO cost on a stationary/correctly-seen door — it only denies a moving frame the authority to rotate the mean.
// yaw shared-error std (rad) per m/s      — anti-ROTATE (0.12→0.50)
    // ── "Be-still-to-update" as CONTINUOUS PRECISION (AIF-aligned; replaces the old hard gate) ──────────────
    // A frame's authority to MOVE the mean falls off smoothly with an UNRELIABILITY = motion × off-axis-position:
    // a still OR well-centred mask keeps authority (u→0); a moving AND peripheral mask loses it (u→1) so it only
    // CONFIRMS. "Confirmation-only" is the limit precision→0, not a branch — no threshold. The motion magnitude
    // combines the per-mask corruption speed (motion_dotd) with the robot's own measured ego-speed (transform
    // chain), and the off-axis penalty grows with the mask's centroid radius². Both enter the per-frame
    // common-mode (mot_*_var below) and the existence reliability weight.
// rad/s → m/s lever (tangential speed of a door ~this far away) for ego-motion
// centroid radius (focal-norm, tan of off-axis angle) at which the periphery
                                       // penalty saturates to 1; 0.50 ≈ tan(27°). Smaller = only near-axis is "central".
// motion magnitude (m/s) at which a fully-peripheral frame becomes fully
                                       // unreliable (existence weight → 0). Larger = more tolerant of motion.
    // A/B FALLBACK — the OLD hard gate (predict-only when moving & off-centre). Default OFF; the continuous
    // precision above is the live path. Set true to compare. still_*/moving_update_center_radius feed only this.
```

## `DoorConfig::ai2_obliquity_yaw_gain`

Original line 274:

```cpp
    // Obliquity yaw cap (TABLE.md §6): the backrest (the door's yaw-carrying surface) is a vertical plate, so
    // ⚠★DEAD KEY (confirmed 2026-07-31) — loaded by door_config.cpp but READ BY NOTHING. It was inherited
    // from the chair/table lineage, where a grazing view of a yaw-carrying surface inflates the shared yaw
    // variance. A door has NO free yaw DOF: the wall fixes yaw, lateral and floor, so the state is [s,w,h]
    // and door_fitter.cpp hard-sets dbg_obliquity_cos = 1.0f with the comment "there is no orientation to
    // observe — the backrest-obliquity yaw cap (chair) is gone". DoorFitter::door_view_obliquity() exists but
    // is explicitly diagnostic-only (a log column).
    // Kept, not deleted, because the leaf angle phi is a fitted DOF on the open-door path and a future
    // leaf-obliquity term would land exactly here. Do not tune it expecting an effect; wire it first.
```

## `DoorConfig::ai2_orientation_motion_ref`

Original line 284:

```cpp
    // Ego-motion reliability of the discrete orientation vote: w = 1/(1+(dotd/ref)²). A smeared/moving frame
    // (large motion_dotd) barely votes on the 4-way mode — the observed 180° flips arrived on motion frames.
```

## `DoorConfig::lidar_bpearl_precision`

Original line 293:

```cpp
    // ── HOW FAR THE LEAF CAN OPEN ────────────────────────────────────────────────────────────────
    // ★90 DEGREES WAS A HARD CEILING AND REAL DOORS GO PAST IT. estimate_phi searched [0, pi/2] and
    // CLAMPED the estimate to it, so a door standing open at ~100 degrees — swung back toward the wall,
    // which is what a door held open actually looks like — had NO representable hypothesis, and the
    // nearest state the model could offer was "nearly shut". Measured live 2026-09-13: a plainly open
    // door read 10 deg. The estimator was not wrong about that door; it had nothing to be right with.
    // 120 deg is the usual travel before a leaf meets a wall or a stop. A MODEL RANGE, not a tuning
    // knob: widening it adds hypotheses, it does not bias the ones already there.
    // ── LiDAR POINTS FOR THE HINGE BRANCH (bpearl) ───────────────────────────────────────────────
    // ★THE LEAF IS GEOMETRICALLY OBVIOUS AND SEMANTICALLY INVISIBLE. Everything this agent fits comes
    // from mask-deprojected points — i.e. only what the segmenter chose to call "door" — and measured
    // 2026-09-13, once the door stands open that is a sliver of JAMB: overlap with the predicted leaf
    // fell to 0.013 at every candidate angle, so the leaf-angle estimate had no evidence and parked near
    // flush on a door open past 90 deg. A leaf swung toward the robot at ~1 m is nonetheless a large flat
    // surface that the low bpearl dome returns cleanly, whatever any classifier calls it.
    // Precision, not a boolean: 0 leaves the ingestor entirely dormant (no DDS participant), and a larger
    // value weighs those rays more against the mask points in the same free energy.
```

## `DoorConfig::phi_curve_csv_path`

Original line 312:

```cpp
    // ── LEAF-TRACKER FORENSICS ───────────────────────────────────────────────────────────────────
    // ★TWO FILES THAT TOGETHER RECONSTRUCT THE DECISION, not summarise it. A whole day was lost to
    // changing the estimator and measuring afterwards: each summary number (phi, then w_sdf, then
    // leaf_pts) answered the previous question and raised a new one, because a single scalar cannot show
    // the SHAPE of a likelihood or the GEOMETRY of a point selection — and every failure so far has been
    // one of those two.
    //   phi_curve  : one row per HYPOTHESIS — every channel's raw value and the final weight, so the
    //                curve can be plotted and its argmin/flatness/monotonicity read directly.
    //   phi_points : one row per cycle — the selected cloud's geometry relative to the WALL PLANE, which
    //                is the quantity that decides whether the LiDAR branch is looking at a leaf or at a
    //                wall. A closed leaf lies IN that plane and is indistinguishable from the wall, so
    //                the signed-distance distribution is the whole story.
    // Throttled by cycle, not by event: an estimator that is wrong INTERMITTENTLY has to be sampled
    // uniformly or the log records only the cycles somebody already suspected.
```

## `DoorConfig::phi_max_rad`

Original line 329:

```cpp
// 120 deg
    // Angular resolution of the hypothesis grid; the step COUNT is derived from range/resolution so that
    // widening the range cannot silently coarsen the search — that would trade the ceiling for a blur,
    // and resolving which angle the leaf is at is the entire point.
```

## `DoorConfig::detect_probe_csv_path`

Original line 337:

```cpp
    // Detector truth table (rc::probe, shared schema — common/detect_probe/detect_probe.h): one row per
    // cycle per live door recording WHERE the robot stood, HOW the door projected, and what the detector
    // did. door had none of this: the ai2 log can say "no mask this cycle" but not from how many DISTINCT
    // viewpoints, so the correlated-absence question could not even be posed for a door.
    // ★Default ON. A diagnostic that defaults off produces a file nobody has on the day it is needed.
```

## `DoorConfig::rgb_contour_check`

Original line 344:

```cpp
    // RGB contour check: score the door's own projected silhouette against image edges (common/contour_edge).
    // Independent of every classifier, which is the point — the semantic posterior collapses from 0.995 to
    // 0.048 on a plainly visible closed door as the robot closes, while its jamb and lintel stay in the RGB.
```

## `DoorConfig::contour_depth_check`

Original line 349:

```cpp
    // ── THE METRIC HALF OF THE CONTOUR CHANNEL, separately switchable ────────────────────────────
    // The ZED-depth test asks the absolute question the RGB gradient cannot: is there a surface at the
    // distance the belief predicts, with space receding behind its boundary? A photograph of a door has
    // the borders and none of the step, so this is the half a poster cannot pass — which is why it
    // exists and why turning it off has a real cost: a door that has genuinely GONE (carried away, or a
    // leaf swung fully clear) loses the one channel that can say "we are looking straight through the
    // place it is supposed to be", and removal then rests on mask absence alone, which is slower.
    //
    // ⚠MEASURED 2026-09-13 AND TURNED OFF IN etc/config.toml FOR THIS DEPLOYMENT. On a door the user
    // confirmed correctly fitted (hanging from its wall, corroborated in viewer3d) this half voted to
    // REMOVE on 489 of 489 cycles moving and 40 of 40 parked — never once positive — at a near-constant
    // verdict of -0.52 to -0.58, driven by a stable `dbg_depth_bias_m` of -0.20 m parked / -0.25 m
    // moving, in a band only 8 cm wide. A systematic offset that tight is a calibration disagreement,
    // not an absence, and `DoorInstance::dbg_depth_bias_m` says so in its own comment: "a fit error, not
    // an absence". Spending it as existence evidence made the door's survival depend entirely on the RGB
    // contour outrunning a permanent penalty: parked the contour reads +2.65 and wins, but on the frames
    // where YOLO goes blind it falls to +0.53, the sum turns negative, and the door is deleted. The
    // deaths looked like YOLO blindness; blindness only removed what was MASKING the constant negative.
    // ★So this is OFF pending a measurement of where the 20 cm lives — ZED depth bias at this range
    // (retina already has a LiDAR-anchored depth-correction dataset for exactly this) or the check's own
    // sampling. It is NOT a repudiation of the channel, and the default stays true so no other
    // deployment changes behaviour underneath itself.
```

## `DoorConfig::frame_contour_check`

Original line 373:

```cpp
    // ── THE DOORWAY-FRAME EXISTENCE CHANNEL (door_frame_evidence.h) ─────────────────────────────────
    // Scores the APERTURE's jambs + lintel — the part of a door that does not move when the leaf swings —
    // against the RGB image (relative to the same frame slid along the wall) and the depth plane (does the
    // hole recede behind the wall on the other side of the edge?). It is what keeps a door alive while its
    // leaf is open, above all a leaf swung OUT of the room the robot is in (live try32: room_2 lost its
    // only door because every existence channel looked at the leaf). Symmetric, weighted by how much of
    // the frame the camera could see, summed into the same single-observation tanh as the leaf contour.
```

## `DoorConfig::frame_depth_check`

Original line 381:

```cpp
    // Its depth half. RELATIVE (wall side vs hole side, 3-6 px apart), so it does not inherit the ~20 cm
    // common-mode ZED bias that turned ContourDepthCheck off; separately switchable all the same.
    // 2026-12-12: read by the existence ledger's leaf-depth channel (core/frame_depth_model.h); false = no such term.
```

## `DoorConfig::frame_casing_m`

Original line 385:

```cpp
    // Width of the CASING lining a doorway (the frame boards), m. The depth half reads the hole side past it,
    // because the casing stands proud of the wall and is NEARER than it (door_frame_evidence.h). Webots'
    // Door.proto: 0.05 m boards; real door linings 0.03-0.10 m.
```

## `DoorConfig::door_control_endpoint`

Original line 390:

```cpp
    // RoboCompDoorControl provider endpoint. Empty ⇒ the feature is off and the UI says so.
    // ⚠The webots-bridge listens on 10017 (its etc/config.toml, which is the file it is run with).
    // An older note recorded 10008; the bridge's own config comment documents that disagreement and
    // says etc/config's 10017 wins.
```

## `DoorConfig::rt_cov_add_chain`

Original line 401:

```cpp
// Part B: add the localization/chain cov J·Σ_chain·Jᵀ to the published RT cov
    // Final review I-4: the interaction anchor's DEVELOPMENT instruments, both DEFAULT OFF (cf. retina's [ZedDump]).
    // anchor_frame_record: etc/anchor_frames.bin, every measured anchor cycle (~17 KB/frame, ≤ 200 MB/run) for
    // tests/replay_anchor_frames. anchor_log: etc/anchor_log.csv, one row per cycle while an anchor exists. Neither is
    // flushed per row: both flush every kAnchorRecordFlushEvery records and at close.
```

## `DoorConfig::decision_log`

Original line 408:

```cpp
    // ★DecisionLog: etc/door_decisions.bin ("DDEC" v1, decision_log.h) — every tracker/existence/φ/identity/room-switch/
    // affordance/anchor decision with its numbers, the reference the DoorCore replay must reproduce. Default OFF.
```

## `DoorConfig::record_inputs`

Original line 411:

```cpp
    // ★RecordInputs: write every compute() cycle's DoorCycleInput ("DCIN" v1, core/door_cycle_io.h) to
    // `record_inputs_path` — the tape the DoorCore replay runs over (input_snapshot.h). Default OFF. One file per run
    // (previous runs rotated beside it); at `record_max_mb` the recording STOPS (the run's start is what matters).
```

## `DoorConfig::tracker_gate_mahalanobis`

Original line 421:

```cpp
    // is retired. Doors are persistent furniture: death OFF by default; birth_min_sep wide. Mirrors table.
```

## `DoorConfig::ricoh_open_detect_rel`

Original line 426:

```cpp
    // ★MODEL PARAMETERS of an OPEN leaf (Task D2; door_leaf_visibility.h). Probabilities of the generative model, not gates.
// Ricoh.OpenDetectRel — ricoh detection rate of an OPEN (edge-on, off-wall) leaf relative to a shut one
// Birth.RicohOpenPrior — prior P(a ricoh door slice is a leaf standing open off the wall); 0 = wall-agreement only
// Existence.CrossPassablePrior — P(a doorway is passable) before the crossing, uninformative
// Existence.CrossLeak — P(localisation error alone reports the body through a WALL)
```

## `DoorConfig::tracker_merge_overlap`

Original line 432:

```cpp
// merge two instances whose seat footprints overlap ≥ this
```

## `DoorConfig::exist_enabled`

Original line 434:

```cpp
    // ── Existence belief (shared rc::exist log-odds channel — the same one table/chair use) ─────────────
    // Evidence is the PIXEL-LEVEL silhouette (the old silhouette probe, replaced by the view-ledger model): occupancy confirms,
    // absence removes, occlusion and out-of-frustum HOLD. The parameters below are physical sensor RATES and
    // one decision boundary — not gains, ramps or detectability curves. Removed with the old scheme:
    // RemoveLogodds / EvidenceGain / ExpectedSupportC / AdequacyRef / AdequacyCap / CalibAdapt /
    // VacateConfidentFrames / OcclusionCheck / ZedEdgeOffset / ZedRangeFull / ZedRangeRef / ZedClearLosFloor
    // (the last of which was parsed but never read). Detectability is now measured from the projection itself.
// Existence.Enabled — use the log-odds belief (else the old prune)
// Existence.OneCurrency — (under OneModel) every mask cause a DENSITY in the same two quantities (final review 9); false = the door-favouring constant of Task 7
// Identity.NamesFromLtsm — door names' counter + change hazard come from ltsm (no door is named before they arrive); false = a fleet without ltsm (counter from the live names only)
// Existence.MaskSegSigmaPx — a mask edge's segmentation sd (px); PROVISIONAL, to be measured live (mask_extent_lr)
// Existence.MaskFragmentProb — P(a door's mask covers only part of it); PROVISIONAL (U(0,1) mean), to be measured live
// Existence.ObjectConfusion — a door mask on a MODELLED object is explained by p(door label | its class) (object_confusion.h, 2026-12-13); false = today's behaviour exactly
    // Existence.PassageEpsImmovable / PassageEpsMovable — PASSAGE OCCUPANCY (object_confusion.h passage_occupancy; owner ruling 2026-12-14,
    // tourDY door_25): P(a real door is blocked by a solid of this kind standing in its passage). GENERIC, owner-approved, NOT fitted:
    // 0.02 an immovable panel front (the confusion_prior list: refrigerator, wardrobe, cabinet, shelving, ...), 1 a movable thing (chair,
    // box, person, any other class). 1 = no constraint (the term is exactly 0): the struct default is today's behaviour, etc/config.toml sets the ruling.
```

## `DoorConfig::exist_view_rate_model`

Original line 453:

```cpp
// Existence.ViewRateModel — one detection rate per view + a look-alike likelihood (view_ledger.h view_bern_llr, 2026-12-12)
// Existence.OneModel — the one-model rebuild of the door decisions (spec 2026-11-14); false = today's behaviour exactly
// Existence.TypicalWidthM/Std — the typical-door SIZE PRIOR of the existence prior only (one-model); Door.Prior* stay the fit's
```

## `DoorConfig::exist_lookalike_prob`

Original line 457:

```cpp
// Existence.LookalikeProb — pi_K, the per-wall prior of a door-shaped non-door; ⚑sensor-model constant, learn offline
// Existence.ActuationLlr — log-odds of "it changed state when WE commanded it"
// Existence.OcclusionMarginM — an occluder must be ≥ this much CLOSER to count
    // Room-containment pose prior: P(a door outside the room walls) ≈ 0. Applies even when the instance is out
    // of view / behind a wall (a localization glitch can birth a door outside; the sensor then can't reach it
    // to vacate it). An out-of-room instance draws this STRONG negative log-odds each frame → removed in a few.
    // ── THE WALL BAND (door_room_band.h) ──────────────────────────────────────────────────────────────
    // A door's aperture lies IN a wall, i.e. between the room polygon (drawn at the room-side face) and the
    // far face T beyond it — so "outside the polygon" is the NORMAL place for a real door. The containment
    // prior is now a static log-prior −½(dist-to-band/σ)² (0 on the band, replaced each cycle, never summed),
    // and a leaf sample past the room-side face (a leaf swung OUT, seen through the opening) loses P(detect)
    // by P(through) (σ below). The retired out-of-room gain / margin keys are gone (the prior is the band alone).
```

## `DoorConfig::exist_geometry_may_refute`

Original line 471:

```cpp
// Existence.GeometryMayRefute — §8.5: the geometry channel may only RAISE L until benched on ROI tapes
// Existence.MaxRoomS — mirrors controller ExploreTour.MaxRoomS: the longest a room's exploration lasts (s); C_delete(route) = C_delete(ordinary) + this
                                             //   and C_miss, the price of a door left undiscovered (room-door-belief spec §3.4)
// Existence.LookSpeedMps — mirrors the controller's nominal advance speed: a look's travel time = straight line / this (a lower bound: the error leans to looking)
// Existence.LookDwellS — mirrors the controller's post-arrival DWELL (s): what a look costs once there
```

## `DoorConfig::door_prior_w_m`

Original line 490:

```cpp
    // The door is a thin panel IN a wall: s (along-wall offset) is localised by the fit (BROAD prior),
    // while w,h are STRONG template priors — a standard leaf ≈ 0.70 m × 2.00 m. Realised as tight seed
    // Σ + tiny process noise (rc::ai's prior is temporal), so w,h stay near template unless sustained
    // consistent evidence moves them. thickness is fixed (across-wall extent, not a DOF). No gate.
    // ★MEASURED AGAINST THE DOORS THAT ARE ACTUALLY HERE, not a generic guess. piso.wbt's Door PROTO
    // is `size 0.1 1 2.1` and `frameHeight 2.1`: 1.00 m wide, 2.10 m tall. The old 0.70 +- 0.06 put the
    // real door FIVE SIGMA out on a prior its own comment calls "strong", so the fit crawled to ~0.75
    // and was held there for ever — the projected leaf stayed ~25% narrower than the door it was
    // looking at, which is visible as the model box being smaller than the mask.
    // ⚠That also capped the phi measurement: IoU between a 1.52 m^2 model and a 2.10 m^2 door cannot
    // exceed 0.72 however right phi is, so the score was flattened before phi even entered. The width
    // was upstream of the phi instability, not a separate cosmetic complaint.
    // ⚠These are apartment facts, and they belong in etc/config.toml per deployment (Door.PriorWidthM /
    // Door.PriorHeightM) rather than compiled in. The defaults are moved because a default that is 5
    // sigma from every door in the only world we run is not a useful prior.
```

## `DoorConfig::door_recess_prior_std`

Original line 510:

```cpp
    // Task 5b: prior σ of the leaf plane's depth d off the wall line (m). < 0 (default) ⇒ derived from the wall band,
    // sqrt(T²/12 + σ_b²) (DoorFit::make_belief_params); set only to probe the model's sensitivity to it.
```

## `DoorConfig::replay_ablate_hull_midpoint`

Original line 513:

```cpp
    // Task E (REPLAY ONLY, never read from a config file): switch OFF the Task-W hull-mismatch term of the sides' midpoint
    // (DoorBelief::hull_mismatch_var added to the mask's common mode) to reproduce the ab7 width collapse on a tape.
```

## `DoorConfig::replay_phi_exhaustive`

Original line 516:

```cpp
    // PF3 (REPLAY ONLY, never read from a config file): score the leaf-angle field by the reference path
    // (DoorBelief::FieldNuisance::exhaustive_leaf) — door_replay --phi-exhaustive, for tools/pf3_replay_identity.sh.
```

## `DoorConfig::bearing_birth_enabled`

Original line 521:

```cpp
    // (the old ZED-only birth gate + ricoh conf/var cutoffs are gone: a ricoh slice births through the same
    //  evidence, weighted continuously by its depth_var — core/door_core.cpp, task Q)
    // ── RGB-360 bearing-only hypothesis birth (Part C-birth; RICOH_360_PERIPHERAL_DETECTION.md) ──────
    // A peripheral 360 "door" bearing (a no-depth mask slice, azimuth calibrated 2026-07-04) that matches
    // no live door and PERSISTS births a BROAD-Σ hypothesis: the mean is placed at a nominal range on the
    // ray, but Σ is huge ALONG the ray (range unknown) and tight ACROSS it (bearing known). The hypothesis
    // authors an Orient affordance (rotate to look); a depth mask then collapses Σ, or it dies unobserved.
    // Default OFF — the whole glance→orient loop is opt-in.
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 24 (at `7da09da1`):

```cpp
// ─── the three PRAGMATIC door affordances: approach / open / cross ────────────────────────────────
```

Line 53 (at `7da09da1`):

```cpp
    // ★CLEARANCE FOR THE LEAF'S OWN SWEPT ARC — a SAFETY quantity, not a preference.
    // A leaf hinged on a vertical aperture edge sweeps a circle of radius equal to its own width, so at
    // 90 degrees it reaches a full `w` out from the wall plane. If it opens TOWARD the robot, anything
    // standing closer than that is inside the arc and gets struck by the door it just asked to be opened.
    // ★AND WE DO NOT KNOW WHICH WAY IT OPENS. `LeafState::swing` is never fitted — door_fitter.cpp sets
    // it once from config and it stays there — so "it opens away from me" is an assumption with nothing
    // behind it. The only safe reading of an unestimated direction is that it could come at us.
    // Hence the minimum stand-off is DERIVED, not configured: aperture width + half the robot's body +
    // this margin. Configuring it as a distance would be silently wrong the first time a wider door
    // appeared; deriving it cannot be.
```

Line 72 (at `7da09da1`):

```cpp
    // Prior width of the leaf-angle belief when estimate_phi() has no fresh mask to refill phi_curve:
    // P(passable) is marginalised over N(phi_est, this). Setting 0 disables this fallback so open/cross
    // appear only while the door is actively segmented. Published via door_open_prob_from_curve.
```

Line 194 (at `7da09da1`):

```cpp
    // Door is pose-only N=3 [cx,cy,yaw] → no size gain.
// position (cx,cy) shared-error std per m/s
```

Line 265 (at `7da09da1`):

```cpp
    // Upload the door pose covariance onto the room→door RT edge (rt_covariance_att, 6×6 SE3), built
    // from the belief's full Σ over [cx,cy,cz,yaw,...]: x←cx, y←cy, z←cz, yaw←ψ; roll/pitch are
```

Line 330 (at `7da09da1`):

```cpp
    // ── Openable door: APERTURE / LEAF decomposition (M0 = structure only) ─────────────────────────
    // A door is an APERTURE (a static hole in a wall) plus a LEAF (a rigid panel hinged on one of its
    // vertical edges) — see door_geometry.h. M0 introduces the decomposition with phi PINNED at 0, so the
    // leaf is flush in the aperture and behaviour is unchanged; phi becomes a fitted DOF in M1 and the
    // hinge side / swing direction become discrete hypotheses in M2. This flag does NOT enable estimation:
    // with it ON, phi is a CONSTANT read from PhiInitRad — a structural smoke test (open the door in the
    // model and confirm the existence channel no longer deletes it), not an inference.
    // Read in exactly one place, DoorFitter::make_belief_params, so the M0 pin cannot drift.
// Openable.Enabled — false ⇒ phi is the literal 0.0f everywhere
// Openable.PhiInitRad — constant opening angle (rad)
```

Line 341 (at `7da09da1`):

```cpp
// Openable.SwingDir — +1 / −1: side of the wall it opens toward
// Openable.PhiMaxRad — physical hinge travel limit (M1 uses it)
    // ── Door panel priors (wall-frame belief θ=[s,w,h]) ────────────────────────────────────────────
    // s (along-wall offset) has a broad prior; w and h have tight template priors (realised via
    // seed Σ + tiny process noise). Thickness is fixed (not a DOF).
```

Line 373 (at `7da09da1`):

```cpp
    // The three pragmatic affordances (approach / open / cross) — see DoorPragmaticCfg above.
```

