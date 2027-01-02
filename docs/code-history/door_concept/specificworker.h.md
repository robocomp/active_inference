# Code comment history: `door_concept/src/specificworker.h`

Historical comments removed verbatim from `door_concept/src/specificworker.h` (base commit `b56383ace917`).

## `Includes`

Original line 67:

```cpp
// rc::door::ProviderFaces: one physical door, one leaf (warm34)
// rc::door::IdentityRow + plan_restore (etc/door_identities.csv)
// DR1: rc::door::apply_passage_proofs
// DN1: the name a door face asks for (memory's name of it)
// DR3 F2: rc::door::live_door_facts
```

Original line 74:

```cpp
// rc::door::AnchorLostMode (Task D-B: the passage anchor's per-cycle lost check)
```

Original line 97:

```cpp
// rc::door::rec::Recorder + rc::door::CameraViewHold (Task 8: the anchor's frame record)
```

## `SpecificWorker::SpecificWorker`

Original line 114:

```cpp
    // (Other concepts' standing claims on room space: the DoorCore computes them ONCE per cycle from the snapshot —
    //  DoorCore::claims() — and both its birth filter and its fit read that set. The worker's own graph walk is gone.)
```

## `SpecificWorker::run_tracker_slice`

Original line 151:

```cpp
    // The tracker slice (birth / associate / merge, Task 4) AND the fit (observe / run_inference / phi, Task 4b) live in
    // the DSR-free DoorCore (src/core/door_core.h); this runs it on the cycle's input. process_door_node is gone: its
    // graph half is CoreWorld::begin_fit / after_fit.
```

## `SpecificWorker::claim_names`

Original line 156:

```cpp
    // ── A DOOR IS NOT DELETED UNDER A CLAIM (claim_hold.h; trace finding S1, TLA REAP_HOLD) ──
///< THE ONE CLAIM RULE (claim_hold.h): edge targets + edgeless claims
```

## `SpecificWorker::hold_for_claim`

Original line 160:

```cpp
    /// If a claim executes on `id`: stop treating it as a door of ours (instance forgotten, every affordance but the claimed
    /// cross removed, HELD), keep the node and its cross affordance, and return true. Else false: the caller deletes as before.
    /// `delete_door`: delete the node too when the claim ends (a retire); false = only the kept affordance (a release).
```

## `SpecificWorker::step_claim_holds`

Original line 164:

```cpp
///< every cycle: the holds whose claim is gone are finished (the deferred deletion)
```

## `SpecificWorker::CoreWorld::stage_images`

Original line 186:

```cpp
        // the existence slice (Task 5): the frames it scores, and the graph half of its removals
```

## `SpecificWorker::step_pragmatic_affordances`

Original line 200:

```cpp
    // (update_existence_beliefs — continuous existence log-odds → evidence-based removal — moved into the DoorCore:
    //  src/core/door_existence.cpp; its graph half is CoreWorld::before_remove / remove_door.)
```

Original line 204:

```cpp
    // Siblings of the epistemic `aff_door_N` under the same door node, and a different KIND of offer:
    // that one asks for a LOOK that shrinks Σ, these ask the consumer to DO something to the door. Each
    // is offered only while this agent believes the action is possible — see door_pragmatics.h for the
    // three preconditions and why none of them is a threshold.
    //
    // ★RUN FOR EVERY LIVE INSTANCE, EVERY CYCLE, from compute() and NOT from process_door_node(). That
    // function bails early on a stale or young instance, and a cycle that cannot compute a precondition
    // must SAY so (rc::pragmatic::Offer::known == false) rather than be skipped: a skipped cycle neither
    // refreshes nor withdraws a standing offer, leaving the consumer ranking a frozen price.
```

## `SpecificWorker::step_transitable_edge`

Original line 216:

```cpp
    // Assert / retract the `transitable` SELF-EDGE on a door's own node from the passability belief.
    // door --[transitable]--> door, present exactly while we believe this robot can get through it.
    // See DoorPragmaticCfg for why the edge is named after the robot fitting rather than the leaf moving.
```

## `SpecificWorker::request_door_actuation`

Original line 221:

```cpp
    // ★THE ONE REQUEST PATH. The strip buttons and the `open` affordance both come through here, so the
    // frame handling, the registration donation and the phi anticipation exist once. Returns false with
    // `why` filled when the request is refused LOCALLY — no provider, or no transform to build a
    // by-place request from. Refusing locally is the safe failure: a request built on a missing
    // transform can only be rejected, or (far worse) match some OTHER door within 400 mm and open it.
```

## `SpecificWorker::DoorIdentity`

Original line 228:

```cpp
    // ── Identity ACROSS RUNS (etc/door_identities.csv) ────────────────────────────────────────────
    // Every owned door node is deleted on shutdown, so at the next launch the
    // numbering restarted from birth ORDER — i.e. from whichever door the robot happened to see first.
    // Live 2026-08-09: door_1/door_2 traded physical doors across a restart, which is exactly what
    // "the affordances are switched" looks like from outside. A door is a hole in a wall and outlives
    // the process, so its name must too: this table maps NAME ↔ APERTURE PLACE and is written to disk.
    // Identity only — no belief. A door coming back re-earns its geometry; it does not re-earn its name.
    // ★KEYED BY ROOM (2026-10-13). xy is in THAT room's frame; rows from different rooms are different faces of
    //   (possibly) the same doorway and must never be compared by place. The un-keyed table mixed room_1 and room_2
    //   coordinates, grew to 14 rows for 3 doors and carried a 3.7e13 m row from a transform read mid-birth.
    // ★AND, SINCE 2026-10-20, THE POSE TO RESTORE IT (door_identity_table.h): yaw/size, the existence belief and the leaf
    //   memory. SINCE 2026-11-14 THE FILE CARRIES IDENTITY ONLY (room, name, place): a room re-entered FROM MEMORY gets its
    //   doors back from the remembered_door notes ltsm posts (step_restore_from_notes), never from this table.
    // ★SINCE 2026-11-15 THE TABLE IS NOT WRITTEN TO DISK AT ALL: it lives for the run (crossings, actuation of the other face, the
    //   looks). A door's name across runs comes back with its note; the name counter and the change hazard go to ltsm through this
    //   agent's node (door_next_index / door_change_hazard) and come back in ltsm_topology's door_memory (step_door_memory).
```

## `SpecificWorker::next_door_index_`

Original line 249:

```cpp
    // The door-name counter (2026-10-29): every fresh name is `door_<next_door_index_++>`, persisted with the table
    // (`#next_door,N`) so a name is never handed out twice, across runs too. Names are OPAQUE (door_identity_table.h).
```

## `SpecificWorker::save_identities`

Original line 253:

```cpp
// the counter + change hazard to ltsm (publish_door_memory); the table stays in memory
```

## `SpecificWorker::door_names_ready`

Original line 260:

```cpp
    // No door is named before ltsm's counter is in, nor in a RECALLED room before its notes are read: a door born in that window
    // takes a remembered door's hole under a fresh name and the note is then refused (names_ltsm1: door_22 born on door_1's hole
    // between the start-up recall and its notes). The old private file covered that window by matching the room's name.
```

## `SpecificWorker::notes_topo_wait_room_`

Original line 267:

```cpp
///< DR1: the room whose notes wait for ltsm_topology (logged once)
///< DR1: "room/face" of a crossed passage no note matched (logged once)
```

## `SpecificWorker::resolve_current_room`

Original line 292:

```cpp
    // ── WHICH ROOM ARE WE IN? (the `current` edge, owned by ltsm_agent) ───────────────────────────
    // ★THE ROOM MUST BE FOLLOWED, NOT LATCHED. This agent used to take `get_nodes_by_type("room").front()`
    // once and keep it for ever, re-resolving only if that node was DELETED. During a room handover BOTH
    // rooms exist at the same time — that overlap is deliberate, it is the only window in which the seam
    // between the two frames is measurable — so `front()` is arbitrary and the latch never let go. The
    // agent then stayed anchored to the OLD room, which is not a cosmetic error:
    //   · a door detected in the new room is created as a child of the old one and its RT edge is
    //     published in the old room's frame, i.e. wrong by the whole inter-room seam (metres);
    //   · the room-containment prior then loads the OLD polygon, finds every new-room door outside it,
    //     and removes it — a path that bypassed the sensor channel entirely (the old per-frame out-of-room gain),
    //     so nothing can rescue it. The visible symptom is doors flickering in and out in the new room,
    //     which looks nothing like a room-tracking bug.
    // (This is the write-once room memo the fleet audit lists as still open in nine agents; this is one.)
    //
    // Returns the room the `current` edge points at, or nullopt when NO such edge exists anywhere.
    // ★nullopt is NOT "no room" and must never be treated as a release — see step_room_following.
```

## `SpecificWorker::step_room_following`

Original line 310:

```cpp
    // Follow `current`, and LET GO of the room we leave. Called once per cycle before anything reads
    // room_node_id_.
```

## `SpecificWorker::reap_archived_rooms`

Original line 313:

```cpp
///< link 5: delete our doors under a room ltsm archived (exit_fact.h)
```

## `SpecificWorker::release_room`

Original line 315:

```cpp
    // ★THE LET-GO RULE (agreed with ltsm_agent 2026-09-12; belongs in CONCEPT_AGENT_LIFECYCLE.md beside
    // REMOVE). An agent anchored to a room that is no longer the current one lets that room go: it stops
    // fitting and removes ITS OWN nodes through its own cleanup path. Nobody deletes anybody else's
    // nodes — a stranger deleting an affordance mid-execution is the stranded-Completed-for-ever defect
    // the fleet already paid for once, and only the owner knows the protocol state.
```

## `SpecificWorker::recall_names_seen_`

Original line 322:

```cpp
    // ── RESTORE ON RE-ENTRY (2026-10-20, tourP2) ───────────────────────────────────────────────────────────────────
    // A room re-entered FROM MEMORY gets its remembered doors back — not only the one just crossed (that keeps its carry
    // path). Each is recreated under the room at its remembered room-frame pose, with its size, leaf memory and its
    // remembered existence belief as a PRIOR; the existence channel then confirms or removes it like any door.
    // ★THE RECALL SIGNAL: ltsm_agent posts `recall_<room>` (metaconcept, object_subtype "room_recall") under each live
    //   door whose other side it remembers, and room_concept re-creates THAT room under that name when the robot
    //   crosses. ltsm retires the recall as soon as the room is live again — possibly before `current` reaches us — so
    //   the names are LATCHED every cycle and the latch is cleared at each switch. A room is a recall iff its name was
    //   announced by a recall since the previous switch. A fresh room never qualifies, whatever its name.
    // A FRESH room (not a recall, incl. the first room resolved) restores nothing: its doors are earned from evidence.
    //   A recalled room's restore is DEFERRED until its
    //   polygon is loaded (has_room_polygon), so the belief init associates the door with a wall, not the identity frame.
```

## `SpecificWorker::LookEntry`

Original line 339:

```cpp
    // ── LOOK AT A REMEMBERED DOOR (2026-10-21, tourP5; door_look.h) ─────────────────────────────────────────────
    // Each identity row of the CURRENT room whose door is not instantiated gets an epistemic "look here" affordance
    // (`aff_door_look_<name>`, has_intention from the room; owned under the aff_door prefix), placed by the shared NBV
    // model at a standpoint that sees the remembered aperture and valued by the expected information gain about the
    // door's existence. Withdrawn when the door is re-born (name or hole), or when absence evidence from the views the
    // robot actually had rules it out — then not offered again this visit. All of it is dropped on a room switch.
```

## `SpecificWorker::CandidateLook`

Original line 356:

```cpp
    // ── AN UNDECIDED CANDIDATE IS UNFINISHED BUSINESS (spec 2026-11-09-undecided-candidate-look) ──────────────────
    // Each open candidate of a promoted room gets a look (`aff_door_look_place_<key>`) at a standpoint that adds a view; the node
    // `door_questions` states whether the current room still has an open question (the exploration drive holds Return and Done on it).
```

## `SpecificWorker::room_p_more_logged_`

Original line 367:

```cpp
    // THE ROOM'S DOOR BELIEF (room-door-belief spec Part A, core/room_door_count.h): logged when it changes
```

## `SpecificWorker::HypLook`

Original line 375:

```cpp
    // ── THE HYPOTHESIS LOOK (one-model, spec §4; door_hypothesis_look.h) ─────────────────────────────────────────────
    // Under Existence.OneModel the remembered-door look (2) and the candidate look (3) are not created: every open question (an undecided
    // candidate, a restored-but-unconfirmed door, a leaf's competing frame-wall hypotheses) is a rc::door::hlook::Question and ONE producer
    // offers the pose that most reduces its uncertainty (`aff_door_look_q_<key>`, gain = the EIG in nats). Producer (1), the live door's
    // D-optimal place look (epistemic_planner), stays: it refines the place of a door that is already born, a question the hypothesis set
    // does not hold (which of several doors exist), and its gain is on the same nats scale.
```

## `SpecificWorker::step_adoption`

Original line 410:

```cpp
// C2.8: an ACCEPTED ltsm proposal for the current room = a recalled entry under its new name
// T(K<-P) from the robot across the frame switch: cross-check only (Task 20)
    // Task 20: the robot-paired T(K<-P) is a logged cross-check of the accepted one, taken at K's first robot block.
```

## `SpecificWorker::EntryMirror::swing_into_source`

Original line 455:

```cpp
        // ★ THE SWING, FRAME-FREE (2026-11-01, warm11: user "the leaf is in the other room, it should know that"). The two
        //   faces' node frames are NOT shared (the entry mirror is rotated ~pi): mapping open_local through them reversed the
        //   side — DOOR_2's leaf, opening into R3, was inherited by room_2's face as "opens INTO this room" at swing log-odds
        //   +37. Each face's across_u points into its OWN room, so a leaf that opens into the room left opens OUT of the room
        //   entered: +1 = the source's leaf opens into the SOURCE room, -1 = out of it.
```

## `SpecificWorker::EntryMirror::hinge_llr`

Original line 462:

```cpp
// Task 11: the source's confidence in the hinge it hands over (≥ 0)
// Task 13: …and in the swing side (≥ 0), carried the same way
```

## `SpecificWorker::EntryMirror::existence_L`

Original line 466:

```cpp
        // ★Task D2: the source instance's existence log-odds, so the door re-made on the far side of the crossing keeps what we
        // believed about it (a fresh instance was seeded with no memory and the old L and the crossing were discarded).
```

## `SpecificWorker::EntryMirror::existence_physical`

Original line 469:

```cpp
// the physical part of existence_L (PlaceBelief::Sp): stays outside vision's saturation
        // For a door recreated in a room entered through it (remember_door / release_room): its pose under root
        // (live rooms all hang from root, so root is the one frame two rooms share) and its attributes.
```

## `SpecificWorker::EntryMirror::T_in_room`

Original line 473:

```cpp
        // The door's pose in every OTHER live room, refreshed while the door lives (room <- door, through the rooms'
        // own chain). `root` moves with the robot, so T_root_door goes stale as the robot keeps driving between the
        // crossing and ltsm's eviction (try41: recreated 0.43 m inside room_2, then removed by its own absence).
```

## `SpecificWorker::EntryMirror::room`

Original line 480:

```cpp
// DN1: the room this face belongs to (door_memo_ only), with `name` the key of memory's passage
```

## `SpecificWorker::CarriedCrossing`

Original line 501:

```cpp
    /// THE LAST CROSSING WHOSE PROOF IS OPEN (clean16): the carried door, the room it hangs in, and the door/room it was carried from. Closed by a confirmation
    /// (the entered room stood) or by a withdrawal (that room was adopted as the one left).
```

## `SpecificWorker::PendingFaceName`

Original line 511:

```cpp
    // ── DN1: a door face keeps the name memory holds for it (door_face_names.h) ──
```

## `SpecificWorker::PassageAnchor`

Original line 520:

```cpp
    // ── THE INTERACTION ANCHOR: the passage door hung from the robot (specificworker_anchor.cpp) ──────────
    // While the controller executes this door's `approach` or `cross` (its `executing` edge, read through
    // PragmaticAffordance::claimed()/claim() = AffordanceManager::read_executing), a shallow copy
    // `door_N@robot` hangs from the robot node (common/interaction_anchor). Its robot-relative pose is
    // initialised ONCE from the room frames, then predicted by odometry and corrected by the bpearl rays and
    // the door mask in the ROBOT frame (door_anchor_update.h), so a room-frame jump cannot move the target.
    // ONE anchor per passage: it survives approach → open → cross, the gaps between claims and the RETRIES of a claim
    // that ended unsatisfied (Task 9), and goes when the cross succeeds (a room switch during the cross IS that), the
    // consumer turns to something else (another object, or close), or the agent exits. A room switch during
    // approach/open relinks it. See step_passage_anchor() for the state machine.
```

## `SpecificWorker::PassageAnchor::bias`

Original line 538:

```cpp
// Task 10: its persistent-bias factor (P − L Lᵀ = the data-space part)
// read from the door with the pose (Task 9: not per cycle)
// Task 19: the cross is the only claim an anchor serves
// the agent node whose `executing` edge we serve (0 = legacy)
// relinked by a room switch: the next claim re-inits from the room
// record v6: bumped on create / every re-init / retry fusion
// record v6: the wall direction prior handed
//   to wall-then-hole this cycle (robot frame)
```

## `SpecificWorker::PassageAnchor::axis_sign`

Original line 548:

```cpp
        // Task 7. The anchor's x-axis relative to the door's wall_u: +1 same, −1 flipped (anchor_from_room puts the
        // robot on −y). Needed to carry the wall RUN [0, wall_len] from the wall frame into anchor coordinates.
```

## `SpecificWorker::PassageAnchor::wall_u_min`

Original line 551:

```cpp
// the door's wall run, anchor coordinates (read with the pose)
// the run came from an associated wall (else the flagged default)
// Task 9: a claim of this passage ended unsatisfied — the next is a retry
// fix round 1: the passage between the casings (leaf + servo)
        // fix round 1, the softer rule near the door (kAnchorPredictMs): the last SEEN posterior, carried by odometry.
```

## `SpecificWorker::PassageAnchor::init_pose`

Original line 559:

```cpp
        // Task 11 fix 4: the pose this passage was initialised with FROM THE ROOM (creation, re-init, retry), carried by
        // the same odometry: the not-seen wait pose before anything is seen (rc::door::wait_pose). Never the posterior.
```

## `SpecificWorker::PassageAnchor::frames_checked_rays`

Original line 563:

```cpp
// Step 0: one-shot frame diagnostics
// fix round 2: the door's P(open), for the visibility check
// fix 3: last cycle wrote the RT edge (logs the transitions)
// Task 12 fix B: the charged unseen time (anchor_unseen_charge)
```

## `SpecificWorker::PassageAnchor::leaf_run`

Original line 568:

```cpp
        // The leaf as the anchor update's own rays see it (spec 2026-10-31 anchor-leaf-from-robot-frame): the last
        // measured posterior (AnchorEvidence::leaf_*), published on the anchor and carried as the next frame's phi.
        // Empty until the first measured frame of this anchor; the room-frame belief seeds only that first frame.
// the frames' leaf posteriors over this passage (door_anchor_update.h)
```

## `SpecificWorker::PassageAnchor::view_lost_llr`

Original line 573:

```cpp
// Task 17 add-on: the belief's own visibility evidence (view_lost_llr_step)
// Task D-B: P(the beams track an alias): filtered at updates, published while the cross is claimed
// ...logged per tenth (a log quantisation, not a decision)
```

## `SpecificWorker::PassageAnchor::cam_hold`

Original line 577:

```cpp
// Task 8 fix 1: the last mask frame, held kAnchorStaleMs (odometry-carried)
// the bpearl's measured azimuth step logged once per anchor
```

## `SpecificWorker::anchor_seq_`

Original line 581:

```cpp
// record v6: PassageAnchor::seq's source
```

## `SpecificWorker::input_snapshot_`

Original line 586:

```cpp
    // Input recording (input_snapshot.h, DoorConcept.RecordInputs, default off): one DoorCycleInput per compute()
    // cycle, written AFTER the cycle so the actuator transcript is complete. The old logic still reads the graph.
```

## `SpecificWorker::anchor_log_rows_`

Original line 607:

```cpp
// final review I-4: flush every kAnchorRecordFlushEvery rows
// Task 8 fix 3: etc/anchor_frames.bin, every measured anchor cycle (replay_anchor_frames)
```

## `SpecificWorker::robot_pose_cov_in_room`

Original line 611:

```cpp
    // The robot's (x, y, yaw) pose covariance in the CURRENT ROOM frame, from the localiser's covariance on the room↔robot RT
    // edge (either direction). nullopt ⇒ no edge or no covariance on it. Used by the approach's arrival σ (D-A fix round 2).
```

## `SpecificWorker::door_wall_node_yaw`

Original line 616:

```cpp
    // The direction (room-frame yaw, mod pi) of the WALL NODE this door hangs from — room_concept's wall, re-estimated with the
    // room — when that wall belongs to the current room frame. nullopt: no wall parent, or it is another room's.
```

## `SpecificWorker::sim_clock_`

Original line 623:

```cpp
// Task 9: the twist's sim/wall rate (common/rt_twist), kept across anchors
```

## `SpecificWorker::check_anchor_ray_frames`

Original line 625:

```cpp
    // Task 7 Step 0: one-shot frame diagnostics of the anchor's measurements (specificworker_anchor.cpp).
```

## `SpecificWorker::semantic_field_`

Original line 740:

```cpp
    // rc::probe row per live door: viewpoint + framing + detector outcome. See the definition for why
    // the ROBOT POSE is the point — absence is integrated as if each frame were an independent trial,
    // and a parked robot manufactures ~100 refutations of one look. Measured in retina on 2026-09-08:
    // while the robot is stopped only 5.1% of frames carry a NEW image (99.6% while moving), so the
    // duplicates are not merely correlated, they are the same pixels. Any fit over these rows must
    // de-duplicate by viewpoint or it will repeat the August failure of a confident fit on copies.
    // retina's graded class posterior, refreshed once per cycle and sampled under each door's own
    // projected contour. Invalid (and inert) whenever retina publishes no posterior.
```

## `SpecificWorker::door_actuator_`

Original line 751:

```cpp
    // Ask a provider — Webots supervisor, home automation, or a person over TTS — to move a door. The
    // robot never learns from the reply that the door IS open: `Delivered` says the provider acted, and
    // whether the world changed stays a perceptual question. A protocol event is not evidence.
```

## `SpecificWorker::door_registration_`

Original line 755:

```cpp
    // room→world learned from doors the OPERATOR has identified by name. Place-matching needs the two
    // frames registered and they are not (measured: 6.45 m apart, ~90.3° rotated), so every successful
    // by-name request donates a labelled correspondence and the transform falls out of ordinary use.
```

## `SpecificWorker::room_node_id_`

Original line 785:

```cpp
    // (the InstanceTracker and the last-birth-mask-frame counter moved into the DoorCore — core/door_core.h)
    // (exist_last_mask_frame_ is the DoorCore's now — the existence slice integrates once per new mask frame there.)
    // (rc::BearingHypothesisStager removed with bearing-birth — see common/peripheral_channel)
```

## `SpecificWorker::CycleScene`

Original line 792:

```cpp
    // ★THE SCENE, READ ONCE PER CYCLE (PF2). The other objects' footprints and the camera model are properties of the
    // graph at this cycle, not of the door asking: every door's epistemic hook and both look steps used to re-walk the
    // graph for them (get_nodes_by_type copies + one RT walk per node, per door, per cycle). Lazily filled on first use,
    // dropped at the top of compute() and again once the tracker slice has run (births and fits move the door nodes,
    // which are themselves `object` nodes and so obstacles to the looks below).
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 23 (at `7da09da1`):

```cpp
 * Owns the generative model (7-param state + compound SDF) for every door
 * node in the DSR graph.  Runs a free-energy minimisation loop, maintains a
```

Line 96 (at `7da09da1`):

```cpp
// rc::door::InteractionState + the three contracts
```

Line 199 (at `7da09da1`):

```cpp
    // ── The three PRAGMATIC door affordances: approach / open / cross ─────────────────────────────
```

Line 256 (at `7da09da1`):

```cpp
// shutdown: persist the doors still alive
```

Line 501 (at `7da09da1`):

```cpp
// Task 12 Fix E: a room switch came during the cross — still crossing                     // Task 12 fix A: the anchor carries the leaf (logs the transitions)
```

Line 630 (at `7da09da1`):

```cpp
    // Bottom panel (replaces the old pose-σ time-series): the WHOLE belief — every state DOF with its
    // posterior σ, Σ as a correlation heatmap, and the 4-mode yaw posterior. The door publishes no σ*,
    // so the inspector drops the σ*/adequacy columns rather than show invented targets.
```

