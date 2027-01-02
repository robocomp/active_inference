# Code history: `door_concept/src/specificworker.cpp`

Comments moved verbatim from `door_concept/src/specificworker.cpp` (base `b56383ace917`).

## `File scope`

<!-- original line 73 -->
> rc::door::crossing_logodds (Task D2)

## `SpecificWorker::request_shutdown`

<!-- original line 239 -->
> ★SEVER THE GRAPH CALLBACKS BEFORE ANY TEARDOWN. This agent connects del_node_signal to del_node_slot,
> and cleanup_owned_nodes() below calls G->delete_node() — from the MAIN thread, where emitter and
> receiver share a thread and Qt's Auto connection therefore resolves to DIRECT. So the slot re-enters
> synchronously while the object is being torn down. bottle_concept severed the callbacks here and
> wrote down the symptom it was fixing ("a del_node delta ... on this already-destructing object — the
> exit segfault"); the other six kept the connection live. Dropping inner_eigen_ afterwards (while G is
> still fully alive) also unsubscribes its internal graph signals cleanly.

<!-- original line 255 -->
> Task 8: persist the decision costs learned this run (graceful exits only; SIGKILL loses them, like the nodes).

## `SpecificWorker::terminal_shutdown`

<!-- original line 283 -->
> SHARED (common/agent_exit) — the reasoning for every step, including why G->reset() cannot be skipped,
> now lives with the code instead of in seven copies of the same comment block.

## `SpecificWorker::refresh_belief_strip`

<!-- original line 326 -->
> Task 8: THE belief

## `SpecificWorker::initialize`

<!-- original line 369 -->
> Task 8 fix 3: the interaction anchor's measured cycles, truncated here (one file per run; replay_anchor_frames).
> Final review I-4: a development instrument, DoorConcept.AnchorFrameRecord (default off).

<!-- original line 375 -->
> OpenCV's helper threads spin while they wait for work, and here they only get single small images (one crop, one frame's colour
> conversion): measured 2027-01-02, 11-16 % of an object agent's CPU was that waiting. One thread, as the calls run inline then.

<!-- original line 395 -->
> ★THE WHOLE PRESENCE PROTOCOL IS SHARED (common/concept_presence). The 134 lines that used to sit here
> were byte-identical across hood/refrigerator/table and differed elsewhere only in comment wording — while
> hiding two agents that had SILENTLY DROPPED a rule (chair and door swept their own live affordances on
> every Degraded bounce). The four rules it encodes, and the gate state the transitions own
> (operating_since_ms / stall_reported / degraded_from_input / first_operating_done), now live with the code
> that enforces them; only the seams below are this agent's.

<!-- original line 471 -->
> The DSR-free decision core (src/core/door_core.h). It reads ONLY the DoorCycleInput, so the snapshot builds one
> every cycle from here on (recording stays behind DoorConcept.RecordInputs). Its decisions reach the DDEC log and
> etc/door_events.csv through log_tracker_event — the same writer, at the same point in the cycle, as before.
> ★BUILT BEFORE THE FITTER: the fit lives in the core (Task 4b), and the DoorFitter (the instance map + the
> existence probes that still need cortex) builds its instances through it and shares its room polygon.

<!-- original line 478 -->
> Task 8: the existence model's tables — the per-camera detector model (spec §8.4: FIXED for the session, refit offline) and the
> decision's costs (§8.2: FIXED within a session too, written offline). Absent files => the compiled
> defaults / the no-sample prior; the line names n for each.

<!-- original line 482 -->
> Existence.OneModel reads the table fitted on the Webots-labelled tapes (Task 5): its zed/ricoh rates differ from the table the
> flag-off path has always read, so the flag-off decisions must not move — the old file stays the flag-off table, untouched.

<!-- original line 561 -->
> Task 8 (ruling R8): the per-view rows tools/fit_detector_envelopes.py fits the detector envelopes on.

<!-- original line 568 -->
> DS1: the per-view swing evidence (rc::door::core::kSwingViewsCsvHeader), beside the fit's ai2 logs.

<!-- original line 613 -->
> Subscribe to graph signals ONLY now that fitter_ (which every slot dereferences) exists, and after
> the startup stale-sweep above. Cross-thread Auto resolves to Queued (never add DirectConnection).
> ★NOT update_node_attr_signal. It fires for EVERY attribute change on EVERY node in the shared graph —
> every RT pose write from robot_concept, every other agent's per-cycle attribute writes — and each
> emission copies a std::vector<std::string> on the DDS reader thread and queues an event to this thread.
> Under a churn burst (a peer restarting is enough) the queue drains slower than it fills, and the main
> thread then does nothing but service slots: the timer-driven compute() is starved (its log stops
> growing), and — the symptom that costs the most — Ctrl-C dies, because generated/main.cpp routes SIGINT
> through a QSocketNotifier serviced by this SAME event loop. The agent can then only be killed with -9,
> which cannot be caught, so every node it owns LEAKS into the shared graph.
> Measured 2026-08-07 on table_concept (identical subscription): main thread pegged at 100% of a core,
> ai2_log.csv frozen, Ctrl-C inert, right after a retina restart. CLAUDE.md already states the rule
> this violated: if you don't need a signal, don't connect it at all (bottle_concept connects none).
> The two things the slot did are now POLLED once per cycle in poll_affordance_protocol().

<!-- original line 643 -->
> ONE detector envelope: the viewpoint the planner asks for is the argmax of the same model absence
> should be weighted by. Replaces cfg_.min_standoff_m (DoorConcept.MinStandOffM), a hand-picked
> stand-in for the near shoulder of exactly this curve.

<!-- original line 679 -->
> Input recording (spec §6.6): the identity table + learned registration exactly as loaded, and the room entered.
> (2026-11-15: no identity table is read any more — door names come back from ltsm — so the tape records none: an empty path.)

<!-- original line 686 -->
> The camera's REAL geometry, read once (intrinsics and the zed mount are both static). BOTH FoVs: a door
> is ~2 m tall, so the VERTICAL axis binds well before the horizontal one, and the horizontal-only model
> this replaced was blind to it. Height from inner_eigen room->zed, NOT a body-relative constant: the room
> floor datum is offset from the body origin and the z-span is room-frame. ts==0 on the main thread.
> ★The camera model is read PER CYCLE at the compute site (rc::nbv::sensor_from_graph),
> NOT once here: the zed intrinsics are published by robot_concept when frames start
> arriving, so reading them in initialize() races the producer. Losing that race leaves
> vfov = 0, which silently collapses the fill model to horizontal-only — the exact bug
> rc::nbv exists to fix, and it drives the robot nose-to-nose with tall objects.

<!-- original line 699 -->
> Which door is which across runs: a door's name comes back with ltsm's remembered_door note, the name counter and the change
> hazard with ltsm_topology's door_memory (step_door_memory). Nothing is read from etc/door_identities.csv any more.

<!-- original line 741 -->
> BELIEF INSPECTOR — the panel that replaced the pose-σ trace. A time-series of two variances showed
> a slice of the belief; this shows ALL of it: every state DOF with its posterior σ, Σ as a
> correlation heatmap (where the structure lives), and the 4-mode yaw posterior. Stretch 2.

<!-- original line 805 -->
> TOGGLE: the button the dashboard came out of is the button it goes back into. A drill-down
> that can only be OPENED is one that stays open — the 1180×900 window sits on top of
> everything and the only way back to a clear screen is to hunt it down in the window list and
> minimise it by hand (which is exactly where it was found, WM_STATE=Iconic).
> ★A MINIMISED window counts as PUT AWAY, not as up: otherwise the first click after
> minimising would "hide" an invisible window and it would take two clicks to see it again.

<!-- original line 828 -->
> ── ASK SOMEBODY TO OPEN / CLOSE A DOOR (RoboCompDoorControl) ──────────────────────────────
> ★NOT "drive the simulator". The provider may be a Webots supervisor, home automation, or a
> person asked over TTS — the robot asks for a door to be moved and does not know or care who
> does it. On the real robot there is no Webots, so the dependency has to be a CAPABILITY.
> 
> ★The button acts on the NEAREST believed door, and its label says which one. Acting on "the
> door" when several are alive would silently pick one; naming it makes a wrong pick visible
> before the request goes out rather than after something opens across the flat.
> 
> ★Enabled state follows getCapabilities(), NOT peer presence. The Webots provider replies
> canActuate=false whenever its [DoorControl] Doors list is absent — the honest answer for a
> world whose doors are scenery — and a button that is enabled because a peer exists and then
> always fails teaches the operator to distrust the button. The tooltip carries the reason.
> ★WHICH PROVIDER DOOR. The interface offers two resolution paths: quote an advertised id, or
> let the provider match by PLACE. Place-matching needs our frame and the provider's world frame
> registered to each other, and here they are NOT — the room frame is room-local, so door_3 goes
> out at (-373, 4440) mm against DOOR_0 at (-3583, 7166) mm, 4 m apart, and the provider
> correctly answers UnknownDoor. That is a real gap and this combo does not close it; it routes
> around it for the case where a human is pressing the button and knows which door they mean.
> "(by place)" stays as the first entry so the registration path can be exercised deliberately.

<!-- original line 874 -->
> ★THE BUTTON AND THE `open` AFFORDANCE SHARE ONE REQUEST PATH (request_door_actuation). They
> used to be one path and one lambda because there was only the button; the moment an affordance
> could also ask, the frame resolution, the by-place refusal, the registration donation and the
> phi anticipation all had to exist exactly once, or the autonomous path would quietly differ
> from the one anybody had ever tested.

<!-- original line 933 -->
> ── WHAT THIS AGENT IS ACTUALLY RUNNING ────────────────────────────────────────────────────
> 
> ★PUBLISHED AT THE END OF initialize(), NOT WHERE THE CONFIG IS PARSED. This agent's own keys
> are settled much earlier, but the SHARED presence unit reads its sixteen [Presence.*]/[Owns.*]
> keys when the coordinator is configured, further down this same function. Publishing before
> that armed the unread sweep on a registry those sixteen had not reached yet, and named every
> one of them "in the file, read by nothing" - confident false positives from the one check whose
> whole value is that it does not cry wolf. The rule is general: publish when the LAST reader has
> run, which is the end of startup, not the end of parsing.
> 
> Prints only the DELTAS - values differing from the code default, plus every A/B arm even at its
> default - and writes the full table to etc/config_effective.csv, this run's own record of which
> arm it was. Config is read once at startup, so a file's mtime never says which run used it.
> 
> declare_complete() CLAIMS that every config key this agent reads goes through a Reader, and it
> ARMS the unread sweep; check_registry_complete.sh door_concept is the grep that keeps the claim
> honest. Re-run it whenever a config read is added.

## `SpecificWorker::nearest_door_for_actuation`

<!-- original line 1080 -->
> Task 11 fix round 1: the APERTURE, not the leaf — the leaf's centre jumps by up to a width when the hinge
> flips (and moves w/2 with every swing); "which door is nearest" must not.

## `SpecificWorker::refresh_belief_inspector`

<!-- original line 1216 -->
> ── WHICH CHANNEL CHOSE THE ANGLE, as a footer bar group ─────────────────────────────────
> ★THE NUMBER THAT ACTUALLY DIAGNOSES THIS AGENT NOW. The leaf angle is decided by a mixture of
> three likelihoods — LiDAR surface (SDF), semantic mask overlap, RGB contour — and which of them
> is deciding is invisible from the angle alone. It is exactly what was needed and missing
> tonight: a phi of 17.8 deg on a door standing open reads identically whether the SDF found the
> leaf and was outvoted, or was silent and the mask walked the estimate back to flush. Those two
> want opposite fixes, and one of them (a summed free energy making the SDF curve a delta, so its
> weight was either ~0.9 or exactly 0) took a CSV column to see at all.
> Drawn as a discrete posterior because that is what it is: the normalised contribution each
> channel made to the winning hypothesis. All three at 0 ⇒ nothing measured the angle this cycle.

<!-- original line 1249 -->
> Task 8: THE belief (every door has one from its first candidate observation)

## `SpecificWorker::log_detect_probe`

<!-- original line 1263 -->
> ─── Detector truth table (rc::probe) ────────────────────────────────────────────────────────────
> 
> One row per cycle per live door: WHERE the robot stood, HOW the door projected, and what the
> detector did. door had no detectability block at all, which is why the question "is this door dying
> because the detector cannot see it, or because absence is over-charged" had no data behind it.
> 
> ★WHY THE POSE IS THE POINT. Absence is integrated as if every frame were an independent trial. It is
> not: measured in retina on 2026-09-08, while the robot is stopped only 5.1% of frames carry a NEW
> image (99.6% while moving), so a parked robot does not merely repeat a viewpoint — it re-integrates
> the SAME PIXELS thousands of times. Without (rx,ry,rtheta) that cannot be seen in the file, and any
> envelope fitted over these rows without de-duplicating by viewpoint will be confident about copies.

<!-- original line 1325 -->
> ★THE LABEL IS PER-CYCLE, and it is not detection_alive. That flag LATCHES (measured on hood:
> 1 in 9432/9432 rows, still 1 at frames_since_det=6172), so as an outcome it is degenerate and
> fit_envelope correctly refuses it. "A mask arrived THIS cycle" is the trial.

## `SpecificWorker::log_phantom_event`

<!-- original line 1349 -->
> Observer pose → view bearing: the classifier failure is VIEWPOINT-dependent, so the eventual p_FA field
> is keyed on (world cell × bearing), never place alone.
> Observer pose → view bearing. SHARED (common/phantom_log/observer_pose.h): the classifier failure is
> VIEWPOINT-dependent, so the false-alarm field is keyed on (world cell × bearing), never place alone.

## `SpecificWorker::compute`

<!-- original line 1395 -->
> (The SHARED mutual-exclusion rule's claim set — who else claims room space — is the DoorCore's, computed ONCE per
>  cycle from the snapshot below and read by both its birth filter and its fit. This walk used to be a second copy.)

<!-- original line 1492 -->
> ── The three PRAGMATIC affordances: approach / open / cross ──────────────────────────────────
> ★DELIBERATELY OUTSIDE the loop above. process_door_node() bails early on a stale or young
> instance, and a cycle that cannot compute a precondition must SAY so rather than be skipped:
> rc::pragmatic holds a standing offer on an unmeasured cycle and withdraws it only on a MEASURED
> one, which is only possible if it is called on every cycle. Skipping instead would leave the
> consumer ranking a price nobody refreshed — the frozen-gain defect the epistemic path already
> paid for once (see common/epistemic_step's header).

## `SpecificWorker::retire_instance`

<!-- original line 1652 -->
> ★ALL FOUR, or the pragmatic ones leak. Deleting the door node drops its RT edge but NOT its
> affordance children, and rc::owned::remove_stale_affordances only runs at startup and shutdown
> — so between those an orphaned `aff_door_1_open` would sit in the shared graph, offered, with
> nothing alive behind it. Four agents already shipped exactly this (TIER B).

## `SpecificWorker::run_tracker_slice`

<!-- original line 1667 -->
> ─── The tracker slice: DoorCore (src/core/door_core.h) on this cycle's input ───────────────────────────────────
> The decisions are the core's; what stays here is the graph side of them (CoreWorld below) and where the core's
> decisions and diagnostic rows go. ★Behaviour-preserving move (Task 4 of the door-core replay plan): the core reads
> the SAME values the old run_instance_tracker read, but from the input snapshot (taken at the top of the cycle) —
> the foreign claims, the camera pose behind the ego-motion and its clock. Those three are cycle-top reads now,
> where they used to be mid-cycle ones (task-4-report.md names each).

## `SpecificWorker::CoreWorld::after_association`

<!-- original line 1789 -->
> EXISTENCE BELIEF: continuous log-odds removal — the principled replacement for the wall-clock
> stillbirth prune below. The prune could not kill a MATURE phantom (processed_cycles≥maturity → "furniture"
> immunity, purely age-based) and its binary streak reset on ANY assignment, so a phantom fed a trickle of
> clutter (door_3: 8 points at 7.4 m) never reached patience AND aged into permanence. The existence belief
> fixes both: it integrates SUPPORT-MASS-WEIGHTED evidence (8 pts where ~130 are expected → strong negative)
> once per sensor frame, with no age immunity — a real door stays only by continuing to be explained.
> ★NO FALLBACK, deliberately — the five agents that retired their prune have none either.
> OFF means NO removal, which is an honest nothing; the alternative was a fallback this
> file's own comment documents as broken (see the note above).
> ★BEFORE the update, deliberately: the row must carry the belief as it stood BEFORE the outcome
> recorded on that same row was integrated. Weighting a trial by the posterior the trial produced
> is circular, and the one-cycle offset is also what confused the August audit until the column
> was renamed `ex_p_prior`. It also means an instance removed THIS cycle still leaves the row
> recording the look that removed it.
> Refresh the graded posterior ONCE per cycle, before any door samples it: it is a property of the
> frame, not of a door, and re-reading it per instance would let two doors in the same cycle be
> judged against different frames.

## `SpecificWorker::CoreWorld::stage_images`

<!-- original line 1826 -->
> Task 8: one geometry look per RGB frame

## `SpecificWorker::CoreWorld::remove_door`

<!-- original line 1851 -->
> ★THE QUESTION REOPENS BEFORE THE DOOR GOES (clean35, 2026-11-10). A door removed for absence leaves where this room's
>  doors are an open question again (step_wall_hypotheses re-seeds the walls later this cycle), but the node deletion
>  reaches the graph first: the controller read "no door, questions settled" in between and ended the tour, a cycle
>  before door_2 was re-born where it had been. Published here, the graph never shows the room doorless and settled;
>  step_candidate_looks settles it again at the end of the cycle if another door still stands.

## `SpecificWorker::CoreWorld::create_door`

<!-- original line 1878 -->
> (The birth seed — the room-frame XY the newborn's model starts at — is noted by the DoorCore itself.)
> ★SENIORITY IS OBSERVED AT BIRTH, not inferred later (common/exclusion). Birth is the only
> moment at which "who was here first" is actually seen: resolving it on a later cycle would
> have a real object, standing legitimately beside a real neighbour, wake up after a RESTART,
> find the neighbour present, and declare ITSELF the junior. Anything not created this run
> stays senior by default — the rule can fail to catch a collision, never invent one.
> ⚠CORRECTION (Task 4b, replaying the fit): this lookup is NOT inert. Task 4 reported the instance as built
>  only in adopt_birth, after it; but the insert above fired modify_node_slot synchronously (same thread), so
>  ensure_instance has ALREADY built it and resolve_at_birth runs — against the DoorCore's claim set, the SAME
>  set the worker's own walk produced (that walk is gone). Behaviour unchanged; on tourR1/R2 the set is empty.

## `SpecificWorker::current_room_name`

<!-- original line 1978 -->
> ─── Identity across runs (was etc/door_identities.csv; since 2026-11-15 the run's table only — see step_door_memory) ───

<!-- original line 1980 -->
> cleanup_owned_nodes deletes every door node on the way out, so at the next launch nothing in the graph says which
> door was which. Names then fell out of
> BIRTH ORDER — the order the robot happens to sweep the room — and the same physical door was door_1 one
> run and door_2 the next. This table is the persistent memory of the places: keyed on
> the APERTURE (the hole in the wall, which is what a door IS), carrying the name and nothing else.
> 
> Locale: read with std::from_chars, write through the classic locale — CLAUDE.md. These machines run
> es_ES, where strtof would silently truncate "4.61" to 4 and put every door on the wrong side of a wall.

## `SpecificWorker::save_identities`

<!-- original line 2000 -->
> 2026-11-15: NOT A FILE ANY MORE. The table lives for the run; what must outlive it — the name counter and the change hazard —
> is published to ltsm (step_door_memory), and each door's name comes back with its remembered_door note.

## `SpecificWorker::step_door_memory`

<!-- original line 2019 -->
> DIAGNOSTIC (stab_explore3, 11-15: never adopted though ltsm published twice). Say what this graph holds: the node by
> NAME (cortex's name index) and by TYPE (a walk that skips the index), so a lost insert and a stale index tell apart.
> Logged when the reason changes and every 10 s while it lasts (a log period, not a model constant).

## `SpecificWorker::identity_weight`

<!-- original line 2079 -->
> Task 8: THE belief (a newborn carries its candidate's)

## `SpecificWorker::upsert_identity`

<!-- original line 2085 -->
> ★ ONE DOORWAY, ONE NAME (2026-10-18, user). A row whose centre lies within this opening's width plus the
>   re-acquire radius describes the SAME hole — the openings overlap once their centres are closer than the
>   width, and the radius is the place uncertainty this agent already uses for "same door". Matching on the
>   radius alone kept room_1's main doorway under two names 1.07 m apart (door_1 @ −1.65 from an aperture fitted
>   on the far jamb, door_5 @ −0.58), and the next run picked whichever was closer: door_5.
>   ⚠ SUPERSEDED 2026-10-21 (tourP9): the OLDEST name of the hole wins, and the place moves by the writer's P(exists)
>   — see rc::door::upsert_row. width_m = 0 (a birth, before the width is fitted) keeps the old radius-only test.

## `SpecificWorker::identity_of`

<!-- original line 2116 -->
> review I-1 / Task 8: the evidence, without the structural prior

<!-- original line 2119 -->
> the views it came from (spec §3.7)

<!-- original line 2121 -->
> Task D-C: the remembered belief's age. DR1: the age of its last EVIDENCE — a detection or the crossing a carried door was born with.

<!-- original line 2124 -->
> a SIGHTING (commands move seen_wall_ms, never this)

<!-- original line 2127 -->
> Task D-C round 2: how well the PLACE is known — the aperture centre s + w/2 along its wall.

## `SpecificWorker::step_epistemic`

<!-- original line 2387 -->
> The cycle around the planner call is SHARED (common/epistemic_step). ★For door the important part of
> that move is the FIRST bail path: the not-yet-initialised belief used to `return` bare, leaving a
> just-completed affordance Completed for ever. Only the is_finite path held the offer; now both do,
> because the shared step has exactly one bail path.

<!-- original line 2393 -->
> ★D4 — A LOOK THE CONTROLLER HANDED BACK IS EVIDENCE ITS SITE IS BLOCKED (gold13: the look was offered inside Bed(1); the
>   controller found no route and spun). The occupancy the controller plans on is not in the NBV planner's obstacle set, so the
>   memory is the only channel. Same model as the approach (door_approach_pose.h); the sites are weighted in the planner.

<!-- original line 2428 -->
> Obstacles = the other fitted objects PLUS THE WALLS. The walls are what makes an edge-on view of a
> door impossible, and without them the planner sent the affordance to a point ON the wall: the leaf's
> ±x faces have normals lying in the wall plane, so their viewpoints sit several metres along it (live
> 2026-08-07: `face=-x d=3.67m`). Furniture alone could never say that — `collect_graph_obstacles`
> reads only `object`/`box` nodes. With the wall present, a grazing sightline has to traverse metres
> of it and `visible_fraction` collapses continuously, so "view the door from a cone about its normal"
> is a CONSEQUENCE of the geometry rather than an angular rule anyone had to write down.
> 
> Every known aperture is punched out of the run, this door's included — otherwise the wall would
> block the honest head-on views too, since the leaf sits inside the wall's own footprint. Other doors
> are gaps as well: you really can see through a doorway across the room.

<!-- original line 2475 -->
> ★D4: the look's offer probability is the share of its worth the hand-backs left; the same Schmitt band as the pragmatic
>   affordances (offer above offer_prob, withdraw below withdraw_prob) — continuous in the memory, no exact-zero test.

## `SpecificWorker::compute_interaction_state`

<!-- original line 2586 -->
> Task L: the span the logs and the cross precondition quote is the EXPECTATION over the whole leaf posterior (the same
> curve P(passable) marginalises), not the span at its mean angle: a posterior split between a shut and an open leaf has
> a mean angle at which neither is true. Without a curve (a mirror's memory) it falls back to the mean angle.

<!-- original line 2592 -->
> ── P(passable) ──────────────────────────────────────────────────────────────────────────────
> MARGINALISED over the leaf-angle posterior, never read off its argmax: measured 2026-09-10 the
> phi support curve is nearly flat (peak 0.007–0.245), so its argmax is noise, and a parameter the
> data does not identify must not be allowed to decide whether an affordance exists.

<!-- original line 2597 -->
> ★Task E: …AND OVER THE APERTURE WIDTH'S OWN (reported, honest) σ: an estimate the mask disagrees with lowers P(passable)
>   (and, in the approach offer below, the predicted P(complete)) continuously instead of reading exactly yes or no.

<!-- original line 2600 -->
> ★ Task 11 fix round 1: IN LOG SPACE (rc::door::passable_logit over the posterior's log weights). The linear float
>   sum underflowed every passable angle of a collapsed curve to exactly 0 — an absorbing "certainly shut" that no
>   later evidence could move. The log-odds is kept beside p_open; p_open = σ(it).

<!-- original line 2606 -->
> Reported evidence: the person's latest report about THIS door is folded in as a survival-weighted mixture (door_report.h)
> into p_open_reported, which only the offers read; p_open (door_open_prob: the open/close contracts' completion) stays
> perception (I1, final review). Survival comes from the leaf channel's inferred push hazard (per second), the belief's own
> open/shut volatility, so an old report fades with no new constant.

<!-- original line 2729 -->
> ★WHICH SIDE is a REGION question, not a half-plane one (live try25/28: the robot, inside room_1 but
> beyond the plane of door_24's partition, was sent to (1.84,2.78) — outside the room). Stand on the side
> whose stand-off is in the same region of the room polygon as the robot; see rc::door::approach_side.

<!-- original line 2734 -->
> ★THE ARC FOLLOWS THE LEAF'S SIDE (chained-actions spec, "Leaf direction in memory"): a leaf that swings AWAY from the side
>  we stand on needs only the body's clearance; one that swings TOWARD it, its length + the swing clearance. A chance
>  constraint on P(hit), weighted by P(toward) (door_leaf_memory.h swing_weighted_arc) — equal to the full arc when it surely
>  swings toward us, so a door of unknown or toward leaf keeps the old standoff.

<!-- original line 2746 -->
> ★AT THE DOOR INCLUDES THE VIEWING ANGLE (tourP8): range alone put the robot "in band" 58° off the normal, 0.69 m from
>  the wall, from where the doorway could not be seen. The opening must be in front: P(w·|cos θ| ≥ body) under the same σ.

<!-- original line 2756 -->
> DR3 round 2: ONE definition of the contract's measurement (door_passability.h door_reach_prob), shared with the published band

<!-- original line 2793 -->
> ★ "AT THE DOOR" FOR A CROSS IS FACING THE OPENING, NOT THE ACTUATION BAND (2026-11-01, user: "the prob of going
>   through is too low even for really good starting positions"). p_within is P(range <= the actuation reach, 2.0 m):
>   the question for `open`/`close`, which ask a provider to move a leaf. warm10: facing the opening at 1-5 deg from
>   2.2-2.4 m it read 0.00-0.01 and P(cross executable) with it; farther away only takes longer to drive through.
>   What decides whether the run can be made from here is the opening's apparent span (P(facing)) and the leaf.

## `SpecificWorker::step_pragmatic_affordances`

<!-- original line 2925 -->
> Task 11 fix round 1 (cost): the leaf channel scores the second jamb every cycle only while the hinge matters.

<!-- original line 2975 -->
> ★D-A: the best standpoint in the actuation band on the robot's side (compute_interaction_state), given the
> standpoints the controller has handed back — P(the contract completes)·P(inside the room)·P(not refused),
> door_approach_pose.h. That score IS the offer's probability (fix round I-1): a band the hand-backs have used up
> falls below WithdrawProb and the offer policy withdraws it, re-offering as the evidence decays. It does not
> depend on where the robot is, so it cannot ping-pong at the doorway (what o.p = 1 used to guard). A changed pose
> bumps the epoch by itself.

<!-- original line 2987 -->
> Fix round 2: the pose and the offer's AVAILABILITY at the NOMINAL σ (the pose floor) — independent of the live σ,
> so no availability cliff and no argmax staircase churning the epoch; the LIVE σ AT ARRIVAL (the localiser's pose
> covariance at the standpoint: translation + yaw × standoff — not the stale far-range mask chain) scales the VALUE.

<!-- original line 2994 -->
> Task E / DR3 r4: band AND P(complete) over the width nodes w, w ± √3σ_w

<!-- original line 2999 -->
> ★ 2026-10-24: ON THE AXIS (door_approach_pose.h) — P(complete) mixes over the door's state, and the search runs inward
>   to the body's reach, so a refused standpoint shortens the standoff instead of moving beside the door.

<!-- original line 3006 -->
> The offer's probability: the share of the band's serviceability the hand-backs have left — the best score now
> over the best score with no hand-back remembered. 1 with no hand-back (as before), → 0 as the band is used up.
> ★ A DOOR THAT DOES NOT EXIST AFFORDS NOTHING (user 2026-10-31, pingpong27: the robot drove at a phantom door_1 on
>   the other wall, existence p 0.05, while its offers stood): open and cross carry P(exists) in their offer.
> ★ EXCEPT A DOOR RESTORED FROM MEMORY AND NOT SEEN SINCE (2026-11-13, chat_e2e15): its approach carries P(exists)
>   in its VALUE, not its offer — going to the standpoint is the act that SETTLES whether it exists
>   (CONCEPT_AGENT_LIFECYCLE.md, "Restored remembered doors": re-requiring a sighting made `cross door_1` fail in
>   tourP2). door_21, restored from a 12-day-old row aged to P 0.30, offered neither an approach (below the offer
>   line) nor a look (it is live), so `cross door_21` failed approach_not_offered 3/3 and the robot never went to
>   see it. Seen ⇒ restored_unseen() ends and the door is an ordinary one; not seen from the standpoint ⇒ absence
>   evidence (P(detect), wall line of sight) retires it. Its cross/open keep × P(exists): never crossed unseen.

<!-- original line 3035 -->
> VALUE (nats): the preference for being at the door (DoorAffordance.ValueApproach) times the chance the approach can
> COMPLETE — p_complete_live: from where the localisation will put the robot AND under the door belief's REPORTED width σ
> (apb.sigma_w, via approach_pose's width nodes — the published band below is their hull), so a poor estimate lowers it
> instead of withdrawing the offer. ★Task E: no longer × (1 − P(reach)).
> That factor made the value vanish on arrival ("approaching a door you are already at is worth nothing") to stop a
> complete→re-offer ping-pong in the OPEN contest — pragmatic offers are not in the open contest any more (they are
> selected only when a passage names them) — and in a passage it would let the door's epistemic look (a few tenths of
> a nat) out-bid an approach that is about to complete. The value is the goal's, not the distance's; the controller
> charges distance itself (G = λ·dist − value, the selector's own score).

<!-- original line 3059 -->
> ★ C1 (controller, bedpilot4_P01; review I2): THE BAND, PUBLISHED. door_reach_prob = P(in band)·P(facing) (with P(open)) cannot
>   tell the controller WHERE the contract would complete, so it publishes that set: the standoffs on the door axis (approach
>   side) at which reach_prob_at — this agent's own definition, at the σ the offer predicts it is read at on arrival (DR3) — meets the approach
>   contract's level (kApproachCompleteProb, the one constant the contract carries). On the axis P(facing) is the aperture's
>   own (a viewing angle of 0), so the interval is the shut-door band the controller must stand in. Written on
>   aff_<door>_approach as aff_view_standoff_min/max (existing types; object_relative is NOT set, so no viewpoint consumer
>   reads them); lo > hi = the contract completes nowhere on the axis. The scan step is the interval's resolution, written
>   only when the interval changes.

<!-- original line 3069 -->
> ★DR3: under the OFFER's problem (apb: the σ the contract is predicted to be read at on arrival), not the current
>   range σ — one model for the offer and its band (door_approach_pose.h approach_band).

<!-- original line 3094 -->
> ★ THE OFFER IS AVAILABILITY: P(shut) (2026-10-29, recog_try18 — as cross_offer_prob is P(passable)). Where the
>   robot must stand (the band, outside the leaf's arc) is the contract's pre: clause, not the offer: multiplied in,
>   a robot that stopped 0.2 m short of the vantage (P(in band) 0.27 at the band's edge under σ) saw `open`
>   WITHDRAWN, and nothing ever moved it back — the door route waited 600 s at a shut door.

<!-- original line 3136 -->
> ★ PAST THE LEAF, NOT INTO IT (2026-10-13). A leaf swung to the FAR side stands up to its own width deep
>   beside the doorway; a through-pose at the fixed CrossStandoffM (1.2 m) on the centre line put the
>   robot's footprint against it — live try36: `standpoint (0.03,-1.05) occupied` by the open DOOR_1 leaf,
>   cross unreachable, robot stuck in room_2. The leaf's own pose says how deep it reaches beyond the
>   aperture plane: stand past its tip by half the body + the swing clearance (never nearer than configured).
> ★THE SWEPT RADIUS, NOT THE ESTIMATED TIP (2026-10-13). The swing SIDE is never fitted (config SwingDir,
>   one value for every face) and phi flips; try43: room_2's face of DOOR_1 modelled its leaf in room_2, so the
>   far-side depth read 0, the target sat 1.27 m out — inside the real leaf at 104° (`standpoint (0.04,-1.27)
>   occupied`, 6361 returns), and the robot stalled IN the doorway. What the kinematics guarantee whatever the
>   side and the angle: the leaf never reaches past its own width from the aperture plane.
> ★ 2026-10-24 (user): "cross should provide a point just at the other side of the door" — DoorAffordance.CrossTargetM
>   (door_approach_pose.h cross_target_depth); unset, the swept-radius depth above.

<!-- original line 3172 -->
> Possible while the door is believed OPEN. 2026-11-01 (user: the robot stood still after crossing): a REACH — the
> standpoint faces the door from where the robot is CLEAR of the leaf's swing (swing side included, door_close_clear.h),
> so the robot drives there; the close REQUEST waits for that clearance (below, where the claim is served). Closing a door
> onto the robot is the one request this must never make. Pragmatic, so never selected by default: a mission's `close`
> asks for it.

<!-- original line 3206 -->
> ── the side effects of a claim ──────────────────────────────────────────────────────────────
> ★ONE-SHOTS, taken from the affordance rather than recomputed from the flags. `open` has a real
> effect in the world; firing it per cycle while the claim stands would queue a request per cycle.
> ★A CLAIM IS SERVED, NOT CONSUMED-AND-FORGOTTEN (2026-10-13). consume_claim() is a one-shot; if the claim
> could not be acted on the cycle it landed, the request used to be lost for good and the claim timed out
> (try43 leg 1: two timeouts, the operator had to open DOOR_1 by hand). It stays unserved until it is
> either acted on or the consumer lets it go.

<!-- original line 3219 -->
> ★PROTOCOL INVARIANT 2: ACT ON WHAT THE CONSUMER IS EXECUTING, NOT ON OUR LATEST PUBLICATION.
> A stale epoch (executing_epoch < epistemic_target_epoch) was refused outright because we could not
> tell which doorway the robot committed to. But the epoch is only a PROXY for that question, and for
> `open` it never resolves: the controller holds the epoch it committed to by design, while we bump
> ours every time the front pose refines by 0.1 mm — so the claim stays stale for its whole life.
> Ask the question itself: is the pose the consumer is actually driving to within actuation reach of
> THIS aperture? Then the request is about this door whatever the epoch, and the provider door is
> chosen by this door's own place (request_door_actuation), not by the robot's pose.
> ★THE CLAIM NAMES THIS DOOR ALREADY: it is a claim on THIS instance's `open` node. The distance test that
>   stood here (claimed pose within ActuationReachM of the aperture, else "NOT sending a door request") was a
>   second proxy for the same question, and it answered it wrong whenever the controller's standpoint repair
>   moved the claimed pose back: try100 leg 1 claimed (-0.69,2.42), 2.2 m from the aperture, the request was
>   withheld for the whole 12 s claim, the open timed out and the mission failed door_wont_open — the door
>   was opened only on the next claim. Whether the robot is close enough to pass is `cross`'s business.

<!-- original line 3291 -->
> ★ A DOOR THAT CHANGES STATE ON OUR COMMAND EXISTS (2026-11-01, warm22 leg 2: door_3 opened on request, was seen open, and
>   still read P(exists) 0.66 — its remembered evidence aged — so `cross` (P(passable)·P(exists) 0.58) was never offered).
>   `open` is offered while the door reads SHUT and completes `satisfied` only once it is SEEN open (perceptual goal), and
>   only after OUR request: a phantom has no leaf to swing on command. One likelihood ratio, Existence.ActuationLlr.

<!-- original line 3299 -->
> Task 8: the likelihood ratio enters the door's view ledger ONCE, at the next existence update (ViewLedger::add_actuation)

<!-- original line 3317 -->
> ★ A DOOR WE TRIED TO OPEN AND THAT DID NOT OPEN (clean5: door_4, a phantom, 18 attempts, L +4.45 throughout, the tour never left the room).
> ★owner 12-14 (tourDH_p1 door_3): a request that went out is judged against the BELIEF, with its update delay — not the
>   controller's verdict — and stays live until this door's next actuation (core/open_attempt.h). Nothing that opens at this
>   place (no request could go out) is the old fixed ratio against; a claim with no request made says nothing.

<!-- original line 3393 -->
> ★D-A: a hand-back names a standpoint the robot could not use — remember it as decaying evidence; the next offer
> re-solves the pose around it (door_approach_pose.h) instead of re-arming the identical one.
> M-4: OutsideRoom too — a standpoint the consumer could not place in its room is a standpoint it cannot use.
> M-3: the CLAIMED pose (the consumer's, after its repairs), else the one offered.

## `SpecificWorker::request_door_actuation_impl`

<!-- original line 3450 -->
> ── world←room: WHERE IS OUR DOOR IN THE PROVIDER'S FRAME ─────────────────────────────────────────
> ★ROOT IS NOT A WORLD FRAME (root-caused 2026-10-12). The RT tree is root→Shadow (static identity)
> and Shadow→room_k (room_concept writes T_robot←room on that edge), so get_transformation_matrix(
> "root", room) is the ROBOT's pose inverse — a frame that moves with the robot. That is the "6.45 m
> and ~90° out" measured on door_3, and it is why a world pose quoted through root wandered by metres.
> It is no longer used.
> ★AND THE LEARNED REGISTRATION WAS POISONED. Every request that named the CONFIGURED id
> (ActuationProviderId = DOOR_1) recorded "this door ↔ DOOR_1" as an operator correspondence —
> including requests for the OTHER door — and pairs from different rooms' frames were fitted together.
> Live logs show 2-pair fits with 1.07-1.47 m residual being used anyway; door_19 went out at
> (-5268, 10327) mm against DOOR_1's true (-4769, 9380).
> Sources, best first:
>   1. the simulator's witness: world←body from robot_gt_* (sim only; absent on the real robot) ∘
>      body←room from the graph. Error = the localiser's error, centimetres, in ANY room.
>   2. the learned registration, but only pairs recorded IN THIS ROOM by an OPERATOR pick.

<!-- original line 3495 -->
> ── WHICH PROVIDER DOOR: operator pick > nearest by place > configured fallback ──────────────────
> ★A CONFIGURED ID NO LONGER OVERRIDES EVERY DOOR. It used to be passed as if an operator had picked
> it, so every door this agent opened — including the second door of room 1 — was sent to DOOR_1.
> Now the provider door is CHOSEN PER DOOR, by world position, and the choice is logged with its
> distance. The configured id is consulted only when there is no frame to match in at all.

<!-- original line 3560 -->
> ★The state text is DoorActuator's refusal_text ("refused: unknown door" / "not actuable"); the
> CamelCase enum names never appear in it, so this latch could not fire until 2026-10-12.

<!-- original line 3570 -->
> ★A SUCCESSFUL BY-NAME REQUEST IS A LABELLED CORRESPONDENCE, and it is free. The operator has just
> asserted "the door I believe here is the one you call DOOR_1" — a pair of poses in the two frames,
> produced as a side effect of pressing a button. Two such pairs pin the rigid transform outright,
> which is what makes the autonomous (by place) path possible at all: a robot deciding on its own to
> open a door has nobody to pick a name from a list.
> ★ONLY AN OPERATOR PICK IS A CORRESPONDENCE. A configured fallback id, or one this agent chose itself,
> asserts nothing new — recording those is exactly how "door_21 ↔ DOOR_0" AND "door_21 ↔ DOOR_1" both
> ended up in the file. And the pair is a fact about THIS room's frame only (Pair::room).

<!-- original line 3594 -->
> ★ARM THE ANTICIPATION. The request just issued is a prediction about the world: from now until the
> swing completes, the leaf angle is a known function of time. Handing that to the estimator is what
> stops the agent being surprised by its own action — with phi pinned, the predicted silhouette
> stayed in the doorway the leaf had just left, all 420 samples went dark, and the existence channel
> deleted the door BECAUSE it obeyed. The command enters as a PRIOR on phi, never as a licence to
> suppress evidence: the estimate is still scored against the image every cycle and can refute it.

<!-- original line 3607 -->
> owner 12-14 (core/open_attempt.h): a new actuation of this door ends the last open attempt's evidence window; an open
> starts the next one's clock — the leaf, if the door is real, stands open from the swing's end

<!-- original line 3615 -->
> ★ONE PHYSICAL DOOR, ONE LEAF (warm34). The provider door id names the PHYSICAL leaf; this face is one of its faces.
>   The command is evidence about the leaf for every OTHER face of it (door_provider_faces.h): their remembered
>   rows move toward the commanded angle, so a face nobody has looked at since does not keep believing the old state.

## `SpecificWorker::step_entry_mirrors`

<!-- original line 3762 -->
> ★ THE ROOM, NOT ITS `proto` EDGE (2026-10-11). `proto` is room_concept's "layout provisional" and may go
>   before ltsm moves `current`; the mirror must survive until then, when release_room ADOPTS it as this
>   room's door. Retiring it on promotion deleted the second face of ltsm's passage (live).

<!-- original line 3768 -->
> ★ A SOURCE THAT DIES WITH ITS ROOM DOES NOT END THE MIRROR (2026-10-12, eviction ON). ltsm moves `current`
>   to the new room and then deletes the old one, door included; if that deletion reaches this cycle before
>   the `current` move does, retiring here would delete the door release_room is about to adopt.

<!-- original line 3800 -->
> ★ THE CROSSED FACE IS NAMED, NOT SEARCHED FOR (spec 2026-10-29 Rev 3, link 2 of the `exit` chain): room_concept
>   wrote `exit` OLD_FACE -> this room when it entered it through OLD_FACE. Until then there is no mirror. (The search
>   it replaces — the door whose aperture contains the proto origin — was a guess about the same fact.)

<!-- original line 3823 -->
> ★DN1: THE FACE ASKS FOR THE NAME MEMORY HOLDS FOR IT. ltsm's passage pairs the crossed face with this room's face of the
>   same hole (a name from an earlier visit or tour); a face memory has never seen takes a fresh name. A remembered name a live
>   node still wears (the source itself, when memory named both faces alike) is taken once that node is gone.

<!-- original line 3866 -->
> Task 8: the evidence the face carries (no prior)

<!-- original line 3876 -->
> The node-added path may have built a tracker instance at insert, BEFORE the twin edge made it a mirror
> (rc::room::is_proto_mirror); the tracker then merged it into its source, one hole by place (pingpong6 leg 2:
> 566 s of mirrors merged away). A mirror is not a belief: drop it. release_room adopts it as this room's door.

<!-- original line 3884 -->
> 3. Refresh the interaction channel from the source — the one belief about this door.
>    Re-read the mirror node every time: update_node writes the WHOLE copy, so a stale copy would erase
>    whatever anybody else added since.
> (Task D2: the source's existence L is refreshed here too, while the source lives — ltsm deletes it with its room.)

## `SpecificWorker::read_topology`

<!-- original line 3915 -->
> ═══ DN1 — A DOOR FACE KEEPS THE NAME MEMORY HOLDS FOR IT ══════════════════════════════════════════════════════════════
> The owner (12-09): names that change from tour to tour are confusing. ltsm's memory already archives each face by PLACE onto the
> face it knows ("door_26 is the hole memory already knows as r2_door_2"), so memory's names were stable while the live ones were
> not: every crossing's mirror took a fresh counter name. The mirror now asks for memory's name of its face (door_face_names.h); when
> a live node still wears that name (memory named both faces of a passage alike, or a namesake is still held in the room left), the
> face takes a fresh name now and is RENAMED in place once that node is gone (cortex keeps the id on a rename: every edge, ltsm's
> passage `match` included, follows the id). Names stay unique in the live graph at every step.

## `SpecificWorker::reap_archived_rooms`

<!-- original line 4021 -->
> ─── LINK 5: THE OWNER DELETES ITS DOORS UNDER AN ARCHIVED ROOM ────────────────────────────────────────────────────────
> ltsm copies the room left into memory and writes `exit` OLD_ROOM -> NEW_ROOM (link 4, exit_fact.h); it deletes nothing
> of ours (user 2026-10-31: it used to delete the whole subtree — 133 foreign nodes per pingpong8, the door being crossed
> among them). Every door node under that room is this agent's (HELD by release_room, or a mirror it made): deleted here,
> and del_node_slot does the held-door bookkeeping (lost_doors_ ⇒ the late carry) exactly as when ltsm deleted it. Links
> 1 and 2 die with OLD_FACE. room_concept deletes the room itself once nothing of ours hangs from it.

## `SpecificWorker::release_room`

<!-- original line 4064 -->
> Our own nodes, through our own teardown path — which drops the epistemic affordance AND the three
> pragmatic ones, then the door node (whose RT edge goes with it). Collected first: retire_instance
> erases from the map we would otherwise be iterating.
> ★ THE ROOM LEFT BEHIND MAY STILL BE LIVE (2026-10-11, door crossing with ltsm eviction OFF): ltsm moves `current`
>   and keeps the old room in the working memory. Its doors are then still true and still somebody's evidence —
>   the crossed one is the counterpart in ltsm's passage node — so they are HELD: this agent stops fitting them
>   (drops the instance and its four affordances) but leaves the door node and its RT under the old room's wall.
>   They go with this agent's owned nodes on exit, or with the room if ltsm ever evicts it.
> ★ A ROOM SWITCH DURING THE CROSS IS THE CROSS'S TERMINAL TRANSITION (fix round 1, controller ruling). The robot
>   has gone through: ltsm moves `current` before door_concept could complete the cross, and the door released
>   below takes its cross affordance with it. Removed HERE, first, so the affordance's link goes before its node.
>   During approach/open the anchor is instead relinked at the end of this function.
> ★ Task 12 Fix E (user, 10-18: "keep going inside so it can localise in the room"): the room switch is NOT the end
>   of the cross any more. The robot is ~0.3 m past the plane when room_concept moves `current`; the controller keeps
>   servoing the anchor until it is THROUGH (s ≥ AnchorCrossStandoffM along the normal). The anchor hangs from the
>   robot, so the switch does not move it: it is KEPT, relinked below to the door re-identified in the new room, and
>   published as for a claimed cross (crossing_through). It is removed by REMOVE (b) once the consumer executes
>   something else (close-behind, the next affordance), or on exit.

<!-- original line 4089 -->
> ★ AND THE CROSSED DOOR IS ALREADY KNOWN IN THE NEW ROOM: its entry mirror (step_entry_mirrors) sits under the
>   new room at the exact transform of the source door. It becomes this room's door instance, so a detection of
>   that door from inside the new room associates with it instead of being born as a duplicate (live: door_26).

<!-- original line 4093 -->
> ★ …AND IT KEEPS WHAT WE KNEW ABOUT ITS LEAF (2026-10-12). The robot just went through it, so the door is
>   open, and from the new room an open door is the one thing door_concept cannot re-detect: the leaf is beside
>   the doorway, there is no shut panel to fit. Live try16: the mirror sat at door_open_prob = unmeasured for the
>   whole stay in room 2. try17: fitted from scratch, its leaf swung the config's way — INTO room 2 — when the
>   real one opens OUT of it, so the LiDAR settled phi at 46° and P(passable) at 0. What carries over is captured
>   when the mirror is made (EntryMirror), because ltsm deletes the source with its room before we get here.

<!-- original line 4106 -->
> ★ NO MIRROR ⇒ RECREATE THE DOOR WE CAME THROUGH (2026-10-12). A remembered room is re-entered already promoted,
>   so no proto ever existed for step_entry_mirrors to put a mirror under, and the crossed door was deleted with
>   the room left behind before we got here (ltsm evicts first). Live try24: re-entered room_1 had NO door, and
>   "cross door" had nothing to go through. The door the robot just crossed is the lost one nearest to it.

<!-- original line 4117 -->
> ★ …OR THE CROSSED DOOR IS STILL LIVE IN THE ROOM LEFT BEHIND (try106 leg 3). ltsm moves `current` and evicts the
>   old room in two steps, and which one reaches us first is a race: when the move wins, the crossed door is not
>   lost yet, so there is nothing to recreate here. It is HELD below, and when ltsm deletes it the carry happens
>   then (step_room_following). Without this, room_1 was re-entered with no door_1 and "cross door_1" failed.

<!-- original line 4124 -->
> ★ OUR OWN MIRROR OF IT, NOW. Both rooms are live at this instant, so each held door's pose in the new room is a
>   direct chain; after the switch the door is no longer fitted and its memo is never refreshed again.

<!-- original line 4133 -->
> (Door names are opaque to every consumer, 2026-10-29. DN1, 12-09: the mirror is BORN with memory's name of its face when that
>  name is free; a held one is taken by step_face_names once its holder is gone — never here, mid-crossing.)

<!-- original line 4144 -->
> The door carried across (recreated just above) is the NEW room's door, not one of the room left: its
> node-added slot already gave it an instance, and retiring it here deleted the node we had just made
> (live try27: recreated, then gone; a phantom born mid-room took its name).

<!-- original line 4149 -->
> ★A door being released is NOT a door that stopped existing. Log it as a release so the
> phantom/death record is not polluted with removals that carry no evidence about the world:
> the existence belief that justified this door is still perfectly valid, we are simply no
> longer the agent looking at that room.

<!-- original line 4159 -->
> ★ THE CROSSED DOOR IS STILL CLAIMED (trace S1): the consumer's `executing` edge targets its cross affordance
>   until the crossing is over, which is after this switch. It is HELD like the others, but its cross affordance
>   stays in the graph until the claim ends (step_claim_holds).

<!-- original line 4180 -->
> The identity table is room-keyed since 2026-10-13: the released room's doors were written under ITS name above
> (before room_node_id_ moves), and the new room's rows are matched only against the new room.

## `SpecificWorker::step_adoption`

<!-- original line 4258 -->
> ★The frame change is the ACCEPTED T(P<-K) on the proposal NODE (Task 20): room_concept writes its fit's transform in
>  the same update_node as "accepted", so it arrives with the verdict and reading it needs no wait. The robot-paired T(K<-P) (Task 19) is only a
>  logged cross-check, taken when K's first robot block arrives (step_adoption_crosscheck).

## `SpecificWorker::confirm_carried_crossing`

<!-- original line 4320 -->
> A crossing refutes the refutation: every "no door here" of this hole (its own row's, an older removal at the same place)
> is lifted, so neither the restore nor the private phantom file carries it on (dm10: door_4 removed, re-born, crossed).
> ONE-MODEL (S10): the removals the crossed door's responsibility covers (the same place under both variances), not a radius.

## `SpecificWorker::step_adoption_crosscheck`

<!-- original line 4371 -->
> The robot-paired T(K<-P) (Task 19) as a CROSS-CHECK of the accepted one (Task 20): once K's first robot block is read,
> both are logged with their disagreement; nothing is moved. Dropped if the room changes before that block arrives.

## `SpecificWorker::proposal_P_from_K`

<!-- original line 4393 -->
> On "accepted", room_concept states the ACCEPTED T(P<-K) on the proposal NODE (rt_translation / rt_rotation_euler_xyz) in
> the SAME update_node as the state (Task 20): one DDS sample, so it arrives with the verdict. The RT edge P -> proposal is
> another DDS topic (unordered, droppable) and is NEVER read for this: an accepted proposal without the node's T is
> malformed and nothing is re-seated.

## `SpecificWorker::step_restore_from_notes`

<!-- original line 4632 -->
> ★DR1 — ONE DOOR, TWO FACES: a face of a passage ltsm remembers as crossed comes back crossed, its proof's evidence re-entered
>  unaged at restore (door_passage_proof.h, PlaceTable::restore_into). Before the refuted places are dropped: a crossing refutes a
>  refutation (drop_refuted_places keeps a crossed row). Without the topology no proof can be applied, and consuming the notes now
>  would restore a crossed door as uncrossed for good: the restore WAITS for it (polled every cycle) and says so, once per room.

## `SpecificWorker::restore_rows`

<!-- original line 4712 -->
> Every door node live in the graph, with its aperture in the ENTERED room's frame when that resolves (ts==0 on the
> main-thread instance; always check the optional), whether it is a door OF that room, and whether it is the face the room
> was entered through (door_restore_facts.h). ★DR3: only those two hold a hole of this room (hole_holders); a face held in the
> room left behind keeps its name (the one-model adoption reads it) but blocks no place.
> ★One of OUR doors is placed by its BELIEF (Task 19): an adoption re-seat moved the belief and rewrote the edge this very
>  cycle, and the ts==0 transform cache is invalidated only by a queued slot that has not run yet — the graph read returned
>  door_43's P-frame place (0,0.01) and blocked room_2's door_19 at (0.07,0.12) in recog_proto6. (step_remembered_looks places
>  live doors the same way.)

<!-- original line 4738 -->
> ★DR3 F3: the entry hole BY FACT — the note of this room that ltsm's passage pairs with the entry face — so the entry hole is held
>  whether or not the entry face's pose resolves, and a mis-placed entry face blocks nothing else. Without the passage in memory
>  the entry face holds its hole by place (the fallback), and an unresolved place there is said: at most ONE second face of the
>  entry hole can then be restored (there is one entry face), and the room's door merge is what would have to retire it.

<!-- original line 4752 -->
> ★DR3 F8: the restore of a room this agent CROSSED into relies on link 2 (exit_fact) or the mirror (link 3, a door of the room) being
>  in the graph by now. ltsm moves `current` only after link 3 when link 2 exists (ltsm specificworker.cpp step_promotion: LINK 4
>  WAITS FOR LINK 3), and room_concept writes link 2 before the robot->room RT edge that ltsm promotes on (dr2acc_01..04 graph_trace:
>  link 1 < link 2 < link 3 < `current`, in all 8 switches). A crossing into this room with neither is the order broken: said loudly.

<!-- original line 4803 -->
> Task 9: the belief comes back from the row (PlaceTable::restored_belief): its ledger, and its evidence aged by the learned change hazard.

<!-- original line 4807 -->
> the remembered leaf ANGLE ages like the existence (door_identity_table.h restore_leaf_phi; warm13 DOOR_2): the node is
> created with, and the belief seeded from, the aged angle

<!-- original line 4836 -->
> ★REBUILD, AS THE CARRIED DOOR DOES (tourP6): the node-added path built an instance at insert time, before
>  the RT edge existed, so it read (0,0); ensure_instance then answered "already exists" and the old code SKIPPED
>  the seeding — door_1 sat unfitted at (0,0) with no approach/cross for 5 minutes, and the tracker birthed a
>  duplicate (door_4) on its real hole. Forget that instance, rebuild it now that the RT is written, and seed it.

<!-- original line 4847 -->
> ★THE BELIEF IS THE MEMORY (Task 9): not a fresh birth's prior and not certainty either — the stored ledger and the aged evidence
>  of the row. The channels take it from here: seen => confirmed, absent where it should be visible (P(detect), wall line of
>  sight) => removed. No seed and no hazard constant of its own: the place table's hazard is learned from revisits.

## `SpecificWorker::refresh_remembered_rooms`

<!-- original line 5022 -->
> ─── AN UNDECIDED CANDIDATE IS UNFINISHED BUSINESS (spec 2026-11-09-undecided-candidate-look) ───────────────────────

<!-- original line 5030 -->
> ON ROOM ENTRY ONLY (final review 10d): the read walks the graph's room, wall and object nodes on the compute thread; once a second it was a standing cost
> for a prior that changes when the robot changes room (the memory the rates are learned from is the rooms LTSM already holds).

## `SpecificWorker::step_candidate_looks`

<!-- original line 5114 -->
> the question's P (widest blob, clean25)

<!-- original line 5146 -->
> ONE L CURRENCY in a cluster (final review, minor 13): a candidate carries its BELIEF's log odds (the widest blob it ever looked, base rate from the wall's count
> posterior), as a door member does; the room-count marginal (`marg`) prices a look elsewhere, it is not a member's evidence

## `SpecificWorker::step_hypothesis_looks`

<!-- original line 5341 -->
> ★WHICH ENTRY EACH QUESTION CONTINUES (final review 8): a question's key can change while the question is the same (a candidate born as a door, a pair
>  forming or dropping), and the entry (the affordance node, the sites already tried) follows the question: its own key, else the entry whose reference
>  aperture stands at the same slot. Entries stay under the key they were made with.

<!-- original line 5416 -->
> ★NEVER REMOVE A NODE THE CONTROLLER IS DRIVING TO (final review 8): an entry no question continues is held while its claim runs and withdrawn after

## `SpecificWorker::step_wall_hypotheses`

<!-- original line 5437 -->
> ★THE WALLS ARE THE SLOTS (room-door-belief spec §3.3). The room's door-count posterior needs ONE fixed set of the
>  locations a door could be, so the seeds are made once per promoted room and KEPT while a door stands: a found door
>  takes the slot it stands in (step_candidate_looks), and the others are where a second door is looked for. (They used
>  to be retired as soon as any door existed, and re-seeded when it was removed — clean31.)

## `SpecificWorker::install_carried_door`

<!-- original line 5518 -->
> A door recreated just above was inserted while room_node_id_ still named the room LEFT: our own node-added slot
> already built an instance for it against that (deleted) room, which reads its RT as (0,0) and makes the
> adoption below see "already exists" and skip (live try25: no leaf memory, the door lost, a phantom picked
> instead). Rebuild it against the room we are in.

<!-- original line 5545 -->
> Task 13: the swing hint is the source's MAP side; likewise

<!-- original line 5558 -->
> ★Task 9 — THE CROSSED DOOR IS BORN IN THE NEW ROOM CARRYING ITS EVIDENCE PLUS THE CROSSING (gold12: door_1 was re-made at
>   BirthLogodds 1.0, forgetting its L = +1.83 and the fact that the robot's body had just passed through it, and died 5 s later).
>   belief = carried_belief(source face's row, crossing_logodds): carried = the face's L_evidence, crossing = ln(CrossPassablePrior /
>   CrossLeak) nats (door_leaf_visibility.h), an EMPTY ledger (views are per room), prior entered by the first update. A face never
>   known (no existence_L) carries nothing: the crossing stands alone. The door's own door_open_prob is NOT read (circular). The
>   exit fact backs the door (backed_faces), so its role is BeingCrossed and no view can delete it. The row is upserted in the
>   new room's place table, so a restore of this room finds it.

<!-- original line 5596 -->
> ★ THE PASSAGE ANCHOR IS NOT A DOOR OF EITHER ROOM. It hangs from the robot, so nothing above touched it; the
>   one thing the room switch owes it (during approach/open, and since Task 12 Fix E during the cross as well) is its
>   ORIGINAL: when the door carried across is the anchored one (same source node, or the name the anchored node
>   wore — a name is never recycled, so it names that node, not a doorway), the anchor now names that door.

## `SpecificWorker::place_door_on_canvas`

<!-- original line 5606 -->
> Put the door on the 2-D graph canvas NEXT TO ITS ACTUAL RT PARENT, and keep it there when the parent
> changes. ★The canvas is a picture of the structure, so it must be anchored to the same node the
> structure is: this used to place every door relative to the ROOM while the RT edge came from a WALL,
> which drew the door floating beside the room with its single edge disappearing off-screen toward a
> wall somewhere else in the layout. It reads as "the door is not connected to the room" — and the only
> way to find out otherwise is to trace the RT chain by hand, which nobody should have to do to trust a
> diagram. No-op unless the anchor actually changed, so it costs one attribute read per cycle.

## `SpecificWorker::step_transitable_edge`

<!-- original line 5658 -->
> ★UNMEASURED HOLDS. p_open_known == false means nothing measured the aperture this cycle — a different
> fact from "measured, and it is shut", and the two must not share a code path. Neither streak advances
> and the edge is left exactly as it is. Today's sentinel work is the same lesson from the other end:
> door_open_prob publishes -1 for NOT MEASURED precisely because 0 is a real answer ("believed shut"),
> and an absence encoded as a legitimate value is indistinguishable from that value.

<!-- original line 5674 -->
> Inside the Schmitt band NEITHER streak grows, so a probability hovering at the boundary holds
> whatever was last decided rather than flapping a public edge at the compute rate.
> ★NO ASSERTION ON PREDICTION ALONE (tourP8 D5): the streak toward asserting advances only on a cycle a leaf /
>  aperture likelihood contributed to (phi_measured); the command anticipation is a prior, not evidence.

## `SpecificWorker::modify_node_slot`

<!-- original line 5738 -->
> a door of the room left behind: HELD there, not this room's (try106: re-adopted against the wrong room)

## `SpecificWorker::del_node_slot`

<!-- original line 5790 -->
> ★ THE DOOR'S AFFORDANCES GO WITH IT. They are not RT children (nobody else's sweep reaches them), so a door
>   deleted by another agent — ltsm evicting the room it was in (2026-10-12, live: aff_door_19, _approach,
>   _cross left floating after room_1 was removed) — left them in the graph with nothing alive behind them.

<!-- original line 5800 -->
> ★WRITE DOWN WHAT IT WAS, NOW (tourP4, 2026-10-20). An instance still in the map here was deleted by SOMEBODY
>  ELSE — our own removals (retire_instance) forget the instance before deleting the node. The usual somebody is
>  ltsm evicting the room we are leaving, and it does so BEFORE `current` reaches us, so release_room's
>  remember_live_identities found 0 instances and the fitted doors' pose rows were never written: on re-entry
>  every row of room_1 was identity-only and nothing could be restored. room_node_id_ is still that room here
>  (or its name is cached), so the row lands under the right room.

## `SpecificWorker::remember_door`

<!-- original line 5872 -->
> Task 8

<!-- original line 5909 -->
> A room just born has no valid robot↔room link yet (room_concept retires it at a birth): its chain can resolve to
> garbage (live try35: t = (3.7e13, 5.2e12) m). A door recreated there would be wrong for ever — refuse it; the
> next room change, or the tracker, will bring the door back from evidence.


## `SpecificWorker::nearest_door_for_actuation` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // ★THE LEAF ANGLE, and whether it is a MEASUREMENT. In M0 phi is PINNED at 0 — it is not fitted
        // from anything, so a UI reading "0.0°" would be an assertion the robot has never checked. That
        // pin is also why a door that really opens reads as absent: the silhouette keeps predicting a
        // flush leaf. Showing the state and its provenance together is the difference between "the door
        // is shut" and "we have assumed the door is shut".
        t.phi = st.phi;                 // DoorState::phi — the belief's leaf angle (LeafPose has no phi)
        t.phi_fitted = true;    // M1: estimated per cycle from silhouette support (DoorFitter::estimate_phi)
```

## `SpecificWorker::refresh_evidence_monitor` (comment corrected 2027-01-02: it no longer described the code)

```cpp
// Build the per-instance BELIEF snapshot (pose state, Σ, the 4-mode yaw posterior, scalar gauges) and push
// it to the bottom panel, throttled to ~5 Hz (a full card rebuild every compute cycle would waste the GUI
// thread). The door has no EvidenceMonitor to share a tick with, so the gate lives here. Main-thread.
// Section 1: push this cycle's evidence-pipeline counters, then (same tick, same data) the belief
// inspector — so the two sections can never show different cycles. Throttled to ~5 Hz.
```

## Four pragmatic affordances (comment corrected 2027-01-02: it no longer described the code)

```cpp
        it->second.aff_approach.remove();   // and the three pragmatic siblings — see retire_instance
```

## Four pragmatic affordances (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // The three pragmatic siblings, same reason: a node deleted by anybody else (the startup sweep,
```

## `SpecificWorker::compute_interaction_state` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // predicate, and return Satisfied for a leaf that may not have moved. p_open_known then stays
        // false, write_interaction_state publishes the neutral 0, and `open` can only complete on a real
        // observation — or time out, which is the honest outcome when nobody ever saw the door open.
        // ★NO CURVE THIS CYCLE IS THE NORMAL CASE AT THE MOMENT IT MATTERS, which is why this branch is
        // not a fallback but part of the design. estimate_phi() clears phi_curve and refills it only from
        // a fresh mask — and this agent's own config records that the ADE20K posterior over a plainly
        // visible closed door collapses 0.995 → 0.048 as the robot CLOSES on it. So the door stops being
        // segmented exactly when the robot is in the actuation zone: read off the curve alone, `open`
        // would vanish at the only range
```

## `SpecificWorker::compute_interaction_state` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // Outside one it stays 0 and unknown, and write_interaction_state publishes the neutral 0.
```

## `SpecificWorker::compute_interaction_state` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // ★THE ACTUATION ZONE IS A BAND. Near edge = the leaf's own swept arc: a door hinged on the aperture
    // edge reaches a full aperture-width out from the wall plane at 90 degrees, and since `LeafState::swing`
    // is NEVER FITTED (door_fitter sets it from config and it stays there) we cannot claim it opens away
    // from us. A robot inside that arc is struck by the door it just asked to be opened. Far edge = beyond
    // it a request is not unambiguously about THIS door. Both edges are physical; the old disc modelled
    // only the far one, so `open` stayed on offer right up against the leaf — failing toward the danger.
    const float d_arc = rc::door::safe_standoff(ap.w, pg);   // the FULL swept arc: the leaf surely swings toward the robot
```

## `SpecificWorker::step_pragmatic_affordances` — `approach` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // ── approach ─────────────────────────────────────────────────────────────────────────────────
    // ★UNCONDITIONAL (p = 1) for a located door: a door can always be walked up to. What falls away as
    // the robot arrives is its VALUE, not its availability — approaching a door you are already at is
    // worth nothing, and saying so as a value rather than as a withdrawal is what stops the
    // complete→re-offer→complete ping-pong a preconditioned version would produce at the doorway. Its
    // completion predicate is door_reach_prob. For a door believed SHUT that is the band, i.e. `open`'s own
    // precondition, so "approach succeeded" and "open became possible" are one measurement; for a door
    // believed OPEN the leaf's arc no longer matters and anywhere within reach counts (InteractionState::p_reach).
```

## `SpecificWorker::step_pragmatic_affordances` — `open` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // ── open ─────────────────────────────────────────────────────────────────────────────────────
    // Possible when the robot is believed to be IN the actuation zone AND the aperture is believed NOT
    // passable. Both halves are needed: offering "open" from across the room is a request the consumer
    // would have to chain by itself, and offering it for a door already standing open is asking for a
    // no-op. The product is the joint probability under the two independent beliefs — no gate on either.
```

## `SpecificWorker::refresh_remembered_rooms` (comment corrected 2027-01-02: it no longer described the code)

```cpp
// ONE-MODEL: the per-wall rates and the room's door-count prior are learned from the rooms LTSM remembers (in the shared graph),
// the current room's own memory twin left out. On a room entry and then at most once a second (a slow read: it walks the graph's
// room/wall/object nodes). The current room is excluded by its room_id (the memory twin carries the live room's room_id); a fresh
// room LTSM has not recognised has no twin yet, so nothing is excluded.
```
