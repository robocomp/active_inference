# Code history: `controller/src/specificworker.cpp`

Removed historical comments from `controller/src/specificworker.cpp`, preserved verbatim by function.

## `SpecificWorker::initialize`

```cpp
	// A plain (default/Auto →
	// Queued) connection marshals the slot to the main thread and is safe: verified with
	// 5/5 clean startups under live peers on 2026-06-23, after the DirectConnection
	// version crashed every time. (See [[dsr-graphviewer-crash-fixes]].)

			// ★CLICKING A POINT IS A "GO", SO IT MUST ARM THE BASE OUTPUT — the same thing Run does.
			// Stop disarms the output (set_output_enabled(false)) and until now ONLY Run re-armed it, so
			// after any Stop or mission abort a clicked target planned a route, computed 0.33 m/s of
			// commanded speed, and drove precisely nowhere: out_ticks stayed 0 and the commander sat
			// silent. The wedge detector then reported the discrepancy honestly and the ESCAPE could not
			// move either, because escape commands go through the same disarmed commander. Two switches
			// had to be on — driving_enabled_ and output_enabled_ — and clicking set only one, which made
			// driving_enabled_ a lie.

	// ── THE REST OF THE EDITOR ───────────────────────────────────────────────────────────────────
	// Until now the only edit an existing tour accepted was a DRAG. There was no way to add a waypoint
	// or drop one, so fixing a route that clipped a corner meant re-recording the whole thing —
	// start_recording() clears the buffer and add_point() refuses outside Recording. Same persistence
	// rule as dragging: the edit is saved the moment it is made.

		// Unlike the route-optimiser dial
		// this replaced, that IS the next cycle — L is a live feedback gain, not a route property.

			// ★CLEAR THE DRIVEN TRACE HERE, BEFORE THE MODE BRANCH. It used to be cleared only after a
			// mission actually started, which meant AFFORDANCE mode — the branch below, which returns
			// early — never cleared it at all. The trace is the one overlay that ACCUMULATES (every
			// other item list is rebuilt each frame), so run after run it kept every metre the robot had
			// ever driven until it hit the 4000-segment cap, and by then the window was a solid mat of
			// old paths with the current one somewhere inside it. A trace belongs to the run that drew
			// it; a new run starts on a clean canvas whatever the mode.

	// ★ONE BUFFER. The viewer and the control path (path_controller_ above) read the same registered
	// room cloud. They were split while the control path held its scan back a frame and the overlay
	// should not pay that lag; the hold is gone, so the split would now only cost a second transform.
	// ── REMOTE RUN/STOP (2026-10-09): a file another process (an operator script, an assistant) can drop
	// into this agent's directory to press the same buttons.

			// (doc amendment 3)
				// EXPLORATION TOUR (exploration_drive.h, spec 2026-11-05): `explore_tour on` / `explore_tour off`.
				// MEASUREMENT (Task 7, tools/measure_policy_inputs.md): `probe <v> <w> <s>` holds the base open-loop
				// (measure_deadband.py); `zdump <n>` writes the next n raw sweeps to lidar_z_dump.csv (floor_band.py).

	// The Stick <-> Loose slider must open on the L the tracker is actually running (load_params ran
	// long before this). Its predecessor opened at a hard-coded midpoint that disagreed with the config.

	// ★2026-08-05 — THE WORLD SNAPSHOT MUST BE ARCHIVED PER RUN TOO. route_world.txt is what
	// tools/route_bench and tools/tracker_sim replay, and it is REWRITTEN AT EVERY ROUTE BUILD. Two sim
	// results taken on different days therefore described DIFFERENT ROUTES while appearing comparable —
	// a 94.7 mm reference measured on a 72.7 m world was compared against 266.9 mm on a 74.8 m world and
	// read as a regression. Archiving it under the run stamp makes every offline number reproducible
	// against the exact route it came from, and lets an old run be re-benched after a code change.

	// Publishing before
	// that armed the unread sweep on a registry those sixteen had not reached yet, and named every
	// one of them "in the file, read by nothing" - confident false positives from the one check whose
	// whole value is that it does not cry wolf.
```

## `SpecificWorker::compute`

```cpp
	// Running J, plotted below the EFE panel. summary() is the SAME accumulator the run is graded on at
	// ★THE L-ADAPTATION PLOT IS GONE, and with it this 2 Hz throttle. It showed cross_rms against
	// rot_per_m, both from MissionRunner::summary(), which is zero unless a MISSION is running — so it
	// drew flat zeros through every clicked target and every affordance drive. The panel now traces the
	// COMMANDED velocities instead, fed straight from the motion commander's output loop (see
	// set_dependencies above), which needs no throttle here and no summary() call: that call copied and
	// sorted the clearance vector on every invocation, which is why this was throttled in the first place.

		session_.policy_interrupt();   // review I1

		// ★THE DISPLAY MUST BE UPDATED HERE TOO, and its absence is why a hold looked like a frozen
		// viewer. compute() used to return on this path without touching it, so the canvas kept the
		// last frame from before the hold — for as long as the hold lasted, which for a failed repair
		// or an unbuildable route is indefinitely. The one state where you most need to see where the
		// robot is and what is around it was the one state that stopped drawing.
		// ★AND SAY WHY, throttled. "It stopped" is not a diagnosis and this path had none: three
		// different causes — an escape owning the base, a route that will not build, a repair that
		// failed — all presented identically, as silence.
```

## `SpecificWorker::log_compute_perf`

```cpp
	// std::println rather than qInfo. ★HISTORICAL NOTE, CORRECTED 2026-08-03: this used to say the
	// generated handler installed a NO-OP that swallowed every qInfo when Component.Debug.Verbose is
	// false. That was true then and is NOT true now — genericworker.cpp's handler suppresses qDebug ONLY
	// and forwards QtInfoMsg/Warning/Critical/Fatal, so qInfo reaches the terminal either way. Kept as
	// println because it costs nothing and stays off the Qt path, not because qInfo is broken.
	//
	// MEAN period alone hid the problem: the loop's median is ~105 ms against a 100 ms target and looks
	// healthy, while the tail runs past a second. So report the WORST period in the window as well — that is
	// the number that corresponds to what you feel as a stall.
```

## `SpecificWorker::load_params`

```cpp
		// Task E: the door passage weighs its step against the door's epistemic look with the SAME λ and margin.
	// RETIRED 2026-12-17 (owner ruling, tourEDw_p2): the control-rate hold is gone; an old config's key is tolerated and ignored.
	// ★EIGHT ASSIGNMENTS WERE HERE AND EVERY ONE OF THEM WAS WRITE-ONLY (removed 2026-09-09 with the
	// sampler that had been their only reader): lambda_continuity, continuity_rot_factor,
	// goal_clearance_relax_dist, goal_obstacle_margin, goal_clearance_min_ratio and the three
	// straight_speed_*. They kept loading from config, clamping, and landing in a struct field nobody
	// read — which is the failure mode this file warns about elsewhere: a knob that looks live in the
	// config, the log and the code, and cannot move the robot. Their config keys are gone too.
	// Carrot lookahead. It was never config-exposed and ran on the 2.0 m default, but MEASURED on this
	// apartment the route only supports ~1 m: clip_carrot_to_reachable binds on 75% of cycles and the
	// achieved carrot_dist has p50 1.06 m. So the clip — not this number — was setting the lookahead,
	// every cycle, through a test that flips as curvature and the live ESDF shift. Asking for a
	// lookahead the geometry can actually give leaves the clip rarely binding.
		// ★"mppi" IS NOW UNRECOGNISED, and warning about it is the point: the sampler was deleted
		// 2026-09-09, so a config still asking for it must not be silently given a different law.
	// Say which way the robot will be driven, at startup, unconditionally. Two attempts at diagnosing
	// "it still does the old thing" were spent reasoning about whether a flag had arrived; one printed
	// line settles it.
```

## `SpecificWorker::control_loop` / `SpecificWorker::finish_why_cycle`

```cpp
		// Selecting a mode
		// or pressing Stop changes what the panel must show, and both leave the pipeline with nothing to
		// plan — so pushing from compute()'s tail meant the UI only caught up on the next cycle that
		// happened to have a target. That is why the mission list stayed shaded until Run, and why Stop
		// left the button reading "Stop".
		// ★ THE ROOM IS RE-RESOLVED BEFORE THE POLL, NOT ONLY INSIDE compute() (2026-10-12, eviction ON). The
		//   tracker rejects every sweep while graph_state has no room, and compute() — the only other place the
		//   room is re-read — does not run while the stream is stalled. When ltsm deleted the room just left
		//   before this agent had followed `current`, that closed a loop: no room ⇒ sweeps rejected ⇒ stall ⇒ no
		//   compute() ⇒ no room, for ever (live try15: robot halted in the doorway, 175 s and counting).
		// ★ Every part of this was already here except the trigger: last_lidar_rx_,
		// lidar_ever_received_, lidar_stalled_ and params.lidar_stall_timeout_ms were all declared
		// and documented, and NOTHING read them. So a stalled stream surfaced only as a robot that
		// stopped moving. Measured 2026-08-18: the controller sat for 65 s with the affordance
		// Offered and room_concept reporting `media fresh=100 served=100` on the SAME topic, and the
		// only clue was a throttled [ctrl-idle] line whose `fresh_lidar=false` also fires on ~half of
		// all healthy cycles (20 Hz loop, ~9.4 Hz sensor). Unmissable is the point of this block.
			// ★A ONE-SHOT STOP IS NOT A HALT. It used to be issued only on the TRANSITION into
			// stalled, which leaves the robot stopped only if nothing commands it afterwards.
				session_.policy_interrupt();   // review I1: the LiDAR-stall hold interrupts the policy's plan
		// The alternative — a GUI-thread timer opening a gate every Period.Compute
		// and using whichever scan happened to survive — was measured at p50 103 ms of lidar age at the
		// decision with sd 17 ms (the beat between two unrelated rates), i.e. a full extra scan period of
		// dead time in a loop that is already delay-limited. It was removed 2026-08-04 along with its
		// ControlDataDriven flag;
	stall_clock_.observe(verdict.cause, leaf, verdict.detail, steady_ms);   // CD2: read by MissionHost::poll
```

## `SpecificWorker::dispatch_mission_command` / `start_door_close` / `start_door_passage` / `start_relative_motion` / `abort_all` / `service_chat_inbox` / `step_relative_motion` / `start_base_probe` / `owe_entry_look` / `step_entry_look`

```cpp
		if (explore_drive_.has_value()) set_explore_tour(false);   // the operator's stop ends the exploration tour too (review I1)
			// "the door" names a door only when the room has ONE (2026-10-12). Room 1 of tworooms-piso has two (DOOR_1
			// and DOOR_0 in an inner wall); picking the nearest sent the robot to whichever it had wandered closer to.
			// A single command: close the door behind and hand the base back to the affordances (2026-10-18, user).
	// ★ CLOSE ON THE WAY (spec 2026-11-02):
	// ★ Live fix 3: a door NOT in the graph that door_concept REMEMBERS (it offers aff_door_look_<door>) starts with the look.
	// ★ Task 8: with the local policy driving, a relative move NEVER re-arms the base — the operator's Stop always wins (the
	//   probe's rule, Task 7 review): a disarmed / paused base refuses the move with the reason.
	// ★A RELATIVE MOVE IS A "GO", like a click: it arms the base output (Stop disarmed it). Small moves are sent
	// by language_agent without a confirmation card, so this is what lets "advance a bit" work after a stop.
	// ★ Task 8: NOT with the local policy driving (refused above when disarmed) — there is nothing to arm here then.
	// (live 2026-10-18).
	session_.operator_clear_turn_sign_fault();   // Task 3d fix round 2: Stop is the operator's explicit acknowledgement
		// ★ AN ORDER FROM CHAT PUTS THE CONTROLLER IN MISSION MODE (2026-10-18, user):
		// ★ ONE NODE, TWO PAYLOADS (doc §7.5 decision 1):
		session_.policy_interrupt();      // review fix 2.1: a hold interrupts the policy's plan
	// ★ Task 8: with the local policy driving, the step is a GOAL for it (RelativeMotion::policy_goal) — its control law and
	//   its own lookahead free tests are off; the policy judges contact. Completion stays RelativeMotion's own tolerance.
			const auto spec = g->turn ? rc::policy::heading_goal(g->pos, yaw, rp.yaw_tol_rad, rp.pos_tol_m)   /* a turn HOLDS its position (fix A) */
			// F1: a Stuck is a hold; the move fails only on the Unreachable verdict (trapped field or reachability belief)
// ── BASE PROBE (controller_base_probe.h, Task 7) ───────────────────────────────────────────────────────────────────
	// ★ NEVER RE-ARMS (review fix round 1): the operator's Stop always wins over a measuring script.
// ── LA1 fix round 1: THE ENTRY LOOK ──────────────────────────────────────────────────────────────────────────────────────────
	// m3: a room switch while a look turn runs (a withdrawn crossing, a relocalisation flip) ends it — the turn is cancelled, not orphaned
		// fix round 2: a FAILED turn (the policy could not continue, timed out) blocks that direction from here — not the look
```
