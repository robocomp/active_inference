# Object replay bench — stage 1 design (2026-12-17)

Owner decisions: 2026-12-14 "pause new modelling work and build the replay bench next, then decide between hand-made and
language-agent classes using the bench to judge them"; 2026-12-16 "Both, staged"; 2026-12-17 "Approve A then C".

## Why

Three weeks of object work were judged one 40-minute Webots tour at a time, on one world, n = 1 per change. Each fix was
checked on the object that motivated it and on nothing else. The interactions between terms were never measured, and the
cause of several failures was guessed wrongly from logs before it was traced. The bench lets any change to the object engine
be judged in minutes, on every class at once, against ground truth. That is the generalisation test we have been missing.

## Goals (stage 1)

- Re-run recorded tours through the CURRENT build of the countable object stack (tracker birth / association / merge plus
  the persistent engine), deterministically, with no Webots and no fleet.
- Score every class against ground truth, over time, in every room: centre error, yaw error, size error, and calibration
  (NEES of the stated covariance, so an over-confident belief is caught as well as a wrong one). Also count phantoms (beliefs
  with no GT object of that class nearby) and misses (GT objects never believed).
- Report one score card per (build, tape set): per class and pooled, with confidence intervals across tours. Compare two
  builds on the same tape set as a paired difference.
- Re-use what exists: the replay tapes (Model.ReplayDump: tracker tape + per-belief dumps), tools/replay/tracker_replay,
  the per-update track log CSV, calib_report.py's GT logic.

## Non-goals (stage 1)

- Not the detector, the mask front-end (frame construction, pixel ownership, self-body in the fitter), or any class that had
  no agent when the tape was recorded. Those inputs are frozen in the tape. Stage 2 (mask-level recording of every label,
  plus LiDAR and poses) covers them and is a separate design.
- Not doors, rooms, the controller, or navigation.
- Not a pass/fail gate. The bench reports; the owner decides. No bound set just above a measured value (standing rule).

## Anti-goals (what would make it a failure even if it runs)

- A bench that disagrees with the live run on the same build. Replaying a tape with the build that recorded it must
  reproduce the live track log (tracker_replay's REPRODUCED verdict, plus the beliefs over time matching the live track log
  within floating-point identity). If it does not, nothing it says about another build can be trusted.
- Scores that silently skip rooms or classes. Today calib_report.py grades only room_1, so bed, toilet and nightstand have
  never been graded. Every ungradable object must be listed with the reason.
- Tuning to the bench. The tape set is a fixed, versioned list. New tapes are added as held-out sets; a change is judged on
  a set it was not developed on before it is believed.

## Approaches considered

- **A. Agent tape replay (chosen for stage 1).** The countable agents already record what they consumed; tracker_replay
  already re-runs birth/association/merge and the engine. The missing pieces are a driver over many tapes, the per-room GT
  scorer, and the score card. It is exact, fast and mostly built. Its limit is that the input is frozen at what each agent
  received.
- **B. Whole-fleet replay from sensor streams.** Dropped: slow, nondeterministic (concurrent agents), and it brings back the
  cost and variance of a tour.
- **C. Mask-level recording for every label (stage 2).** Covers new classes and detector or label changes, and retina's
  stored images even allow re-running a new detector. It is the basis for judging language-agent class cards. Next design.

## Inputs

- **Tape set.** Each recorded tour pass contributes `<run>/replay/<agent>/tracker_<class>_<t>.bin` plus the per-belief
  dumps, `<run>/tracklogs/*.csv` (the live track log), `<run>/gt_error.csv` (the robot's GT world pose against its estimate
  per tick), and the world's GT object file. The first set is tourED_p1 and tourEDw_p2 (engine-v2.6, recorded 2026-12-16,
  about 400 and 220 MB). Recording is a runner switch (Model.ReplayDump = true in every countable config, tapes copied out
  of the overlay after each pass; see tourED_runner.sh). Every new tour should record, so the set grows for free.
- **Ground truth.** The living world's gt_objects.tsv
  (crossing/fixtures/three_rooms_objects_live1212/gt_objects.tsv): world pose per GT object. Sizes come from the protos
  or the class manifest; the builder decides and documents it. Never read worlds/heldout/ (standing blindness rule).
- **Room → world transform, per room, not only room_1.** For each room id, fit a rigid 2-D transform from the robot's
  room-frame pose (track log robot_x/y/yaw with room_id, or the room agent's log) to its GT world pose (gt_error.csv), matched
  by timestamp (Procrustes, as calib_report.py does for room_1). Report the fit residual per room. A room whose residual
  says the fit is unreliable is reported, not silently used.

## What the bench does

1. For each tape in the set: run tracker_replay (current build) to produce the replayed beliefs over time in the same
   schema as the live track log (one row per instance per update). This needs a small addition: tracker_replay writes a
   track-log CSV.
2. Self-check: with the recording build, the replayed CSV must equal the live track log. This is required before scoring.
3. Associate beliefs to GT objects per room: same class, by a probabilistic assignment using the belief's own covariance
   plus the room-fit residual. That is a model statement, not a distance cutoff. Beliefs with no GT counterpart are phantoms;
   GT objects never matched are misses.
4. Score per object over time: errors and NEES. Summarise per class with the time-average and the final value, and pool
   across tours with bootstrap CIs.
5. Two-build mode: same tapes through build X and build Y; report paired differences per class with CIs.

## Output

A plain-text score card per run (`bench_report.txt`) plus a CSV of per-object rows, written next to the tape set or into
$BENCH_OUT. It has no plots in stage 1. Per class it gives the number of objects, the mean and final centre error, yaw error,
size error, median and 90th-percentile NEES, phantoms, misses, and every ungraded object with its reason.

## Constraints

- C++ side: C++23, and/or/not, std::from_chars (the agents' locale rule: a harness that parses agent data must call
  setlocale(LC_ALL, "")). Python side: float(), never locale parsing.
- Builds: mem_make at most -j8.
- The bench must not need Webots, the GPU, DSR or any running agent.
- Deterministic: same tapes plus same build gives the same report, bit for bit.

## Left to the builder

The exact CSV columns of the score card, the size source for GT objects, the assignment algorithm (it must use the
covariance), how the tape set is listed (a manifest file is suggested), and whether the scorer is Python (re-using
track_log_load.py and calib_report.py logic) or C++. Python is suggested for the scorer, with C++ only inside tracker_replay.

## Decisions after the builder check (2026-12-17)

Marked (call) = my call, for the owner to check.

1. **What is replayed and self-checked.** Stage 1 replays the belief STATE: centre, yaw, size and their full covariance,
   from the engine. tracker_replay must expose the replayed engine belief per update through a callback; this is a real
   change, not "a small addition". The self-check compares only those columns (cx, cy, yaw, w, d, h, sd_*) with the live
   track log. Existence (exist_*), removals made outside the tracker, mask_px / cam_pts / lidar_pts and the robot pose are
   AS RECORDED: read from the tape or the live log, not re-decided. So stage 1 cannot judge changes to existence. (call)
2. **NEES uses the engine's full covariance** over the scored DOFs, reported per DOF group (position, yaw, size) with the
   dof stated. It is not the track log's diagonal. (call)
3. **The track-log CSV per pass.** The agents rotate their log on restart. In a two-pass run, the pass-2 directory holds
   both: the `*.csv.<stamp>` file is pass 1 and the plain `*.csv` is pass 2. The runner copies the logs only after pass 2.
   The builder maps each rotated file to its pass by time against the pass start in the run logs. (call) The tourED runner
   is also fixed to copy pass 1's logs into the pass 1 directory.
4. **Warm-start instances** (restored from memory) may have no birth on the tape. The builder checks what the tape holds for
   them; any restored instance the bench cannot replay is listed as ungraded, with the reason.
5. **GT sizes come from the world** (the living world's .wbt and its protos, which are not held-out), never from the
   class priors: scoring size against the prior would be circular. (call)
   - **Yaw symmetry** (round tables, 180-degree chair/nightstand/bed) is taken from the manifest if it encodes it, otherwise
     from a short hand list in the bench config with a comment per class. (call)
   - **Class to GT name** uses calib_report.py's prefix map (FRIDGE for refrigerator; NIGHTSTAND_L/R and TABLE_* by
     prefix). Misses are counted only over GT objects of classes that have a tape. (call)
6. **Room to world** is one rigid fit per (run, room id), with the room id from the track log. Its residual is reported per
   room and added to the ASSIGNMENT covariance only. NEES uses the belief's own covariance, with the fit residual printed
   next to it, so a bad fit is visible rather than hidden. (call) A room visited too briefly to fit is ungraded, with the
   reason.
7. **Divergence (two-build mode).** Tracks whose replayed decisions DIFFER from the recording are scored separately and
   excluded from the paired differences. Their count and share are printed. "A build" is a tracker_replay binary path given
   to the driver; the driver does not build anything. Tapes that name no build (v1) are COUNTERFACTUAL only. (call)
8. **Run time.** The plan's first task measures how long tracker_replay takes on the tourED set. The tape-set manifest is
   checked into git; the tapes are not (they are hundreds of MB).

## Known limits to state in every report

- Stage 1 cannot see changes upstream of the tape: retina, the mask front-end, pixel ownership, or the self-body handling in
  frame construction.
- With a changed tracker, replayed births and associations can diverge from the recording. The per-belief frames are still
  the ones the live run built, so a counterfactual birth that the live run never made has no frames. tracker_replay already
  classifies AGREES / DIFFERS; the report must show how much of each run diverged.

## Amendments 12-17 (implementation)

Added after the final whole-branch review; the text above is unchanged.

1. **Stage-1 tape set = tourEF** (`tourEF_p1`, `tourEFw_p2`), the first recording that carries the camera mask complement's
   inputs (Task 1b). tourED / tourEE stay in the manifest as COUNTERFACTUAL-only rows: their complement was not recorded, so no
   build reproduces them and their passes are always UNTRUSTED.
2. **Self-check equality.** The engine results, footprint and gate covariance are compared bit for bit inside tracker_replay
   (C++). Against the live track log, cx/cy/yaw/w/d/h and the `sd_*` columns are compared at the log's own print resolution
   (6 significant digits, `{:.6g}`): the log is the only live record of them.
3. **Unvisited rooms.** A GT object left unmatched in a room the robot never entered in the pass (no gt_error pose inside its
   world polygon) is ungraded, not a miss.
4. **NEES is reported twice**: with the belief covariance only (decision 6, `nees_*`) and with the room-fit error added
   (`nees_*_fit`: the fit residual and its rotation uncertainty).
5. **Not replayed.** A node with no replayed row (rests_on / support-bank instances with no dump, a missing or truncated dump)
   is ungraded "not replayed (no dump)" in stage 1: never scored, never paired. Missing / truncated dumps and instances with no
   dump are printed per pass as a note.
6. **Per-instance verdicts; pairing on decisions.** tracker_replay gives each instance two sticky verdicts, DECISIONS (births,
   merges, track order, assignment) and VALUES (engine results, footprint, gate covariance). Decision 7's "replayed decisions
   DIFFER" means the decision verdict: paired differences use tracks whose decisions reproduce in both builds (a value
   difference is the measured effect); decision-DIFFERS tracks get their own per-class line. The tape-level verdict is
   unchanged.
7. **Tracker shape gate is replayed.** The live agent associates with the shape gate on; the replay now builds each track's
   shape envelope from the replayed belief. An initialised instance with no usable dump gates on its centre only, counted and
   printed ("shape gate: N tracks centre-only"). Before this fix every tourEF tape replayed NOT REPRODUCED.
8. **Recording-build identity is a pinned reference replayer.** The manifest's `reference_replayer` column names a pinned
   tracker_replay that is the recording-equivalent replay of the pass whatever its build id (the shape-gate fix changed the
   replayer's id, not the recorded agent code). Empty for the counterfactual rows. The tape's recorded build id stays printed.
9. **Complement check.** Per pass and build the report prints the complement counts (carried / rebuilt / probe-guard
   failures); a recording-equivalent replay that did not rebuild every carried complement, or failed the probe guard, makes the
   pass UNTRUSTED; another build gets a note; a pre-1b tape prints "not recorded (pre-1b tape)".
10. **Section 3 headline pools trusted passes only**; untrusted passes are reported in a separate block below it.

