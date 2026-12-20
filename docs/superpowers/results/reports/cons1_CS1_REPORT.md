# CS1 — consumers disagree with the belief (branch fix/cs1-consumer-uncertainty, base 64985590)

## (a) what the producer publishes
* `countable_concept/src/countable_pose_cov.h` (new, pure): the RT block is now the exact linear image J·Σ·Jᵀ of the belief's
  6x6 Σ (state cx,cy,H,w,h,yaw): full translation block (x,y,z) AND the translation<->yaw column, both triangles, on ONE scale with
  `size_std_m` (same `rt_cov_scale·Σ`; the old code scaled one and not the other). Chain variance still added to x,y; yaw diagonal is
  still the marginal (mode-entropy) variance. PSD is preserved (only non-negative numbers are added to diagonal entries).
* `common/rt_covariance/rt_covariance_block.h` (new, pure, no DSR): `Se3Var` gained `xyz_yaw`; `block(Se3Var)` builds the 36 floats;
  `position_cov_xy(span)` reads the room-frame xy block with its off-diagonal. `rt_covariance.h::publish` uses `block()`.
* Existing attributes suffice for what the RT block can hold. **NOT expressible without a new attribute: the covariance between
  position and SIZE** (cy <-> depth for a wall-backed object, the very case the review names). The RT block has no size slots and
  `size_std_m` is marginal only. A per-face variance attribute (4 floats, J Σ Jᵀ of each face) would carry it: I did not add one
  (needs a cortex reinstall). The controller now uses the position block; the front-face refinement waits on that attribute.

## (b) controller: soft occupancy, no k, no cap
* `ObjectSigmaInflationK` and `ObjectSigmaInflationMaxM` are deleted (config.toml, ControllerParams, specificworker, tracker).
* `rc::ObjectObstacle::pos_cov` (room-frame xy covariance). `standpoint/soft_footprint.h` integrates the footprint over the pose
  Gaussian (7x7 Gauss-Hermite along Σ's principal axes, nodes/weights by Golub-Welsch): q_c = P(cell in footprint | exists).
  `rasterise` stores q per cell per uncertain object (cell-major + a support bitmask for culling); the kernel prices a body at
  `-log(1 - p · max_{covered c} q_c)` once per object (comonotone coupling = lower bound of the union; exact as sigma -> 0 or for a
  footprint large against sigma). Same code is GridPlanner's and the Oracle's (one `rasterise`).
* sigma -> 0 / pos_cov = 0: bit-identical to OX1 (tested at planner and oracle level; p=1 still stamps the hard polygon).
* p = 1 or no stated p stays HARD at the mean footprint (a hard stamp has no probability to spread). Every countable publishes
  p < 1, so every uncertain countable takes the soft path; cabinet / legacy table / foreign obstacles are unchanged.
* Tracker reads the full xy block (`position_cov_xy`) instead of max(var_x,var_y); the canvas halo keeps sqrt(max diag).
* Known limit: live LiDAR hits (`live_hits`) are only taken inside the MEAN polygon, as before.

## (c) agents' own standpoint / visibility planner
* `rc::nbv::Obstacle` gained `p_exists` (default 1 = hard / no belief) and a position covariance. Opt-in reader:
  `collect_graph_obstacles(..., with_existence=true)` reads `obj_exist_prob` + the RT xy block (only when the room is the parent).
  Countable `offer_inputs` opts in; door/perception_card/others are untouched (default off) — they still treat every obstacle as hard.
* `plan_faces`: only a CERTAIN obstacle vetoes a standpoint (`stands_inside_certain`); soft ones weight the face's gain by
  `p_clear_at` (box_occupancy, the same soft footprint). `plan_countable` passes `soft_stand = (in.stand == nullptr)`, i.e. when the
  shared Oracle holds the world it alone prices standing (no double count).
* `rc::nbv::oracle_obstacles()` splits obstacles exactly as the controller does (hard polygons / ObjectObstacle with nats and
  pos_cov); `epistemic_planner.cpp` uses it for `stand_oracle_.set_world`.
* Occlusion: `visible_fraction` and the offer view's camera samples (offer_view.h) weight a ray by Π(1-p) over crossed soft obstacles.
  NOT done: pose uncertainty of an occluder (existence only), and the offer view's LiDAR ray synthesis (`synth_rays`) still stops
  at every obstacle. `approach` standpoint options (object_approach_options.h) still use `stands_inside` (hard).

## tests (all new ones written against the old API first: they did not compile on base; then green)
* common/standpoint/tests/pose_uncertain_object_test.cpp: integral conserved (0.8000 for sigma 0..0.6), wider/softer with sigma,
  sigma -> 0 = hard (p=1 occupancy bit-identical; p=.9 identical nats), anisotropy and off-diagonal pick the smeared side. PASS.
* countable_concept/tests/pose_cov_test.cpp: off-diagonals round-trip (floor + hanging, scale 1 and 4), symmetric, PSD, one scale
  with size_std. PASS.
* common/nbv/countable_planner_test.cpp: certain object on the +y standpoint -> face loses; p=0.02 phantom -> face still wins at
  ~(1-p) of its value, with and without the oracle; smeared phantom no worse; occlusion 0.000 / 0.980 / 0.500 for p = 1 / .02 / .5. PASS.
* controller/tests/test_existence_weighted_obstacles.cpp sections 9-10 (planner-level + cost). PASS.
* Regression, still PASS: standpoint ctest (oracle, oracle_parity golden, p_stand_parity, task8), nbv ctest, controller tewo,
  test_standpoint_fit, test_grid_planner_escape.

## cost (controller), test section 10, 9x7 m room, cell 0.06 (Planner.CellSize), objects sigma 0.2/0.3 correlated, p = 0.9
* per-cycle path: `set_world` is skipped when the inputs hash is unchanged; a rebuild (covariance / live-hit change) costs 0.5 ms
  (6 objects) / 0.9 ms (12) INCLUDING the room raster; at 18 Hz (55 ms budget) that is <2 %.
* standpoint fit query: 0.6 us (no objects) -> 6 us (6 or 12 uncertain objects) per `fit_nats_turning`.
* replan `plan()` across the room THROUGH the objects (worst case, event-driven, not per cycle): 6 objects 112 ms sharp-soft vs 171 ms
  pose-uncertain; 12 objects 143 vs 353 ms. Both are far above the 6 ms of an empty room: the cost is the soft-toll search itself that
  OX1 already introduced; the covariance adds ~1.5-2.5x on top in this synthetic pile-up. Not measured on the live robot.

## not run
The full countable_concept ctest and every hand-built controller test were NOT run (each is a multi-minute memory-gated build);
run: gain_query_test, existence_look_info_test, size_std_test, pose_cov_test (countable); standpoint + nbv ctest suites; controller
tewo, test_standpoint_fit, test_grid_planner_escape. Agent TUs (countable scene_graph / epistemic_planner / specificworker, controller
obstacle_tracker / specificworker) compile. No live run. test_grid_planner_curtain's documented build line is stale (needs -I../common).

## verification round 2
* Full builds: countable_concept/build and controller/build linked (bin/ fresh). countable_concept/tests/build full ctest, -E
  pmb_calibration_known_failure: 79/81, the 2 failures are the known motion_weight_spin/rho0; engine_golden/lidar_golden passed, nothing re-recorded.
  The controller has no ctest (hand-built tests): tewo, test_standpoint_fit, test_grid_planner_curtain/escape pass; standpoint ctest 5/5 incl. golden parity.
* Replan cost: the time was per-state kernel calls (state_risk evaluated at every relaxation, ~8 per state, each walking the body's cells
  and a log1p per touched object). `plan()` now memoises state_risk per (cell,heading) for the duration of the plan (identical values).
  Before -> after, same bench: 6 objects sharp 112->20 ms, uncertain 171->28 ms; 12 objects sharp 143->30 ms, uncertain 353->54 ms.
  The world rebuild is not per replan (set_world skips on an unchanged key). plan() runs SYNCHRONOUSLY on the control cycle
  (controller_session.cpp, only when the target changes or no plan exists; no worker thread), so a replan does stall that cycle by its duration.
