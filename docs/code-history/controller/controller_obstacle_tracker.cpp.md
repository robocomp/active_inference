# Code History: `controller/src/controller_obstacle_tracker.cpp`

Historical comments removed from `controller/src/controller_obstacle_tracker.cpp`, preserved verbatim under their enclosing function or member.

### `ControllerObstacleTracker::read_obstacle_polygons`

```cpp
// The door being crossed is not an obstacle here either (2026-10-11): when it is the ONLY object node,
// exempting it above empties the typed list and lands HERE, which put its box straight back across
// the doorway (live: "no route" through the passage corridor, the box at the wall line).
```

```cpp
// ★ THE ROOM IS NOT AN OBSTACLE. The room node carries width_m/depth_m (its extent, for viewers),
// so this width/depth sweep happily turns the entire room into one room-sized obstacle box — the
// robot is then inside a solid object covering every cell, no target is ever footprint-feasible,
// and the 2-D canvas paints the whole floor in the green Object colour instead of leaving it the
// near-white room fill. Observed live: 27018/27018 cells occupied with a green floor.
// This fallback only runs when NO typed object/obstacle node exists, which is a perfectly normal
// state (no concept agent running) — so the failure appears exactly when the world is EMPTIEST,
// which is the least likely case to be tested and the worst one to fail in.
// Excluded by identity, not by type, because room_concept's node type has changed before.
```

```cpp
// ...and the same for every other node that carries an extent WITHOUT being a thing to avoid.
// ★ THE FLOOR IS THE ONE THAT BIT US. room_concept publishes a node named "floor" whose
// width_m/depth_m are the WHOLE ROOM's extent (room_scene_graph.cpp:887) purely so a viewer can
// scale its display mesh. This sweep turned it into a room-sized obstacle box: every cell
// occupied, no target ever footprint-feasible, and the 2-D canvas painted entirely in the green
// Object colour — the literal "green floor". Walls are the same story (width_m = wall length).
// These carry an extent because something has to DRAW them, which is not the same as something
// to drive around: the room boundary is already enforced by the room polygon, and the residual
// hulls arrive separately, already shaped.
// Matched by type AND name, because these node types have been renamed before in this codebase
// and a silent miss here disables navigation completely rather than degrading it.
```

```cpp
// ── The object's OWN position uncertainty (CS1) ───────────────────────────────────────────────────────
// rt_covariance is a 6x6 row-major SE3 covariance [x,y,z,rx,ry,rz] — ONE 36-float block written directly on the edge by the
// concept agents (cortex's own RT api keeps a RING there, hence the exact size test in position_cov_xy). Its xy block, the
// off-diagonal included, is the covariance of the footprint's room-frame translation. It is NOT used to grow the polygon:
// that was the old k*sigma inflation, capped at 0.30 m because an unbounded margin walls the room. The footprint stays the
// mean polygon at its true extent; the uncertainty rides with it (rc::ObjectObstacle::pos_cov) and the occupancy is the
// footprint convolved with the pose Gaussian — a soft occupancy OX1's −log(1 − p) already prices, which needs no cap because a
// wide sigma spreads a fixed risk over more cells instead of thickening a wall. Read ALWAYS: the canvas draws sigma as a halo.
```

```cpp
// ★ THE NODE'S OWN NAME (2026-10-18, user). The canvas used to print a per-rebuild counter ("d_1"),
//   so the door every other agent and window calls door_5 read d_1 here, and which object was which had
//   to be guessed. Every concept agent names its nodes (door_5, table_1, …); that IS the identity.
```

```cpp
// ── OX1: THE OBJECT ENTERS AS WHAT ITS PRODUCER BELIEVES ABOUT IT ───────────────────────────────────────────
// P(cell blocked) = P(exists)·P(cell ⊂ footprint | exists): a certain object (p = 1) and one whose producer states
// no belief (no obj_exist_prob: cabinet_concept, the legacy table, a foreign "obstacle" node) stay the hard polygon
// they always were — the second by residual_risk.h's no-belief rule, not by an assumed p. Any other p prices the
// footprint at −log(1 − p) in the planner's soft layer instead (rc::object_existence_nats; the session adds the
// live hits). No cut on p anywhere: the price is continuous in p and infinite only at p = 1.
// (live 12-09: bed_30 at P 0.02, a hard 1.75 x 2.10 m box, held the robot "no route" for over two minutes.)
```

```cpp
// ── residual_concept OCCUPANCY GRID: TAKEN AS CELLS, NOT AS POLYGONS ─────────────────────────
// ★★★THE ROUND TRIP IS GONE (2026-08-20). residual used to publish `grid_obstacle_hulls`: each
// connected component of its occupancy, C-space inflated by 0.25 m, decomposed into an exact
// rectangular cover, which this function decoded back into polygons for the planner to rasterise
// into a grid again. Two faults lived in that trip. The inflation was counted TWICE — 0.25 m here
// plus the robot's own half-extent applied by GridPlanner at query time — so one 5 cm cell of
// residual became a no-go zone close to a metre across; and a cover of tiles is a lossy,
// unstable re-encoding of a grid, which churned the planner's world at 20 Hz under a stationary
// robot (measured: one (cell,pose) verdict re-decided 33 times in five minutes).
// ★So take what residual actually knows: `grid_occupied_cells`, its own resolution, marked
// directly. The robot's shape is then applied exactly once, where it belongs.
```

```cpp
// ── ...AND HOW MUCH RESIDUAL BELIEVES EACH ONE (2026-10-19, try96 leg 3) ─────────────
// The cell list is a LATCH (one near hit sets it); the Beta field beside it says how much
// evidence stands behind the latch. The planner turns that into a cost (residual_risk.h)
// instead of a wall, so a weak curtain cannot seal the map. No field ⇒ every cell HARD.
```

```cpp
// Drawn as what they are — one square per occupied cell at residual's own resolution. The
// display used to show the inflated hulls, which over-stated the obstacle by a body width
// and hid exactly the discrepancy this change exists to remove.
```

```cpp
// Per-cycle obstacle/object debug prints removed (they embedded the table's wobbling size/center,
// so the dedup reprinted every frame and clogged the console).
```

### `ControllerObstacleTracker::update_active_obstacle_polygons`

```cpp
// Per-cycle "Current obstacles debug" print removed (wobbling geometry → reprinted every frame).
```

### `ControllerObstacleTracker::twist_delta`

```cpp
// (twist_corrected() lived here. It composed a clamped room<-robot pose with the published body twist
// to land it on the scan instant, and it was ONE OF FOUR copies of that SE(2) step in this fleet.
// Removed 2026-09-09: RT_API::TimeQuery::Extrapolated does it, once, inside the transform query — see
// the note at the query site in handle_lidar_points.)
//
// Exp(xi*dt) for the cached body twist — the robot's own motion over dt, in the robot frame it started
// in. dt may be negative (walk back).
// ★★★THIS IS NOW A DELIBERATE SECOND IMPLEMENTATION, AND THAT IS THE POINT. It used to be shared with
// twist_corrected() so the probe below "exercised the same arithmetic the correction relies on". That
// reasoning inverted the moment the correction moved into RT_API: a probe that calls the code under
// test cannot detect that code being wrong. So this stays here, reading the LEGACY [adv, side] array
// pair, while production reads the AXIS-order ring through cortex — two implementations, two attribute
// layouts, one expected answer. If they diverge, twist_pred_err_m says so per cycle.
// ⚠It follows that this must NOT be "simplified" by calling the API. Its value is that it does not.
```

```cpp
// ★ AXIS ASSIGNMENT — this robot's frame is +Y FORWARD, +X lateral. The twist ARRAY is ordered
// [adv, side, _], so index 0 is the FORWARD rate and belongs on the frame's y axis, not its x.
// Getting this backwards is not a small error: it rotates the predicted displacement by 90°, so
// the prediction lands √2·|motion| away from the truth — WORSE than assuming the robot never
// moved. Measured 2026-08-04 against 421 logged forward-driving cycles, predicting the next pose
// from the true body twist: adv→x gives p50 25.86 mm, adv→y gives p50 0.07 mm.
// (The frame is stated by the safety gate's own integrator, `x += adv*sin(th); y += adv*cos(th)`,
// and by the carrot bearing being atan2(x, y) rather than atan2(y, x).)
```

### `ControllerObstacleTracker::handle_lidar_points`

```cpp
// ── THE RATE THE UI SHOWS, COUNTED WHERE A SCAN IS ACTUALLY ACCEPTED ─────────────────────────
// ★★★MEASURED IN WALL TIME, NOT FROM THE STAMPS. `lidar_period_ms_` above is an EMA of the
// difference between successive SOURCE STAMPS, which answers "how fast does the sensor say it is
// sampling" — it stays at the nominal period even when we drop every other frame, because the
// frames we do get are still stamped one period apart. The question a human asks looking at a
// lagging overlay is the other one: how many scans per second is this process actually turning
// into a cloud. Those two differ by exactly the drop rate, which is the interesting quantity.
// ★This codebase has been bitten by rate displays before — four of them once disagreed, each
// measuring a different stage and none saying which. So: counted HERE, after the dedup gate and
// before any work, one place, and the label says what it counts.
// A sliding window of arrival instants: rate = (n-1) / (newest - oldest). Robust to a burst and
// self-clearing after a stall, with no EMA constant to explain.
```

```cpp
// ── THE NEWEST SCAN IS REGISTERED DIRECTLY (the one-frame hold was removed 2026-09-09) ────────
// What the hold was for, and why neither reason survives:
//  1. REGISTRATION. Waiting a frame let room_concept publish that scan's room←robot pose, so
//     InterpolatedRT bracketed it instead of clamping at the leading edge. The extrapolating RT
//     query below does that job directly, reproducing the pose at the scan instant to 0.22 cm p50
//     against the 2.8 cm of obstacle lag the wait cost. Superseded, and measured.
//  2. SMOOTHING. The stated beneficiary was the MPPI safety gate, which fired in 1-cycle pulses
//     and had no temporal state of its own: dropping the hold took safety_guard_cycles to 124
//     against a 16-61 baseline, lin_jerk_effort to 92.6 against 17.5-55.0, rot_reversals to 54
//     against 17-28 (2026-08-04, n=1, Webots). ★THAT GATE NO LONGER EXISTS. ControlMode became
//     "plain" one day after that A/B, and the MPPI sampler is now deleted outright. The live
//     consumers of this buffer are detect_path_blockage → replan, which already debounces with
//     blockage_streak_/blockage_confirm_cycles + a cooldown; the temporary-obstacle tracker,
//     which fuses temporary_obstacle_history_scans (5) frames; and the footprint predicate along
//     the carrot chord. None of them turns a single transient scan into a command pulse.
// ★So the hold was paying ~48 ms of reaction latency to protect a consumer that had been retired.
// ★WHAT TO WATCH on the first runs, and what to score it on: the August numbers CANNOT be the
// baseline — safety_guard_cycles is structurally 0 in plain mode, so a run comparing it against
// 16-61 is comparing against a tracker that no longer runs. Score this on `replans`,
// blockage_streak behaviour and clearance instead, and expect gap_ms to fall ~78 → ~30.
```

```cpp
// ── THE RT QUERY DOES THE EXTRAPOLATION NOW (2026-09-09) ─────────────────────────────────
// TimeQuery::Extrapolated is Interpolated inside the ring and, past its ends, walks the pose along
// the twist room_concept publishes in that same ring slot. This used to be twist_corrected() here,
// one of FOUR copies of the same SE(2) step across this fleet — retina, viewer3d and
// media_transport carried the others, and the axis-assignment bug had to be fixed in three of them
// on 2026-09-04. Now there is one implementation, in RT_API, and it reads the twist in AXIS order
// so no consumer re-encodes a body-frame convention.
// ★rt_twist_compensation still selects it, so the A/B against plain interpolation is unchanged.
// ★AND IT NOW SAYS WHETHER IT CLAMPED. A timestamped RT query that falls outside the ring used
// to return the end block and look exactly like a success, so a whole cloud could be registered
// against a pose from another instant with nothing to show for it. rt_query_clamped_ is that
// admission, logged per cycle beside the fix dt.
```

```cpp
// ── RAW z DUMP for controller/tools/floor_band.py (Task 7): the next N sweeps, robot frame, pre band, pre
// self-filter (the self flag is a column, so the script can drop them itself). Armed by the remote `zdump <n>`;
// costs nothing when not armed. Written on this thread only; the arm is an atomic.
```

```cpp
// ── TWO SETS FROM ONE CAPTURE (Task 7, lidar_height_band.h) ─────────────────────────────────────
// The converter is built once per band: the LEGACY buffer keeps [TemporaryObstacleMinHeight, max] for every old
// consumer, unchanged; the CONTACT buffer holds [Lidar.ContactMinHeightM, max] for the local policy. Same
// registration, same self-filter — only the floor cut differs. The raw sweep is copied once for the second.
```

```cpp
// Task 8: the helios's grazing far floor is cut from the POLICY set by source (lidar_height_band.h).
// ★ Task 14 fix round 3 (try77): the robot's own returns are dropped HERE, in the rigid robot frame at
//   capture (rc::lidar_capture_is_self), not by the reader after the cloud is room-frame — re-expressed on a
//   later pose, a self return is displaced by the motion since capture and can land in the contact band.
```

```cpp
// ── ONE BUFFER, BOTH CONSUMERS (the display buffer was removed 2026-09-09) ───────────────────
// This used to fill a SECOND buffer with the newest scan for the viewer, because the control path
// was holding its own scan back a frame and the overlay should not pay that frame of visible lag
// (4-6 deg of cloud swing at 0.9 rad/s). With the hold gone the two buffers would carry the SAME
// scan, and the display copy was the worse of the two: it registered the whole sweep with one
// transform where the room buffer resolves room←lidar PER PLANE, which is the term that grows with
// turn rate. So the viewer now reads lidar_buffer() directly and a full cloud transform + copy per
// cycle goes away with it.
```
