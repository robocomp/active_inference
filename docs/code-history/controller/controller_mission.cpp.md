# Code History: `controller/src/controller_mission.cpp`

Historical comments removed from `controller/src/controller_mission.cpp`, preserved verbatim under their enclosing function or member.

### `MissionRunner::set_mode`

```cpp
// Affordances and Mission (a typed command) are the SAME condition as far as the base is concerned — the
// affordances drive, the command only restricts what they may select — so moving between them must not end the
// run (live try24: selecting Mission disarmed the base and the robot sat still).
```

### `MissionRunner::select`

```cpp
// Use the ONE canonical refresh. This used to rebuild display_wps_ inline, which bypassed the
// drive-mode gate and the click-target precedence that refresh_display_waypoints() applies — so
// selecting a mission could leave the canvas showing a route the mode says is not driving, or a
// stale click marker sitting on top of it. Two code paths for "what is drawn" is one too many.
```

### `MissionRunner::insert_point` / `MissionRunner::remove_waypoint`

```cpp
// ── EDITING AN EXISTING TOUR ──────────────────────────────────────────────────────────────────────
// ★WHY THESE EXIST. Dragging was the whole editor: move_waypoint() could reposition a stored tour's
// points, but there was no way to ADD one or DROP one. Fixing a tour that clipped a corner meant
// re-recording it from scratch, because start_recording() clears the buffer and add_point() refuses
// outside Recording. So a five-metre correction cost the whole route.
//
// Both target the same list move_waypoint() does -- the recording buffer while recording, otherwise
// the SELECTED library mission -- so editing behaves identically whether the tour is being built or
// revisited. Both refuse while Running, for move_waypoint's reason: editing the route under a
// measured run would invalidate it without saying so.
```

### `MissionRunner::start`

```cpp
// The ONLY failure path here that used to be silent — and silence is the worst possible answer,
// because on_run only enables driving when start() succeeds. A mission that cannot start therefore
// left the robot halted with nothing printed, which is indistinguishable from "the button did not
// work". Every refusal says why.
```

```cpp
// ── MOVE THE MISSION INTO THE CURRENT ROOM FRAME (2026-10-10, mission_frame.h) ─────────────────────────
// An estimated room's frame is the robot's pose when the room was born, so a mission recorded on another run
// (or on the surveyed layout) is in a different frame. Register the outline it was recorded in against the
// current one and move the waypoints; refuse if the outlines do not match (a different room).
```

### `MissionRunner::stop`

```cpp
// ★★★THIS LIST WAS IN write_csv()'s FIELD ORDER, NOT THE FORMAT STRING'S, and the two
// diverge from the 16th argument on. Every number after `d2v` was therefore printed in
// the wrong slot, and three floats landed on `%d` — undefined behaviour, which is where
// the `-1073741824 replans` came from. It was not a corrupt counter; it was
// lat_accel_max reinterpreted as an int.
// ★WHAT IT COST: the console reported `clearance 23.220 min / 24.087 p05` — those were
// dev_norm and mission_cost — while the ACTUAL clearance, 0.059 m / 0.079 m, was printed
// one line lower labelled `lap-to-lap`. The one line a person reads to decide whether a
// run was safe was reporting 23 m of room where the robot had SIX CENTIMETRES.
// ★write_csv() and write_run_json() name their fields and were always correct, so the
// recorded data is sound and only the console lied. That is the worse failure mode, not
// the better one: the numbers a person acts on live-came from the broken path.
```

### `MissionRunner::summary`

```cpp
// ★clear_norm is NOT summed into J, and that is architectural rather than statistical. Clearance
// is the PATH's responsibility — the planner's footprint predicate, the band, repair->replan —
// not the tracker's, which carries no obstacle data at all by construction. Scoring the
// controller on it charges one layer for another's work, and makes safety TRADEABLE: an
// optimiser would happily sell 3 mm of margin for a smoothness gain.
// The nine-lap trial settled it empirically too: across three 3-lap runs on identical config,
// cross_track_rms held to cv 2.7% while min_clearance swung cv 132% (0.0016 .. 0.0784 m). The
// controller did the same thing every lap; what moved was where the path put it. A term with
// that variance also made J unusable as an objective — cv 36% against 4% for r_dev.
// It stays COMPUTED and LOGGED, because it is the number that says a run came within 2 mm of
// something, and that must never stop being visible. It is simply not a controller cost.
```

### `MissionRunner::write_csv`

```cpp
// ★ THE HEADER MUST MATCH THE FILE, OR THE FILE IS NOT DATA.
// The header used to be written only when the file was ABSENT, so adding a column to an existing
// log appended wider rows under a narrower header. That is exactly what happened when `mode` was
// added: mission_metrics.csv ended up with a 20-field header and 21-field rows, silently shifting
// every column index for the newer half of the file. Nothing complained, and the file cannot be
// analysed at all — two attempts to read the same column from it disagreed, and the disagreement
// WAS the corruption. A metrics file that is quietly wrong is worse than no metrics file, so an
// append into a mismatched header now REFUSES and says what to do about it.
```
