# Code History: `controller/src/trajectory_controller.cpp`

Historical comments removed from `controller/src/trajectory_controller.cpp`, preserved verbatim under their enclosing function or member.

### `TrajectoryController::refresh_active_params`

```cpp
// safety_priority_scale used to inflate three things: d_safe, the sampler's obstacle weight and
// its collision penalty. Only d_safe is left, so this is now exactly "how far beyond the body do
// we stand off, scaled by priority".
```

```cpp
// Reactivity family: output smoothing and the PD brake. (It also retuned the sampler's
// warm-start inertia; that half went with the sampler, 2026-09-09.)
// Caution family: safety margins (calm side only). Was d_safe AND the collision penalty; the
// penalty was a cost weight and is gone.
```

### `TrajectoryController::set_path_presmoothed`

```cpp
// Resets only — the geometry is already smooth and already footprint-checked, so relax_path
// and smooth_path_spline are not merely unnecessary here, they are harmful (see the header).
// This used to call set_path() and then overwrite path_room_, which RAN both passes in full
// and threw the result away.
```

### `TrajectoryController::stop`

```cpp
// ★2026-08-05 — STOP MUST INVALIDATE THE ARC-LENGTH PROJECTION. PlainTracker carries s_hint_, a
// monotone-forward projection, and nothing was resetting it. After a mission stop it still held the
// arc length where the robot left off — near the END of the route — so on START the 2 m search
// window looked at [75, 76] on a fresh 76 m route and the tracker steered at the route's END POINT
// while the robot stood at the beginning: "it does not go to the mission, it just moves down to the
// wall", with route_s pinned at 0.20 m.
// reset() asks for a RE-ACQUIRE, not a rewind to zero — this same stop() is called mid-mission to
// install a repaired curve, where the correct answer is the robot's current position, not s = 0.
```

### `TrajectoryController::compute`

```cpp
// ★THE CAPTURE RADIUS MUST NOT BE INFLATABLE BY A MOVING GOAL. It was the largest observed
// change in dist_to_goal, which is wrong: that changes when the GOAL moves too — a replan, a
// repaired standpoint, a re-installed route — so one multi-metre target change widened the reach
// permanently. A hairpin then satisfies both conditions (distance genuinely grows for several
// cycles while the robot turns around) and arrival fired MID-ROUTE. Observed: stopped dead with
// cmd_adv 0.000 at d_goal 13.42 m, not stuck, not aligning.
// The robot's own DISPLACEMENT cannot be inflated that way, and by the triangle inequality it
// bounds any honest change in distance-to-goal. So that is the bound.
```

```cpp
// STICTION FLOOR — but only while it cannot overshoot. Applying it unconditionally is what made
// the final rotation HUNT instead of settling: the floor is 0.10 rad/s and the tolerance is
// 0.06 rad, so one cycle at the floor sweeps 0.10·dt. At the healthy 105 ms cycle that is 0.010 rad
// (fine), but the loop's measured tail runs to ~1.5 s, and 0.10·1.5 = 0.15 rad — more than TWICE
// the tolerance band. The robot therefore drives straight through the band, flips sign, and does it
// again: a limit cycle that never terminates, which is exactly "turns near the target and can't
// find the final position".
// So the floor is only applied while the remaining error is big enough to absorb a worst-case
// cycle at that rate. Inside that, the proportional term is used as-is and simply decays. This
// removes the overshoot without weakening the stiction help where it actually matters.
```

```cpp
// ── RATE-LIMIT THE CARROT, AFTER THE CLIP ────────────────────────────────────────────────────
// ★It must be AFTER. A first version limited carrot_room BEFORE clip_carrot_to_reachable and did
// nothing measurable: the per-cycle step stayed at mean 0.147 m / max 1.794 m against a 0.21 m cap,
// because the jump is INTRODUCED by the clip, not by the projection. The clip re-tests the route
// fragment against the LIVE ESDF every cycle and yanks the carrot in — measured, it fires on 75% of
// cycles and collapses the carrot under 0.5 m on 15% — so when that test flickers the target moves
// 1.7 m in one cycle. Limiting upstream of the thing that jumps limits nothing.
//
// ASYMMETRIC ON PURPOSE. Pulling the carrot IN is the safety direction (the clip has just decided
// the route fragment beyond here is not admissible), so that is allowed to happen immediately and
// in full. Only the RELEASE is rate-limited. Chatter needs both directions — pull in, let out, pull
// in — so damping the release alone kills the oscillation without ever delaying a safety pull-in.
```

```cpp
// ★UNREACHABLE, AND DELIBERATELY LEFT AS A HARD STOP. ControlMode has exactly two values and the
// branch above takes both, so falling through here means someone added a third and did not give it
// a dispatch — the MPPI sampler used to be that third, and its silent selection on an unreadable
// config key is precisely the failure this guards against. Returning `out` unchanged would command
// a zero the caller could not distinguish from a legitimate stop.
```

### `TrajectoryController::detect_path_blockage`

```cpp
// Look ahead along the planned path in room frame and query the ESDF at each sample. If several
// consecutive samples are blocked for several consecutive cycles, tell the caller to replan.
//
// ★MUST RUN IN BOTH CONTROL MODES. This used to be step 15 of compute(), which the PD branch returns
// long before reaching — so under ControlMode="pd" `path_blocked` was permanently false and NOTHING
// could trigger the planner. That is the one thing the elastic band structurally cannot do for itself:
// a gradient band cannot escape an obstacle sitting on the route, because the distance field's gradient
// there is axial (Zhou 2020 Fig. 2, and RouteSpline::self_test reproduces it). The band owns geometry,
// A* owns homotopy, and this is the handover between them — with the tracker driving there is no
// sampler left to notice the route is unusable.
//
// Depends only on path_room_, the pose and the ESDF, so it is valid anywhere after the field is built.
```

### `TrajectoryController::compute_carrot`

```cpp
// ── WINDOWED, NOT GLOBAL ──────────────────────────────────────────────────────────────────────
// This used to scan EVERY segment of path_room_ and take the spatial nearest. In continuous mode
// path_room_ is the whole multi-lap route, and a tour crosses itself: the apartment tour's outbound
// and inbound legs run 0.6 m apart. A global search binds the carrot to whichever branch is nearer
// IN SPACE, which at the middle of a spur is the leg going the OTHER WAY — so the robot turns
// around and drives back down the way it came. Reported live as "it turns around where the way out
// and the way in cross or are very close", and measured as cross_track 1.10 m rms / 4.03 m max on a
// run that then declared itself complete at waypoint 6.
// RouteSpline::project and RouteFollower::advance both already refuse to do this, and say why.
//
// The window must be SHORT relative to the arc-length separation between nearby branches, not merely
// "small": on that spur the two legs are 0.6 m apart in space but only ~3 m apart in arc length, so a
// 3 m window would still reach the wrong one. It only has to cover how far the robot can travel in a
// cycle plus tracking drift — 0.7 m/s over a 100 ms cycle is 7 cm — so 1.5 m forward is already
// generous by a factor of twenty, and a little backward slack absorbs the robot being pushed back.
```

### `TrajectoryController::build_esdf`

```cpp
// ── WHAT THE LIDAR ACTUALLY MEASURED, kept separate from what the room MODEL asserts ──────────
// This grid mixes two sources with different frames of truth. Lidar points are EGOCENTRIC: they are
// already in the robot frame and a pose error cannot move them. The furniture and the room polygon
// are room-frame MODEL, transformed in below with robot_pose.inverse() — so a pose error moves them,
// and a pose JUMP slides them sideways relative to the lidar returns of the very same walls.
// Measured 2026-08-02: the localiser snaps laterally by 75 mm on ~7% of updates. Taking the union of
// two disagreeing wall sets then paints a PHANTOM wall alongside the real one, narrowing the apparent
// corridor by up to that offset and moving it every time the pose jumps. Everything downstream reads
// it: clip_carrot_to_reachable, the safety gate, the PD bumper's side probes, the band's live field.
//
// The model exists to fill what the lidar CANNOT see (walls vanish at grazing incidence and close
// range) — not to restate what it already reports. So injection now defers to the measurement: a
// model point is dropped where the lidar has already put an obstacle nearby. Where they agree it was
// adding nothing; where they disagree the lidar is the one that cannot be wrong about the robot frame.
```

```cpp
// ── THE WALLS ────────────────────────────────────────────────────────────────────────────────
// The room boundary was sampled by set_room_boundary and, until now, was consumed ONLY by
// relax_path and smooth_path_spline — path SHAPING. It never reached this grid, so every safety
// term downstream (obstacle cost, CBF barrier, collision test, and all six lateral probes) knew a
// wall existed only while the LiDAR was currently returning from it. Three things make that fail
// exactly at a thin salient corner, which is where the robot was observed clipping walls:
//   • the self-filter drops every return within max(0.40, body+0.08) = 0.405 m of the robot centre,
//     against a circumscribed radius of 0.325 — so a corner closing on the body is DELETED from the
//     field in the last 8 cm, precisely when it matters;
//   • a salient corner seen at a grazing angle yields few returns, and its far face is occluded
//     until the robot is already around it;
//   • probing harder cannot help: the probes read this field, and the wall was not in it.
// Walls are geometry we already know from the room model, so there is no reason to rediscover them
// from a sensor every cycle. Same room->robot transform as the furniture above.
```

```cpp
// A room polygon is ONE input, and this stack has already been bitten once by a bad one (the
// grid planner saw 27018 of 27018 cells "outside" and refused to plan anywhere). A boundary is
// an outline, so it should mark a thin trace — if it claims a quarter of the window, it is not
// an outline and every rollout would collide. Drop it and say so rather than freeze the robot.
```
