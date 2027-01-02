# Code History: `controller/src/grid_planner.cpp`

Historical comments removed from `controller/src/grid_planner.cpp`, preserved verbatim under their enclosing function or member.

### File scope / `GridPlanner::rebuild_offsets`

```cpp
// (point_in_polygon moved to common/standpoint/standpoint_oracle.h with the rasterisation, K3)
```

```cpp
// ── HEADING INDEX h IS A YAW, AND THE FOOTPRINT'S OWN THETA IS NOT ───────────────────────
// h means "travelling in direction (DX[h], DY[h])", i.e. a room YAW: forward = +x at h = 0.
// Every caller agrees — pose_free is handed target.yaw_rad and robot theta + pi/2, and plan()'s
// move table is (cos, sin) of this same angle. RobotFootprint's theta is a DIFFERENT quantity:
// its forward axis is +y, so a yaw becomes a footprint theta only after a quarter turn. That is
// the entire reason support_radius_yaw() exists, and this line is where it was missing.
// ★WHAT IT COST. The body is 0.2716 m half-width laterally and 0.2300 m half-length. Rotated
// 90 deg from its direction of travel, the planner modelled it 4.2 cm too NARROW across the
// track — where a corridor closes — and 4.2 cm too LONG along it, where a standoff or a pocket
// does. At the configured 0.05 m margin that left 8.4 mm of genuine standoff sideways instead
// of 50, which is the difference between a comfortable pass and a scrape. Silent, because the
// hull is nearly symmetric and nothing ever throws.
// MIGRATION MONITOR — see orientation_census() / pose_free_legacy(). The pre-correction
// rasterisation, kept ONLY so the change can be measured against the world the robot is
// actually in rather than argued about. Delete both, and the census, once it is trusted.
```

### `GridPlanner::heading_bucket` / `GridPlanner::inside_room_or_passage`

```cpp
// K3: one quantisation, shared with the oracle
// K3: the oracle's, the one set_world rasterises with
```

### `GridPlanner::set_world`

```cpp
// ── K3 (2026-11-26): THE RASTERISATION IS THE SHARED ORACLE'S (common/standpoint/standpoint_oracle.h rasterise) ─────────
// Moved there unchanged, so an agent offering a standpoint builds the SAME occupancy from the same inputs; the rules it applies
// are the ones documented here before the move:
//  · OUTSIDE the room (and every passage) is occupied — walls need no separate representation and cannot be accidentally
//    omitted. A margin of one circumscribed radius (+ margin + one cell) pads the lattice so a body near the boundary is
//    representable.
//  · ...UNLESS the polygon is unusable (it marks >= 95 % of the lattice outside: live, 27018 of 27018 cells once), in which
//    case the mask is DISCARDED and planning continues on the obstacle set alone — loud, a degraded mode (below).
//  · Obstacles at TRUE extent — no inflation; a cell counts if its centre is inside. Sub-cell slivers are missed by design at
//    this resolution, which is why the safety margin exists and why it is ONE number rather than a per-stage guess.
//  · RESIDUAL'S OCCUPANCY, MARKED DIRECTLY: a HARD residual cell marks every planner cell its square touches (rounding
//    OUTWARD); a SOFT one (finite OccupiedCells::risk_nats, 2026-10-19 try96 leg 3) adds its nats to the one planner cell
//    holding its centre and never touches occ_ — so it can raise what a route costs but never disconnect the map (a thin
//    weakly-evidenced curtain of latched cells once sealed the robot off from a door approach). Live-hard cells (Task 3c fix
//    round 1) are marked after the persistent ones, so a planner cell is "live only" exactly when nothing persistent is there.
//  · occ_nocells_ = everything but the residual stamp, and src_squares_ the hard cells' true squares, for the sweep.
```

### `GridPlanner::fit_nats_some_heading`

```cpp
// K3 (2026-11-26): -log P(the body fits) is the SHARED oracle's kernel (common/standpoint/standpoint_oracle.h), run on this
// planner's own raster — the object agents' p_stand calls the same function on the same rasterisation of their inputs.
```

### `GridPlanner::cell_free`

```cpp
// compared in squared CELLS (integers, exact in float) — not metres, where a sqrt/hypot ulp at exact equality could
// call free a cell whose nearest occupied cell sits exactly at the reach (Fable round 2)
```

### `GridPlanner::why_cannot_sweep`

```cpp
// ★ EXACT GEOMETRY (fix round 2, owner ruling): the swept body — the footprint polygon itself, bare hull, no margin —
//   must not INTERSECT an occupied cell's square at any yaw of the arc. The 8-bucket rasterisation (+ safety margin) answers
//   "does the planner's inflated, quantised body collide", which refused turns the real body makes freely.
//   A cell the body ALREADY overlaps at the start yaw is forgiven only while the overlap AREA does not grow (the body is
//   evidently there; pressing deeper is a collision).
```

### `GridPlanner::plan`

```cpp
// ★ PREFER A WAY OUT FROM WHICH THE GOAL IS REACHABLE (objects_eps1 leg 2, 2026-11-20). The nearest feasible cell
//   can lie in a pocket the belief has sealed — the body overlaps residual cells on both sides of it — and then
//   every plan from here fails "not connected" although the robot drove in through that very matter. So first look,
//   within the body's reach, for a feasible cell that REACHES the goal, stepping only through free cells and
//   residual-only cells (the evidence the robot's own presence contradicts) — never through the room mask or an
//   obstacle polygon. The reach is the circumscribed radius: the matter the body overlaps lies within it, and a pose
//   just past that matter is within one more body radius of it. Nothing found → the nearest feasible cell, as before.
```

```cpp
// ── REACHABILITY FIRST (exact, cheap) ─────────────────────────────────────────────────────────────
// A move from ANY heading at a cell to (n, d) needs only cell_free(n, d), d = the move's direction. So the cells
// the lattice reaches are exactly those a flood fill reaches with that rule — one pass over cells instead of over
// (cell, heading) states with a priority queue. When the goal is not among them, A* would exhaust the whole
// lattice to say so (measured, controller/tests mock: 130-270 ms per "no route" plan while a person blocked the
// only doorway). Same verdict, same failure class; A* runs unchanged when the goal is reachable.
```

```cpp
// CS1: state_risk is a pure function of (cell, heading) in this world, and A* relaxes each state from up to 8 neighbours — so it is
// evaluated once per state and remembered for this plan() (nats are >= 0: -1 marks "not yet"). Same values, ~1/8 of the kernel calls.
```

### `GridPlanner::self_test`

```cpp
// (7) FEASIBLE AT BOTH ENDS, IMPOSSIBLE IN THE MIDDLE — the failure the arrival path cannot see.
// A standpoint is verified at ONE heading; the terminal rotation sweeps the whole arc. The Shadow
// hull measures 0.568 m across (the two drive wheels, x = ±0.284) and 0.460 m along, so lying in a corridor it needs
// 0.568 m. (The OLD four-mecanum hull swept a span that PEAKED between planner buckets, 0.615 m near 30 deg against 0.543
// m at the ends, so a slot between the two admitted the robot pointing along it and trapped it part-way round.)
// ★2026-10-20: the body is now mesh ∪ the TWO drive wheels. Its exact swept span still peaks (0.602 m near 70 deg
// measured off the hull), but pose_free() quantises to the planner's 45-degree buckets, where the width is 0.568 at 0
// and 0.5684 at 45 deg: the grid cannot tell the peak from the ends, so NO slot admits the ends and refuses the middle at
// yaw 0. COVERAGE LOST: this test no longer checks 'both ends fit, a mid-arc PEAK between buckets refuses'. It checks the
// plain guarantee instead (ends at yaw ±90 fit the 0.460 m length; the turn is refused because the arc passes the
// 0.568 m width), slot 0.51 m, and test (8)'s 0.52 m. The between-bucket peak is NOT covered by any test now.
// ★THE NUMBERS HERE WERE RESTATED WITH THE YAW CORRECTION, and the old ones are worth recording
// because they were wrong twice over: they read "0.46 x 0.65 body, diagonal 0.796 m", which is the
// INSCRIBED and CIRCUMSCRIBED diameters treated as though they were the body's sides. The slot they
// produced (0.75 m) only trapped the robot because the 0.10 m raster was inflating everything by two
// cells — so the test was passing on rasterisation error, against a body that was itself rotated 90
// degrees. Both are fixed: the true hull, and a cell fine enough that the assertion is about the
// body rather than about the grid.

// A 0.51 m slot running along x at y = 1.5: wider than the body's LENGTH (0.460, the robot pointing along the slot),
// narrower than its width (0.568) which turning round must present on the way. ★2026-10-20: the old trap
// (ends at yaw 0, a mid-arc PEAK between planner buckets) cannot be built with the two-wheel hull: at the
// planner's 45-degree buckets it is 0.568 at 0 and 0.568 at 45, so no slot separates them. A body that cannot
// turn in a slot narrower than its width is the same guarantee, stated at the ends the robot really drives.
```

```cpp
// ★2026-10-20: 0.01 m cells (as in (7)). At the default 0.10 m the raster shrinks a wall by up to a cell, and the window
// between 'stands' (0.460 + raster) and 'turns' (0.568, wheels) is narrower than a cell for the two-wheel hull.
// COVERAGE LOST: the 0.75 m slot at the default raster also exercised coarse-raster inflation; this now runs only at
// 0.01 m with a 0.52 m slot (plain 'narrower than the body is wide'), so the raster-inflated path is no longer covered here.
```

```cpp
// (12) DOOR PASSAGE. The live run of 2026-10-11 (crossing/try4_here, controller_2.log), at its own numbers:
// room_1's wall line at y=4.61, door_19's aperture 1.0 m wide, door_concept's cross standpoint (-0.52,5.81)
// at yaw 1.56 — 1.2 m past the wall, OUTSIDE the room polygon. Residual carries the open leaf (swung 90°
// into room_1 off the hinge jamb) and the far jamb 8 cm inside the corridor: the aperture centre door_concept
// remembers (-0.62) and the one its through-pose implies (-0.53) differ by that much.
// Three worlds, the live config's cell (0.06 m) and margin (0.05 m):
//   (a) the room alone — the standpoint is not in the world at all;
//   (b) the corridor of the live run, anchored on the door NODE (the leaf, at (-1.05,5.12)) — the standpoint is
//       free and unreachable, which is the "no route: 72335 expansions" the robot held on;
//   (c) the corridor door_passage_corridor builds now, along the standpoint's heading — a route exists, and
//       every point of it is inside the room or the corridor.
```
