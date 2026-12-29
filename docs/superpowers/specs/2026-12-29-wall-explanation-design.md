# The wall explains a point by probability, not by a distance

Status: CLOSED 2026-12-29, step 1 FAILED its pass rule, the switch stays OFF (result at the end). Approved by the owner the same day. Component: `residual_concept`.

## Why

The residual is what no model explains. It starts the question "there is something unexplained, shall I create a concept?" and the
controller drives around it. Today everything within a fixed distance of a wall counts as wall:

- read-out of the grid: `Clusterer.WallMarginM = 0.35` (`build_explainers`, explainer 3), a yes/no test on each cell;
- marking by the ZED: `ZedBoost.InfraWallMarginM = 0.10` plus 3 sigma of the stereo depth (`infrastructure_mask`), about 0.36 m at 3 m.

Live 2026-12-29 (run ncMirror1): a plant in the bathroom's corner, about half a metre wide, left two cells, both 0.38 m from the wall. In
the whole run no residual cell lies closer than 0.35 m to a wall. The question's box was a 10 x 5 cm strip, and on the second look the vision model answered
"none" because the crop showed mostly wall. (The box itself is fixed separately, from the detector's mask.)

Modelled objects are already explained softly, by the probability that the point lies inside the object given its published covariance. The
floor competes with "obstacle" in a mixture. The wall is the last hard distance.

## Goals

1. A thing that stands against a wall and sticks out further than the wall's own uncertainty is unexplained.
2. The wall itself never becomes an obstacle: no curtain of false cells along walls, also when the robot is badly localised.
3. No distance to tune: the reach of the wall follows from quantities the system already measures or publishes.

Not goals: thin things on a wall. A mirror 3 cm deep is inside the uncertainty of the wall and stays explained by it; no residual can show
it. It needs the detector's word, not this change. Also out: floor, ceiling and robot explainers, and the controller's use of the cells.

## Approaches

- **A. Smaller fixed margin** (say 0.15 m). One line. It is again a number that is wrong when the localisation is worse or the point farther,
  and it breaks goal 3.
- **B. Margin of k sigma.** Follows the uncertainty, but k is a chosen cutoff.
- **C. Mixture: wall against something else (recommended).** The same form as the floor's term. The reach comes out of comparing two densities.

## The model (C)

For a cell, or a point, at signed distance `d` inside the nearest wall edge:

    p_wall(d) = pi N(d; 0, s^2) / ( pi N(d; 0, s^2) + (1 - pi) u )

- `u = P / A`, perimeter over area of the room polygon: the density, near a wall, of the distance to the wall of a point placed uniformly in
  the room. It says "something else could be anywhere in the room". No free number.
- `s^2` is a sum of variances, each with its source:
  - the wall: `delimiting_polygon_cov` of that edge, `v_off + 2 t c + t^2 v_phi`, with `t` the distance along the edge from its midpoint;
  - the robot's pose: `v_pos + (r s_theta)^2`, from the room-robot RT covariance (`compute_pose_sigma`), with `r` the range;
  - the sensor: `ExplainSensorSigmaM` at the read-out; for a ZED point its own `s0 + q r^2`;
  - the cell: `cell^2 / 12`, only at the read-out.
- `pi = 0.5`: no preference. This is the one assumption. The reach depends on it weakly: 0.5 to 0.9 moves it from about 1.9 s to 2.8 s.
- Outside the polygon the point is explained, as today.

It replaces both tests:

1. **Read-out**: `explained()` returns `max(p_wall, p_objects)`. The grid already takes the decision at 0.5.
2. **ZED marking**: a wall point is not marked when `p_wall > 0.5`. It is still traced, so it clears free space, as today.

What it gives, by hand, with this run's pose uncertainty (0.033 m, 0.012 rad), a wall term of 0.04 m (the wall map's model term, NOT read from
the graph) and `u = 1 /m` as an example: at 3.1 m, `s` is about 0.07 m and the wall reaches about 0.13 m for the LiDAR, about 0.18 m for the
ZED. With the pose uncertainty five times larger the reach grows by itself. These are estimates to be replaced by measured values in step 1.

A missing `delimiting_polygon_cov` must not make the wall sharp. The wall then keeps today's margin, and one log line says so.

## Risks

- **Doors.** An open leaf, a frame or a handle within 0.35 m of the wall is invisible today and would become an obstacle. This is the main
  risk, because it can block a crossing.
- **Outline errors larger than their covariance**: corners, skirting boards, recesses. They would appear as a line of cells along the wall.
- **More residual objects**: radiators, shelves, towels. Correct, but the robot will ask about more things, and the controller's free space
  shrinks by what is really there.

## How it is accepted

Three steps, in order, and no variants:

1. **Shadow.** Both rules are computed; only the old one is published. For every occupied cell that the two rules judge differently the dump
   writes its place, both verdicts and the nearest wall and door. One tour of the three rooms.
   Read: how many cells change, and what each one is (a real thing, a door leaf, the wall).
2. **Pass rule for switching**, fixed now: every group of changed cells that lasts more than one dump lies on a real thing of the world
   file; none lies on bare wall; none lies in a door's passage while that door is open.
3. **Switch on, one tour**, against the "before" tour: legs completed, collisions, planner refusals at doors, residual cells on bare wall.
   Report, and the line is closed.

If step 1 fails on door leaves the finding goes to the door agent, which owns the leaf, and this stays off. No exception for doors is added
here.

## Tests

- `p_wall`: 1 at the wall for small `s`; decreasing with `d`; the 0.5 point moves out when any variance grows; the edge's angular term makes
  the ends of a wall softer than its middle.
- The plant's case: a wall, a 0.5 m plant 0.05 m from it, this run's uncertainties. The old rule leaves only the front cells; the new rule
  leaves every cell beyond the wall's reach.
- Bare wall with points drawn with the stated variances: the share of cells left unexplained equals the mixture's own error rate.
- No covariance on the room node: the old verdicts, cell for cell.
- Switch off: the published grid is identical to today's.

## Calls made here, for the owner to check

- `pi = 0.5`.
- The ZED marking changes together with the read-out. Alone, the read-out would show only what the LiDAR marks.
- Existing margin keys stay, used only when the covariance is missing or the switch is off.

## Result of step 1 (tour ncWall1, 2026-12-29, 3/3 legs, 4 room visits)

FAILED: groups of changed cells that last more than one dump lie on bare wall. The switch stays off and the line is closed.

- **ZED marks (the larger part).** 235 lasting groups, 9582 cells; 60 % of the cells are more than 0.25 m from every listed object. They follow the
  bare walls of all three rooms, both sides of the free-standing wall at x = -4.3 included, for up to 14 of 45 dumps. 44 % of the per-dump marks
  are a single return, so the read-out is stricter than the grid would be; a wall-long group is still on bare wall by the rule fixed beforehand.
- **LiDAR grid cells.** 84 lasting groups, 1269 cells. Most lie on real things that today's margin hides: the charger, the bathroom plant, the
  bedroom plant, the TV stand, the desk, a radiator (65 cells in 45 of 45 dumps). One group, 61 cells for up to 12 of 39 dumps, runs along the
  bathroom's bare wall at y = 9.15. One, in 45 of 45 dumps, is the closed door DOOR_0. A strip on the west wall (x = -8.2, y 1.4 to 3.1) was not identified.
- Distances use footprints of the world file, some entered by hand (cabinets, wardrobe, plants), so the shares are approximate; the verdict does
  not depend on them.

Data: `crossing/ncWall1_p1/keep/` (`wall_shadow.csv`, `wall_groups.py`, `wall_groups.csv`, `wall_groups.png`).
