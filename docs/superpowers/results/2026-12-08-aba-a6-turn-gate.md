# A/B/A A6: standpoints must hold the controller's rasterised turn (proposal, awaits auro)

Branch `feat/aba-turn-gate` (from engine-v2 22b1f8ed), uncommitted. Owner asked for it 12-08. Scorer only: no engine, no agent code.

## Why
chairaba1 (CHAIR_1, CHAIR_2) and chairaba2 (CHAIR_5), 12-07/08, gave NO VERDICT. The arrivals were 0.285–0.59 m from the
standpoint (tolerance 0.25), and the face turns were refused ("the local policy cannot continue: no motion escapes"). Standpoints were
judged feasible with a disc of 0.4252 m (circumscribed 0.3252 + RouteSafetyMargin) and 0.3752 at the jambs (A5). The controller
refuses a turn by a coarser test: `GridPlanner::pose_free` snaps the robot to its 0.06 m cell, and the footprint (+ FootprintSafetyMarginM 0.05)
covers every cell it clips.

## The three changes
1. **A6, the standpoint disc** = `turn_reach()` + the goal tolerance. `turn_reach()` ports `RobotFootprint::cell_offsets_yaw`
   line for line. It uses the controller's hull, margin, `Planner.CellSize` and `kHeadings`, read from their sources, and takes the worst case over the robot's
   position in its cell × 8 headings × covered cells. Result: **0.5144 m**, identical to a C++ harness compiled against
   `common/robot_footprint` (0.5144). Adding the goal tolerance 0.25 gives a **0.7644 m** disc against walls, footprints and jambs. The robot can arrive
   anywhere within 0.25 m of A or B and must turn there.
2. **Chair rule ranks on sight lines through ANY footprint** (table_occlusion's 2nd term), not tables only. It makes no difference in the base
   world (the two terms coincide for every chair).
3. **Face pre-flight** (`aba_visit.sh face_step`, `aba_geometry.py turn_room <wbt>`): if the pose reached is already inside
   turn_reach of a wall or footprint, record `face skipped[no_turn_room:…]` once (NO VERDICT) instead of three refused retries.

## Tests
`test_aba_turn_gate.py`: 9/9 pass (rasteriser on synthetic squares; the bounds; the C++ cross-check; gate on a synthetic room;
the chair ranking with synthetic occlusions). `test_aba_door_jambs.py`: passes. **`test_aba_model.py` FAILS by design**: it asserts
HOOD_0's range moves IN (−0.52); under A6 it moves OUT +1.16. The assertion encodes the old disc, so auro decides whether to update it.

## Base regression (threerooms-piso.wbt, plan() before → after)
| object | before | after |
|---|---|---|
| BED_1 | moved −0.08 | moved −0.42 |
| CHAIR_0 | +0.00 | +1.86 |
| CHAIR_1 | +0.00 | **INFEASIBLE** (failed live: chairaba1) |
| CHAIR_2 | −0.15 | **INFEASIBLE** (failed live: chairaba1) |
| CHAIR_3 | −0.17 | −0.56 |
| CHAIR_4 | −0.06 | −0.63 |
| CHAIR_5 | +0.00 | **INFEASIBLE** (failed live: chairaba2) |
| FRIDGE_0 | −0.11 | −0.49 |
| HOOD_0 | −0.52 | +1.16 |
| NIGHTSTAND_L / _R | +0.44 | **INFEASIBLE** |
| TABLE_1 | +0.00 | −0.03 |
| TOILET_1 | +0.66 | **INFEASIBLE** |
| TABLE_ROUND | error | error (unchanged) |

choose_chair: CHAIR_5 → **CHAIR_3**.

The gate flags exactly the three chairs that failed live. It also removes both nightstands and the toilet. The worst case is
conservative, since the controller often turns where an obstacle is a little nearer than 0.51 m. auro must rule whether a guaranteed turn (A6 as written)
or something weaker is the bar. A weaker bar would mean the expected reach, or turn_reach without the goal tolerance (0.514 m disc).
