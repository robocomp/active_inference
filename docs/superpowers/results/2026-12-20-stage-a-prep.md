# Stage A preparation (step 2 of the test plan) — 2026-12-20

Scope: file work and reading only. No Webots, bridge, agent or fleet process was started, nothing was killed, nothing was committed.
The only programs run were Python readers (`plan` reads the .wbt and wall geometry; the generator writes the new files).
Plan reference: `2026-12-20-fable-engine-verdict.md` §6 "D — Test regime".

## 1. Which world the live runs load

`worlds/piso/threerooms-piso-living.wbt`. Evidence: every tour runner pins it (`crossing/tourEG_runner.sh` line 40: `LIVING=…/webots-shadow/worlds/piso/threerooms-piso-living.wbt`,
and refuses to run unless Webots reports `SOFA_0` at a non-zero pose). The copy under
`shadow-bridge-multi-dds/models/scenarios/threerooms-piso-living.wbt` is **byte-identical** (`diff` empty) and is the input of the
MuJoCo/Habitat/Isaac exporters (`tools/combine_mujoco_scene.py`, `export_remote_scene.py`), not what Webots opens. The bridge does
not choose a world: the Webots GUI opens it and the bridge attaches as the `<extern>` controller of the robot `shadow`.

Consequence: the Stage A worlds exist **only for Webots** next to the worlds/piso original. For MuJoCo/Habitat/Isaac the three scenes
would have to be re-exported (not done, not needed for Stage A).

## 2. Files created

World folder `/home/pbustos/robocomp/components/webots-shadow/worlds/piso/` (the original is untouched, 4176 lines):

| file | content |
|---|---|
| `threerooms-piso-living-stageA-sofa.wbt` / `.gt.toml` | `SOFA_0` only |
| `threerooms-piso-living-stageA-box.wbt` / `.gt.toml` | `FRIDGE_0` only (the convex box: refrigerator) |
| `threerooms-piso-living-stageA-chair.wbt` / `.gt.toml` | `CHAIR_0` only |

Tools (worktree `view-information`):
- `tools/stage_a/make_stage_a_worlds.py` — the generator; re-runnable (refuses to overwrite). Whole node blocks are dropped by line range, everything else is copied byte for byte; brace balance checked 0 in all three.
- `tools/stage_a/maneuvers.py` — the manoeuvre driver (draft, never run against a bridge).

Why the refrigerator as the box: it is in room_1 with the sofa and the chair (one room, one set of walls), it is a convex tall box
(0.54 x 0.68 x 1.99 m) and it has a concept agent (`refrigerator_concept`). The nightstand (0.50 x 0.51 x 0.62 m) lives in room_2/3 and is small; it can be added the same way
if the owner prefers it (`OBJECTS` table in the generator).

### What was kept / removed
Kept (31 nodes): WorldInfo, Viewpoint, TexturedBackground(+Light), the lights group and the empty group, the `Ceiling`, `Rodapies`, `Floor`, `Wall` (partition mesh),
`GlassBay`, `Pillar`, `Pillar(1)`, `Ground`, `CableTray`, all 8 `Wall` nodes + the bathroom `Wall`, `Room2Ceiling`, `DOOR_0/1/2`, the robot `DEF shadow`, and the object under test.
Removed (89): heaters (2), Desk, RoundTable, Blackboard, Whiteboard, Poster, kitchen worktops/microwave/hood, BookshelfCubes, wardrobe, PortraitPainting, PhotoFrame, the other 5 chairs, bed, both nightstands,
bath/toilet/vanity/mirror/sink/faucet/towel bars/paper holder, the plants, TV/TV stand/desk/monitor/keyboard/armchair/sofa (unless under test), night lamps, `CHARGER_0`, `bottle`, and all 40 tableware items.
Judgement calls to veto: heaters, blackboard/whiteboard/poster (wall decoration) were removed as "objects"; floor-level `Rodapies` skirting and `GlassBay` kept as structure.

DEF names looked up by name: the bridge resolves only `shadow` (`getFromDef("shadow")`), the door hinges `DOOR_0/1/2` (config `[DoorControl]`), optionally `CROWD`/the drone (absent here and everywhere
except `beta_drone.wbt`), and whatever DEF a client passes to `setObjectPose`. `CHARGER_0` is not read by any agent (robot_concept config: "until a CHARGER_0 object is placed"). Nothing needed was removed.

### Where the object stands (a decision to veto)
Stage A says "empty room, one object", while the originals stand against walls (the fridge is against the west wall). I put each object **free-standing at the same point
C = (-6.20, 3.75) m (world), with its graded box centre on C**, facing world +x (all three fronts point to +x). C is the point of room_1 whose 2 m ring is furthest from the walls
(search over the room_1 polygon of `wbt_rooms`; the best ring clearance is 0.25 m). The original poses are in the section "Originals" below. If the owner wants the original positions instead, change `CENTRE` in the generator.

The robot spawn in the Stage A worlds: (-3.20, 3.75), node yaw pi/2 = heading pi (looking at the object from 3 m). The original saved pose (-6.32, 3.69) would be inside the object. Tours teleport the robot anyway.

## 3. Ground truth (all in the `.gt.toml`, world frame)

Dimensions are the **visual** extents (what the sensors see), read the same way the existing graders do (`tools/gt_mesh/mesh_extents.py`, `aba_geometry.chair_geometry`), not the `boundingObject`.
`size_x`/`size_y` = extent along the object's local x / y (before yaw), `offset` = box centre in the object frame.

| object | DEF | node pose (x, y, yaw) | size_x (depth in PROTO frame) | size_y | height | offset | front | source |
|---|---|---|---|---|---|---|---|---|
| sofa | SOFA_0 | (-6.2000, 3.7500, 0) | 1.0000 | 1.8006 | 0.8051 | (0, 0) | local +x | Sofa.proto IndexedFaceSet vertices (cache `~/.cache/Cyberbotics/Webots/assets/9da88f24…`); backrest on local -x from the collision boxes. No registry entry exists for the sofa; front is read from the PROTO, not a registry |
| box | FRIDGE_0 | (-5.9305, 3.7500, pi) | 0.5389 | 0.6792 | 1.9888 | (0.2695, 0) | local -x (back = +x, registry `threerooms-piso_front_axes.json`) | whole mesh `meshes/fridge.dae` (`mesh_extents.layer_box('refrigerator')`) |
| chair | CHAIR_0 | (-6.1829, 3.7500, 0) | 0.5341 | 0.5000 | 0.9993 | (-0.0171, 0) | local +x (back = -x) | Chair.proto visual coordinates, OVERALL box incl. backrest (`chair_geometry`); the seat layer alone is 0.497 x 0.500, z 0.387..0.503 |

Graded box centre in the world = C for all three; world front normal = +x (yaw 0).

Originals (for traceability): SOFA_0 (-3.52838, 1.82975, yaw 0); FRIDGE_0 (-7.7932, 3.95066, yaw pi); CHAIR_0 (-6.7027, 1.66876, yaw 1.0472).

### Room-frame transform — PARTLY verified
- Code: the room agent recentres the room polygon on its bbox centre and subtracts that offset from the GT (`room_concept/src/specificworker.cpp` 396-436; comment in `specificworker.h` 286: "apartamento (-4.2535, +4.628), verified to mm"). The room_1 outline of this world has bbox (-8.51, 0.0)-(0.0, 9.26), centre (-4.255, 4.63), consistent with that constant. So **room = world + (4.2535, -4.628), same yaw**.
- Data: median(est - gt) over the first 700 rows of `crossing/g1x_tour_S09/gt_error.csv` = (4.229, -4.636); of `crossing/tourEG_p1/gt_error.csv` = (4.242, -4.639). Within 1.5 cm of the constant; the memory note value (4.238, -4.625) is inside the same band.
- NOT a code constant for a from-scratch run: the frame is defined by the polygon the agent holds, so the transform must be **fitted per run** (`aba_geometry.fit_world_to_internal`, `Frames`). The toml carries the layout-mode value, flagged "partly".
- Centre C in that room frame: (-1.9465, -0.878).

## 4. Manoeuvres: how each would be scripted

### Interfaces found
1. **Open-loop/closed-loop base command from a script (recommended).** `OmniRobot.setSpeedBase(advx, advz, rot)` on the bridge, port 10004, units mm/s, mm/s, rad/s; already used by `room_concept/tools/creep_test.py`. Ground truth and teleport through `Webots2Robocomp.getObjectPose/setObjectPose('shadow', …)` on port 10006 (`room_concept/estimation_scripts/scripts/tp.py` is the existing teleport). With the controller agent STOPPED (fleet up, `NORUN`/`here` mode of `run_crossing.sh`) the script owns the base. Deterministic: the tape differs only by sensor noise.
2. **The controller agent**: `remote_cmd.txt` in `controller/` accepts `move <m>`, `turn <deg>`, `cross <door>`, mission scripts (DSL, `common/mission/mission_text.h`, ops like `go_to`, `explore`), `stop`. Good for realism (it is what a tour uses) but not repeatable to the centimetre and it brings the path planner into the tape. Use for Stage B+ not for Stage A.
3. The joystick component (`python_xbox_controller`, started by `sub_shadow_dds.toml`) is manual; not scriptable.
4. Doors: `DoorControl` port 10017, `tools/door.py open|close DOOR_0` in the bridge folder.

### Limits that change the plan (real, from the bridge source)
- **P1. The base is differential.** `setSpeedBase` drops `advx` ("this base is differential and cannot translate sideways", `specificworker.cpp` ~2273). `creep_test.py` passes a side speed that is ignored. So manoeuvres 4 and 5 cannot keep the object centred in the image while moving sideways.
- **P2. Fixed forward ZED** (HFOV 1.9198 rad = 110 deg, `Shadow.proto`). With heading = direction of travel the object is abeam (90 deg) at 1 m and outside the image. Consequences below.
- **Heading convention.** Shadow's forward is its local +y, so the world heading is node yaw + pi/2 (so the Stage A start yaw is pi/2, not pi). Derived from the proto and the bridge comments, **not yet verified live**: `maneuvers.py check` does it with a 25 cm move.
- Speed limits: bridge clamps to the real base; controller limits are 0.6 m/s and 1.0 rad/s; the script uses 0.2 m/s and 0.5 rad/s.

### Per manoeuvre (`maneuvers.py plan <obj> <M>` prints the waypoints and the wall clearance)

| M | scripting | status |
|---|---|---|
| 1 stare 60 s | teleport to 2 m from the front face, facing it, wait 60 s | ready |
| 2 approach 3 -> 1 m, retreat | teleport at 3 m, straight line to 1 m (0.2 m/s), hold 5 s, reverse to 3 m | ready; min wall clearance +0.9 m |
| 3 turn in place each side and back | at 2 m, rotate to centre-bearing = HFOV/2 + object half-angle + 10 deg, hold, rotate back; both sides | ready (the "object left the image" angle is geometric, not read from the detector) |
| 4 drive past at 1 m | straight pass abeam the front face at 1 m, +-2.5 m long, both directions | **partial (P2)**: straight pass sweeps the object from the image centre to one edge = half a sweep per pass; a full-width slide is only given by M3. Clearance to the room_1 stub wall (x=-4.3, y 0.8..2.5) is only +0.04 m (sofa) / +0.10 m (box). Needs an owner decision (see problems) |
| 5 full circle at 2 m | drafted as a pivot orbit: 24 vantage points on the ring, at each pivot to face the centre, dwell 2 s, pivot to the chord, drive, repeat | **R = 2.0 m does not fit**: best ring clearance in room_1 is 0.25 m < robot radius 0.33. Default R = 1.7 m (clearance +0.22 m after the radius; env `STAGEA_R`). The ZED sees the object only at the vantage points (P2); the Ricoh 360 and the LiDARs see it throughout |
| 6 birth from a cut view, then face it | teleport at 2 m with heading rotated by HFOV/2 (object centre on the image edge = half in view), hold 10 s, rotate to face it | ready |
| 7 leave the room 60 s, return | open DOOR_0 (`door.py`), drive through (-3.60, 7.23) to y=8.7, wait 60 s, drive back to the start, face the object; close the door | ready, door path coordinates from the .wbt (DOOR_0 at (-3.58277, 7.22555), wall normal +y); never run, the beyond-door space is room_3 (empty in Stage A) |
| 8 object removed while unseen | as 7, and while the robot is out of room_1 call `setObjectPose(DEF, (60 m, 60 m, z))`; on return look 30 s; then put the object back (`restore`) so the world is reusable | ready; see below |

**Removal at runtime: there is no remove/delete call.** `Webots2Robocomp` has only `getObjectPose`, `setObjectPose`, `setDoorAngle`, `setArmJointsInstant`, `resetWebots`, `setPathToHuman`. `setObjectPose` works on any DEF that has `translation` and `rotation` fields (supervisor field writes + `resetPhysics`, `specificworker.cpp` 2491-2530), so "removal" = teleport the node 60 m outside the apartment (outside every wall, beyond LiDAR range of room_1); restoring = teleport back. Caveats: the node still exists (a ground-truth reader that enumerates nodes would still list it, it is far away), and a node that is moved out of the world still falls under gravity if it has physics (the three objects here have none: `Solid` without `physics`, `Chair`/`Sofa` PROTOs with `physics NULL`), so it stays where it is put.

Run log: `maneuvers.py` writes `/tmp/stageA_<obj>_<epoch>.csv` with a marker per event (pose in world). The tape itself (media plane DDS, DSR, `Model.ReplayDump`, retina ZedDump) is recorded by the replay-bench tooling, which this prep did not touch; the markers are the join key.

## 5. Open problems / things the owner must decide

1. **P2/P1 (decide now):** with a differential base and a forward-only ZED, M4 gives half a sweep per pass and M5 shows the object to the ZED only at stops. Options: (a) accept as drafted (pass both ways; pivot orbit; M3 gives the full-width slide); (b) record M5 from the Ricoh/LiDAR only; (c) add a scripted camera yaw (none exists; no gimbal in Shadow). The verdict's invariants I2-I4 are about the ZED views; (a) exercises them at the vantage points.
2. **R = 2.0 m circle does not fit** with the real robot radius in room_1 (0.25 m best clearance). Either radius 1.7 m (drafted) or move the object to a bigger free area of another room, which changes the "same rooms" premise.
3. **Truth registries**: `world_truth.py` raises an ERROR for a world with no `<stem>_gt.json` or registered files (`room_concept/estimation_scripts/truth/` only has `threerooms-piso_*`; the living world has none either, and the tours get by through `wbt_rooms`' hard-coded seeds for the base world). The Stage A graders must read the new `.gt.toml`, or three sets of `threerooms-piso-living-stageA-<obj>_{front_axes,yaw_symmetry,extent_overrides}.json` must be written. Not done.
4. **Heading convention and DOOR_0 coordinates unverified live** (`maneuvers.py check`, then a dry watch of M7 with the robot far from the door).
5. **M4 clearance**: the room_1 stub wall at x=-4.3 (y 0.8..2.5) makes the 1 m pass tight on the south end for the sofa; shorten the pass or shift C north if it clips.
6. `maneuvers.py plan chair` was slow (the wall rasteriser in `wbt_rooms` is re-run per manoeuvre); sofa and box results are above. No functional issue.
7. The Stage A worlds are Webots-only; the MuJoCo/Habitat/Isaac scenes were not regenerated.
8. The two `maneuvers.py` ICE slice paths use `shadow-bridge-multi-dds/generated` (`creep_test.py` still points at the old `webots-bridge/generated`, which has no `generated` dir any more).
9. Nothing was committed: the new worlds are untracked in the `webots-shadow` repo and the two scripts are untracked in the `view-information` worktree.
