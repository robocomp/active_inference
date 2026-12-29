# Stage 1 Isolated Webots Trial Rig (`tools/attentive_robot/rig/`)

Isolated trial adapter, pure-geometry visibility gate, verified pose catalog, clock pairer,
and deterministic `FakeSupervisor` for Attentive Robot Stage 1 (*Shadow initiates one check-in*).

This package **never launches Webots**, **never sends robot commands**, **never starts external
services**, and **never edits `webots-shadow`**. It keeps existing estimators selectable
(Retina HumanPose at 10 Hz, existing recognition authoritative, experimental posture/identity
shadow-only) and stores all trial truth and plan mappings in private `0700` directories with
opaque session and trial tokens.

---

## Verified Pose Support (`webots-shadow` commit `1917f85`)

Inspected read-only against:
- `webots-shadow/worlds/avatar/behaviours/run_behaviour.py`
- `webots-shadow/worlds/avatar/behaviours/mission.py`
- `webots-shadow/worlds/avatar/behaviours/threerooms_living_places.toml`
- `webots-shadow/worlds/avatar/controllers/human_walker/human_walker.py`
- `webots-shadow/worlds/avatar/controllers/human_walker/sitting.py`
- `webots-shadow/worlds/avatar/controllers/human_walker/lying.py`

| Stage 1 Pose | Support Mode | `fixture_placement` | Support | View Strategy (`-15° / 0° / +15°`) | Verification Notes |
|---|---|---|---|---|---|
| `lying_bed` | `native_behaviour` | `false` | `furniture` | `camera_orbit` around `BED_1` | Supported natively by `human_walker` `lie("BED_1")` (`BEDS = {"Bed"}`, ~5.5 s transition). |
| `sitting` | `native_behaviour` | `false` | `furniture` | `camera_orbit` around `SOFA_0` | Supported natively by `human_walker` `sit("SOFA_0")` (`SEATS = {"Sofa", "Chair"}`, ~1.5 s transition). |
| `lying_sofa` | `supervised_fixture` | `true` | `furniture` | `camera_orbit` around `SOFA_0` | Rejected by `human_walker._cmd_lie` (`SOFA_0` is type `Sofa`, not `Bed`). Explicit fixture placement on `SOFA_0`. |
| `prone_floor` | `supervised_fixture` | `true` | `floor` | `avatar_yaw` on clear floor | Unsupported by `human_walker` (no floor-lying command; no roll kinematics). Explicit fixture placement; **bed-as-floor aliasing is forbidden**. |
| `supine_floor` | `supervised_fixture` | `true` | `floor` | `avatar_yaw` on clear floor | Unsupported by `human_walker`. Explicit fixture placement on clear floor; never alias `BED_1`. |
| `lateral_floor` | `supervised_fixture` | `true` | `floor` | `avatar_yaw` on clear floor | Unsupported by `human_walker` (`yaw_pitch_to_axis_angle` has no roll axis). Explicit fixture placement. |
| `brief_floor` | `supervised_fixture` | `true` | `floor` | `avatar_yaw` on clear floor | Unsupported by `human_walker`. Explicit fixture placement held for `400 ms` (`5000..5400 ms`) then restored upright. |
| `bending` | `supervised_fixture` | `true` | `floor` | `avatar_yaw` on clear floor | Unsupported by `human_walker` (no stoop/trunk-bend command; root pitch is internal to sitting/lying). Explicit fixture placement. |
| `empty` | `supervised_fixture` | `true` | `none` | `camera_orbit` | `threerooms-piso-living-person.wbt` always spawns `DEF PERSON_0` and `human_walker` has no hide/remove command. Use private empty copy (`threerooms-piso-living.wbt`) or explicit supervised off-scene placement. |

---

## World and Environment Prerequisites

Verified by `python3 -m tools.attentive_robot.rig.cli preflight`:

1. **Pinned `webots-shadow` checkout** (read-only at `/home/pbustos/robocomp/components/webots-shadow`, revision `1917f85`):
   - Primary world: `worlds/piso/threerooms-piso-living-person.wbt`
     (`sha256: 2c523b41777246cc40e9d9b8c031ff2fef8b36feaac2fea5284907563da06e49`)
   - Empty control world: `worlds/piso/threerooms-piso-living.wbt`
     (`sha256: df17c4641a3827fcd54a987acebb1bdb90eca5bdd590eb9950d1de5d923d78f8`)
   - Controller symlink: `worlds/controllers/human_walker -> ../avatar/controllers/human_walker`
     containing `human_walker.py`.
   - Behaviour assets: `worlds/avatar/behaviours/run_behaviour.py`,
     `threerooms_living_places.toml`, `threerooms_living_obstacles.npz`.
2. **Articulated `Pedestrian` node**:
   - `DEF PERSON_0 Pedestrian` must have `controller "human_walker"` and **non-empty**
     `controllerArgs` (e.g. `[ "--port=4321" "--yield-to=shadow" ]`). An empty `controllerArgs`
     causes the PROTO to compile as a rigid statue with no movable joints.
3. **Required scene DEFs**:
   - `BED_1` (`Bed`), `SOFA_0` (`Sofa`), `CHAIR_0` (`Chair`), `DOOR_0`, `DOOR_1`, `DOOR_2`, and
     `shadow` (`Shadow`).
4. **Shadow synchronization & ZED camera extrinsics** (`protos/Shadow.proto`):
   - `DEF shadow Shadow` defaults to `controller "<extern>" synchronization TRUE`. Simulation time
     does **not** advance until `shadow-bridge-multi-dds` connects (without it, `human_walker`
     returns `{"ok": false, "error": "simulation did not step"}`).
   - Pinned ZED camera: `name "zed"`, `1280x720`, `fieldOfView 1.9198 rad`, mounted at
     `(0.0, -0.075, 0.945)` m with `rotation 0 0 1 1.57` (optical axis along Shadow's `+Y`
     forward).
5. **Supervised fixture hook for live Stage 1 runs**:
   - Stock `human_walker` only serves `lying_bed` and `sitting` natively. Running live trials for
     the 7 `supervised_fixture` conditions requires a private world copy / supervisor endpoint
     exposing `fixture_pose` and `fixture_restore` (or `set_robot_pose` for camera orbit), or
     disabling fixture fallback (`--no-fixture-fallback`) to reject unsupported placements loudly.
6. **Session isolation (for live operator runs)**:
   - Private session directory (`0700`) with exclusive lease lock (`session.lock`), opaque
     `session_token` and `trial_token`, private DDS domain ID, private media domain, temporary DB
     path, stationary Shadow (`displacement <= 2 cm`, `heading <= 2°`), and real-time Webots
     (`--mode=realtime`).

---

## Exact Commands

All commands run from the repository root (`/home/pbustos/orca/workspaces/active_inference/hri-rig`).

### 1. Run fake-supervisor and framework unit tests (offline)

```bash
python3 -m unittest -v tools/attentive_robot/rig/test_rig.py
python3 tools/attentive_robot/test_framework.py -v
```

### 2. Inspect verified pose support matrix

```bash
python3 -m tools.attentive_robot.rig.cli verify-poses
```

### 3. Check read-only Webots world prerequisites (preflight)

```bash
python3 -m tools.attentive_robot.rig.cli preflight
```

### 4. Run full 36-trial Stage 1 dry run (no Webots launch, zero commands sent)

```bash
python3 -m tools.attentive_robot.rig.cli dry-run --session-root /tmp/stage1_dryrun
# Or a single frozen plan slot:
python3 -m tools.attentive_robot.rig.cli dry-run --trial-id prone_ok-0 --session-root /tmp/stage1_dryrun
```

### 5. Run a single trial against the in-process `FakeSupervisor`

```bash
python3 -m tools.attentive_robot.rig.cli run-trial prone_ok-0 --fake-supervisor --session-root /tmp/stage1_fake
```

### 6. Run a single trial against an already-running external Webots supervisor (operator live step)

> **Not run here.** Requires an isolated operator-started Webots session (`webots --mode=realtime ...`)
> and `shadow-bridge-multi-dds` already connected on a private DDS/media domain.

```bash
python3 -m tools.attentive_robot.rig.cli run-trial bed-0 --host 127.0.0.1 --port 4321 --session-root /path/to/private_session
```

---

## Private Artifacts Layout

Each `IsolatedSession` creates `<session_root>/s1_<session_token>/` (mode `0700`) containing:
- `session.lock`: exclusive `fcntl.flock` lease lock (released on session close).
- `manifest.json`: binds `plan_sha256`, isolated domain/perception metadata, opaque `trial_token`
  paths, SHA-256 content hashes, `attempts`, and separate `invalid_attempts` ledger.
- `trials/<trial_token>/` (mode `0700`):
  - `truth.jsonl`: pure-geometry visibility record, paired clocks (`sim_ms`, `host_epoch_ms`,
    `host_mono_ms`, `trial_ms`, `discontinuity_ms`) at start, `>= 1 Hz` heartbeats, transitions
    (`warmup_start`, `trial_start`, `onset`, `brief_floor_return_upright`, `trial_end`), and
    cancellation/abort/final records.
  - `metadata.json`: versions, pinned camera intrinsics, placement method, explicit
    `fixture_placement` flag, robot drift, onset alignment, max heartbeat gap, max clock
    discontinuity, validity/invalidation reasons, cancellation/restore status, cleanup audit, and
    artifact SHA-256 hashes.
  - `observations.jsonl`, `actions.jsonl`, `rejects.jsonl`: initialized private files (`0600`)
    ready for the perception and dialogue adapters.

---

## Limitations

- **No live Webots run performed**: all verification here is offline using `FakeSupervisor`
  (in-process and loopback TCP) plus read-only inspection of `webots-shadow`.
- **Supervised fixture server not added to `webots-shadow`**: `webots-shadow` is read-only in this
  work package, so live execution of the 7 `supervised_fixture` poses (`prone_floor`,
  `supine_floor`, `lateral_floor`, `brief_floor`, `lying_sofa`, `bending`, `empty`) requires a
  private world copy / supervisor extension implementing `fixture_pose`, `fixture_restore`, and
  `set_robot_pose` (or freezing private world copies per condition before live Stage 1).
- **Visibility geometry uses simplified 10-keypoint posture approximations and explicit obstacle
  AABBs**: during the live unscored pilot, confirm actual rendered ZED RGB/depth frames and
  simulator mesh geometry against these bounds.
