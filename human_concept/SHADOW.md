# Human estimation in shadow mode

The current estimator owns the person nodes, posture, motion, action offers and normal memory updates in both modes. Shadow fits run alongside it. They cannot change WM, confirm an identity or update the ordinary bone and appearance stores.

## Select a mode

Edit the existing sections in the two TOML files and restart the agents.

| File | Key | Shipped | Current estimator alone |
|---|---|---|---|
| human_concept/etc/config.toml | HumanConcept.Shadow | true | false |
| human_concept/etc/config.toml | HumanConcept.PostureShadow | true | false |
| lthm_agent/etc/config.toml | Memory.Shadow | true | false |

The independent [declarative posture comparison](RECOGNITION.md#declarative-posture-experiment) uses the current fitted skeleton. It writes a third local snapshot, `posture_comparisons.json`. Set only `PostureShadow` to false to disable that comparison while keeping the experimental skeleton fitter.

Missing keys default to false. Enabling only the human worker provides local comparison snapshots without memory feedback. The existing LTHM identity suggestion feature remains independent of these switches.

For concurrent runs set the same unique `CORTEX_HUMAN_SHADOW_DIR` for both processes of each pair. The default is `~/.local/state/cortex/human-shadow`. Use a private local directory. Both workers need access under the same user. The atomic owner-only snapshots are ignored after two seconds, but remain on disk until replaced or deleted. The last 128 reports in `fits.json` can include full poses. `priors.json` carries only return calibration and matching identifiers. Neither contains images or appearance vectors.

## Inspect an encounter

From the repository root, replace 1 with the encounter ID. Pass `--db PATH` before the command if using a separate database.

```bash
./lthm_agent/run.sh encounters
./lthm_agent/run.sh shadow 1
```

LTHM records only matches on node, tracker, frame and capture timestamp within an active encounter. The worker samples at its own rate, so counts can differ from camera counts. It keeps the most recent 32 pending observations per track. SQLite tables `shadow_fits` and `shadow_lengths` retain comparisons and calibration separately. LTHM drops the full pose before storage and retains the pelvis and fit diagnostics.

| Fields | Interpretation |
|---|---|
| valid, room_coordinates | A finite accepted fit and availability of the camera-to-room transform |
| joint_delta_m, pelvis_delta_m | Differences from the current fit in metres. Neither measures error against ground truth |
| depth, layers, choice | Exact depth timestamp match, candidate count and selected index. Zero selects the initial layer |
| support, occluded, shift_m | Inlier ray count, rays attributed to nearer people and final forward range adjustment |
| face, dino, foot | Orientation cues. Missing cues are null |
| swap, margin, resolved, delay_ms | Side choice, cost difference, threshold decision and capture-time delay. The margin is an uncalibrated score |
| bones, transferred | Local upper arm, forearm, thigh, calf, shoulder width, hip width and torso lengths in metres, plus count of imported limbs |

## How the comparison works

The live worker copies unambiguous detections after the normal update. A background thread runs an independent kinematic estimator per WM node and tracker. A backlog over three frames drops the oldest waiting frame. Camera polling still runs on the compute thread. A 12-image buffer matches aligned ZED optical depth in float metres or Z16 millimetres. Missing depth disables the image terms. Missing capture timestamps disable depth matching and LTHM pairing.

The estimator proposes up to six range layers from joint patches and a short constant-velocity prediction. It scores body capsules, discourages duplicate ownership across people and uses bounded coordinate ascent. After energy minimization it refines translation along the pelvis ray using visible surfaces. It skips samples better explained by another person. This implementation keeps the existing tracker associations.

Two temporal hypotheses compete over the left/right labels of arms and legs. The estimator uses projected motion, face confidence, a DINO descriptor and foot geometry when available. Up to 300 ms of future evidence can resolve ambiguity. Sparse captures and processing backlog can increase report latency. The floor cue requires a near-level camera and a consistent ground plane close to room height zero. The regression weights come from simulated Webots turns. Real-camera generalization remains unverified. Regenerate them with `python3 human_concept/tools/export_orientation.py PATH_TO_TURN > human_concept/src/orientation_weights.h`.

Calibration uses resolved standing fits, symmetric confident measurements and two-second blocks. Limb and torso estimates need three consistent blocks across at least two projected shoulder-span categories. Widths are diagnostic. Only the four paired limb lengths can transfer. Both encounters must have operator-confirmed links to the same profile. LTHM excludes overlapping encounters and repeated use of the same session, node and tracker. It suppresses segments with historical standard deviation above 5 cm. Fresh priors can fill missing local estimates for up to 1.5 seconds of capture time. Removing a link stops new priors. Already queued comparisons can still use their input snapshots.

## Handoff on 2026-12-28

Work in `/home/pbustos/robocomp/components/active_inference`. The implementation and tests are in the working tree on top of `7c9148a8`. A fresh checkout of that commit alone will lack them. Before changing branches check `git status --short -- common/human_shadow.h human_concept lthm_agent`. Preserve untracked sources, tests, weights and tools. The pre-existing `human_concept/etc/config` and `human_concept/python/` are unrelated.

### Where to continue

| Task | Source relative to the repository root |
|---|---|
| Frame stamps, camera transform, DINO association | `human_concept/src/skeleton_source.cpp`, producer in `retina/src/graph_publisher.cpp` |
| WM update order, image subscription and background queue | `human_concept/src/specificworker.cpp`, `shadow_worker.cpp` |
| Side hypotheses, calibration, velocity, private VFE fit | `human_concept/src/shadow_engine.cpp`, `human_concept/cpp/core/vfe_inference.cpp` |
| Candidate ranges, joint scene scoring and capsule rendering | `human_concept/src/shadow_geometry.cpp` |
| Snapshot format and freshness | `common/human_shadow.h` |
| Capture pairing, SQLite storage and prior retrieval | `lthm_agent/src/specificworker.cpp`, `memory.cpp`, `cli.cpp` |

### Rebuild and run isolated tests

Use the local RoboComp/DSR environment with C++23, CMake, GCC, Eigen 3, Ice, Qt 6 Core and SQL, QSQLITE, pkg-config, Python 3.11+, pydsr and NumPy. The recorded replay also needs Python OpenCV. The native tests link the generated CMake object files in the standard build directories. Run from the repository root. Reserve DDS domains 85–88 for these tests and run them sequentially. They require neither a running simulator nor production WM.

```bash
cd /home/pbustos/robocomp/components/active_inference
(
  set -e
  export CORTEX_HUMAN_SHADOW_DIR="$(mktemp -d)"
  for agent in human_concept lthm_agent; do
    cmake -S "$agent" -B "$agent/build"
    cmake --build "$agent/build" -j3
  done
  bash human_concept/tests/test_shadow.sh
  python3 -m unittest lthm_agent.tests.test_agent
  python3 human_concept/tests/smoke_track.py
  python3 human_concept/tests/smoke_recognition.py
  python3 lthm_agent/tests/smoke_dsr.py
  python3 human_concept/tests/smoke_shadow.py on
  python3 human_concept/tests/smoke_shadow.py off
)
```

The native test checks occlusion, alternative range selection, stale input, duplicate suppression, storage isolation, linkage, transfer and unlinking. It exits silently on success. Eight LTHM unit tests and the three standalone smoke tests passed. The paired test starts both real workers with synthetic WM, timestamps and a temporary database. The latest run matched 36 of 36 observations with shadow enabled. With shadow disabled it recorded 35 ordinary observations, zero matches and no snapshots. Exact counts vary with startup and scheduling. There is no depth publisher in this test.

### Reproduce the recorded run

The local dataset is external to Git. Keep the directory structure, including `inputs.npz`, `features.npy` and `frames/*d.png`. For another machine, pass the copied novel directory as the first argument. The shell script prints counts to stderr and writes one JSON report per detection to stdout.

```bash
data="$HOME/avatar-tests/orientation-20261228"
out=$(mktemp -d)
bash human_concept/tests/replay_shadow.sh "$data/novel" > "$out/replay.jsonl"
echo "$out"
```

The repository harness reproduced the original temporary harness output byte for byte on this machine. Of 1,200 recorded frames, 1,117 had selected detections. All 1,117 yielded valid fits, 1,068 passed the side margin threshold of 1.8, 49 remained unresolved and 297 chose swapped ordering. There were 185 multi-layer cases and **zero non-initial depth selections**. A separate synthetic test demonstrated that a wrong background layer can be replaced. Investigate this difference on real occlusions.

This replay uses one known avatar at a time, the first recorded joint depth candidate, cached DINO features, synthetic 100 ms spacing, a level camera at 1 m and default inference settings. It bypasses Retina, DDS, online associations, the live baseline and LTHM. A resolved choice can be wrong. The historical offline scores in `$data/REPORT.md` belong to a different implementation. Use `$data/turn` for weight export and keep `$data/novel` for evaluation. Related reports are under `~/avatar-tests/{depth-hypotheses,scene,multiview,side-hypotheses}-20261228/REPORT.md`.

### Next experiment and open questions

1. Score the native replay against `novel/truth.npy` using the avatar and frame indices in `inputs.npz`. Check axes, camera height, joint mapping and time alignment against the original scoring scripts before computing errors. The JSON pose is 18 contiguous XYZ triplets in metres. Use BODY_18 joints 2–13 for limb comparisons. Report missed detections separately, side disagreements, mean joint error, joints over 50 cm, temporal jitter and decision delay. Compare on identical frames.
2. Run an end-to-end live test with the [Webots avatar mission plan](../docs/superpowers/plans/2026-12-27-avatar-human-memory-experiments.md). Start the apartment, WM and Retina with `[HumanPose]` enabled, DINO enabled and person segmentation active. Check for existing workers before launching. Agent IDs 13 and 39 must each have one owner. Use one fresh directory for both workers and the CLI. From the repository root run the following in a terminal and keep it open.

```bash
export CORTEX_HUMAN_SHADOW_DIR="$(mktemp -d)"
echo "$CORTEX_HUMAN_SHADOW_DIR"
(cd human_concept && exec bin/human_concept etc/config.toml) &
human_pid=$!
./lthm_agent/run.sh --db "$CORTEX_HUMAN_SHADOW_DIR/test.sqlite" live &
memory_pid=$!
```

3. Start with a stationary robot. Record front and back starts, a slow turn with the feet visible, a turn with feet obscured, a seated interval, then two avatars crossing and reappearing. Capture simulator truth and the baseline on the same clock. Archive successive `fits.json` snapshots during the run if full joint poses are needed. Deduplicate by node, tracker, frame and stamp. SQLite alone cannot reconstruct joint error.
4. Inspect the test database with the commands below. Set the encounter ID from the listing. For persistence, use the [LTHM CLI](../lthm_agent/README.md) to link two non-overlapping encounters of a known avatar to one test profile while the later encounter is active. Check `transferred` before and after linking and after unlinking. A new node or tracker is needed within the same session. Avoid using the production profile database.

```bash
db="$CORTEX_HUMAN_SHADOW_DIR/test.sqlite"
./lthm_agent/run.sh --db "$db" encounters
encounter=1
./lthm_agent/run.sh --db "$db" shadow "$encounter" > "$CORTEX_HUMAN_SHADOW_DIR/reports.jsonl"
# After the experiment, stop only the two workers launched in this shell.
kill -INT "$human_pid" "$memory_pid"
```

5. If reports are absent, check both switches, owner, shared directory, snapshot age, advancing skeleton IDs and timestamps, unique tracker IDs and live person nodes. If depth is always false, check ZED media discovery, depth focal lengths and identical capture stamps. If DINO is null, check the per-frame descriptor and segmentation. If feet are null, check floor height, camera tilt, ankle confidence and nearby people. Measure live throughput and wall-clock latency separately from `delay_ms`.

Live Webots depth synchronization, accuracy, processing cost, multi-person identity stability and real-camera performance remain open. Keep the current estimator authoritative while evaluating them. The earlier multi-hypothesis identity association and encounter-graph experiments remain offline.

### Posture validation

See [POSTURE_VALIDATOR.md](POSTURE_VALIDATOR.md) for private recording, live explanations, offline replay, labelled tests and the left/right inversion failure. The archive is opt-in. The validator uses the ordinary fitted skeleton independently of the shadow skeleton estimator.
