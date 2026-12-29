# Human pose and elementary motion

Each person instance owns its bone lengths, Laplace estimator, controller and recognition window.
The original eleven pose parameters retain their order. Indices 11–13 and 14–16 add left and right hip flexion, lateral angle and knee flexion in radians. All usable BODY_18 joints enter the weighted fit. Face landmarks remain fixed offsets. The fit CSV now includes mu0 through mu16. The old eleven-parameter Python reference cannot validate this larger posterior.

With CalibrateBones enabled, each segment starts with its first usable measurement.
Paired limbs share the mean of usable left and right measurements. A single visible side is sufficient.
Shoulder and hip offsets use half the corresponding width. The torso uses the neck to pelvis distance.
CalibSmooth controls subsequent updates. Calibration is per track and ends when the instance is removed.
It is an estimate from measurements before fitting, not a posterior over bone lengths.

After the first fit, every Gauss–Newton step is bounded relative to the previous frame by OmegaMax times elapsed seconds for angular coordinates and VLinMax times elapsed seconds for the two translation coordinates. The published controller also limits acceleration. Global Kabsch alignment and calibration can still move Cartesian joint positions.

## Working memory

The fitted room-frame pose feeds recognition. Missing joint rows and low confidence gate the evidence.
The display mesh uses the controller output, which can lag behind recognition.

- human_posture_scores contains smoothed normalized heuristic scores in order standing, sitting, lying, crouching, bending, kneeling, unknown. They have not been calibrated on real people.
- human_posture is the best label at score 0.5 or greater, otherwise unknown.
- human_speed_mps is net horizontal pelvis displacement per second over up to 1.2 seconds. A value of -1 indicates unavailable speed.
- human_motion can be stationary, moving, walking, rising, lowering or unknown. Walking requires foot order reversal along the direction of travel. Stationary describes the pelvis and allows gestures.

No recognition is attempted for camera-frame fallback. CSV replay assumes room coordinates in metres with +Z up. Kneeling assumes floor Z near zero. LTHM records posture, motion and speed alongside observations. These labels describe movement, not intent or social activity.

## Where an unseen person is

`person_track.h` filters the fitted pelvis into a position and a velocity on the floor, and holds the probability that the person can still be found by looking. The person node carries them as `human_track_state` (x, y, vx, vy, cov_xx, cov_xy, cov_yy), `human_track_stamp_ms` and `human_here_p`. When the person is not seen the state is a PREDICTION: `human_detection_alive` is then false and nothing may be stored as an observation of the person. Parameters are in `[HumanTrack]`. An unseen person counts as gone after about 2.8 s where the camera would have shown them, and after about 13 s where it would not.

The agent offers `aff_<person>_track`: keep facing the person. It is a lasting contract without completion or timeout, taken only when an order names it. Its target is constant; the executor reads the moving goal from the person node. While it is executed the person node is kept through a loss, until "gone" is the more probable and DeathFrames more cycles have passed.

## Tests

Run from human_concept with the normal RoboComp environment.

    cmake -S . -B build
    cmake --build build -j4
    cmake -S cpp -B build/core-tests
    cmake --build build/core-tests -j3
    /usr/bin/ctest --test-dir build/core-tests --output-on-failure
    python3 tests/smoke_recognition.py
    python3 tests/smoke_track.py

The smoke tests reserve DDS domains 86 and 85 and use synthetic standing poses in a temporary working directory. They require pydsr and Python 3.11+. The core tests cover all posture templates, motion logic, fitted sitting and gait, independent legs, speed bounds and symmetric calibration. Real-world accuracy remains unmeasured.

## Declarative posture experiment

The live recognizer in `src/recognition.cpp` remains the sole source of posture and motion for WM and LTHM. With `[HumanConcept] PostureShadow = true` a second thread compares the rules in [etc/postures.json](etc/postures.json) against that recognizer. Both receive the same fitted room-frame joints, observed confidence and steady-clock fit time. The experimental skeleton fitter has a separate `Shadow` switch and is unnecessary for this comparison.

Set `PostureShadow = false` and restart to run only the original posture recognizer. Missing keys default to false. The shipped config enables the comparison. `PosturePath` is relative to the worker's working directory unless absolute. The default assumes you start in `human_concept`.

### Add a posture without rebuilding

Use a private copy of the JSON file for experiments. Set `PosturePath` to that file before starting. Add this object to the existing `tags` array and save the complete file, preferably by atomic replacement.

```json
{
  "name": "straight_knees",
  "parent": "standing",
  "hold_ms": 250,
  "features": {"knee_deg": [180, 35]}
}
```

The worker checks the file at most once per second while processing observations. A changed valid file resets the comparison histories. An invalid replacement leaves the last valid rules in use and reports `load_error`. Without any valid file, no comparison label is produced. The original WM labels and seven scores stay unchanged. The language agent does not yet author these files.

Version 1 permits up to 32 competing classes and 64 independent tags in 64 KiB. Names use lowercase letters, digits and underscores, start with a letter, have at most 48 characters and must be unique. The name `unknown` is reserved. Every tag names a base class as its parent and sets a hold between 0 and 60000 ms. Each feature has a target mean and positive Gaussian width in the same units. The parser accepts only the following features.

| Feature | Measurement |
|---|---|
| tilt_deg | Neck-to-pelvis axis inclination from upright, 90 when horizontal |
| knee_deg | Angle at the knee, 180 when straight |
| hip_ankle_ratio | Pelvis height minus ankle height, divided by leg length |
| thigh_z_ratio | Hip height minus knee height, divided by leg length |
| knee_floor_ratio | Knee height above room Z zero, divided by leg length |
| pelvis_z_m, shoulders_z_m | Midpoint heights in room metres |
| chest_z | Vertical component of the normalized cross product of pelvis-to-neck and left-to-right shoulder vectors |

The comparison uses Gaussian compatibility products per supported leg. Base classes compete with an unknown term and use the original 220 ms smoothing and 0.5 decision threshold. A tag needs the matching parent and average compatibility of at least 0.5 over its hold. A missing required feature yields a null tag score. At least one observable leg, both hips and the neck are needed for fresh evidence. Scores are heuristic and use the fitted point estimate. They do not integrate over posterior covariance.

The three supplied lying variants are experimental candidates. Near-floor means close to room Z zero. It does not establish support or contact. Chest orientation does not measure head direction or gaze. Missing shoulders or contradictory shoulder and hip ordering suppress the orientation cue. A consistent left/right inversion can still exchange prone and supine. Do not infer a fall from these tags.

### Inspect results

```bash
dir="${CORTEX_HUMAN_SHADOW_DIR:-$HOME/.local/state/cortex/human-shadow}"
python3 -m json.tool "$dir/posture_comparisons.json" | tail -65
```

The owner-only snapshot retains the last 128 reports and stays on disk after shutdown. Use a fresh directory per experiment. Check the top-level `written` epoch milliseconds before interpreting it. Each report identifies the node, tracker, frame and timestamp. `current` and `current_scores` describe the original recognizer. `label`, `scores`, `agree`, `candidates`, `tag_scores` and `generation` describe the comparison. Missing room coordinates suppress comparison. `dropped` counts samples evicted from the 128-entry input queue. A reload or dropped samples can temporarily change the comparison history. Motion remains entirely with the original recognizer.

### Reproduce the experiment

From the repository root, build the worker as described in [SHADOW.md](SHADOW.md). Reserve DDS domain 86 for the two sequential worker tests. The optional recording requires the dataset described there.

```bash
bash human_concept/tests/test_postures.sh
python3 human_concept/tests/smoke_recognition.py
python3 human_concept/tests/smoke_recognition.py --current-only
# Optional recorded single-avatar fits
out=$(mktemp -d)
bash human_concept/tests/replay_shadow.sh > "$out/poses.jsonl"
bash human_concept/tests/test_postures.sh "$out/poses.jsonl"
```

On 2026-12-28 the six definitions reproduced every baseline label on 10,007 template and perturbed synthetic inputs and 1,117 recorded Webots fits. The maximum absolute score difference was 1.20e-7 or less. The offline replay used complete reconstructed poses without original visibility masks. It tests agreement conditional on those fits. Synthetic checks covered the three lying variants, duration, elevated bodies and missing shoulders. The running worker accepted a new tag, survived invalid JSON, then changed its comparison label while WM remained standing.

Next, record real avatar holds on the floor and on a raised surface. Include both side views, back views, deliberate left/right swaps, partial occlusions, sitting and bending. Measure candidate precision, missed holds and detection delay per episode against simulator truth. Live accuracy for the new tags remains unmeasured.

## Posture validator

Use [the validator runbook and experiment results](POSTURE_VALIDATOR.md) to record recognition inputs, explain individual constraints and test a new rule on labelled historical readings.
