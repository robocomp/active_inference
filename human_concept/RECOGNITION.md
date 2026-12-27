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
