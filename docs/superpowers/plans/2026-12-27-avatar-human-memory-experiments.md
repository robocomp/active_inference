# Can CORTEX reconstruct an avatar’s day?

**Experiment plan · 27 December 2026 · Webots threerooms apartment**

Status: planned for after the current tours. All targets below are proposed engineering criteria. No live avatar results have been collected for this report.

The first decision is whether the robot can maintain a stable account of a person while either moves. The second is whether observations support useful memories across encounters. A correct account may contain gaps. Inventing a continuous story across those gaps is a failure.

## First run

Place Shadow where it can see the approach to the sofa and the seated avatar. Leave the robot stationary. Start logging before giving the avatar a mission. In the dedicated avatar chat, say

> Stay in the kitchen for ten seconds. Walk to the sofa, sit down and stay there for thirty seconds. Stand up and wait.

If the starting point is outside the camera view, record when the person first becomes visible. The robot cannot be expected to know where the journey began.

| What actually happens | Expected human_concept output | Expected LTHM record |
|---|---|---|
| Visible person waits | Standing, then stationary after the motion window fills | Anonymous encounter with repeated observations and little horizontal drift |
| Person approaches sofa | Moving, then walking if alternating steps are visible | Ordered room-relative positions with changing speed |
| Person sits | Lowering followed by sitting if knees and ankles remain observable | Time-stamped transition samples followed by a stable seated interval |
| Seated person waits | Sitting and stationary can coexist | No extra encounters from ordinary pose jitter |
| Person stands | Rising, standing, then stationary | Same encounter if the room, track and visibility remain continuous |

A useful first result is a timeline a reviewer can align with the avatar log. LTHM currently stores samples. Generate the timeline offline and retain the original samples for diagnosis.

## Setup and evidence

1. From the sibling webots-shadow checkout, open `worlds/piso/threerooms-piso-living-person.wbt` in real time. Start Shadow’s bridge and the normal perception stack. Check that Retina publishes advancing skeleton frames, room transforms resolve and human_concept creates a person node.
2. Start one LTHM instance with a fresh database for the experiment. Keep the same database across runs only for the memory tests. Record the repository revisions, model configuration, camera pose, simulation rate and run ID.
3. Use the avatar chat for missions. Save the prompt, accepted steps, interruptions, actual controller states and completion status. For a repeatable control, run the supplied script below. Use only one command source at a time.
4. Keep avatar state, mission text and controller logs outside the robot graph and all inference inputs. Collect controller state separately for chat runs. Verify which fields are actually logged. The supplied behaviour guarantees a pose log. Capture posture, yielding and gait phase separately if absent.
5. Record a timestamped WM trace of person nodes, RT, skeleton visibility, model generation, posture scores, motion and speed. Keep the human fit CSV and LTHM database. LTHM stores selected labels and speed, not the full score vector.

### Repeatable control

Run these in separate terminals from the indicated directories.

```bash
# webots-shadow
webots --mode=realtime worlds/piso/threerooms-piso-living-person.wbt

# webots-shadow/components/shadow-bridge-multi-dds
python3 tools/start_bridge.py --simulator webots

# active_inference/lthm_agent, after WM is available
mkdir -p "$HOME/avatar-tests/run-01"
./run.sh --db "$HOME/avatar-tests/run-01/lthm.sqlite" live

# webots-shadow/worlds/avatar/behaviours, once recording is ready
python3 run_behaviour.py kitchen_to_sofa.toml --log "$HOME/avatar-tests/run-01/truth.csv"
```

The control walks at 0.8 m/s from the kitchen to SOFA_0 and ends seated. It does not include standing up. Keep recording for 30 seconds after arrival. A robot blocking the route can trigger yielding. Mark those intervals as actual stops. Score interrupted missions separately.

Inspect from active_inference/lthm_agent. Replace 1 with the observed encounter ID.

```bash
db="$HOME/avatar-tests/run-01/lthm.sqlite"
./run.sh --db "$db" encounters
./run.sh --db "$db" observations 1
./run.sh --db "$db" surprises
```

## Experiment sequence

Run three repetitions of each feasible condition, then repeat failures with the same route and viewpoint. Change one factor at a time. Use the first run for setup and freeze thresholds before scoring subsequent runs.

| ID | Mission or controlled change | Expected result and diagnostic |
|---|---|---|
| A1 | “Stand still for 30 seconds.” Use front, side and oblique views separately. | One stable track per uninterrupted view. Measure pelvis jitter, label changes and false walking. Check whether missing ankles explain unknowns. |
| A2 | Repeat A1 while Shadow approaches, turns and retreats. | Room-relative pelvis stays fixed. A trajectory correlated with robot motion suggests a transform, timestamp or localization problem. |
| A3 | “Walk to the sofa, stop, then return to the kitchen.” Repeat at two supported speeds. | Speed rises and falls with actual movement. Walking requires alternating foot evidence. Moving is acceptable when gait is obscured. Compare outbound and return errors. |
| A4 | “Sit on the sofa, wait, stand up and wait.” Repeat five times if supported. | Independent knee flexion, stable sitting and standing, correctly ordered lowering and rising. Inspect joint angles and fitted height if the RT height appears frozen. |
| A5 | Repeat the same recorded skeleton input with CalibrateBones enabled and disabled. Reset the worker between conditions. | Shared left/right lengths should reduce held-out joint error when avatar proportions differ from the template. Report ties or regressions. Never evaluate on the initialization frames alone. |
| A6 | Walk behind furniture. Arrange measured short and long losses of sight, below and above the configured 2 s encounter gap. | Short gaps can preserve an encounter if the track survives. Long gaps start another. No fabricated samples during invisibility and no path drawn across the gap. |
| A7 | “Leave the visible area. Come back and sit on the sofa.” Then restart LTHM and repeat. | New sessions remain anonymous. After explicit association, history spans encounters in time order. Retracting a link removes only that segment from the profile. |
| A8 | Start a sofa mission, then interrupt it with “Stop and return to the kitchen.” | Estimated motion follows the executed reversal. No seated episode should appear merely because sitting was originally requested. |
| A9 | Repeat A3 and A4 while Shadow follows at a distance, then briefly occupies the route. | The avatar may yield. Separate the real stop from tracking loss. Compare motion and trajectory errors against stationary-camera trials. |

For A5, replay room-frame BODY_18 joints with matching confidence and timing. Use the same cadence in both conditions. A fit residual against the same detections measures consistency. Claim anatomical accuracy only with independent reference joint positions and an agreed mapping between avatar joints and BODY_18. The controller’s root pose alone cannot supply this reference.

### Memory and correction test

After confirming the avatar’s identity from the experiment log, use a test profile. Substitute actual profile and encounter IDs. Verify anonymity **before** linking.

```bash
./run.sh --db "$db" create "Avatar A"
./run.sh --db "$db" link 1 1
./run.sh --db "$db" link 2 1
./run.sh --db "$db" history 1
./run.sh --db "$db" trajectory 1
./run.sh --db "$db" unlink 2
./run.sh --db "$db" trajectory 1
./run.sh --db "$db" observations 2
```

Encounter 2 should remain inspectable after unlinking. Restart the CLI and confirm the correction persists. A tracker ID is never proof of personal identity. Kitchen and sofa may belong to one DSR room. Use evaluation-only spatial zones for those places.

## Scoring

The behaviour log uses simulation time. LTHM uses host receipt time. Record paired simulation and host timestamps throughout each trial. Interpolate between pairs, split at resets and exclude pauses. Without a verified clock mapping, report event order only. Transform reference positions into the same room frame using an independently measured transform. Establish the avatar-root to pelvis offset before computing position error.

Annotate visible, partially visible and hidden intervals independently of detector success. Score all visible time for coverage, including missed detections. Report fully visible and partially visible intervals separately. Score transitions separately from stable intervals. Use controller state or reviewed video as reference. Keep unknown predictions in the confusion matrix.

| Measure | Proposed initial target |
|---|---|
| Fresh person coverage in unobstructed intervals | At least 90% of visible time |
| Static horizontal pelvis jitter | 95th percentile distance from run median below 0.10 m |
| False walking during stationary intervals | Below 5% of stationary time, including A2 |
| Standing and sitting | At least 85% recall for each fully visible stable posture after a 1 s settling interval |
| Horizontal trajectory error | Median below 0.20 m and 95th percentile below 0.50 m on aligned visible samples |
| Walking speed | Mean absolute error below 0.20 m/s on steady segments |
| Sit and rise | At least four of five transitions in each direction detected within 1.5 s of annotated onset |
| Persistence | Zero invented samples across complete loss of observation, zero automatic identity merges and all confirmed links reversible |

Report the number of trials, eligible seconds, missed events and worst run alongside averages. Separate pose error from jitter. A stable offset can pass the jitter test while failing the trajectory test. A low-confidence unknown is preferable to a false commitment, but reduces coverage or recall.

## Later experiments and prerequisites

| Experiment | Prerequisite | Expected outcome |
|---|---|---|
| Daily routine | Confirmed links across independent days and meaningful time coverage | Room/hour counts reflect observed days. Repeated same-day missions must not inflate habit evidence. |
| Unexpected routine change | Learned baseline and an explicit surprise model | A well-observed deviation should receive higher surprise than the familiar routine. Compare matched visibility. |
| Two people meeting | Two independently controllable avatars and distinct tracks | One co-presence candidate per sustained pair after 3 s in the same room. Run a distant-pair control to expose false social interpretations. |
| Dining or conversation | Suitable seated or gesturing actors, contextual evidence and a VLM integration | A proposed explanation with uncertainty. Co-presence alone cannot establish conversation or dinner. |
| Mission inference | Competing intention hypotheses and a held-out test set | Maintain ambiguity on shared route prefixes and revise after a turn or interruption. Compare predictions with executed steps and the original goal separately. |

The initial world supports a kinematically controlled avatar. It cannot validate balance, force or physical contact. Defer chair sitting, kneeling, crouching and lying until the controller can execute those poses reliably. Automatic re-identification, habit prediction and semantic activity recognition are outside the initial acceptance test.

## Run report

Record one row per trial. Attach the aligned timeline, trajectory overlay, confusion matrix and links to the raw logs.

| Run | Mission | Executed steps | Visibility | Track / encounter IDs | Coverage | Jitter / error | Transition latency | False events | Decision |
|---|---|---|---|---|---|---|---|---|---|
| Pending | | | | | | | | | |

**Decision after the first series.** If the stationary avatar appears to move when Shadow turns, investigate localization and capture-time transforms first. If motion is stable but sitting fails, inspect joint coverage, calibration and fitted residuals. If WM is correct but history is fragmented, inspect frame association and encounter boundaries. Advance to routine and social experiments after the underlying observations and memory corrections are reproducible.

Implementation references include [human recognition](../../../human_concept/RECOGNITION.md) and [LTHM](../../../lthm_agent/README.md). In the sibling webots-shadow checkout see `worlds/avatar/behaviours/README.md` and `worlds/avatar/controllers/human_walker/README.md`.

## Results: tracking a person by turning in place (2026-12-28)

Six trials of the first run (kitchen, sofa, sit 30 s, stand) with the order `track person_0`, against the three parked runs of 2026-12-27. A new database each time. Raw data in `~/avatar-tests/run-01..03` (parked), `track-00..06`, `still-01` and `stop`.

| Measure | Parked (3 runs) | Tracking |
|---|---|---|
| Longest time without the person, at the exit from view | 4.6, 3.8, 3.6 s | none |
| Out of view, from the true positions | 6.6, 5.5, 5.4 s | 0.0, 0.0, 0.0 s (track-04..06) |
| Bearing of the person from the picture's centre, 95th percentile | 52, 49, 51 deg | 7, 6, 6 deg (track-04..06) |
| Encounters in the database | 3, 2, 2 | 1 in every trial |
| Error while walking, median | 0.21 to 0.23 m | 0.22, 0.21, 0.23, 0.25, 0.22, 0.23 m |
| Error while seated, median | 0.22, 0.22, 0.23 m | 0.24, 0.24, 0.24, 0.25, 0.24, 0.24 m |
| Walking speed, mean absolute error | 0.23, 0.18, 0.18 m/s | 0.15, 0.14, 0.15, 0.16, 0.16, 0.16 m/s |
| True movement of the robot's position | 0.000 m | 0.000 m |

With the track on offer and no order, the robot did not move in 60 s.

**What did not go as expected**

- *A person standing still seems to move when the robot turns.* In `still-01` the robot turned between +30 and -30 degrees six times. The 95th percentile distance of the pelvis from its median was 0.31 m; the target is 0.10 m. It is not a fixed delay: the bearing error does not go with the turning speed (slope -0.005 s). It is a wobble of about 1 degree, 0.3 m at 7 m, and it is already there when the raw skeleton is placed with the recorded camera pose, so it enters before `human_concept`. Localisation and the capture time of the picture are the two candidates. Nothing was tuned.
- *Dropouts at 6.7 m.* In track-01..03 the detector lost the person for 0.5, 0.9 and 1.8 s as they started to walk, near the centre of the picture. Run-01 had the same, 1.9 s. The robot held its heading and the encounter did not split.
- *A bad first trial.* In `track-00` the order was given before the recorder wrote its first line, so its position errors are not valid. It had one encounter and no loss of view.
- *A recorder fault.* Until track-03 the recorder read the robot's pose from a cache that is never refreshed without a Qt event loop. The out-of-view, bearing and turning-speed figures of track-00..03 are therefore not valid. Person positions are not affected, nor are the parked runs. Fixed: it asks for the pose at the picture's own time.

**Stopping while the person walks**

| How | The base goes on turning for |
|---|---|
| `stop` through the command file | 0.04 s |
| `human_concept` ended with SIGTERM | 0.16 s |
| "stop" in the chat, after "keep looking at me" in the chat | under 0.2 s (0.00 measured over 0.15 s windows) |

After each stop no affordance was left executing. The chat ran with gemma4:12b, the model of this computer.

**How tracking ends (after the review, in the simulator, raw data in `~/avatar-tests/endings`)**

| End | The affordance stops being executed |
|---|---|
| The time asked for is over ("keep looking at me for 8 seconds") | at 8.0 s |
| `cancel` | 0.3 s after it |
| A move order (`turn 20`) | 0.1 s after it, and the turn is made |
| The person leaves | 3.3 s after they vanished, as `lost`; when they came back the robot stayed still |

Before the review's fixes the first three left the affordance marked as executing. The same session showed a second fault: asked again, the model (gemma4:12b) repeated "I am keeping you in view" and started nothing. The chat no longer gives it a sentence to copy, and a claim of watching with nothing started is corrected.
