# Shadow in the three-room apartment · 29 December 2026

## What we tested

Could a stationary Shadow recognize a person lying on the floor, distinguish furniture support and ask one private question? This follows the [fixed-camera pilot](2026-12-29-live-pilot.md). These are unscored diagnostics. The [Stage 1 protocol](../stages/01-surprise-dialogue.md) requires independent geometric visibility checks before scoring. We inspected ZED images and supervisor positions here, without certifying projected visibility or contact.

A private copy of `threerooms-piso-living-person-sofa-view.wbt` used Shadow, the Webots DDS bridge, robot_concept, room_concept, LTSM, Retina, bed_concept, sofa_concept, human_concept and LTHM. ZED supplied 1280 × 720 RGB and depth. The current posture estimator drove decisions. A separate depth tap used timed camera transforms, masks and furniture hypotheses. The test ran on Webots port 15593 and domains 92–95. No navigation or outside assistance was requested.

The supervisor moved one standing avatar to a fixture at about 5 s during a 30 s wall-clock session. Floor and sofa placements used rigid transforms. The bedroom fixture used the final articulated human_walker lying pose. These transitions do not simulate falling. Only the private scripted responder received the scenario. The supervisor recorded truth separately. A question required at least three qualifying captures spanning one second, with no gap over 800 ms. The observer required recent clear floor under the torso and rejected ambiguous associations.

## Living room

Shadow started at (−1.10, 3.55) m with yaw 2.72 rad for floor trials and (−1.05, 1.65) m with yaw 1.50 rad for sofa trials. Counts below describe each session, including standing. Multiple fits can share a timestamp.

| Run | Geometry snapshots | Raw lying fits / all fits | Qualifying observations | Questions |
|---|---:|---:|---:|---:|
| a2/floor1, supine, recalled room | 142 | 406 / 456 | 0 | 0 |
| a3/sofa1 | 115 | 0 / 68 | 0 | 0 |
| a3/sofa2 | 115 | 0 / 69 | 0 | 0 |
| a7/floor1, supine, room estimation with saved history | 147 | 507 / 559 | 1 | 0 |
| a7/side1, side, same session | 147 | 147 / 203 | 0 | 0 |
| a9/floor1, supine, empty initial history | 146 | 469 / 525 | 1 | 0 |
| a9/side1, side, same session | 149 | 128 / 181 | 1 | 0 |

Empty initial history did not resolve the problem. The camera estimate in a9/floor1 spanned 3.91 × 6.55 m with 111 resets, followed by 99 resets in a9/side1. Across all eight sessions including the bedroom, supervisor displacement stayed below 0.5 mm, yaw changes below 0.01° and the largest gap between truth samples was 457 ms.

### What blocked the question

In a2 the supine avatar produced 406 lying fits over 262 stamps. 144 stamps had two lying fits. The observer marked 154 lying observations ambiguous, 102 lacked observed clear floor and five overlapped furniture. The session log contains 103 localization swaps across startup and testing. This first run used a 48 ms sensor period. Later runs used 32 ms and a single DDS LiDAR source. Several settings changed, so comparisons are diagnostic.

In a7/floor1 the estimated camera position spanned 10.74 m along one axis and 10.60 m along the other. The producer reset spatial evidence 134 times between the first and last of 147 snapshots. The single avatar yielded 317 distinct lying timestamps, 190 with two lying fits. Of the 315 lying observations the observer emitted, only two had floor support, one of them ambiguous. The side trial had 124 resets in 147 snapshots. Side placement was close to the sofa and contact was uncertain.

### Sofa and ceiling

In a2, 67 sofa entries in the geometry stream placed the support at 3.01 m. The floor and ceiling project onto the same furniture footprint. The [producer](../../../../tools/attentive_robot/geometry/producer.py) now considers points below the camera when voting for a level support surface. The [regression test](../../../../tools/attentive_robot/geometry/test_geometry.py) returned 3.00 m with the old implementation in a scene with only ceiling returns over the footprint. The corrected code abstains there and recovers a 45 cm surface when present.

With the change, a3 repeatedly produced a sofa estimate of 45–46 cm. A second hypothesis sometimes yielded 71 cm. The filter cannot distinguish a seat from every other surface below camera height. Both sessions produced standing fits only and no confirmed lying person on a sofa. The images alone cannot establish that context suppressed a question.

### Bedroom

Starting at (−2.89, 11.65) m with yaw 1.25 rad, the private memory posted room_2. The [startup recall implementation](../../../../room_concept/src/specificworker.cpp#L464) accepts only room_1. In a8/bed1 we used online estimation and empty private LTSM history. The camera was initially stable. During the session the producer reset spatial evidence 117 times across 133 snapshots. The bed agent initially held births pending a usable room outline, later released them, and no bed support reached the observer. Retina repeatedly reported depth on six of eighteen joints. All 292 observations had missing torso evidence and an unknown posture. No question was sent.

## Decision

Hold the 36-trial matrix. No floor session sustained enough evidence to ask. Consequently the help reply and silence timeout remain untested here. The furniture trials cannot demonstrate successful suppression. Keep the existing thresholds for the next pilot.

1. Replay stationary scans through room_concept and identify why the published camera transform changes. Compare a short robot-relative support history propagated with measured motion against the current room coordinates. Retain the five-second freshness limit and invalidate on uncertain motion.
2. Trace the paired lying fits back to source detections and tracks. Check whether overlapping orientation detections or persisting hypotheses explain them before merging anything. Include a genuine two-person control.
3. Validate room outline, furniture footprint and height, avatar contact and torso depth together before treating a quiet control as informative. Repeat the floor, furniture and silent cases with independent visibility checks.

## Records

Local logs and images are in `~/avatar-tests/apartment-hri-ofe9p7/<run>/<trial>/`. Each folder includes `zed_rgb.jpg`, `truth.jsonl`, `geometry.jsonl`, `readings.jsonl`, `observations.jsonl`, `clock.jsonl` and `pilot.json`. Run directories contain the agent logs. The private root contains the launcher, fixture, and diagnostic scripts. From that directory run `python3 summary` for counts and `python3 stats a7/floor1 a8/bed1 a9/floor1` for camera ranges and changes in the cumulative transform reset counter. These logs stay local.

Excluded startup and placement checks include a1 (startup), a3/sofa3 (intersecting pose), a4 (tilted robot), a5 (unsupported bedroom recall) and a6 (no stable room before stopping). All 109 offline tests passed, including the native depth tap and the ceiling regression.
