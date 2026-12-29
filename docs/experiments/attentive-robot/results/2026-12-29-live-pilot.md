# Stage 1 fixed-camera Webots pilot · 2026-12-29

## Scope

This unscored pilot tested whether direct floor observations and a sustained lying estimate can cause a private check-in. The sender supplied 640 × 384 RGB and range data to Retina. A native depth tap in the disposable DSR graph estimated observed floor. The current human_concept recognizer supplied fitted poses. LTHM ran alongside them. The experimental session used the same observation and episode code as replay. Only a fresh surprise could deliver the question. A scripted responder saw its role and the question. No robot mission was issued.

The world was a fixed-camera test room with a stationary transform, one rigid avatar moved from an upright pose to a test pose at 5 s, and a raised box for the negative control. The platform was present before the avatar moved. No bed or sofa agent was running. This setup cannot establish semantic furniture recognition, autonomous navigation, conversational competence with people or safety.

## Results

The first set published every 25 ms for about 25.5 s after warm-up. The second published every other frame for about 30 s. The runs used identical Retina configuration including the 10 Hz auxiliary pose detector. Trial order, startup time and machine load varied. The second set ran alongside an independent apartment instance. Treat the comparison as diagnostic.

| Stream | Condition | Longest Retina gap | First question after pose | Outcome |
|---|---|---:|---:|---|
| 40 Hz | Face up | 2025 ms | 1632 ms | Assistance requested |
| 40 Hz | Raised platform | 3449 ms | None | Quiet |
| 40 Hz | On side | 5074 ms | None | Miss |
| 40 Hz | Face down | 6751 ms | None | Miss |
| 20 Hz | On side | 701 ms | 1549 ms | Unresolved after 8 s of silence |
| 20 Hz | Face down | 750 ms | 1495 ms | Resolved after reassurance |
| 20 Hz | Raised platform | 450 ms | None | Quiet |
| 20 Hz | Face up | 649 ms | 1626 ms | Assistance requested |

No repeated question was delivered. In the 20 Hz platform trial the observer classified 152 readings as lying with unknown support. Clear floor was never established there. Silence on the platform therefore demonstrates conservative abstention only.

The two 40 Hz misses had one and zero qualifying readings respectively. The 20 Hz repeats had 19 and 29. A five-second floor cache and 800 ms maximum inter-observation gap make long processing gaps important. An input rate of 20 Hz still yielded only about eight recorded Retina frames per second. Repeat paired trials before attributing the difference to the input rate alone. Retain the current confidence and expiry thresholds for the next pilot.

## Reproduction and decision

See the [session instructions](../../../../tools/attentive_robot/session/README.md). Local logs are under `~/avatar-tests/attentive-x8NoL7`. Runs p1–p4 are the original pilots and q1–q4 are the second set, numbered by scene. The audit joins supervisor timestamps after collection and verifies the delivered actions against the episode evidence. Neither set is eligible for the live matrix.

All 108 offline tests passed including three session tests. The 36-case fixture uses a fake supervisor and synthetic geometry and posture measurements. It checks interaction logic, including misaddressed questions and missed detections. No actuator command or external assistance was sent.

**Hold Stage 2.** Next run an apartment pilot with confirmed bed and sofa support, the real robot pose source, validated visibility and a private supervisor for unsupported avatar poses. Include a person already on the floor when first seen. The current policy needs previously observed clear floor under the person and can abstain indefinitely in that case.
