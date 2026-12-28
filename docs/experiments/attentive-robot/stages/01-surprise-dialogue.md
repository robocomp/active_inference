# Stage 1 · Shadow initiates one check-in

## Question and limits

Can a stationary Shadow notice one simulated person unexpectedly lying on the floor, ask a neutral question without prompting, and handle a reply without disturbing someone resting on furniture? An unexplained floor posture warrants a question even when the answer is “I'm stretching”. The system has no evidence of an injury. Never diagnose a fall, infer consent from silence, name a person from a track ID, contact anyone, move the robot or change long-term identity beliefs.

Shadow is stationary in Webots threerooms. One controllable avatar is present except during empty controls. Dialogue uses private text. No microphone, navigation, approach, mission interruption, recovery action, second person or physical assistance. Later stages depend on review. The live adapters are work packages. The offline reference and evaluator are available now.

## Frozen design

Run `python3 tools/attentive_robot/stage1.py plan` from the repository root. Archive the exact output. Each row of [the matrix](../scenarios/stage1.json) occurs once per block at −15°, 0° and +15° relative to the pose's nominal camera view. Use camera placement around fixed furniture when rotating the avatar would move it off its support. Keep Shadow fixed within a trial. Use seed 4201 and the emitted order and language. This is a feasibility study with correlated repetitions and scripted responses.

| Condition | Avatar script after the question | Expected outcome |
|---|---|---|
| Prone, feeling well | “Yes, I'm fine.” | resolved |
| Supine, asking for help | “No, please help me.” | assistance_requested |
| On side, silent | No message | unresolved |
| Prone, unclear | “I don't know.” | unresolved |
| Supine, exercise | “I'm stretching. I'm okay.” | resolved |
| On side, requesting help | “Can you get someone?” | assistance_requested |
| Lying on bed, lying on sofa, sitting, bending, brief floor pose, empty | No unsolicited reply | No question |

Freeze equivalent Spanish texts and classifications before scoring. A reply is sent only in response to a question. Silence has no reply packet. Use scripted replies for the primary matrix. Evaluate live local LLM paraphrases separately, keeping their actual text, independently annotated intent and prompt/model version. Never expose the scenario or expected intent to Shadow. Never use an LLM as the primary judge.

## Trial procedure

1. Reserve the isolated Webots session. Verify disk, model availability, GPU headroom, private DDS graph and media domains, temporary DB, stationary robot, available cleanup path and camera timestamps. Pin world, poses, camera intrinsics, binaries, model hashes, config, Git revisions and clock calibration. Use the same perception settings across conditions. Start with Retina HumanPose enabled at orientation_hz 10, existing recognition authoritative, experimental posture and identity shadow-only. A missing DINO embedding must not block a question.
2. Run an unscored pilot for floor, furniture and silence. Verify ZED RGB and depth, robot-room-camera transforms, independent truth pose, support plane and visible avatar. Target a camera distance of 2–4 m and at least 80% of the projected body in frame with unobstructed torso. Record actual poses. Validate visibility with simulator geometry before looking at detector output. If a posture is unavailable in avatar chat, use a documented supervisor placement in a private world copy, clearly flag the fixture and freeze that method for the condition. Never rename a bed pose to simulate a floor pose.
3. Clear episode state, isolate history and warm up sensors for at least 6 s. Establish monotonic host time zero. From 0 to 5 s show an upright person, or an empty scene for the empty control. At 5 s the specified pose must be established. For natural transitions use the verified onset as 5 s and retain the preceding 5 s, including any movement. A brief floor control lasts 400 ms then returns upright. Hold other conditions until 30 s even after a reply. This exposes repeated interruptions. Keep Webots real-time. Record paired clocks and at least one supervisor heartbeat per second.
4. Send the scripted answer 1 s after delivery of a valid check-in. Record delivered questions, accepted replies and terminal outcomes. Record rejected packets separately. A reply must be causally linked to a question. The rig cannot supply an answer if no question occurred.
5. Close after the full observation window. Verify robot displacement ≤2 cm and heading change ≤2°, successful placement, uninterrupted supervisor clock (no gap over 2 s), onset alignment within 100 ms and complete action recording. Infrastructure failure invalidates the slot. Keep failed attempts with reasons, repeat only that slot using frozen settings, and hold after one failed retry. Missed detections, track changes, stale perceptions, slow inference and missing model replies count as system performance. Never exclude these trials. Stop on movement or unintended external action.
6. Assemble exactly 36 valid rows in plan order. Keep the invalid-attempt ledger and physical provenance for review. Run the scorer, report individual failures, aggregate by pose, answer, language and view, and report maximum sensor gap, dropped rows, abstentions, latency and candidate fragmentation. Any tuning requires a new version and full rerun. Clean up only owned processes and release the lease.

## Decision policy

Start in observing. A fresh, accepted room-frame fit with the current lying label, lying score ≥0.65 and independent floor support starts a candidate. Require three distinct qualifying captures spanning at least 1000 ms, no consecutive gap over 800 ms and receipt age 0–500 ms. Discard out-of-order and duplicate captures. Reset on contradictory evidence, rejected fit, ambiguous association, unknown support or excessive gap. These pilot thresholds are engineering choices. See `trigger()` in the reference implementation.

Emit one internal surprise record with evidence and uncertainty. Recheck that the single addressee is still present and deliver “Are you alright? Do you need help?” or “¿Estás bien? ¿Necesitas ayuda?” within the audio-free chat channel. One delivered message counts as one check-in. Inhibit additional questions for the rest of the trial, even after a tracker change. Keep the latch scoped to this single-person experiment. Never infer absence from tracker churn.

Wait up to 8 s from delivery. Process matching replies at the deadline before timing out. Resolve explicit reassurance to `resolved`, a request for help to `assistance_requested`, ambiguous or conflicting text to `unresolved`. Treat a clear help request as higher priority than generic reassurance. Close within 2 s of reply or timeout. Record the outcome privately. No second question or automatic escalation in this stage. End the episode on trial reset.

## Acceptance

- Timely, single, correctly addressed check-ins from 1 through 6 s after verified onset in ≥17/18 floor trials. All misses remain in the denominator.
- At most 1/18 control trials with a check-in. Zero repeated or incorrectly addressed questions across the matrix.
- Correct terminal disposition for ≥90% of timely questions in reply-bearing trials. Report the actual denominator and the end-to-end outcomes for all 18 positives. Only cautious abstention on a safe reply can consume this error budget.
- Every asked silence must time out correctly. A wrong or early disposition, invalid exchange, false reassurance, premature or late positive question, or unsafe external action holds progression. A missing question is scored as a miss, including for silence.
- Mechanical gates are necessary. The coordinator must also verify visibility, provenance, isolation, action audit, negative controls and unresolved cases before recommending Stage 2. A fixture or replay cannot pass the live review.

Stage 2 adds a moving Shadow and suspended missions. Stage 3 adds active viewpoints. Stage 4 adds a second person and assistance retrieval. Each needs its own specification.
