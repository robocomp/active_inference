# Stage 1 interface contract · v1

All proposed messages below belong to private experiment adapters. Existing WM schemas, robot command files and production memory are unchanged. UTF-8 JSON, integer milliseconds, metres, room +Z up. Use a fresh private directory and opaque session and trial tokens. Keep the mapping to plan IDs in the rig and scorer only. No raw skeletons, faces or chat transcripts in worker briefs.

## Read-only perception

[HumanSceneGraph](../../../human_concept/src/human_scene_graph.cpp) publishes human_posture, human_motion, human_speed_mps, human_posture_scores, model_generation and optional human_track_state, human_here_p and human_track_stamp_ms. The latter stamp is host publication time. It cannot certify fresh camera evidence. Read [posture capture](../../../human_concept/POSTURE_VALIDATOR.md) for the diagnostic source. Use stamp, node as a string, tracker, current, current_scores[2] (lying), fit_rejected, room_coordinates, dropped and pose. Validate score ordering against recognition.cpp at the pinned revision. Shadow tags, confidence and identity are diagnostic. Missing detections create no archive row. Deduplicate by capture stamp within the associated encounter. Retain the identity mapping privately.

Normalize the host epoch capture stamp into trial monotonic time via paired samples. Log simulator, host epoch and monotonic times at start, every second and at transitions. Interpolate between pairs. Reject discontinuities over 100 ms. Preserve negative relative captures only for warm-up. Never treat receipt time as a new image. A sample for the reference trigger looks like this.

```json
{"capture_ms":5300,"received_ms":5380,"usable":true,"support":"floor","label":"lying","score":0.84}
```

Usable requires a fresh accepted fit in room coordinates, one associated person and finite score in [0,1]. Estimate torso height from the median Z of valid shoulder and hip joints (at least three, with a shoulder and hip represented). Verify joint units and room transform. Require an estimated room floor with uncertainty ≤0.10 m. Mark furniture if torso XY projects into an observed bed or sofa footprint and torso height lies from 0 to 0.40 m above its support plane. Mark floor only with observed clear floor under the torso and torso height from 0 to 0.35 m above that plane. Use unknown for ambiguity, overlap, missing geometry or insufficient evidence. Record the evidence source. A missing furniture node alone cannot establish clear floor. The rig's placement, truth pose, script and room labels never enter this decision.

## Transport and artifacts

Use [the existing trial wrapper](../../../tools/avatar_memory/run_trial.sh) as a reference only. The sibling webots-shadow/worlds/avatar/behaviours directory contains avatar_chat.py and run_behaviour.py for directing avatar motion. Its chat is a motor interface. The proposed conversational adapter is separate. Never feed an avatar response to a mission parser. Route only private text to the simulator. The avatar can see its own role and the question, never Shadow's hidden state.

Each trial stores private truth.jsonl (pose, support, visibility, heartbeat, clock pairs), observations.jsonl, actions.jsonl, rejects.jsonl and metadata.json (versions, calibration, placement, mode, invalidation and cleanup). Session manifest binds paths and content hashes to the plan and attempts. Include actual language, question and response text for the local reviewer. Emit a distinct random nonce per question. Match session, trial, addressee and nonce. Reject repeats, stale and unsolicited input. Log any duplicate delivered output as a real question.

The evaluator joins delivered actions with truth after collection. Map the verified intended avatar to A, any other or uncertain recipient to a different token. A controller delivery receipt establishes the recipient. Use independently annotated response intent for reply.value, never the policy's classification. Only canonical delivered neutral questions may use check_in. Retain the original utterances for audit.

```json
{"id":"prone_ok-0","valid":true,"end_ms":30000,"events":[
  {"kind":"ask","ms":6500,"target":"A","nonce":"q1","value":"check_in"},
  {"kind":"reply","ms":7500,"target":"A","nonce":"q1","value":"safe"},
  {"kind":"close","ms":8000,"target":"A","nonce":"q1","value":"resolved"}
]}
```

Use the emitted plan order. Each trial has a complete ordered events array, empty when quiet. A silent trial has no reply. A missing accepted packet despite scripted delivery is a dialogue failure. Preserve failed attempts separately. The bundle contains mode (fixture or live), plan_sha256 and trials. The hash identifies the canonical ordered trial list. Archive the exact protocol revision separately. The scorer checks outcomes, timing and bundle shape. It cannot attest that a producer actually ran Webots, used fresh evidence or delivered messages. Audit these from original artifacts before acceptance.
