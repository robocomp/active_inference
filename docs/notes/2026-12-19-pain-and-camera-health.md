# Pain and camera health: the body as part of the robot's model of itself

Design note, 2026-12-19. Status: idea, nothing built. Scope: Shadow in Webots first, then the real robot.

## 1. The idea in one paragraph

Pain and camera failure are the same kind of problem. Both are facts about the robot's own body that the robot must
infer, not read off a flag. Each becomes a hidden variable in the robot's model of itself, with its own generative
model of what the sensors should report, and is estimated by ordinary inference. No thresholds: intensity and health
are continuous posteriors, and their effects (on planning, on the precision of other channels, on what the robot
reports) follow from where those posteriors enter the existing models.

What separates pain from ordinary surprise is precision. When a door is not where expected, a concept agent updates
its belief and the surprise is gone. When the body is strained, the preferred state ("intact and within limits") is
held so precisely that changing beliefs cannot remove the error. Only acting can. That is the whole definition used
here: pain is a prediction error about the body under a prior preference too precise to be explained away.

## 2. Pain

### 2.1 Signals (what Shadow can measure)

- Commanded against measured velocity of the base: blocked, pushing against something, wheel slip.
- IMU: jolts (contact), tilt (ramp, tipping).
- Contact points: available in Webots now; bumpers or skins on the real robot later.
- Arm joint torque: the Kinova has torque sensors.
- Motor temperature and current, where the drivers expose them.
- Battery is already a node (`battery_V`, `battery_A`, robot_concept). It is the homeostatic counterpart, closer to
  hunger than to pain, and belongs in the same model.

[OPEN] Which of these the real Shadow actually exposes (motor currents, encoders comparable to commands, bumpers)
decides whether the first version runs on the robot or only in Webots.

### 2.2 The model

A body-integrity model, part of the robot's model of itself (inside robot_concept, or its own concept agent). For
each body variable it holds a generative model and a prior preference: a preferred range and a precision. The
precision rises steeply as the variable approaches damage (a heavy-tailed or barrier-shaped prior), so urgency grows
continuously instead of switching on at a cut-off.

It publishes pain to the graph as a quantity with a location and an intensity:

- location: the body frame where it occurs, from the frame tree in ROBOT_GEOMETRY.md ("left side of the base",
  "wrist"). Different locations call for different actions and different explanations.
- intensity: the precision-weighted prediction error.

New attributes are registered type-attributed in cortex (`dsr_attr_name.h`), never through `runtime_checked_*`.

### 2.3 What pain does, at four timescales

1. **Reflex.** Below planning, the primitives back off or stop. This is the one place a hard limit is justified,
   because it is a safety guarantee, not inference, and it is the existing rule that primitives enforce speed and
   force limits. Keep reflex and preference separate: if the planner's learned preference did the safety work, a
   badly learned preference would be a safety bug.
2. **Planning.** Predicted pain enters expected free energy as risk, so policies predicted to hurt are avoided, the
   same way the controller weighs goals against uncertainty now.
3. **Learning.** Pain teaches prediction. Places, objects and actions become associated with predicted pain ("that
   doorframe catches my left side"). Anticipated pain is the robot's fear. It also lowers the confidence of the
   affordance involved, so precision learning slows near it.
4. **The robot's model of what it can do.** Pain that persists after the cause is gone (a damaged wheel, a worn
   joint) lowers the robot's estimate of its own capacities. Sensitisation, kept for a useful reason.

Language: pain is a natural source of why-questions ("why did that hurt here?"), and the robot can report it ("I
bumped my left side on the table leg") or ask for help.

### 2.4 First experiment

An obstacle the range sensors do not see: a glass table, or something low under the field of the downward bpearl
dome. The robot hits it, feels pain at a body location, learns to predict pain at that place, and avoids it on later
passes. Nothing in vision or LiDAR ever explains it, which shows pain carrying information the other senses lack. It
needs only the velocity mismatch and the IMU.

Pass: avoidance on the next pass through the same place, pain localised to the right body frame, no change in
behaviour elsewhere.

## 3. Camera health

### 3.1 What exists today

retina has a stall detector (`retina/src/stream_rate_monitor.h`: a stream is stalled when no new stamp arrives for
`stall_s`) and a publish-hold watchdog when the RGB feed goes stale. That catches a camera that stops sending. It
misses the failures in which frames keep arriving but are wrong:

- frozen: the same image with fresh timestamps (a driver or bridge repeating its last buffer);
- black or saturated;
- lens partly covered (dirt, a hand, a cable);
- mount knocked: the camera works but its extrinsics are wrong;
- late: frames much older than their timestamps.

### 3.2 The model

Each camera (`zed`, `ricoh`) gets a health variable in the robot's model of itself, a posterior over hypotheses:
working, frozen, blind, occluded in a region, moved. Each hypothesis has a generative model of what the frames
should look like given what the robot knows. Detection is model comparison. P(working) multiplies the precision of
that camera's channel for every consumer, so a doubtful camera fades out gradually, the same pattern as the existing
outlier mixtures (e.g. the foreign-mask mixture).

Health lives as an attribute on the sensor node, next to its media descriptor. robot_concept (or the self-model)
owns it, and every consumer reads the same number.

### 3.3 Evidence

- **Ego-motion, the strongest test.** When the base turns, the image must change by an amount predictable from
  odometry and the IMU. No change under motion is overwhelming evidence of a frozen camera. With the robot still,
  the camera cannot be tested, and the posterior should stay uncertain, not drift to "fine".
- **Cross-checks.** ZED depth against the LiDAR on walls separates "fine" from "moved" (self-calibration's territory).
  ZED against Ricoh where their views overlap.
- **What the robot expects to see.** The room model and object memory predict what is in view. If they predict a
  door and two chairs and retina reports nothing for several frames, either the objects are gone or the camera is
  blind. The LiDAR still seeing the door decides which.

### 3.4 The consequence that matters most: P(detect)

The lifecycle contract (CONCEPT_AGENT_LIFECYCLE.md) removes objects on absence weighted by P(detect)
(`common/detectability/detectability.h`, `p_detect(...)`). Today P(detect) is a function of geometry only. If it
does not include the camera's health, a frozen or black camera produces absence evidence everywhere it looks, and
concept agents delete objects that are still there.

Fix: P(detect) = P(camera informative) × P(detect | geometry). A blind camera then produces silence, not absence,
which is "occlusion HOLDS" applied to the sensor itself. This is the first thing to build, because it is the failure
that would corrupt the graph silently.

### 3.5 Active testing

When the camera's health is uncertain and matters for the current plan, a small rotation of the base carries the
most expected information about it. Expected free energy should choose it with no special rule.

### 3.6 Broken camera or lights off?

The first response is the same either way: the camera carries little information, its precision and P(detect)
drop, nothing is deleted. The distinction matters only for what the robot does next, so it can take a few seconds.

- **A dark room still produces noise.** Auto-exposure raises gain and exposure within a second or two, shot and read
  noise grow with gain in a predictable way, and there is almost always residual light (window, doorway, standby
  LEDs, a screen). A dead camera or broken pipeline typically gives exact digital zeros or a constant value with zero
  frame-to-frame variance. Noise is evidence that the sensor is alive. [OPEN] robot_concept does not publish ZED
  exposure or gain today, the ZED SDK provides them.
- **Lights off has one cause for every camera.** Give each room an illumination variable in the world model (owned
  by room_concept or a small lighting model) alongside the health variable per camera. ZED and Ricoh going dark
  together is explained by one room-level change; two independent failures at the same moment would be a
  coincidence. One camera dark while the other sees a lit scene points at that camera. The Ricoh's 360° view usually
  sees a doorway or a window: if that region stays lit while this room goes dark, the camera works.
- **Time course.** Lights off is a step followed by partial recovery as auto-exposure adapts. Failures are abrupt and
  permanent, or come with stuck counters or repeated buffers (the frozen test catches those).
- **Ego-motion in the dark.** A dim image amplified by high gain still has faint structure that moves with the base,
  as odometry predicts, once a few frames are averaged. Pure zeros do not move.
- **Active tests and context.** Turn toward the doorway or a window, drive into the lit neighbouring room (a working
  camera recovers at once), or switch on the robot's own light if it has one. Context raises the prior on lights
  off: a person seen near the switch a moment before, evening, a smart-home light state. The LiDAR is unaffected in
  both cases, so it does not discriminate, but it keeps the room model's predictions alive.

The two outcomes lead to different actions. Lights off is a change in the world: the room's state is updated, the
robot may ask a person to turn the light on, nothing is wrong with the robot. Camera broken is a body fault: the
model of what the robot can do is updated, the plan changes (rely on the LiDAR, drive slower), and the robot reports
it ("my front camera has failed"). Here camera health joins pain in the same integrity model.

### 3.7 Experiments (Webots)

Inject each failure into the media stream: freeze the buffer, zero it, mask a region, rotate the extrinsics a few
degrees, delay the frames. Separately, switch the scene's lights off.

Pass:
1. no object is removed while a camera is bad (write this test first);
2. P(working) falls within one short drive for frozen and black;
3. lights off and black frames are told apart within one short turn;
4. a moved camera is attributed to extrinsics (self-calibration), not to failure.

## 4. Order of work

1. P(detect) × P(camera informative), with the no-deletion test (3.4, 3.7.1).
2. Camera health posterior with the ego-motion and noise evidence; publish on the sensor node.
3. Room illumination variable and the lights-off experiment.
4. Body-integrity model with velocity mismatch and IMU; the invisible-obstacle experiment.
5. Pain in expected free energy and in the capacity model.

## 5. Wording

In anything published, call it nociception and allostasis. The design is about function, and "pain" draws reviewers
into whether the robot experiences anything.
