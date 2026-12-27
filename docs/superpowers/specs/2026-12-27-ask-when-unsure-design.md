# Ask when unsure: the robot asks the developer to confirm an unstable object

Status: APPROVED by the owner 2026-12-27, with the armchair agent. Owner, 2026-12-27: in the frozen version "it is more important to know what it does not know
than to fix everything"; take the confirmation, tighten the belief, and ask again until all parameters are confirmed.
Ruling the same day: a confirmation is STRONG EVIDENCE, not a lock (option A).

## Intent

An object whose belief keeps changing is recognised as uncertain, and the person is asked about it, one parameter at a
time. The answer enters the belief as evidence and stays. The engine's likelihood is not changed.

## Why the object's history, not its sigma

The worst beliefs are often the most confident (2026-12-14-instability design). The history does separate them. acceptA1,
births of the same agent on one real object within one room:

    ARMCHAIR_0   42      SOFA_0   20      phantoms, all of one agent in one room   5
    CHAIR_1       2      TOILET_1  2      the other 11 objects        1

72 of the 84 births on the armchair and the sofa were merged back at once: the held object did not explain what was
seen, so another was proposed. Each proposal carries its own size and pose.

Two signals are needed (acceptA1 track logs, width, p90 - p10 over the object's life against its own sigma):

    wandering:         TABLE_ROUND 0.78 m (sigma 0.035)   ARMCHAIR_0 0.61 (0.065)   SOFA_0 0.50 (0.073)
    steady and WRONG:  ARMCHAIR_0 held at 1.83, 1.89 and 2.00 m with spread <= 0.04; the real width is 1.05

Wandering finds the first group. Only the repeated births find the second. The engine's own noise scale (lambda_hat) finds
neither: 0.45-0.64 on the armchair, 0.2-0.8 on stable objects. A spread of the PROPOSALS was considered and dropped: a newborn starts at the
class prior, so its size mostly repeats the prior.

## Design

1. **Uncertainty per parameter** (existence, class, size, pose), kept by the owner agent for each object:
   - size and pose: the belief's covariance plus the variance of its own past estimates (how far it has wandered while the
     object stood still).
   - class: the class factor's probability. It is weak when no agent holds the right class (today, the armchair).
     A birth that is merged back is evidence that the held object does not explain what is seen: it counts against the
     class and size held, once per look.
   - existence: the occupancy probability, with removals followed by a birth at the same place counted as evidence
     that the removal was wrong.
2. **Which question.** The one with the largest expected drop in entropy per unit cost of asking, compared with the value of
   a look: if a near, still look would settle it, the robot looks first. Asked only with the object in view and the robot
   at rest. One open question at a time. "I don't know" is an answer: that question waits for new evidence.
3. **How it is asked.** By language_agent, with the camera image and the model drawn on it:

       "I keep changing my mind about this one. Is it a sofa?"      -> yes / no, it is an armchair
       "Is it about 90 cm wide?"                                    -> yes / no, about 75 cm
       "Is the drawing in the right place?"                         -> yes / no

   A "no" on the pose does not move the object: it widens the pose and makes the robot look again.
4. **What an answer does.** It uses the existing claim path (chat -> `chat_intention` -> LTOM -> `ltom_report_*`), extended
   with `is_a`, `is_not`, `exists`, `size`, `pose_ok`. The owner agent folds it in once, as an observation:
   - existence and class: log-odds from the speaker's reliability;
   - size: a Gaussian at the stated value, its sigma the rounding of the question;
   - pose_ok: a Gaussian at the pose that was drawn, its sigma the smallest offset visible in the drawing.
   A confirmed parameter does not decay and is not re-estimated frame by frame.
5. **When the camera disagrees later (option A).** Masks do not move a confirmed value. Their disagreement accumulates
   separately as evidence for "it has changed", counted once per standpoint and not per frame. When that makes the question
   worth asking again, the robot asks: "You told me this was an armchair 90 cm wide. Has it changed?"
   A move is not a contradiction: the pose follows the existing `moved` path; class and size stay confirmed.
6. **Memory.** LTOM keeps the confirmations with the object and returns them at recall, so they survive a restart.

## Decisions

- **Developer trust: 99 %** (owner, 2026-12-27). Confirmations made on a drawing are their own family of reports, starting at
  Beta(99, 1), 4.6 nats, and still learned from outcomes. The Beta(4, 1) of ordinary reports is unchanged.

- **An armchair agent** (approved by the owner, 2026-12-27). It is the shared countable program with its own manifest,
  id and size prior, not new code. Two facts shape it: in acceptA1 the 389 detections held as the armchair were all labelled
  "sofa", so an agent that listens only to "armchair" would have received none of them; and between agents the object born
  first keeps the space, so the wrong sofa would block the armchair. The confirmation settles both. "No, it is an armchair":
  - `is_not(sofa)` retires the sofa agent's object by its own class evidence;
  - `is_a(armchair)` makes the armchair agent accept "sofa" masks AT THAT PLACE, and only there;
  - the armchair is born by its tracker at the next sighting, as every object is.
  Unconfirmed, the armchair agent takes only masks labelled "armchair".

## Not included

Tuning the sofa likelihood, retina's top-3 classes, confirming doors or rooms.

## Steps and tests

1. Uncertainty from history, sofa agent only, logged, no questions. On acceptA1 the armchair and the sofa rank first; objects
   with one birth per room rank last.
2. Answers folded in, tested by replay with scripted answers. After confirmation: no births on that object, no class flips,
   size held. A wrong answer is questioned again once the robot has seen the object from several standpoints.
3. The armchair agent: manifest, size prior with its source, and the hand-over sofa -> armchair after a scripted answer.
4. The question in the chat, live with the owner answering.
5. Restart: the confirmations are recalled and not asked again.
Then the same code for the other countable agents, by configuration.

New graph attributes need a cortex reinstall by the owner; step 1 needs none.
