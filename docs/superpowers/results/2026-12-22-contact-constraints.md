# Walls and neighbours as constraints in the one-shot joint solve: result (2026-12-22)

Spec: `specs/2026-12-22-contact-constraints-joint-solve-design.md` + amendment (neighbours as unknowns with their own covariance).
Code: 942b7c99 (replay `--constraints`, runner, scorer), S2 harness 4a733d9d. 156 solves, all exit 0; one scoring
(`2026-12-22-contact-constraints.score.txt`). Constraints off reproduces the gate's row byte for byte.

## Verdict by the rule: FAIL (wall contact and neighbours do not go into the attended-look solve)
| rule | result |
|---|---|
| R-S1: A1 front, 20 synthetic sofas against a wall, ≥ 19/20 within 2 cm / 2° | **0/20** FAIL (A0 front 1/20) |
| R-W: A1 front, 8 Webots wall scenes, R2 < 1 per class, R3 ≥ 7/8 | R2 sofa 2.42, armchair 2.89; R3 w 8, d 0, c 2: FAIL |
| R-S2: A2 front, 20 sofas with nightstands, ≥ 19/20 | **0/20** FAIL |
| R-free: walls must not move free objects | 28/28 within A0's sd, none attached: PASS |
| A2s (reported): truth inside 2 sd with a neighbour 5 cm wrong | 10/20 (A2 with honest neighbours: 12/20) |

What the walls did, frontal look (median |error|): synthetic depth 15.0 → 6.0 cm, cx 3.3 → 1.9 cm, truth inside 2 sd 4 → 13 of 20.
Webots: depth 18.6 → 18.2 cm, nothing. All looks: no change (the data already see depth). Yaw: median 0.5°, inside 2·gap/w.

## Why (analysis after scoring, reported, not ruled)
**The data pull the box shallow, and the attachment is too weak by design to stop it.**
- At the solution the box's back face stops short of the wall: synthetic +1 to +23 cm (5 to 23 cm in 17 of 20), Webots by
  16 to 22 cm in all 8, with the depth error the same size and sign (box too shallow).
- The WF1 attachment is bounded: −log of the {against a wall, free} mixture saturates at about 4.35 nats (its free branch). This is
  deliberate (RC1 B.2: an attachment must not be able to buy a large error). Where the back is short by more than about 10 cm, the
  free branch wins (r ≈ 0): in all 8 Webots scenes and 3 synthetic ones. Where the data allow it (gap ≤ 6 cm), it attaches (r ≈ 0.9)
  and depth comes within 1–5 cm.
- Containment is one-sided: it only stops the box crossing the wall, and the box never reaches it.
- So the frontal data energy is not flat in depth, as an unseen back face should make it. It prefers a shallow box by more than 4
  nats. That is the bias already on record: the LiDAR beam term pins depth through the card's fixed seat/back split, and the camera
  SDF term pulls inward (gate arm (a); `LIKELIHOOD.md` §3.2). A wall cannot correct a depth the data claim to know.
- This case was not among the pre-written readings (A1 fixes neither S1 nor W).

**Neighbours:** lateral position and width were already 1–2 cm and 0.3 cm from the front, so a bound on the side adds nothing.
With a neighbour 5 cm wrong and its σ saying so, the truth stays inside 2 sd in 10 of 20 (12 with honest neighbours): the covariance
softens the harm but the test cannot show a gain.

**Free objects:** untouched (R-free PASS), so the bounded mixture does what it was built for.

## What it says
- Walls and neighbours are the right information for the faces the robot does not see. But they can only enter once the data
  energy is honest about not seeing them: a hidden back face must leave depth flat, not biased.
- That points to the likelihood, not to the constraints: the per-ray LiDAR term and the SDF camera term, against the designed faces
  form with its "hidden face = no information" branch (`LIKELIHOOD.md` §3.1–3.2; `Model.FaceObservations` and
  `Model.LidarFaceObservations` exist behind flags and have never been tried in the joint solve).
- Run time: median 77 s frontal, 19 min all looks.
