# Stability of the represented world on four live tours (2026-12-24)

The owner's goal, set on 12-24: the robot is not a cartographer. The represented world must stay still while the robot moves;
accuracy is needed only when interacting.

The scorer is `room_concept/estimation_scripts/crossing/tour_stability_score.py`, in the main checkout and uncommitted like the other
tour scripts. Its definitions are in its docstring and were fixed before the four tours were scored. Three bugs in the scorer were found
on tourEQ, by checks that do not look at errors against the truth, and fixed before the four-tour run:
- the removal-line pattern missed one form;
- GT tables with no pose were taken as matches;
- room ids lost precision as floats, and the robot pose was differenced row to row instead of over a window.

The robot's forward axis (robot_yaw + π/2) was read from the data: measured objects sit at +30..+150° of robot_yaw.

The tours (same route; tourEN stopped after 2 of 3 legs):

| Tour | Arm |
|---|---|
| tourEN | A |
| tourEO | B |
| tourEP | A, repeat |
| tourEQ | B, repeat |

A = the old config. B = faces off and complement off, now the live default.

## Totals

| | EN (A) | EO (B) | EP (A) | EQ (B) |
|---|---|---|---|---|
| real objects represented | 13 | 15 | 15 | 15 |
| node births on real objects | 42 | 85 | 74 | 79 |
| of which extra (beyond one per object) | 29 | 70 | 59 | 64 |
| of which the armchair born as "sofa" | 5 | 15 | 22 | 18 |
| real-object nodes removed | 30 | 67 | 55 | 62 |
| removed, then the same object re-born | 29 | 63 | 52 | 58 |
| median gap removal → re-birth | 0.8 s | 0.8 s | 0.7 s | 0.7 s |
| median node life | 14.2 s | 5.0 s | 5.4 s | 5.5 s |
| yaw flips (one step > π/4) | 8 | 1 | 5 | 1 |
| centre drift while the robot moves (sum, cm) | 1011 | 595 | 707 | 377 |
| size drift while the robot moves (sum, cm) | 1465 | 837 | 1561 | 639 |
| interaction views (still, ≤ 2 m, ±30°) | 52 | 5 | 26 | 8 |

## Births per real object

| | EN | EO | EP | EQ |
|---|---|---|---|---|
| CHAIR_0..5 | 2 1 5 3 2 0 | 6 8 10 6 3 4 | 4 3 7 4 7 2 | 3 9 8 6 2 8 |
| TABLE_ROUND | 2 | 3 | 5 | 4 |
| FRIDGE_0 | 1 | 2 | 3 | 2 |
| HOOD_0 | 2 | 2 | 2 | 2 |
| NIGHTSTAND_L / R | 4 / 7 | 1 / 1 | 1 / 1 | 1 / 1 |
| BED_1 | 5 | 1 | 3 | 1 |
| TOILET_1 | 0 | 5 | 4 | 3 |
| SOFA_0 | 3 | 18 | 6 | 11 |
| ARMCHAIR_0 (all as "sofa") | 5 | 15 | 22 | 18 |

## What it shows

1. **The main instability is identity churn, not pose noise.** Almost every extra birth is the same object removed and re-born a moment
   later: the median gap is 0.7–0.8 s in all four tours, and the median node lives about 5 s.
   - This is the "sofa and armchair keep appearing and disappearing while the robot is static" that the owner saw on 12-20, measured.
   - The cause is the removal, not the association. The removing lines are the class agents' existence decision
     ("P(exists) (occupancy × class) × in-room < 1/2") and the countable `[existence] removing`. The next frame's detection then has no
     node to match and births a new one, often reusing the old name by RESURRECT.
2. **The churn is the same in both arms.**
   - B removes it for the bed and the nightstands (one node each in both B tours; 3–7 in A).
   - It does not remove it for the chairs, the toilet, the round table, the sofa or the armchair. Those agents churn equally in A and B,
     so the camera term is not their cause.
3. **B is the more stable arm on pose:** fewer yaw flips (1 and 1 against 8 and 5) and less drift while moving (377–595 cm against
   707–1011 cm). The bed and the nightstands carry most of A's drift and all of its flips.
4. **The fridge and the hood drift 30–70 cm in sum while the robot drives, in both arms.** Their published pose keeps moving under
   passing views. That is the "the world must not shake" failure in its pure form, on objects whose identity is otherwise stable.
5. **These tours almost never interact.** There are 5–52 interaction views in a whole tour, and most objects have none. A crossing tour
   cannot measure accuracy-when-interacting; that needs approach stops.

## Consequence for the work order

The first stability fix is in removal (existence), not birth or association. The removal → re-birth cycle is the largest term, it is
shared by every agent that churns, and it explains the sofa without any sofa-specific cause. The sofa association design should be
rewritten around it, as a removal/permanence design. The armchair-as-sofa births are the second-largest term and need the armchair class
(or retina top-3).
