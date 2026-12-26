# The faces arm, with and without walls: result (2026-12-23)

Spec amendment 4ac69199 (rules fixed before running); tools 814a4dc0. 172 solves, all exit 0; one scoring
(`2026-12-23-contact-faces.score.txt`). Arms: F0 = camera faces + LiDAR faces (`--face-obs --lidar-face-obs`, in the per-frame run
and in the joint solve), F1 = F0 + walls (CW1 + WF1 once at θ), F2 = F1 + neighbours as unknowns.

## Verdict by the rule: FAIL on every rule
| rule | result |
|---|---|
| R-S1: F1 front, synthetic against a wall, ≥ 19/20 | 0/20 |
| R-W: F1 front, Webots wall | R2 sofa 1.71, armchair 0.61; R3 w 6, d 6, c 0: FAIL |
| R-S2: F2 front, synthetic with nightstands, ≥ 19/20 | 0/20 |
| R-free: F1 against F0 on 28 free scenes | 2 scenes flip yaw (0.4 → 2.7 rad): FAIL |

## What the faces did (frontal look, median |error|; reported)
| | A0 (SDF + beam) | F0 (faces) | F1 (faces + walls) |
|---|---|---|---|
| synthetic wall: depth | 15.0 cm | 30.4 cm | **1.7 cm** |
| synthetic wall: width | 0.2 cm | 10.3 cm | 8.7 cm |
| synthetic wall: cx / cy | 3.3 / 2.3 cm | 12.1 / 15.4 cm | 8.2 / 13.4 cm |
| synthetic wall: axis yaw / front or axis wrong | 0.7° / 0 of 20 | 20° / 8 | 14° / 5 |
| Webots wall: w / d / centre | 1.1 / 18.6 / 8.6 cm | 11.3 / 6.9 / 18.9 cm | 11.2 / 6.9 / 18.8 cm |
| Webots wall: front wrong | 0 of 8 | 5 | 4 |

The yaw errors are real: re-scored with a quarter-turn relabel allowed, there are no relabels and the axis error stays 14–20°.
R-free fails on front flips (the two fronts tie under faces; see the dev note in the amendment), not on wall capture
(no free scene attaches).

## Reading
1. **The hidden-face branch works as designed.** From the front, faces leave depth free (synthetic F0 depth 30 cm, Webots 7 cm
   against SDF + beam's 18.6 cm), and the wall then decides it: synthetic depth 30.4 → 1.7 cm with walls. This is the pre-written
   reading "F0 depth near the prior's error, F1 fixes it".
2. **But the face form throws away what the SDF + beam got right.** Width 0.2 → 10 cm, yaw 0.7° → 14–20°, the front lost in about half
   the scenes, centre 3 → 8–19 cm. Four extremes per view do not pin yaw and width separately: a turned box of another width has the
   same outline extremes. The front is a property of the parts, which faces do not see.
3. **The two forms fail in opposite places.**
   - SDF + beam: honest about what it sees (width, yaw, front) and dishonest about what it does not (depth).
   - Faces: the reverse.
   Neither, alone or with walls, gives the attended look the whole box.
4. Run time: median 5 min frontal, 39 min all looks, about 4× SDF + beam.

The decision memo's option 3 stands. What these two tests add, for its design:
- **Depth:** take it from the prior or a wall, never from a frontal look's data.
- **Width, yaw, front:** take them from the frontal look with SDF + beam.
- The likelihood that does both does not exist yet. Its shape is now visible: SDF + beam where the object is seen, and the faces'
  hidden branch where it is not.
