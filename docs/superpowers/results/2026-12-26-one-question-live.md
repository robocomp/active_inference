# One question for "same object" (A) — live tour tourEU (spec §5.3). Line closed.

2026-12-26. Same route, world, fleet and configs as tourET; `countable_concept` rebuilt (engine 92e711fd) with `Tracker.OneQuestion = true`
in bed, nightstand, toilet, chair, hood, refrigerator, table; sofa off. 3/3 legs. One tour, one scoring.
Tools: `tour_stability_score.py`, `tools/existence/focus_score.py`, `diag/one_question_live.py`, `diag/one_question_replay.py`.

## Verdict
A stays ON in six agents and is switched OFF for the toilet (`toilet_concept/etc/config.toml`), by the keep rule fixed before the run
(on only if births drop and hood, toilet and phantoms do not get worse), applied per agent.

## Stability (S) and accuracy (A), side by side
```
                                 tourER   tourES   tourET   tourEU
                                 no A     no A     no A     A on
births, all agents                 38       58       74       37
births without the sofa            31       44       53       29
  of which bursts (<= 1 s merge)    2       12       20        1
real objects removed               11       32       44        8
phantom births                      2        0        5        2
drift while moving, cm           1015     1206     1391     1007
size drift while moving, cm      1552     1630     1857     1233
drift while still, cm              69      106       54       72
yaw flips                           2        1        1        3
                                                tourET   tourEU
focused object, path slot, e_xy m                0.042    0.071   (different objects were in focus)
interaction view, e_xy m (rows)                  0.025/46 0.012/45
false removals (census)                             16       5
```
- Mechanism: 1140 detections were explained; all went to a node on the right object where that can be graded (0 cross-object, 177 table
  detections ungraded: TABLE_1 has no GT pose). No birth burst of the refrigerator/chair kind occurred. 15 of 15 objects held at the end.
- Attribution: tourET is the worst of the three earlier tours. The sofa also fell from 21 to 8 births with its switch OFF, so part of the
  tourET -> tourEU drop is run-to-run variation. Against tourER, which had almost no bursts, births without the sofa are about equal (31 vs 29).
  A removes the bursts; one tour does not show a gain beyond that.

## Watch list
- **Toilet: worse.** 126 detections formerly rejected by the shape gate reached the fit; depth went 0.711 -> 0.606 -> 0.569 -> 0.547 -> 0.538 m.
  In tourER/ES/ET it stayed at 0.70-0.72 m. Size error 0.27 m against 0.13-0.14 m. Position 0.075 m (0.05-0.23 m without A). -> OFF.
- Hood: same (3 births; e_xy 0.15 m, before 0.13; size error 0.60 m, before 0.52-0.60).
- Phantoms: 2 beds, 10.9 s and 0.2 s (tourET: 4 beds, up to 3.3 s). No detection was explained onto either, so A did not keep them alive.
- Refrigerator: 20 -> 2 births (tourER and tourES also had 2), e_xy 0.05 m. 21 frames down-weighted against 3; none within 0.5 s after an explained detection.
  It was not misplaced on this run, so whether A can move a misplaced node was not tested.
- Chair: 0 mis-associations in 309 explained detections. CHAIR_0 ends 0.47 m off (tourET 0.43, tourES 0.44, tourER 0.13).
- Bed: e_xy 0.079 m, about 1 cm above the earlier range (0.035-0.071).

## Notes
- The last-leg sofa approach mission failed as infeasible, as in tourET.
- `focus_score.py` crashed when a round table was in focus (yaw period 0). Fixed: no yaw error for an any-yaw object. tourET's score is unchanged.
- The tape replays to the same 37 births.
- Open, on existing items only: sofa/armchair -> retina top-3; toilet size -> the toilet shape item.
