# One question for "same object" (A only) — offline replay (spec §5.1)

Date 2026-12-26. tracker_replay at 92e711fd with `--one-question on`, 24 tapes (8 agents x tourET/ES/ER). Script:
tools/existence/diag/one_question_replay.py. B is held (2026-12-26-one-question-go-check.md).

One replay run. The report was computed twice from it: the first version's `lost` column was wrong (pandas `.gt` is a method, so the
ground-truth comparison was always false and every suppressed birth on a real object counted as lost); no other column used it.

- burst = live births merged away within 1 s; burst_left = those the replay still makes.
- lost = a suppressed birth with no other live node of that agent on the same GT object at that moment.
- explained = detections assigned although their gate rejected them; cross = explained across two GT objects.
- ungraded / gone_no_gt = no posed GT object near (TABLE_1/1B have no pose; phantom beds).

```
  tour        agent  born_live  born_replay  extra  burst  burst_left  gone_no_gt  lost  explained  cross  ungraded
tourET          bed          5            2      0      2           0           3     0         97      0        52
tourET        chair         13           13      0      0           0           0     0        615      0         0
tourET         hood          4            4      0      0           0           0     0        423      0         0
tourET   nightstand          2            2      0      0           0           0     0        175      0         0
tourET refrigerator         20            2      0     18           0           0     0        197      0         0
tourET         sofa         21            9      0      9           0           1     0         89      5         7
tourET        table          7            7      0      0           0           0     0        304      0        37
tourET       toilet          2            2      0      0           0           0     0        101      0         0
tourES          bed          1            1      0      0           0           0     0        110      0         0
tourES        chair         27           14      0     12           0           0     0        453      0         0
tourES         hood          3            3      0      0           0           0     0        113      0         0
tourES   nightstand          2            2      0      0           0           0     0         51      0         0
tourES refrigerator          2            2      0      0           0           0     0          0      0         0
tourES         sofa         14            6      0      8           0           0     0        146      3         0
tourES        table          7            7      0      0           0           0     0        200      0       138
tourES       toilet          2            2      0      0           0           0     0        155      0         0
tourER          bed          1            1      0      0           0           0     0        126      0         0
tourER        chair         12           12      0      1           1           0     0        195      0         3
tourER         hood          3            3      0      0           0           0     0         87      0         0
tourER   nightstand          3            3      0      0           0           0     0        242      0         0
tourER refrigerator          2            2      0      0           0           0     0         69      0         0
tourER         sofa          7            5      0      0           0           0     0         35      7         4
tourER        table          7            6      0      1           0           0     0        186      0        94
tourER       toilet          3            3      0      0           0           0     0        151      0         0

per tour, all agents / without sofa
                born_live  born_replay  extra  burst  burst_left  gone_no_gt  lost  explained  cross  ungraded
        tour                                                                                                  
all     tourER         38           35      0      2           1           0     0       1091      7       101
        tourES         58           37      0     20           0           0     0       1228      3       138
        tourET         74           41      0     29           0           4     0       2001      5        96
no_sofa tourER         31           30      0      2           1           0     0       1056      0        97
        tourES         44           31      0     12           0           0     0       1082      0       138
        tourET         53           32      0     20           0           3     0       1912      0        89

LOST (no other node on that object at that moment)
none

CROSS-OBJECT
                                    n  e_min  e_max  p_med
tour   agent det        node                              
tourER sofa  ARMCHAIR_0 SOFA_0      6   1.16   1.21  0.540
             SOFA_0     ARMCHAIR_0  1   1.10   1.10  0.570
tourES sofa  SOFA_0     ARMCHAIR_0  3   0.96   1.11  0.670
tourET sofa  ARMCHAIR_0 SOFA_0      4   1.21   1.25  0.615
             SOFA_0     ARMCHAIR_0  1   0.39   0.39  1.000
```

Result against §5.1
- The four bursts are gone: tourET fridge 18 -> 0, tourET sofa 9 -> 0, tourES chair 12 -> 0, tourES sofa 8 -> 0. One 1-s burst remains (tourER chair).
- No real object loses its birth (lost = 0), so the neighbour risk (an unborn chair 0.6 m from a known one: P(one) 0.80 in
  one_question_wiring_test) does not occur on these tapes. It remains possible in a room with closer chairs.
- Cross-object: 0 among the graded detections outside the sofa agent (269 of 690 table detections have no GT pose and are ungraded); 15 in the sofa agent, all SOFA_0/ARMCHAIR_0 (off live).
- Also suppressed: chair_337 (tourES), a second node on CHAIR_1 that lived 314 s live.

With the sofa agent off, as it will run live: tourET 74 -> 53, tourES 58 -> 45, tourER 38 -> 37 births (all births, phantoms included).

Limits. The node set and the beliefs are the tape's: this does not show that a node moves to its object, nor what follows from it.
The bed agent's 52 ungraded explained detections in tourET are far from any real bed: a phantom node can now collect detections it
used to refuse.

## Final review (12-26): what the live run can and cannot be expected to show

1. The fit has its own outlier weight (`rc::fe::weigh_frame`, countable_fitter.cpp:2050): a frame far from a confident belief is tempered
   towards zero. tourET refrigerator_26 logged chi2 353 -> weight 5e-13 and 1091 -> 2e-12. During the burst that node was ~0.5 m from its
   detections with sigma 3-5 cm, so the detections A hands it will probably be discarded: A stops the duplicates but probably does NOT
   move the node. The weight on explained detections is not measured (no tape holds one).
2. Existence counts the look as a hit all the same, so a misplaced node, or a phantom, becomes harder to remove.
3. 3690 of the 4050 explained detections of the seven agents lie within BirthMinSepM of the node, where a birth was already blocked: they
   were ignored before and now enter the fit (hood 85 %, toilet 89 % of assignments). The replay cannot test the effect.

Read the live run on: births; node error (fridge at its closest view); EXPLAIN lines against "down-weighted" lines; phantom lifetimes
(bed); hood and toilet pose and size drift.
