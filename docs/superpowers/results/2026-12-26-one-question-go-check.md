# One question for "same object" — §5.0 go/no-go (spec 2026-12-26-one-question-same-object-design.md)

Date 2026-12-26. One scoring of the recorded tapes; no second look.

Method. tracker_replay (all 8 agents × tourET/ES/ER, 24 tapes) with a new gate-CSV column `p_one_seed` =
`rc::one_or_two(merge_track(node), seed(det), this cycle's other detections, merge_model(p, room area))` for every
(detection, node) pair within 1.5 m. For each detection the replay left unassigned, the node with the largest P(one)
is the one A would give it to. Ground truth: the stability scorer's room→world fit and nearest-GT rule
(tour_stability_score.py) for the detection and for the node's current centre.
Script: tools/existence/diag/one_question_go.py · rows: /tmp/pone50/unassigned_best.csv (not committed).

```
tour   agent         unassigned  A fires  same GT  different GT  det no GT  median P(one)
tourER bed                  126      126      126             0          0  0.96
       chair                350      195      192             0          3  1.00
       hood                  87       87       87             0          0  0.99
       nightstand           242      242      242             0          0  0.99
       refrigerator          69       69       69             0          0  0.98
       sofa                 196       29       22             7          0  0.04
       table                175      175       92             0         83  0.99
       toilet               151      151      151             0          0  0.98
tourES bed                  110      110      110             0          0  0.96
       chair                488      455      455             0          0  1.00
       hood                 113      113      113             0          0  0.99
       nightstand            51       51       51             0          0  0.99
       sofa                 157      146      143             3          0  0.96
       table                201      200       62             0        138  1.00
       toilet               155      155      155             0          0  0.98
tourET bed                   97       97       45             0         52  0.90
       chair                745      615      615             0          0  1.00
       hood                 423      423      423             0          0  0.99
       nightstand           175      175      175             0          0  0.99
       refrigerator         197      197      197             0          0  0.97
       sofa                 121       90       78            11          1  0.93
       table                304      304      267             0         37  1.00
       toilet               101      101      101             0          0  0.99
```

Bursts: tourET fridge 197/197 fire on FRIDGE_0's own node; tourES chair 455 fire, 0 on another chair; tourES sofa 143
same object. Neighbouring dining chairs: 0 cross-chair pairs fire in any tour (AG1 holds for chairs).

Different-object pairs: 21, all in the sofa agent, all SOFA_0 ↔ ARMCHAIR_0 (the armchair reaches the sofa agent as a
"sofa" detection). 19 are 1.0–1.27 m apart with P(one) 0.51–0.83; 2 are 0.23–0.39 m apart (P 0.996–0.998) where the
two objects' GT discs meet. The merge sweep already makes the same call live: tourET sofa log, MERGE SOFA_0 into
ARMCHAIR_0 ×1. "det no GT" (table, bed) = detections farther than half-diagonal + 0.5 m from any posed GT object
(TABLE_1/1B have no GT pose), not counted either way.

Verdict by the spec's rule ("no different-object pair fires"): NO-GO on the sofa agent; GO on the other seven.

## B: pre-flight check of the scale s = (nu + T)/(nu + k) on the same rows (not built)

T, k = the gate's joint statistic of every detection A + the gate would assign, tourET/ES/ER pooled; nu = the spec's MAP
(tools/existence/diag/one_question_nu.py, reads the gate CSVs in /tmp/pone50).

```
class          n    nu    s p10   p50    p90    p99   share s<1
bed         1002  2.42    0.79   1.34   7.66  16.95   0.19
chair       5575  2.00    0.37   0.78  11.93 175.58   0.61
hood         725  2.00    1.47   3.11   7.68  10.57   0.06
nightstand  1420  2.00    0.35   0.71  10.16  78.17   0.53
refrigerator1046  2.00    0.38   0.47  18.18  24.52   0.69
table       1962  2.00    0.37   0.95  29.75 207.13   0.51
toilet       451  2.29    2.12   2.68   3.29   4.11   0.06
```

1. nu sits on or near its support bound (2) in every class: the data do not determine it, the bound does.
2. Toilet, hood: the median look multiplies the covariance by 2.7-3.1, every cycle. The shape term has a standing excess there
   (the class model does not match the object), so a settled node would never settle. Breaks AG2.
3. Fridge, chair, nightstand: the median look multiplies it by 0.47-0.78, every cycle: the overconfidence B was meant to cure, made worse.
4. Scaling theta-theta and the cross blocks both by s is not a valid covariance for large s.

T is not distributed as the model assumes, so s is not evidence about the belief alone. B is held; no replacement is designed here.
