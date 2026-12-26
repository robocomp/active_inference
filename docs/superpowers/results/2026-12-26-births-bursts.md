# Births 32 → 54 → 66 across tourER / tourES / tourET: duplicate bursts, not drift

Same object agents in all three tours (bins vi-3ee62827-envfocus; only the controller differs, and its focus code is a log).

## What grew

Right-class births on real objects, split by how the node ended (score_stability/<tour>/<tour>_nodes.csv):

```
                         tourER  tourES  tourET
right-class births          33      52      53
  born-and-merged < 1 s      2      17      19
  the rest                  31      35      34
```

Without the born-and-merged duplicates the tours agree (31 / 35 / 34): nothing carries over between runs. The growth
(and most of the armchair-as-sofa count in tourET) is bursts of duplicates, about one every 0.4 s for 4–10 s, on one or two
objects per tour: tourES CHAIR_1 (12) and SOFA_0 (5); tourET FRIDGE_0 (18) and ARMCHAIR_0 as sofa (8).

## The loop

1. An existing node's belief is misplaced by 0.5–0.7 m with a small position σ (refrigerator_26: σ 2.8 / 3.7 cm, 0.5 m off).
2. A correct detection of the same object arrives. The centre test passes (m² 2.9 against 9), but the **shape term** rejects
   the pair: its points lie outside the believed solid (t_out median 129 for the fridge, 25–70 for the others; joint gate 12.5).
3. Unassigned → tracker birth → the next merge sweep says P(one object) 0.6–0.94 and drops the newborn into the old node.
4. The old node learns nothing: "merged into the survivor: no memory of its own", `Δstate=0, stable 30/30`. Next detection: 2.

Evidence: tracker_replay `--gate-csv` on the tourET fridge / sofa and tourES chair / sofa tapes, every replay "AGREES"
with the live decisions; per-pair medians:

```
                       rejected  why    e_raw  m²centre  shape_t  gate
tourET fridge             197    shape  0.60     2.9      129     12.5
tourET sofa(armchair)     111    shape  0.72     4.0       33     12.5   (most)
tourES chair              599    shape  0.26     1.6       70     12.5   (most)
tourES sofa               164    shape  0.72     4.1       25     12.5   (most)
```

## How the fridge belief got there

refrigerator_26 was born and fitted from 4.8–6.5 m (median 5.9 m), one line of sight, robot slowly turning: σ fell from
0.35 to 0.03 m in 5 s while the centre settled 0.5 m lateral of the true fridge. Localisation was not the cause
(gt_θ − est_θ = 1.61 ± 0.02 rad over those seconds, ~10 cm at 6 m). Not every burst is a far fit: tourES chair_321 had
σ 0.18 m at 1.2 m, and the shape term still rejected its detections.

## Two places a fix could go (owner decides)

- **The survivor ignores the merge's verdict.** A detection the gate calls "not this object" and the merge then calls "this
  object" is the model contradicting itself; the surprise of that pair is evidence against the survivor's belief and is today
  thrown away.
- **Overconfident far fits.** σ of 3 cm from a single far view is not what the far-view common-mode covariance is meant to allow.
