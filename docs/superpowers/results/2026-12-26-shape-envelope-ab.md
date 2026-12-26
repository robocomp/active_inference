# Shape envelope A/B: tracker replay on four tours (2026-12-26)

Spec: docs/superpowers/specs/2026-12-25-shape-statistic-envelope-design.md section 6. Script: tools/existence/envelope_ab.py. Verbatim
output: 2026-12-26-shape-envelope-ab.txt (same directory). One run, one scoring; nothing was tuned after seeing the numbers.

## What was run

The 32 tracker tapes of tourEN, tourEO, tourEP and tourEQ (8 classes each) were replayed twice with the same binary, once with
`--shape-envelope-bbox off` and once with `on`, writing the gate, detection and merge CSVs (`--merges-csv` was added for this: it
only writes the replay's merge pairs). Off reproduces the recordings: 0 mismatching cycles on every tape. Ground truth and room fits
come from the crossing scripts' loaders (`tourEN_EO_score.score_run`), matching as in `tour_stability_score.py`; a replay birth's
stamp is the dets CSV stamp of its cycle and its room is the robot's room at that stamp. All ids are strings of the numeric id.

## Result

R3 passes for chair and table and fails for toilet. R4 passes. **R5 fails for sofa and table: this is a regression.** R7 passes
(no rise; but see the limits). The B arm was not started; the result goes back to the owner.

```
R3  pooled over four tours (pairs with covariance within 0.5 m)       off assigned%  on assigned%  on median t  gate
    chair   (6296 pairs)                                                    1.3           77.7          5.42     12.53   PASS
    table   (2255)                                                         13.6           78.7          0.86     12.53   PASS
    toilet  (374)                                                           0.0           22.7         15.92     12.53   FAIL
R4  assigned pairs with covariance, off -> on:  bed 455->455, nightstand 1125->1125, refrigerator 1236->1236, sofa 549->1227  PASS
R5  assignments beyond 0.5 m, off -> on:  chair 2->2, bed 454->454, sofa 400->777 FAIL, table 8->481 FAIL, others unchanged
R6  births, off -> on:  chair 113->113, sofa 96->77, table 36->34, others unchanged
R7  phantoms 2->2 (hood, both arms), false merges 2->2 (chair, CHAIR_0|CHAIR_2, both arms); no rise
```

## Reading

The envelope does what it was built for on the chair: the share of near detections that get assigned rises from 1.3 to 77.7 per
cent and the median shape t falls from 169 to 5.4, under the joint gate. The table moves the same way. The toilet's median t falls
tenfold (155 to 15.9) but stays above the gate of 12.53, so R3 fails there by its own wording.

The cost is the one R5 guards against. On the table the assignments beyond 0.5 m rise from 8 to 481 (tourEQ: 0 to 95, tourEO: 6 to
350), on the sofa from 400 to 777. A sample of the new far assignments on tourEQ has centre distances 0.5 to 1.2 m, a shape t median
of 4.5 (table) and 1.0 (sofa), and none was assigned in the recording (table: 0 of 95). The box spanning the parts is
large for a table, so a detection a metre from the centre sits inside the envelope with t near zero: the shape term no longer says
anything about where the centre is, and the centre term of the joint gate does not stop it. This is the cross-object risk the
rule was written for. Sofa births fall 96 to 77 and sofa assignments with covariance rise 549 to 1227; with R5 failing, this is
more likely merged identities than better tracking, which this replay cannot tell apart.

Chair: 1652 assignments differ from the recording on tourEQ (the effect itself), with no birth, merge or candidate difference, and no
rise in far assignments (2 to 2).

## Limits

Existence is not re-decided offline: its hit and miss are on the tape, so removals cannot change. The replay is centre-only (no
predicted visible centroid), so the live agent may behave differently. `shape_centre_only` is 0 on every tape in both arms: every
track had a dump, so no pair was gated on its centre alone. On the on arm the sofa and table tapes birth differently from the
recording (sofa 24 birth mismatches on tourEQ); the replay then holds nodes the recording created from the tape's dumps, so the
sofa merges' ground truth was read from the recording's own birth line for those ids (counted in no birth table). Phantom and
false-merge counts are small (2 and 2), so R7's no-rise verdict is weak evidence. The 22 table births with no posed ground truth
(TABLE_1/1B) are reported as `?unposed_gt`, not phantoms. The sofa's R4 gain should not be read as a benefit while R5 fails. The
script's own first run matched every birth as ungradable (a room-id float rounding in my key lookup); it was fixed before any
number was read as a result, and the merge-resolution fallback above was added after the first scoring pass; neither changes a
rule.
