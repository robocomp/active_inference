# Edge transitions, Gate 0 rerun with a converged sampler: PASS by the rule, but the width gets worse than the prior (2026-12-21)

Rules `tools/step3/edge/PREREG_RERUN.md` (commit b9979318, before the run). Only the sampler changed. Scores and convergence log: `2026-12-21-edge-gate0-rerun.txt`.
Two starts per scan (prior, truth) agree on all 160 scans at 16000 sweeps (the cap; 28, 15, 5, 0 disagreements at 2000, 4000, 8000, 16000).

**Verdict: PASS, 8 of 8** (both sizes within 2 sd: 20/20 in seven cases, 19/20 in solid/wall). The first run's FAIL was the sampler.

**What the pass is worth: little.** True width 1.80 m; the prior alone says 1.95 ± 0.35.

| case | w, mean ± sd | mean width error (prior alone 0.15) | centre error |
|---|---|---|---|
| solid whole | 2.06 ± 0.29 | 0.26 | 0.08 |
| solid wall | 2.27 ± 0.30 | 0.47 | 0.19 |
| solid oblique | 2.09 ± 0.27 | 0.29 | 0.11 |
| solid cut | 2.03 ± 0.33 | 0.23 | 0.11 |
| L whole | 2.04 ± 0.31 | 0.24 | 0.15 |
| L wall | 2.29 ± 0.30 | 0.49 | 0.42 |
| L oblique | 2.07 ± 0.31 | 0.27 | 0.42 |
| L cut | 2.04 ± 0.32 | 0.24 | 0.25 |

- In 0 of 160 scans is the width estimate nearer the truth than the prior's. (Comparison added after the verdict; not part of the rule.)
- Gate 0 had no power against "too wide with a large sd": the prior alone would pass it 20/20. My design flaw. The tape rule 2 (beat the prior) was meant to catch that.
- Reading (not tested): "reaches at least here" cuts off the narrow half of the prior, while "ends here" is worth too few nats to cut off the wide half, so the mean moves up.
  Worst with a wall 5 cm behind, the usual place of a sofa.

## State
The design's next step (re-record six scenes in Webots, then the four rules once) is formally open. Not started: the synthetic result predicts it fails rule 2. Owner's decision.
