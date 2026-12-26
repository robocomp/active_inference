# Upper bound: the engine with the TRUE part proportions (result, 2026-12-21)

Spec: `specs/2026-12-21-oracle-proportions-design.md` (rule fixed before running, commit `4a8f5b99`). Same recorded 16 sofa and
armchair scenes, same frozen harness, only the card's part fractions replaced by the Webots meshes' (arm 0.20 m, back 0.25 m, seat top
0.45 m, arm top 0.70 m). Data: `replay_tapes/webots_masks/engine_oracle/`, `score_16_engine_{score,oracle}.txt`.

## Verdict by the rule: still fails → the fixed shape is NOT the (whole) cause

Live engine, card proportions → true proportions (16 scenes):

| | YOLOE masks | TRUE masks |
|---|---|---|
| R2 sofa / armchair (need < 1) | 0.82 / 11.56 → 0.68 / **1.59** FAIL | 0.59 / 3.44 → 0.56 / **1.00** FAIL |
| R3 w / d / centre (need 14/16) | 9 / 12 / 15 → 12 / 10 / **9** FAIL | 10 / 10 / 15 → 13 / 10 / **8** FAIL |
| R4 (need 14/16) | 11 → 13 FAIL | 3 → 8 FAIL |
| rms w / d / centre (m) | 0.277 / 0.216 / 0.104 → 0.099 / 0.102 / 0.072 | 0.174 / 0.119 / 0.091 → 0.083 / 0.087 / 0.071 |
| median w / d / centre (m) | 0.115 / 0.050 / 0.030 → 0.080 / 0.090 / 0.060 | |
| worst w / d / centre (m) | 0.98 / 0.79 / 0.39 → 0.21 / 0.23 / 0.18 | |

Camera-only engine with true proportions: R2 fails (armchair 1.72 / 1.64), R3 fails (centre 5 / 4 of 16), R4 passes (15/16).
Boxer on the same 16 scenes (unchanged, from the Webots test): R2 sofa 0.11 / armchair 0.52, R3 16/16 on all three, worst 0.12 m.

## What it says
- The wrong proportions caused the **large** failures: the worst errors drop 4× (armchair_free3: 0.98 / 0.79 / 0.39 m → 0.21 / 0.05 / 0.08 m)
  and the width improves everywhere.
- But the **typical** depth and centre get WORSE (median depth 5 → 9 cm, centre 3 → 6 cm), and the engine becomes more over-confident
  about the centre (truth within 2 sd in 9 of 16, was 15). Exact part fractions do not make the posterior honest.
- So: a more flexible shape would help against gross failures, but it would not by itself produce a well-behaved posterior; the
  remaining fault is elsewhere (the likelihood's error model). Structural mismatches left in on purpose: no legs (the real seat base starts
  at 0.10 m) and a slanted backrest modelled as a box — these could explain the worse centre/depth, untested.

## Notes
- Scorer: a line break added for the 16-scene filter broke R2 on the first try (Python error, no output); fixed; the 24-scene score
  reproduces `score.txt` exactly.
- One sofa and one armchair; exact proportions are never available live, so this is optimistic.
