# Erratum: the sofa is 1.00 m deep, not 0.92 (2026-12-21)

Found by Fable (`2026-12-21-fable-data-driven-decision.md` §6), confirmed in the simulator's `Sofa.proto` (1.80 × 1.00; armchair 1.10 × 1.00 was right).
0.92 is the class card's prior mean, so the prior alone was scored with zero depth error on four of six tapes. The session's mistake. Scorer fixed; all arms rescored: `2026-12-21-sofa-truth-erratum.txt`.

| arm | mean size error, was | now | within 2σ, now |
|---|---|---|---|
| prior alone | 0.205 | **0.232** | 10/12 |
| base | 0.304 | 0.317 | 4/12 |
| ax / ls | 0.325 / 0.321 | 0.338 / 0.334 | 3/12, 7/12 |
| held, heldlf | 0.205 | 0.232 | 10/12 |
| A3 LiDAR faces (`lf`) | – | **0.193** | 4/12 |

- No verdict changes: A3 still fails its rule 1 (sizes within 2σ), badly. But "no variant beats the prior on mean error" was wrong: `lf` does.
- `sofa_12`: "the mask holds the true depth, 0.92" is wrong. The mask's points reach 0.92 of 1.00; the base engine returned 0.64. So 8 cm are missing in the mask's points, the remaining 28 cm are the engine's.
- The synthetic gates used a 0.92 sofa as their own truth: unaffected.
