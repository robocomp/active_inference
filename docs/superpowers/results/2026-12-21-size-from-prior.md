# Step 3.1 of the rethink: corrections, and size held at the class prior (2026-12-21)

> **Correction 12-21:** the sofa is 1.00 m deep, not 0.92. Rescored in `2026-12-21-sofa-truth-erratum.md`; no verdict changes.

Six tapes (sofa_11, 12, 17, 25 = one sofa 1.80 × 0.92; sofa_13, 16 = armchair 1.10 × 1.00), 24 replays, all exit 0. Table: `…/score.txt`.
Centre truth = Webots pose + the room offset of `tools/stage_a/step1_scene.py` (proto origins, good to a few cm).

| arm | mean size err (m) | sizes within 2σ | mean centre err (m) | centres in the 95 % ellipse (diagonal) |
|---|---|---|---|---|
| class prior alone | 0.205 | 10/12 | – | – |
| `base` (before) | 0.304 | 4/12 | 0.362 | 2/6 |
| `ax` = base + room-axis fix | 0.325 | 3/12 | 0.333 | 2/6 |
| `ls` = ax + sofa layer spread | 0.321 | 7/12 | 0.301 | 2/6 |
| `held` = ls + size from the prior | 0.205 | 10/12 | **0.487** | 1/6 |
| `heldlf` = held, LiDAR faces instead of the beam | 0.205 | 10/12 | 0.154 | 3/6 |

`ax` and `ls` reproduce Fable's separate counterfactuals (0.325, 0.321).

## What was built
1. `[shape].layer_spread_m` in the sofa card (concept-loop worktree, card still uncommitted); `install_concept.py` refuses a card without a sourced one.
2. Room-axis prior: residual ½ sin 2Δ (was ¼ sin 4Δ, zero at 45° too), behind `Model.RoomAxisQuarter` (default false = the frozen engine). On, it
   changes the bit-exact goldens (engine_golden, lidar_golden, persistent_belief) and fails bed_replay_pin: bed_1 ends 0.47 m off at σ 0.11.
   The old form ends 0.31 m off at σ 0.30 and passes on that σ; both runs wander in yaw. The pin does not decide between them. Owner's call.
3. `Model.SizeFromPrior` (default false): (w, h) are CONSIDERED (Schmidt-Kalman, engine hook `considered_dofs()`): they keep the prior's mean and
   variance, position / yaw / H get the optimal update and carry the size's uncertainty. Zeroing the size Jacobian would have treated the prior
   width as exact. Checked against the analytic filter: `engine_considered_dofs_test`. Models without the hook: unchanged by construction.
4. The prior-alone row and the centre error are in the score sheet.

## Findings
- F1. Holding the size makes the size score equal the prior's, by construction. It is not evidence of anything else.
- F2. It does NOT make the position right, and with today's beam term it makes it worse (0.30 → 0.49 m; sofa_11 1.17, sofa_12 0.62, at σ 4–15 cm).
  On the cut views the centre sits at the FRAGMENT's centre (sofa_17: 0.58 m off, σ 0.04): both ends of the fragment are taken for edges.
  Same root as the size error (rethink §1.2). Holding the size hides it from the size score only.
- F3. `heldlf` has the best centre (0.154 m) but is still overconfident (sofa_17 0.44 m at σ 0.04; sofa_16 capped on 1092 of 1517 updates).
  This is a reading after the fact on in-sample tapes, not a pass of any rule. A3's code is still unreviewed.
- So the rethink's "position and yaw keep their data" is refuted as a safe state on these tapes. Nothing here should go live.
Reproduce: `tools/step3/size_prior_matrix.sh TAPES SENSOR CARD OUT` (2.5 min), `lidar_face_score.py OUT ax ls held heldlf`.
