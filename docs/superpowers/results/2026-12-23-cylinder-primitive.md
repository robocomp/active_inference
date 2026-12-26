# Cylinder primitive, synthetic test (R1-R4), 2026-12-23

Spec: `docs/superpowers/specs/2026-12-23-cylinder-primitive-design.md`. Scorer: `tools/cylinder/score.py` (committed in dfd835fe before the
run). Verbatim output: `2026-12-23-cylinder-primitive.score.txt`. Replay: `countable_concept/tests/build/replay` (7da26215),
`--cylinder TRUTH OUT --card FILE`, 20 stems per set (`*_live` dumps). All 40 replays exited 0, no NaN rows.

## Verdict

| Rule | Result | Detail |
|---|---|---|
| R1 probe within tolerance, >= 18/20 per set | FAIL | B 13/20, C 20/20 |
| R2 V5 joint solve from birth, >= 18/20 per set | FAIL | B 12/20, C 20/20 |
| R2 V1 frontal only, cx, cy, r, >= 18/20 per set | FAIL | B 7/20, C 8/20 |
| R3 boxes untouched | PASS (with a disclosed deviation) | r3_rows 4/4 identical; ctest failure set = the 6 pre-existing failures |
| R4 kernels | PASS | primitive_test and beam_convex_test pass on rerun |

**Three of five rule lines fail, so phase 2 (live wiring) and the Webots-bottle amendment wait for the owner.** Nothing was changed
or re-run after the scorer saw the data.

Tolerances as in the spec: B 0.0129 m on cx, cy, r (H report-only; H is the bottle's own height above its support); C 0.02 m on cx, cy, H, r.
Error is the absolute error per DOF. R2 V1 uses cx, cy, r on both sets (H excluded, as the spec lists).

## Set B (bottles, tolerance 0.0129 m)

Median absolute error, mm:

| Estimate | cx | cy | H (report-only) | r |
|---|---|---|---|---|
| probe (min started at truth) | 8.9 | 6.9 | 16.3 | 4.1 |
| front (frontal look only) | 21.3 | 6.9 | 15.9 | 1.5 |
| all (joint solve from birth) | 7.2 | 4.3 | 15.9 | 2.1 |

Per-scene errors are in the score file. Counts within tolerance: probe 13/20, front 7/20, all 12/20. The failures are dominated by cx and cy
(the position DOFs) at 1 to 2 cm, not by r (r error is mostly 1 to 7 mm). The frontal view alone has a median cx error of 21 mm, in 13 of 20 scenes
outside tolerance, and the joint solve cuts it to 7 mm.
H sits 16 to 19 mm off truth in most B scenes under every estimate, a consistent bias.

## Set C (floor cylinders, tolerance 0.02 m)

| Estimate | cx | cy | H | r |
|---|---|---|---|---|
| probe | 4.4 | 6.6 | 0.6 | 3.9 |
| front | 22.6 | 6.3 | 0.9 | 1.8 |
| all | 5.7 | 5.4 | 1.1 | 0.9 |

Counts within tolerance: probe 20/20, front 8/20, all 20/20. R1 and R2 V5 pass on C. R2 V1 fails: the frontal look leaves cx
about 2 to 4 cm off in 12 of 20 scenes (the depth of a frontal view is not observed alone, which is what V1 tests), so a cylinder
does not escape the hidden-depth problem on a single frontal look. One scene (syn_cyl05) is off 21 mm in r and 36 mm in cy in the frontal solve.

## R3, boxes untouched (disclosed deviation)

- `bash tools/cylinder/r3_rows.sh countable_concept/tests/build/replay /tmp/r3_t9`: `4/4 identical`.
- ctest (`/usr/bin/ctest -j16`): common/ai_belief 18/18 pass. countable_concept has exactly 6 failures, all PRE-EXISTING, which fail
  with or without this branch (controller ruling): `replay_test` (field_count), `class_mixup_armchair_known_failing`,
  `motion_weight_spin_known_failing`, `motion_weight_rho0_known_failing`, `instability_sigma_parked_known_failing`, `pmb_calibration_known_failure`.
- The spec's wording is "every existing ctest passes". That is NOT met literally. R3 is scored as "rows 4/4 identical AND the ctest failure set equals the
  pre-existing set", which is a deviation, stated here and not hidden.

## R4, kernels

Rerun with `ctest -R "primitive_test|beam_convex_test"` in common/ai_belief/tests/build: both pass (2/2). Quoted lines:
- `[Cyl] margin vs brute (1996 rays): worst |err| 6.22e-15`; `[Cyl] support vs brute: worst 5.63e-08; FD: 50000 checked, 0 failed`;
  `[Cyl] dt FD: 49790 checked, 0 failed; dm FD: 49789 checked, 0 failed`; `primitive_test: PASS`.
- `[Cyl] energy vs reference: 2000 rays`, relative error of p: median 5.99e-08, max 4.88e-05; `[Cyl] grad vs FD: worst per-ray ||g-fd||/||fd|| 1.12e-05`;
  `[Cyl] rim graze sweep: all finite`; `beam_convex_test: all passed`.
- Beam energy relative error on the box reference is max 9.67e-05, close to the 1e-4 bar; the cylinder's is 6.46e-05.

## Open findings

1. The convex beam kernel's noise-free optimum lies off the truth along the (cy, r) valley: +5 mm on a 3 cm bottle in Task 5's test. That is a
   bias in the kernel itself, and it is of the same size as the probe error that fails R1 on B.
2. The bottle is about 12 px wide at the 2.4 m camera range, so its centre is observed to a fraction of a pixel's worth of metres, and the 1.29 cm demand sits near what the
   geometry can deliver (spec call 6 anticipated this).
3. A scorer defect, found before any verdict existed: the first scorer run rejected every row because its width check was 28 instead of 27 values after the stem.
   Fixed in 9b1935ac and the same data scored again; no rule, tolerance or result was changed.

## Consequence

R1, R2 V5 (set B) and R2 V1 (both sets) fail. Phase 2 and the Webots amendment wait for the owner. The data decides nothing about the next step; that is the owner's.
