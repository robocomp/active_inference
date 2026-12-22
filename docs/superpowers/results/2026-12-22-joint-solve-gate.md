# Joint solve from birth: the gate (result, 2026-12-22)

Spec: `specs/2026-12-22-joint-solve-gate-design.md` (rules fixed before running, 5fc97085; numerical amendment before any scored solve).
Data: `replay_tapes/webots_masks/gate/` (run/, arms/, score.txt, arms.txt). Code: bbfa4a26. All 144 dumps solved; every look count
matched the masks. One run, one scoring.

## Verdict by the rule: FAIL → option 3 (size held by the class prior; the engine keeps centre, yaw, front, existence)

| | rule | result |
|---|---|---|
| Synthetic, camera + LiDAR, all looks | ≥ 19/20 within 2 cm / 2° per set | wall **8/20**, free **0/20** FAIL |
| Webots TRUE masks, all (good) looks | R2 < 1 both classes; R3 ≥ 14/16; R4 ≥ 14/16 | R2 sofa 0.97 / armchair **1.59**; R3 w 9, d 6, c 6; R4 9/16 FAIL |
| Webots YOLOE masks (read only) | same | R2 0.87 / **1.20**; R3 9 / 6 / 6; R4 9/16 FAIL |

Median errors from birth (Webots TRUE): w 5.5, d 10.5, centre 4.8 cm, against w 1.0, d 3.5, centre 1.0 cm for the same energy minimised
from the truth (F1). Synthetic free: cy 7.9, h 6.1 cm. Front never wrong with LiDAR (the two-front comparison works). Laplace σ: median
w 8.2, d 5.2, centre 2.7 cm; positive definite in 9 of 16 Webots and 25 of 40 synthetic solves (the rest have no σ and count as misses).

## Why (comparisons made after scoring, reported, not ruled)
**Synthetic: the start, not the energy.** The minimum F1 found from the truth has LOWER energy than the one reached from birth in 19 of
20 free cases (median ΔJ 105, the two 18 cm apart) and 13 of 20 wall cases. From birth the solve stops in a worse local minimum. This is the
spec's pre-written case "fails from birth, passes from the truth ⇒ the model needs an initialiser".

**Webots: the energy does not pin depth.** Here the birth-started minimum is lower than the truth-started one in 7 of 16 (TRUE masks),
higher in 9, with a median difference of only 2 units of J, while the two sit 7 cm apart in depth. The energy has several near-equal
minima along depth (with the card's box against a reclined back, F2 of the follow-ups); the local Laplace σ (5 cm) cannot represent that,
so R3 fails on depth and centre. Even from the truth this energy missed depth by 3.5 cm.

**Camera only:** the birth minimum is LOWER than the truth's in 12 of 16 Webots and 13 of 20 synthetic wall cases, front wrong in about
half: the camera energy alone prefers wrong boxes (as the first probe found).

## The single frontal look (owner's addition, report-only)
| | width | depth | centre |
|---|---|---|---|
| Webots TRUE, look 0 alone: median error | **1.7 cm** | 18.7 cm | 8.1 cm |
| R3 (truth within 2 σ, of 16) | **16** | 0 | 4 |
| Synthetic, look 0 alone: median w / h error | **0.2 cm** | 15 cm | |

One frontal look measures the width (the faces it sees) to 2 cm with an honest σ, better than all looks together (5.5 cm). It does not
measure depth (the faces it does not see) and its depth σ is far too small: the camera and LiDAR terms carry no depth information from
the front, and the card's proportions fill it in with false confidence.

## Diagnostic arms (per-frame engine restarted at the truth; median error, cm)
| | (c) as is | (a) camera w,h rows off | (b) camera gradient = FD of its energy |
|---|---|---|---|
| synthetic wall, width | 6.4 | **1.2** | 4.0 |
| synthetic free, width | 6.1 | **1.1** | 4.0 |
| Webots TRUE, w / d | 11.4 / 9.2 | 11.0 / 9.4 | 16.2 / 9.0 |
Cause 1 (the camera's inward size goes into θ) is confirmed on the exact-model synthetic: removing it takes width from 6 cm to 1 cm.
Cause 2 (the GN stop point) explains a part (6 → 4 cm) and does not keep the box at the truth. Neither changes Webots: there the shape
mismatch and the flat depth dominate.

## Run time
Median 235 s per solve set (1.6 ms per energy evaluation, 4–27 frames, D 30–132): a keyframe smoother on this energy would need a large
speed-up before it could run live; with the gate failed this is not pursued.

## What it says
- The hand-written energy is right near the truth on exact geometry, but it is multi-modal: from what the robot has (its first estimate)
  it does not find the truth's basin, and on the real meshes depth is nearly flat across several minima. Neither a better solver nor the
  removal of the recursion fixes that. The decision written before running applies: size held by the class prior.
- The owner's precision-on-demand fits the data: a still, frontal, close look measures the faces it sees (width, height, front) to about
  2 cm with an honest σ; depth needs either the prior or a look that sees the side.
