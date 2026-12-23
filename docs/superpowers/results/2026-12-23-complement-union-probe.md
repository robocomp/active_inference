# Complement on unions — result (12-23)

Spec `docs/superpowers/specs/2026-12-23-complement-union-probe-design.md` (0fb6da65); tools c0d3611a on `probe/complement-union`
(replay reproduces D0 bit for bit on 3 scenes; with `MV_FAULT_BACK` unset the generator is byte-identical; class sums equal the
term to 1e-15). 116/116 runs ok, one scoring: `…complement-union-probe.score.txt`.

## Probe A — where the complement's pull comes from

| set | verdict (rule) | drop split self / wall / other | largest part×face drops | complement's own minimum |
|---|---|---|---|---|
| S1 synthetic sofas | **other** (18 other, 2 wall) | −2 % / +3 % / +99 % | back ±x ends, back top, arm outer faces | shallow in 20/20 |
| W Webots | **other** (16/16) | +15 % / −2 % / +87 % | arm outer faces, back top, back ±x ends | mostly shallow |
| F fridge boxes | **other** (10 other, 10 wall) | 0 / +41 % / +59 % | box ±x side faces | shallow in 19/20 (−4 … −20 cm) |
| MPB backrest-less masks | **other** (20/20) | +12 % / +2 % / +87 % | back ±x ends, back −y, arm outer faces | −30 cm (scan edge) 20/20 |

- **Self-occlusion and the supporting wall are not the cause.** Explanations 2 and 3 of the design are refuted; explanation 1
  (proportions) was already ruled out for the synthetic set.
- **The complement alone prefers a shallower box on every set, the single box included.** On the fridge the point term and the
  LiDAR outweigh it (P2), on the sofa they do not.
- **The drop sits on faces seen edge-on or at a grazing angle:** the ±x side faces (the sofa's ends, the fridge's sides) and the
  backrest top. Their image is a thin strip along the mask's outline. Their area grows with depth.

**Working hypothesis (not yet tested — the decision table's "inspect those samples" step).** A sample is charged
c = 1 − Φ(s/σ_px), the probability its pixel lies outside the mask. A correct face that projects as a strip within ~σ_px of the
outline has s ≈ 0, so c ≈ ½ on every sample, although the face is right. Its cost scales with its projected area, which grows
with depth, so the term buys energy by shrinking the box. The same would explain the 12-21 finding "the mask term alone is
biased small". The next step is the per-sample inspection: s/σ_px and the viewing angle of the samples on those faces at the truth.

## Probe B — masks missing the backrest

| DOF | complement ON vs OFF (rule) |
|---|---|
| cx | hurts (+0.09 cm, 11/20) |
| cy | helps (−0.31 cm, 12/20) |
| **H** | **hurts, 20/20, median +5.8 cm** |
| w | hurts (+0.50 cm, 19/20) |
| h (depth) | hurts by rule, median +0.29 cm (10/10 split) |
| yaw | hurts (+1.0°, 16/20) |

- Solved depth error: ON 2.6 cm, OFF 3.4 cm (whole masks: 15.0 / 0.2). The camera state at the truth is still pulled −25.6 cm
  with the term (−1.1 without), but without the backrest's points the solve leans on the LiDAR for depth.
- The missing part shows up in **height**: the complement charges the backrest's region, now outside the mask, and the box
  loses 5.8 cm of height in every scene. The study's §10 depth under-coverage does not reproduce as a depth error here; the
  amplification by the complement does, on the dimension the missing part carries.
