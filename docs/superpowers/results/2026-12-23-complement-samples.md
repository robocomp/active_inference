# Complement per-sample inspection — result (12-23)

Spec: `2026-12-23-complement-union-probe-design.md`, Amendment 1 (5df84a85, rule fixed before running). Tool `--complement-samples`
(41d84a60 on `probe/complement-union`; old modes byte-identical, sum check worst 1.6e-15). 56/56 ok, one scoring:
`…complement-samples.score.txt`.

## Verdict (S1, by the rule): CONFIRMED — the outline strip

| set | drop carried by: in / **strip** (\|z\| ≤ 2) / out | complement energy at the truth: strip / out | drop by viewing angle, cos ψ ≥ 0.6 |
|---|---|---|---|
| S1 synthetic sofas | −32 % / **+132 %** / 0 % | **95 %** / 0 % | 56 % |
| F fridge boxes | −2 % / **+102 %** / 0 % | **96 %** / 0 % | 53 % |
| W Webots | −23 % / +68 % / +70 % | 65 % / 34 % | 66 % |

- **With an exact model and a perfect mask, the complement's energy at the truth is almost all outline blur** (95–96 %),
  none of it from faces that really fall outside the mask. Its drop toward a shallower box is entirely those strip samples.
- **It is the outline, not grazing faces.** P3 named edge-on faces; per sample, more than half the drop comes from faces seen
  nearly head-on (cos ψ ≥ 0.6). Every visible face's outermost samples sit within ~2σ_px of the mask edge, pay c ≈ ½, and
  get cheaper as the box shrinks inside the mask.
- **Webots adds real mismatch:** a third of the energy at the truth is on samples clearly outside the mask (z < −2): the real
  object's shape and the mask differ from the card's box. That half is a geometry/mask question, separate from the blur.

## Reading

The term charges c = 1 − Φ(s/σ_px), the probability that a sample's pixel is outside the mask, but treats the model's own
coverage of that pixel as certain (a = V·(1−τ)·P_in carries no outline uncertainty). A correct model therefore pays ½ per
outline sample, and the only way to stop paying is to pull the silhouette inside the mask by ~2σ_px — a shrink bias built into
the term. On a single box the camera points (and the LiDAR) push back; on a union of parts they do not, and the box loses ~30 cm
of depth. The same mechanism fits the 12-21 finding "mask term alone biased small".

## Next (owner decides)

A design for the complement's outline: score each sample's label against the model's own coverage probability near its
outline (a soft predicted silhouette, the same σ_px on both sides), so that a correct outline costs nothing in expectation —
the symmetric render-and-compare form. No code changes before that design is approved.
