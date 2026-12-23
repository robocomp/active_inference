# Mask-complement probe — does the rendered-mask term help? (design, 12-23)

Owner 12-23: "we haven't tested the creation of a synthetic mask from the object model, compared with the retina's mask. Could
that likelihood improve the current results?" Then: "write the probe design and run it".

## What already exists (found while designing)

The two-sided mask comparison is already in the engine. `countable_mask_complement.h` (owner-approved 12-13, the dining-table
misfit):
- renders the model's camera-facing faces as quadrature samples;
- scores each sample's pixel against the retina mask. An OUTSIDE label where the model is visible costs
  −log(1 − a·κ), with κ from the class's mask pixel error rate ε;
- treats occlusion (walls, other objects' boxes), transmission and the image border as unknown, not as background.

The other half — mask pixels the model doesn't explain — is the point channel. Together they are the render-and-compare
likelihood at silhouette level.

It runs in the camera bucket: `CountableEngineModel::accumulate_camera_extra` → `accumulate_mask_complement`, evaluated at the
camera state c. Every frame of every scene in the frontal-depth diagnostic carried it, rebuilt: logs "240..292 frames carry the
camera mask complement, N rebuilt", all 112 runs. So the diagnostic's finding — the camera state sits ~30 cm shallower than the
truth on the sofas — was measured with the term ON.

The owner's question therefore becomes a counterfactual: what does the term contribute, per DOF, and along depth?

## Arm

**D2 = D0 + `--no-complement`.** The replay flag already exists: it drops `frame.complement` before every update. There is no
code change. Same sets S1 (20 synthetic wall sofas), W (16 Webots TRUE live), F (20 fridge boxes); same `--front-diag` output
(E, T, S0–S3 rows, depth scan); the latent rows LE/LT come in the same output (the reproduction check showed the current binary writes them after T).

The binary is built from a clean worktree at 5feff6f2, so the cylinder plan's in-progress engine edit cannot enter. Reproduction
check first: D0 on syn_wall00, sofa_wall1_true_live and syn_fridge00 with this binary must be `cmp`-identical to
`frontdiag/run/D0`.

## Measures (fixed before the run)

1. **Per-DOF effect on the frontal solve E.** For each scene and each DOF (cx, cy, H, w, h, yaw), the paired error
   |θ_E(D0) − θ_T| against |θ_E(D2) − θ_T| (yaw wrapped). The term **helps** that DOF in a set if D0's error is the smaller in
   ≥ half the scenes AND the median paired difference is < 0. It **hurts** under the mirror condition. Otherwise **neutral**.
   (Half = the same majority rule as the diagnostic; no new constant.)
2. **The term's depth profile.** C(δ) = J_D0(δ) − J_D2(δ) along the scan, latents re-solved in both. Report:
   - its argmin, classed *at truth* (|δ_c| ≤ 2 cm, the grid step), *shallow* (< −2 cm) or *deep* (> +2 cm);
   - its depth width σ_c = 0.02/√(curvature at 0), classed *depth-informative* if σ_c < 8 cm (the diagnostic's flatness
     constant).

   This is the term's marginal contribution, not its isolated energy; that is the quantity that matters for the solve.
3. **The camera pull at the truth.** The LE/LT latent rows: the camera state's depth offset from θ at T*, D0 against D2. Does
   the complement hold the camera state at the true depth, or is it the reason it leaves?

## Expectation, stated before the run

From the geometry: a frontal silhouette barely changes with depth, so C(δ) should be flat or weak (σ_c ≥ 8 cm) on S1 and W. The
term should help w (anti-inflation) and possibly yaw, and be neutral on depth. If instead it pulls shallow, it is part of the
camera bias the diagnostic found, and the first-crossing design must account for it.

## Decision table

| Result | Next |
|---|---|
| helps w/yaw, depth neutral or flat | keep it; the sofa depth fix stays the first-crossing term (queued) |
| pulls depth shallow (argmin shallow in ≥ half, LE/LT pull shrinks without it) | it shares the blame; the first-crossing design must also cover the complement's visibility (it samples faces, not rays) |
| hurts any DOF in a set | report to the owner with the scenes; no change without a design |
| neutral everywhere | it adds nothing on these scenes; a deeper render (RGB-D ROI) is the first-crossing term, already queued |

## Non-goals

No code change, no new term, no tuning. One run, one scoring. The score reads errors against the truth only after the run is
complete.
