# Mask-complement probe — result (12-23)

Spec: `docs/superpowers/specs/2026-12-23-mask-complement-probe-design.md` (597193ae). Arm D2 = `--no-complement`, 56/56 runs ok,
binary from a clean worktree at 5feff6f2 (reproduction check: every shared row of D0 bit-identical on 3 scenes). Full table:
`2026-12-23-mask-complement-probe.score.txt`. One run, one scoring; no code changed.

## Verdicts (rules fixed in the spec)

| Set | cx | cy | H | w | h (depth) | yaw | C(δ) argmin | camera depth at T*, ON → OFF |
|---|---|---|---|---|---|---|---|---|
| S1 synthetic sofas (20) | hurts | hurts | hurts | hurts | **hurts, median +14.9 cm (19/20)** | hurts | shallow 20/20 (at the −30 cm scan edge) | **−30.1 → 0.0 cm** |
| W Webots sofa/armchair (16) | hurts | hurts | hurts | hurts | **hurts, median +10.5 cm (14/16)** | hurts | 8 shallow / 8 deep | −24.0 → −5.9 cm |
| F fridge boxes (20) | helps | helps | hurts (+1.4 cm) | helps | **helps, median −17.5 cm (20/20)** | helps (tie) | shallow 17/20 | −0.1 → **+29.5 cm** |

## What it says

- **The expectation was wrong.** I predicted a depth-neutral term. It is the strongest depth term in the camera bucket, in
  both directions.
- **On a single box (fridge) it is what holds depth.** Without it the camera state drifts ~30 cm deep (nothing in the points
  bounds the back), and the solved depth error grows by 17.5 cm.
- **On a union of parts (sofa, armchair) it is the cause of the shallow pull the diagnostic found.** With it off, the camera
  state at the truth sits at the true depth on the synthetic sofas (−30.1 → 0.0 cm). The earlier suspect — the nearest-face SDF
  of the points on a union — is cleared: the point term alone is unbiased there.
- **Webots:** with it off the camera offset is −5.9 cm and the LiDAR's −6.9 cm on the same scenes (the residual offset is
  shared by both sensors). Four W scenes flip to a 90° yaw without it (armchair_free1/2, armchair_wall3 already flipped with
  it on); it holds yaw there.

## Not yet known (next step, not run)

Why a parts union makes the complement pull shallow. Candidates, to be separated by a per-part / per-face decomposition of the
complement energy along the depth line on S1 (no code change to the term):
1. **Card proportions ≠ the rendered object's proportions.** The card's fixed fractions (seat depth 0.645 …) place the
   backrest/arms where the synthetic sofa has none; predicted faces land on non-mask pixels unless the box shrinks.
2. **Self-occlusion among the object's own parts is not modelled** (the term's stated limit): a part's face hidden behind
   another part could still be charged where its pixel is outside the mask.
3. The occlusion term V against the wall the sofa stands on.

Consequence for the queue: the first-crossing camera design was queued as the sofa depth fix on the SDF suspicion. That
suspicion is refuted; the fix belongs in the complement's handling of unions.
