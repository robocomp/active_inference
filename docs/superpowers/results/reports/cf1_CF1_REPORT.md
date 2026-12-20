# CF1 — real chairs dragged to low existence by the class factor

Branch fix/cf1-class-factor-drag (worktree cf1), based on fix/cm1-class-mixups 871fc630. Not pushed, not merged.

## Q1. What made L_cls −13 on chair_321 (tour6_p1)

The cause was the SIZE SUMMARY (Λ ≈ −14), not the singleton and not a double entry of the class prior.
- The singleton took at most about 1 nat off chair_321 at that time; it was the only chair with a large p then.
- The class prior enters the persistent posterior once (at the first update), and Λ is scored on size_likelihood(), which has no prior. There is no double count.
- Synthetic box clouds (the legacy path, as in class_mixup_test) do not reproduce it: Λ stays about +6.4, even with merged-mask contamination.
- Live replays reproduce it, both before and after CM1 (replay of 271 chair dumps under crossing/*/replay with the PR1c chair prior; scratchpad /tmp/claude-1000/s/963707699821/scratchpad/cf1diag/scan_pr1c.txt). On the 91 dumps whose final posterior is chair-sized (H 0.6–1.0, w and h 0.33–0.63):
  - Pre-CM1 summary: final Λ < 0 on 3 of 91, mean +3.80, min −17.2.
  - CM1 summary: final Λ < 0 on 7 of 91, mean +1.04, min −73.4. **CM1 makes real chairs worse**; chair_110 went from −1.9 to −49.
  - Posterior ÷ class prior (Σ₀, class_prior_mean): final Λ < 0 on 0 of 91, mean +5.13, min +1.18. It agrees with the Λ that the state alone implies (chair_110 +6.7, chair_111 +7.5).
- Mechanism: the summary is a recursion of per-frame Laplace pieces, each linearised at a different point and with a different Woodbury/Schur treatment. Its information can be tighter than the posterior's and centred elsewhere. A data-only mode search on real camera clouds diverges to 5–10 m boxes, so the camera-only likelihood is ill-posed. "Linearise at the data mode" (CM1's choice between the posterior and the cloud box) cannot be made reliable.

**Not fixed here, flagged.** Replacing the persistent path's summary with posterior ÷ class prior is the model-level fix the scan supports. It has two open issues:
- The depth_unobs pseudo-prior (AI2DepthUnobsPrecision, toward the prior mean, every camera frame) leaks into a division-based summary. A posterior that differs from Σ₀ through it is not data.
- The ÷ summary has transient dips. chair_17 had a trajectory min of −1776, when H's posterior went near the prior variance for a few frames; its final value is +1.18.

Both need a model decision; I did not make one in this branch. Recommendation: do not merge CM1's cloud-box linearisation as it stands on the persistent path.

## Q2. Is the singleton inhibition a model?

No. It subtracted p_j for every sibling with a larger Λ, at any distance. The weakest of four real chairs lost about 3 nats for being the fourth chair. A duplicate on the same cloud lost only its twin's p (about 1 nat) and stayed a confident chair.

Porting VO1's cardinality part (fix/vo1-volatility-singleton 835fd2a9, without the volatility or size-jump parts) fixes the dining-set drag. It adds:
- A Poisson(λ) count prior per room. Chair λ = 4 gives odds 4/(m+1) ≥ 1 for m ≤ 3.
- Exclusion weighted by the merge sweep's one_or_two P(one object).

It does NOT fix chair_321's −14, which is the size summary (Q1).

One correction to VO1, made here. VO1 added log P(distinct) = Σ log(1 − p_j w_ij) to the LOG-ODDS. P(distinct) is the probability of a second, independent condition, so it must multiply the class PROBABILITY:

P_cls = σ(logit π + Λ + cardinality) · Π_j (1 − p_j w_ij)

With VO1's form, a duplicate with Λ +7.4 on one chair's cloud kept L = +4.2 (P 0.985). With the product it gets P ≈ 0.01. For a weak Λ the two forms agree. argued_against is now "L_cls below the label-only logit".

## Q3. Fix and test

- New test countable_concept/tests/dining_set_class_test.cpp:
  - Setup: four chairs on a 0.6 m square around a table, with 30 frames each of all faces plus the top; a duplicate seeded 0.3 m off chair 0 and fitted to chair 0's clouds. It uses the agent's Λ, the agent's one_or_two with the chair tracker's values, and the class step iterated to its fixed point.
  - Asserts, all from the model:
    - Each chair's L_cls in the set is ≥ its L_cls alone, and P > ½.
    - The weaker of the pair on one cloud has P < ½ and is argued against; the stronger keeps P > ½.
    - The other three keep P > ½.
  - Red runs:
    - With SingletonInhibition = 1 (HEAD): chairs 0, 2 and 3 lost 3.0, 1.0 and 2.0 nats against alone, and the duplicate kept P 0.992.
    - With VO1's log-odds exclusion: the duplicate kept P 0.985.
  - Green after the fix.
- Ported from VO1: common/concept_manifest/cardinality.h; the [prior.cardinality] blocks in seven manifests (the permanence-text edits were not taken); cardinality_rate in countable_config; the p_one matrix in apply_class_factor; SingletonInhibition removed from seven configs and the ub1_box fixture and refused in config_migration_test; VO1's class_factor_test cases.

## Flags

- FilterLog is off live, so Λ is not in the live logs; every number above comes from replays.
- The chair λ = 4 is VO1's uncited convention, not measured.
- MergeSplitProb 0.0178 enters the pair weight and is RO5's flagged in-sample value.

## Round 2 (coordinator ruling: option 5) — commit 9eb208f2

What was built:
- The persistent summary is now the posterior's (H, w, h) marginal with what is not data divided out:
  - (i) the class prior N(μ₀, Σ₀), entered once;
  - (ii) the short-height prior's once-entered quadratic.
- It is recomputed on every update whose GN converged.
- class_log_evidence reads the likelihood in canonical form (D, η). It inverts only D + Σ_class⁻¹, never D. For a PSD moment-form summary this is the same number as before.
- CM1's cloud-box linearisation is reverted.

The depth_unobs pseudo-prior (iii) is NOT divided. This was measured, and it is flagged in the code.
- It is a camera-channel term on θ + the persistent shared camera offset, so its share of the posterior cannot be separated frame by frame.
- Dividing its raw precision per frame removed more than the posterior holds: chair_90's w, h became indefinite, Λ −1.1.
- Dividing the offset-diluted per-frame share, eff(J) = J(I + PcJ)⁻¹, over-counts, because the offset is the same in every frame. On the 91 replays: 26 trajectories went below −5 and 8 final values below 0.
- Left in, it acts as data only along an extent the cloud does not span.

Also tried and rejected: per-update increments (Σ⁻¹_post − P̄⁻¹). They read mode moves that carry no information as slopes; Λ reached −4417 on chair_40.

The dips:
- **The −1776 (chair_17).** On non-converged GN updates the engine keeps P̄. The learned volatility e^ω (ω_H ≈ −5.7, so Q ≈ 0.0033 m², comparable to Σ₀ = 0.0049) makes predict_theta_on relax Σ by about half per step, while the mean is held (that function's flagged "mean term ≈1e-6" assumes the configured Q). Divided, that reads as a slope with no curvature. Fix: skip non-converged updates. chair_17 now bottoms at −34.6.
- **The other dips** (chair_44 −61: posterior 1.48 × 0.33; chair_86 −12.9: 0.32 × 1.0; chair_17: H 0.55, h 0.23) occur where the posterior itself is not chair-shaped at that frame. Λ is right to say so.

Scan over the 91 chair-sized live posteriors:
- Final Λ < 0: 0 (was 3 before CM1, 7 with CM1); mean +5.18; min +1.18.
- 3 transients below −5.

Acceptance:
- dining_set_class_test passes.
- class_mixup_test is RED on its 2 armchair-as-bed cases (P 0.97). Its 5 other cases pass, and the same holds with persistent=true.
  - Cause: at the bed-sized posterior, the mixture gives the armchair's faces to clutter, and the data have zero (w, h) information there. A Laplace about the posterior cannot see the other mode.
  - Passing it needs one of two things: an evidence term at the alternative's own mode (CM1's idea, made per-hypothesis), or camera visibility (the interior points as ranges contradicting the box).
- Suite: class_mixup_test plus the two known motion_weight failures.
