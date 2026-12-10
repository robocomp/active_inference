# OF1 case 3: one persistent posterior per support hypothesis (design, 2026-12-10)

Owner choice (12-10), replacing the rejected prior swap (PS1). Source of the defect: Fable engine review 2026-12-10 §7.1, §7.2, §1.2
and §6; PS1 state note `.superpowers/sdd/2026-12-09-on-furniture-support/ps1-state.md`.

## The defect

A `rests_on` body (a cup) keeps ONE persistent posterior whose span base is the support mixture's MOMENT-MATCHED base
b̄ = Σ r_k μ_k, σ_b² = Σ r_k (σ_k² + (μ_k − b̄)²). The H prior N(b̄ + h̄, σ_h² + σ_b²) and the short-height hinge enter that posterior
once, at its first update, at whatever b̄ the readout gave then.

- At r = 0.5 / 0.5 floor / table the base is 0.375 m with σ_b ≈ 0.37 m: a cup bottom no hypothesis wants.
- Case 3 (a cup on the floor under the table): the first update runs at the prior-only base (the table's footprint holds the
  centre, b̄ ≈ 0.73); the H prior and the hinge enter there, and the posterior keeps H near the table top after the readout has
  moved to the floor (+24.6 σ).
- PS1 swapped the entered prior when b̄ moved: exact float `!=`, a hard hinge on/off at the mean, and a recorded entry that can
  differ from what the engine entered. Rejected.

## The model

The support is a discrete latent k ∈ {floor, unmodelled surface, each support node in the room} (the stager's candidate set,
unchanged). Given k the body is the OF1 body: base b ~ N(μ_k, σ_k²), own height h = H − b ~ N(h̄, σ_h²) (+ the class's short-height
prior), contact point uniform on k's top. So

    p(y_1:t, k) = π_k · p(c | k) · p(y_1:t | k),

and the posterior over k is r_k ∝ π̂_k · p(c | k) · p(y_1:t | k).

- **One persistent engine per hypothesis.** Hypothesis k owns a full `CountableBelief` whose span base is k's own top (μ_k, σ_k²),
  never the mixture's. Its class prior (H centred at μ_k + h̄, variance σ_h² + σ_k²) and its short-height hinge enter ONCE, at its own
  first measured update, by the engine's existing once-only mechanism. Nothing is ever swapped. Every hypothesis receives the same
  frames.
- **The evidence.** p(y_1:t | k) = Π_t p(y_t | y_<t, k). Each update's term is the engine's Laplace evidence at the mode it reached:
  log p(y_t | y_<t, k) ≈ −J(x̂) − ½ log det(𝟙 + P̄ W), with J = the data energy + ½ (x̂ − x̄)ᵀ P̄⁻¹ (x̂ − x̄) the GN accepted against,
  P̄ the predicted prior, W the information the posterior keeps (`PersistentEngine::last_log_evidence`, new, read-only: it changes
  no state). At a first update x̄, P̄ are the class prior centred at k's base, so the first term is the prior predictive and carries
  the "which base explains the top" information that the separate data-only H likelihood carried before. That term (the
  `height_evidence()` extraction) is not used for r any more.
- **The contact term** p(c | k) is the stager's footprint likelihood (mass_k / A_k, 1 / A_room for floor and unmodelled) at hypothesis
  k's own xy posterior. It is a prior on the contact point, not data, so it is evaluated fresh at each readout and never summed.
  The engines' common class xy prior is the same for every k and cancels.
- **The published belief** is the mixture: θ̄ = Σ r_k θ_k (yaw on the MAP hypothesis's branch), Σ = Σ r_k (Σ_k + d_k d_kᵀ), span base
  moment-matched over the hypotheses' bases, built on a copy of the most responsible engine (so engine-side queries read one real
  posterior). For r_k = 1 it IS hypothesis k's posterior, bit for bit. Consumers that need the hypotheses (approach standoff,
  seniority / occupancy weights) read r_k (`inst.support_r`) as today.
- **Birth and pruning.** The bank is born with the instance: one hypothesis per candidate. A candidate that appears later is born
  at that update from the published mean (a data seed), and its accumulated log evidence starts at the prior-weighted mixture
  evidence of the existing hypotheses ("the past data are as probable under k as under the model so far", stated approximation:
  its first update then pays the shared parameters' Occam factor once more than the others; parked). A hypothesis whose candidate
  vanished from the set is dropped (its support no longer exists). Otherwise a hypothesis leaves only when its responsibility
  underflows to exactly 0 in double (≈ e⁻⁷⁴⁵ relative to the best): that is the Bayesian outcome, and the underflow test is a
  NUMERICAL guard, not a model cut-off.
- **Numerical rule.** A NaN evidence from any hypothesis on an update means the update carries no comparable number; that update
  adds nothing to any hypothesis (flagged numerical guard). The step bound (Tracker.MaxStepM) acts per hypothesis exactly as on the
  single belief; a rejected update still contributes its evidence (the rejection protects the state, the frame was still
  observed).

## Scope / cost

- Floor-anchored and hanging classes never build a bank: their path is unchanged (goldens, replays, bed/nightstand pins).
- A resting body carries 2 + (support nodes in the room) engines; each update costs that many engine updates. The measured cost
  per update is reported in the result note.
- Task 9 (parked): with hypotheses, the approach can offer one standpoint per hypothesis, weighted by r_k, instead of the
  expectation-form standoff that landed between hypotheses. Done here if it falls out of the same inputs.

## Not changed / parked

- Frame staging (the LiDAR select box, the beam ray set, the camera band) reads the PUBLISHED span; per-hypothesis staging is
  parked (exact for r_k → 1).
- The bottom face's extra variance depends on σ_k; the energy carries no per-point log R normaliser, so hypotheses with different
  σ_k are compared without that ½ log R term on bottom-face points (stated limit; the agent does not stage that variance today).
- Replay dumps of a resting instance (Model.ReplayDump) would need one stream per hypothesis; a resting instance opens no replay
  stream (logged), parked.

## Tests (synthetic, truth off every prior)

(i) 50/50 floor / table ambiguity: no hypothesis's base is pulled toward 0.375; each keeps its own; r converges to the truth as
views arrive. (ii) OF1 case 3 passes, removed from the known failures. (iii) a bank whose evidence makes r_B = 1 publishes exactly
the posterior of a single engine entered at base B directly (the old exact-swap target). (iv) a recalled posterior (first update
done) in every hypothesis: no prior re-enters, r converges. (v) OF1 1b NEES inside its interval. All 8 OF1 end-to-end cases.
