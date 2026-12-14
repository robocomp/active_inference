# Instability raises the value of a look — design (short)

Owner idea, 2026-12-14: "one thing the robot does not do is to look closer or/and steadier to an object that is
changing a lot in its dimensions. That unstable behaviour should offer a large amount of nats."

## Why

The per-update track logs (tourDV/DW/DX, `track_log_<agent>.csv`; analysis
`scratchpad/viewpoint/report2.md`) show that the beliefs that are most wrong are also the most confident:

- TABLE_ROUND collapses to a 0.05 × 0.52 m slab, 30–50 cm too near, with σ 3–5 cm (median NEES 16–66).
- The fridge is 30 cm off with σ 2 cm (NEES 102–167); the hood 16–87 cm off (NEES 11–69).

The look offers are scored on Σ (`EpistemicPlanner`, D-optimal ΔH on the belief's covariance, weighted by
P(detect)). A belief with a collapsed Σ therefore offers almost no nats, so the robot never goes back to the objects
that need it most. Instability is treated as noise to average away, not as news about the model.

There is one more place it is lost. `countable_frame_fe.h` (GF1) scores each frame's innovation
d² = sᵀ(P̄ − P)⁻¹s in an inlier/outlier mixture and TEMPERS frames that look like outliers. A sequence of large
innovations is read as "bad frames" and down-weighted, when it is really evidence that P is too small.

## Goals

- An object whose estimate keeps jumping by more than its own covariance predicts gets an honest, larger σ.
- That larger σ raises the expected information gain of a look, so its agent offers the epistemic affordance strongly.
- The best offer is a near, steady, unobstructed view (the "closer and steadier" part).
- A stable object is unchanged: same σ, same offers.

Non-goals: fixing the cause of a structural misfit (e.g. YOLO skipping a table top; that is feat/table-shrink and
the tourDY mask check). This design makes the misfit VISIBLE and ACTIONABLE; it does not explain it.

Anti-goals: no σ floor, no innovation threshold, no "if NIS > k then look" rule, no per-class tuned constant.

## Approaches considered

1. **Learned precision scale per object (chosen).** A latent variance scale λ on the measurement model, with a
   conjugate Gamma prior on its precision 1/λ. Each update's innovation chi-square d² (with k measured dimensions)
   updates it: shape += k/2, rate += d²/2 (with a forgetting factor so it can recover). The posterior mean of λ scales
   R in the next update, so σ tracks the actual misfit. Stable objects keep λ ≈ 1. This is the standard
   variational-Bayes adaptive-noise filter (Särkkä & Nummenmaa 2009); it replaces the hard inlier/outlier choice
   with a continuous posterior over the noise scale.
2. **Promise vs delivery.** Use the existing G5 log (`<class>_delivered.csv`: predicted vs realised entropy drop per
   update) to learn how much the planner over-promises, and inflate Σ by that. Works on the same signal, but only
   after looks have been taken, and it learns a class-level ratio, not a per-object state.
3. **Instability as its own epistemic term.** Add the variance of recent estimates directly to the look's value. That
   double-counts against Σ and is not a quantity of the generative model, so it is a heuristic.

Approach 1 is the model-level one; approach 2's log becomes its validation (the over-promise ratio should fall to ~1).

## Design

- **State.** Each instance carries (α, β) for the Gamma posterior on 1/λ. The prior is shared per class and is a
  hyperprior learned from the class's instances (the same pattern as the class priors held by each concept).
- **Update.** After each measured cycle the engine already has P̄, P and the step s (GF1). Compute d² and k there,
  update (α, β), and use λ̂ = β/α to scale the next update's R. The GF1 inlier/outlier mixture stays for single
  freak frames, but its outlier branch is now relative to λ̂R, so a run of large steps raises λ̂ instead of being
  repeatedly tempered away.
- **Recovery.** Forgetting on (α, β) per update (exponential, its time constant expressed in updates, set from the
  class's measured update rate, not tuned) lets λ̂ fall back once the estimate settles.
- **Look value.** No change to `EpistemicPlanner`: it already scores ΔH on Σ, and Σ is now honest. "Closer and
  steadier" comes from the existing sensor half (P(detect), stand-off band) plus the view's own measurement noise,
  which grows with range and ego-motion; if a view's R does not already include ego-motion, add the
  interaction-matrix term the controller uses (CLAUDE.md modelling note) so a moving glance is worth less than a stop.
- **Where.** The shared countable engine (`countable_frame_fe.h` + the persistent update), so every countable class
  gets it. Hood and cabinet follow if their update path exposes P̄, P and s.
- **Logging.** Add λ̂ and d² to the track log, so the tours show it working.

## Tests (red first)

- An object whose true size swings between two values every few frames: its λ̂ rises, σ covers the swing (NEES ~ k),
  and the planner's best face gain rises by a large factor against the same object held still.
- A stable object: λ̂ stays within a few percent of 1 and its offers are unchanged (gain within a small tolerance).
- One freak frame in a stable track: tempered by GF1 as today; λ̂ barely moves.
- Replay check (not a pass bound): on tourDV/DW/DX tracks, TABLE_ROUND's and the fridge's NEES fall toward k, and
  the chairs' NEES (already ~1) do not change.

## Left to the builder

The forgetting time constant's derivation, the exact class hyperprior form, and where in the persistent update λ̂
enters R. Every constant introduced must be justified in a comment and flagged if not derived.
