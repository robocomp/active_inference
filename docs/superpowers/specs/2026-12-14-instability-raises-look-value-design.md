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

---

## Revision 1 (2026-12-14, owner: "3-way split plus the bed fixes")

### Why the revision

tourDYw_p2, bed_29: the engine ALREADY turns large innovations into a larger σ — the volatility path
(`PersistentEngine::learn_volatility`, spike-and-slab on "moved in this interval"). There it misfired. A non-converged fit of a
partial view while turning was scored as "moved"; the slab carries the class size prior on (H, w, h) ("a different instance may
be in the slot"), so Q on the size grew ×500, σ blew up, and the association gate (centre Mahalanobis only) then admitted the
robot's own tray (z 0.79–0.80 m, < 0.3 m from the camera) and a floor-spanning mask as "bed". A λ̂ on R stacked on top would
double-count the same innovations and widen the gate further.

### The model: every innovation has THREE explanations, and the responsibilities route it

For each measured update with step s, predicted P̄ and posterior P:

| hypothesis | likelihood of s | prior | updates |
|---|---|---|---|
| **noise** (inlier of an object that stayed; noise λ·R) | N(0, P̄ + λ̂R) | (1−π_m)(1−π_o) | λ's Gamma posterior (§GF2) |
| **moved** (the object moved in the interval) | N(0, P̄ + M) on the data factor | π_m = 1 − e^{−r·Δt} | the volatility statistic (Q) |
| **outlier** (the mask is another object's) | N(0, S + σ_o²) | (1−π_m)π_o | nothing (the frame is tempered) |

* The engine's P(moved) becomes the THREE-way posterior: its log odds subtract log[(1 − π_o) + π_o·N_out/N_in] (GF1's outlier
  mixture evidence, `outlier_mixture_log_evidence`) from the stayed side. This is "volatility's own statistic gets the matching
  factor": E[w²] = P₃(moved)·E[v² | moved, data].
* GF1's existing combination P(outlier) = (1 − w_raw)(1 − P(moved)) is then EXACTLY the three-way posterior of "outlier", and
  r_noise = w_raw·(1 − P(moved)) is exactly the three-way posterior of "noise" (algebra in `countable_frame_fe.h`). λ learns only
  from r_noise; a moved or an outlier frame does not inflate λ.
* "noise" is relative to λ̂R: the update runs at λ̂R, so S, d² and the moved/outlier Bayes factors are all taken against the
  learned noise. A run of large innovations raises λ̂ (the noise branch), which in turn lowers both the moved and the outlier
  odds of the next one — the double-count the coordinator flagged cannot happen, because one innovation is split, not copied.

### "Moved" needs a converged fit — a likelihood term, not a gate

An update whose damped Gauss–Newton did not converge already reports P = P̄ + d·dᵀ (d the kept move, θ̂ − θ̄, F1 round 9 /
WF1): "the frame told us nothing reliable about where θ is, beyond the point we stopped at". The move statistic must read the
data the same way. The data factor (Λ, η) that feeds the moved/stayed Bayes factor is given the SAME location uncertainty d·dᵀ:
Λ' = (Λ⁻¹ + ddᵀ)⁻¹ = Λ − Λd dᵀΛ/(1 + dᵀΛd), η' = η − Λd·(dᵀη)/(1 + dᵀΛd) (Sherman–Morrison, nothing singular inverted).
A displacement ALONG the direction the fit was still moving then carries no move evidence; a converged update (the engine's
existing, flagged stop rule) is unchanged bit for bit. Continuous in d; no new threshold (the converged/capped switch is the
engine's existing flagged one; this term rides on its capped branch).

### A move does not free the size unless the evidence is for "a different object in the slot"

The single slab M = diag(move², move², σ²_H, σ²_w, σ²_h, rot²) is split into two hypotheses:
* **same object moved**: M_same = diag(move², move², 0, 0, 0, rot²) — a pose jump; the size is the object's own.
* **replaced** (a different instance of the class in the slot): M_repl = the full M (size by the class prior).

with prior shares (1 − ρ_r, ρ_r) of the class's move rate, ρ_r = `replace_share` in the manifest's `[prior.permanence]`, with
its own source. A class that does not declare it keeps today's single slab (ρ_r = 1, bit for bit). The size's E[w²] gets only
P(replaced | data)·E[v² | replaced, data]; P(moved) for GF1 is the sum of both.

### Self-body in UPDATES, and size-aware association (bed faults b, c)

* (b) The robot's own body (top plate / tray, `rc::self_body`, the BirthSelfBody model) is owned in updates too: (i) the
  association likelihood of a detection is multiplied by its world fraction f (its log enters the association statistic as
  −2 ln f); (ii) each update point's information is multiplied by its own P_world (R/P_world, the mixture weight of "this point
  is the world's"), so a body point that slips through carries no information. Same σ (AI2SigmaBaseM), same silhouette.
* (c) Association scores extent and height, not only the centre: the detection's robust spans along the track's axes and its
  vertical span are compared with the belief's solid envelope under a ONE-SIDED (censored) Gaussian — a partial view may show
  less than the object, never more: t = Σ max(0, e_obs − e)²/(var_e + var_obs). The gate is the existing gate's TAIL
  PROBABILITY carried to the joint statistic (χ²₂ + Σ one-sided χ²₁ terms, ½δ₀ + ½χ²₁ each), so no new gate constant.

### Findings carried from the first build pass (the λ̂ part, §GF2)

* **The offer stays at base R.** `predicted_gain` builds its own FrameLatents (noise_scale = 1) and reuses the latents'
  UNSCALED marginals. If the offered look also ran at λ̂R its gain would be nearly invariant (Σ and the look's information scale
  together), so the design's "a larger honest Σ raises the look value" REQUIRES the offer to price a calibrated, standing look.
* **Ego-motion is already in R.** The update's camera R carries the fresh ego-motion latent (`fresh_cam`: MotionCm·motion·
  periphery, or the measured ZED timing on the flagged path); the offer prices a STANDING look (no fresh share). A moving glance
  is therefore already worth less than a stop; nothing is added.
* **λ̂ < 1 is held by the class prior.** If R over-states a class's real noise, q < k and λ̂ falls; the hyperprior (shape
  α₀ = 33 = n/2 of the 66-frame calibration of the camera boundary error, mean = the class's other instances' pooled λ) holds
  it near the calibration until the data outweigh it. No floor at 1 (that would be a clamp).
* **NEES caveat.** λ̂ makes σ honest about the MEASUREMENT noise. With no process noise, P still shrinks as 1/N_eff, so a
  genuinely time-varying truth (a swinging size) keeps NEES ~ N_eff, not ~k. Covering a changing truth is the volatility's job
  (Q), now gated by the converged/replaced terms above — the two no longer compete for the same innovation.
* **Persistent latents do not rescale.** At ρ_cam = 1 (parked) the engine never rescales b_cam's marginal ("a change of our own
  σ is not an observation"), so λ̂ reaches the shared-error cap only through its fresh share (1 − ρ²) as the view changes.
* **Forgetting** of λ's data part is ρ_cam (the camera shared error's own view kernel), not a time constant (flagged).

### Tests (red first)

1. bed_29 replica: a partial view while turning, fit capped → P(moved) stays at its prior, σ stays honest, size kept.
2. The tray mask (z ≈ 0.8, inside the body silhouette) is not associated to a bed.
3. A floor-spanning "bed" mask is not associated to a settled bed.
4. A swinging object gains σ and look value.
5. A stable object is unchanged.
6. One freak frame barely moves anything (λ̂, Q, σ).
Plus a REPLAY (not a pass bound) on the tourDV/DW/DX/DY track logs.

## Revision 2 — what the build found (2026-12-14, for the owner)

* **The outlier branch is scored on the move's basis.** Rev 1 put GF1's step-based outlier evidence (`step_innovation` on the
  posterior step, P̄ vs P) beside the move's Bayes factor (`jump_evidence` on the UNCAPPED data factor Λ, η). They are not on one
  scale: a 0.3 m mask bleed gave log BF_move = 15603 against log BF_out = 152 (the posterior step is common-mode limited, the data
  factor is not), so "moved" won at p = 1 and the outlier branch never acted. Now the outlier is the same `jump_evidence` with a
  ONE-FRAME slab N(0, σ_o²) on the metre DOFs (σ_o = Tracker.GateFallbackM, yaw 0), prior π_o: mix = log[(1 − π_o) + π_o·BF_out].
  One frame tells "outlier" from "moved" only by prior and slab width; the next frame tells them apart by persistence. The noise
  scale's responsibility is the engine's P(stayed, inlier | data) on the same basis (`last_stay_inlier_p`). GF1's step-based
  weight still tempers the frame (unchanged).
* **Parked, a rocking object raises λ̂ but not σ** (test `instability_sigma_parked_known_failing`). λ̂ scales the per-point R
  (averaged away by the Woodbury common mode) and the per-frame common-mode budget fresh_cam, which is 0 when parked; the
  persistent b_cam floor (σ_cx ≈ 1 cm) holds σ. The look value does rise (the offer prices a standing look at base R against a
  larger λ̂-weighted posterior). Open: the frame-level excess a rocking object makes is a per-frame common-mode term that has no
  budget while parked; λ̂ needs one to act on (owner decision).
* **While moving, the ρ_cam forgetting leaves ~1/(1 − ρ) frames of memory** (3 at ρ = 0.7) against α₀ = 33: λ̂ cannot leave the
  prior while the view changes. ρ_cam is the camera bias's decorrelation, not the noise scale's; a separate time scale is needed
  (owner decision; flagged in rev 1).
* **Replay (approximate, diagonal, not a bound): λ̂ falls below 1 on every class** (chairs median 0.37, hood 0.62, fridge 0.72,
  table 0.83, bed 0.92). Innovations measure frame-to-frame self-consistency; error against GT on these tours is dominated by a
  persistent bias innovations cannot see. Scaling R by λ̂ < 1 therefore risks a MORE over-confident σ against GT (upper bound:
  chairs median NEES 2.0 → 4.4). Recommend: log λ̂, do not feed it to R live until a model term separates the persistent bias.

## Revision 3 — owner ruling 2026-12-14: λ̂ is LOGGED ONLY

**Ruling.** λ̂ is computed and written to the track log (`lambda_hat`), but it is NOT applied to R. The switch is
`Concept.NoiseScaleInR` and it defaults to false. The three-way split (noise / moved / outlier), self-body in updates and the
shape gate are kept. At base R the VB statistic is base R's (λ_used = 1).

**Why: the replay finding.** λ̂ fell below 1 on every class, and the error against GT is a persistent bias that innovations
cannot see.

The replay is approximate: diagonal σ, no three-way split, ρ from the view kernel, both passes, against the GT fixture. Its
"NEES after" column assumes σ ∝ √λ̂, so it is an upper bound on the effect.

| object | median λ̂ over nodes (range) | median NEES vs GT | NEES if λ̂ fed R (upper bound) |
|---|---|---|---|
| TABLE_ROUND | 0.83 (0.60–1.13) | 70.5 | 62.0 |
| FRIDGE_0 | 0.72 (0.56–1.10) | 151.4 | 176.9 |
| HOOD_0 | 0.62 (0.50–0.94) | 10.7 | 20.2 |
| BED_1 | 0.92 (0.42–1.05) | 0.4 | 0.6 |
| CHAIRs | 0.37 (0.13–1.60) | 2.0 | 4.4 |

So λ̂ does not explain the table's or the fridge's NEES. Fed into R, a λ̂ below 1 would shrink σ further against GT.

**Open (the parked gap, `instability_sigma_parked_known_failing`).** Nothing in the model widens σ for an object that a parked
robot watches rock.
- The logged λ̂ notices it: 3.8 ± 0.4 at a ±3 cm rocking.
- Even if λ̂ were applied, it would scale only the per-point R, which the Woodbury common mode averages away, and fresh_cam,
  which is 0 when parked.
- The persistent b_cam floor (σ_cx ≈ 1 cm) holds σ below the motion's rms of 2.1 cm.

λ̂ also needs its own time scale: the ρ_cam forgetting leaves about 3 frames of memory while the view changes.
