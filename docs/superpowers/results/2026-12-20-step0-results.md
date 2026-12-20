# Step 0 of the Fable plan — results (2026-12-20)

Instruments only; **no engine change**. All numbers are offline replays of the live dumps, bit-identical to live
(`countable_concept/tests/build/replay`), plus a synthetic reproduction (`countable_concept/tests/step0_cap_repro_test.cpp`).
Tapes: sofa s11 s12 s13 s16 (s16 = the armchair, labelled sofa) s17; bed b28 b29 b30 (b30 = the radiator phantom).
Matrix: `2026-12-20-step0/matrix.txt` (72 replays, 24 in parallel).

## Go/stop: GO. Both step-0 questions are answered and both faults reproduce in a synthetic test.

### Fault 1: why updates cap. The footprint "unobserved-axis" boost makes the energy discontinuous

`accumulate_footprint` (`countable_belief.cpp` ~775) adds a precision `depth_unobs_precision · (1 − two_sided)` to w and h.
`two_sided_fraction` is a **hard count** of points beyond a fixed band ±δ (0.10 m), and it is a function of θ (the points are
expressed in the box frame). Every θ step that moves a point across ±δ changes the precision in a jump. On the sofa,
`AI2DepthUnobsPrecision = 20000 /m²` and the residual to the 1.95 m prior is up to ~1 m, so one point crossing is worth
hundreds of nats. The Gauss-Newton prediction never matches the actual change, so steps are rejected, λ climbs, and the
update ends at `gn_iters_max` (25) with its information thrown away (`capped_discount`).

- **Counterfactual `--depth-unobs 0`** (this term alone off) cuts capping: b28 28→0 %, b29 2→0 %, b30 14→0 %, s16 20→0 %,
  s13 38→6 %, s12 52→25 %, **s17 100→9 %**. No other single switch does this. Mask-complement off (`nc`) helps whole
  views but wrecks the bed shape (w 1.70, d 2.1, H 0.3). More iterations (`it100`) does not help.
- **Synthetic:** a cut one-face view, cy swept in 10 µm steps. With the boost at 20000 the largest change per step is
  **1727 nats** (mean 0.48). With the boost off the largest is 0.29 nats.
- The existing gradient-consistency test (`persistent_belief_test` `energy_gradient_consistent`) states that it holds
  "two-sidedness" fixed, so it never sees the jump.
- **Left over (s12 25 %, s11 59 % with everything off):** with complement, top and footprint all off, the camera-point term
  itself still zig-zags in H on the cut view (`gn_s17_all_off.csv`: H steps +2.4σ, −3.1σ, +2.6σ …). This is the box-surface
  facet switch at the top edge (`camera_box_rays`: the min over facets). It is a second, smaller kink.

The boost is also a threshold construction (a hard ±δ band count) of the kind CLAUDE.md asks us to avoid. The model-level
replacement belongs in step 3 (the visible-part observation model), which replaces "one face seen" with explicit per-face
visibility. A stop-gap would be to evaluate `two_sided` once per update at the update's starting θ (staged, like the wall
staging), which makes the energy smooth within the GN.

### Fault 2: why the camera stops counting (Itr_cam = 0). A ratchet on a lifelong look history

`LookHistory::add` (`common/capture_clock/capture_clock.h:296`) gives a capture the nominal looks it adds **beyond the
running maximum** `u` (`span = max(0, nominal(N_eff) − u)`). N_eff = n²/S over the object's whole life, with the pooled ACF
(r_inf 0.495, sup N_eff 2.02).

- Live sofa_12: during the stare the fitter weighed captures every ~0.7 s (span 5–7 per capture; 3780 nominal looks by
  cycle 596). From cycle 595 the captures came every ~0.09 s, and each fast capture is highly correlated with the recent
  ones, so **N_eff falls** below its maximum. The span is 0 from cycle 597 to the end of the tape (542 updates), **including
  the new viewpoints at cycles 1272 and 2475** (npts 41766 and 20436). The camera channel is then weighted 0 for ever, and
  LiDAR (weight 1) reshapes the box alone, which is the reshape the owner saw.
- **Synthetic:** 850 captures at 0.7 s and then 0.09 s. The span is 0 from the first fast capture (index 851) onward.
- The ACF is a *within-cell* statistic (same view), but the history is per object. A new viewpoint is not a correlated
  repeat, yet it is charged as one.

The model-level fix: a look history **per view cell** (or ACF conditioned on the viewpoint change), so new views count, plus
no ratchet loss when the rate changes. This is where the owner's "frontal, still, uncut views must count more" enters as
model, not as a gate.

### Not done in step 0

- sofa_11's image (side cut or end view): there is no saved image, and the tape holds points only. Still open.
- Per-class bench report (cap rate, σ under stare, channel attribution): the matrix above covers the 8 live tapes. The
  stage-1 bench objects (bed/nightstand/toilet, 0–3 % capped per Fable) were not rerun.

## Tool changes (tool-only, engine untouched)

`countable_concept/tools/replay/replay.cpp` counterfactuals: `--no-complement`, `--top-precision X`, `--depth-unobs X`,
`--gn-iters N`. Diagnostics: `--frames FILE` (per-update look weights and dt), `--gn-trace FILE` (per-GN-step channel
energies and undamped step in σ). `--to N` now exits early.
