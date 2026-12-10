# OF1 result: objects that rest on furniture, end to end (synthetic)

Date 2026-12-09. Branch `feat/of1-on-furniture`. Plan `docs/superpowers/plans/2026-12-09-on-furniture-support.md`, Task 10.
Spec `docs/superpowers/specs/2026-12-09-on-furniture-support-design.md`.

## What was run

`countable_concept/tests/of1_end_to_end_test.cpp` is graph-free. It builds the support candidates directly, as
`collect_support_candidates` would return them. It renders the cup's clouds as first-hit camera views of a true scene. It then
drives them through the agent's own tracker cycle (`trk::run_cycle`, with the marginalised birth plausibility and the
support-weighted claims) and through a copy of the fitter's engine side:

- the lazy init stages the prior-only base before the belief is rebuilt, then applies `seed_height`;
- every update stages the base from the cumulative beliefs (`support::stage_support`, never `step()`);
- `update_guarded`'s step bound is applied.

The class is the `of1_cup` test fixture. Truth is not the prior: the table publishes its top at 0.74 ± 0.03 and its true top
is 0.77. The cup's own height prior is 0.10 ± 0.03 and its true own height is 0.085. The footprint is 0.07 × 0.09 against the
class's 0.08 × 0.08. The room is 5 × 4 m.

## Results, case by case

**(1) On the table, 50 seeds.** Every seed gave exactly one track. r_table was above 0.99 in 50 of 50 (minimum 0.99585). The H
error was within 2σ in 50 of 50 (mean error +2.0 mm, mean σ_H 28.2 mm). The base error |b̄ − 0.77| was within σ_b in 50 of 50
(worst 0.75 σ_b; b̄ = 0.7402 ± 0.0397).

NEES was run in two synthetic worlds:

- **(1a), the brief's world (depth noise only).** NEES mean 0.005, outside [0.647, 1.428]. This was expected before the run.
  The persistent path carries the camera detector's boundary error b_cam (σ 0.0289 m, a measured value), which does not
  average over frames, so σ_H cannot fall much below it. A world that never draws that error must give NEES ≪ 1.
- **(1b), every cloud of a run displaced by a b_cam drawn from the model's own prior.** NEES mean **4.19**, outside the
  interval. This is a known failure, diagnosed below. Without the one outlier seed the other 49 average 0.93.

**(2) On the floor in the open.** r_floor 0.9696 and r_unmodelled 0.0304, so the floor is the most responsible support.
b̄ = 0.0243 ± 0.154, so |b̄| is within σ_b.

The brief's bound b̄ < 1e-3 is **not reachable under the fixture's priors**, and the reason is in the model itself. The floor and
the unmodelled surface share the footprint likelihood 1/A_room. Their responsibility ratio is therefore the prior ratio (0.15 /
0.05) times the height likelihood ratio, about 1/93. That gives r_unmodelled ≈ 0.03 and b̄ ≈ 0.03 · 0.80 = 0.024 m. The measured
0.0243 equals r_unmodelled · 0.80. Following the Task 4 ruling, a replacement check was used and no prior was moved.

**(3) On the floor under the table.** r_floor 0.9665, so the floor is the most responsible support, and the cup was born
once. The **H belief is wrong**, however: H = 0.5175 ± 0.0176 against a true top of 0.085, an error of +25σ. This is a known
failure with the same cause as (1b), diagnosed below.

**(4) Table top republished 0.74 → 0.78 mid-run.** The base was 0.7402 before the republish. The first update after it staged
0.7801, which equals an independently computed readout of the new candidates (0.7801). It then stayed at 0.7801 for 10 more
updates. H stayed at 0.8570 → 0.8571, |ΔH| 0.0000 against σ_H 0.0282.

**(5) Cup moved table → floor** (0.45 → 0.80 m along x, across the table edge at 0.60). After the move there was one track and
one birth.

The switch latency was predicted three ways. Each prediction is the same `readout()` the agent calls, evaluated on evidence
pooled by information weight. The per-frame H information is the one measured on the table: j = 2473 /m², after N = 20 updates
holding 49463 /m². The three cases differ only in the forgetting at the move update:

| prediction | Q_H at the move update | leaves the table (r_table < 0.5) | floor most responsible |
|---|---|---|---|
| A: no response to the move | 1.6e-13 m² throughout | n = 6 | **n = 158** |
| B: permanence spike, closed form | jump_var_H = σ_h² = 9e-4 m² | n = 1 | n = 4 |
| C: the engine's inferred volatility, value read after the update | 0.0234 m² | n = 1 | n = 1 |
| **measured** | | **n = 1** | **n = 1** |

The measured latency matches C exactly. A shows the "memory" problem the HMM hazard was meant to solve: over cumulative
evidence with constant Q, the floor would need about 158 moved frames, because the cup's 20 table frames sit at about 9.5 times
the information-weighted distance. **As wired, the engine does not have that problem.** At the first moved frame the
permanence model's P(moved | data) is 1, the inferred Q_H rises from 1.6e-13 to 0.0234 m², and the data-only H summary forgets
the table. **No hazard or decay was added.**

**Finding:** the xy mean is **not re-acquired** after the move. It stays at (0.449, 0.002) while its σ grows to 0.25 m (0.30 m
by 150 updates); the true position is (0.80, 0.00). The H anchor follows the cloud's top. The xy does not follow, because every
moved point is about 0.35 m from the box at the old pose. Its SDF responsibility is about 0, so the frame carries no xy
information. The support readout reaches the right answer, the floor, but only through the height term. The footprint term is
evaluated at the wrong xy.

**(6) Tray on the table** (mixture level; the tray candidate is hand-built, π = one `on` node's share). r_tray 0.9386,
r_table 0.0610. b̄ = 0.7870 ± 0.0167 against a tray top of 0.790, and H = 0.8774 against a truth of 0.8750.

**(7) Ambiguous overhang** (centre on the table edge). The views come first from the off-table side, then sweep over the table.
σ_b went 0.1698 at the prior-only staging → 0.0470 at update 6 → **rose to 0.0476** at update 12 → 0.0475 at the end. The
table stayed the most responsible support (0.9917).

So σ_b does grow, but only after the first drop, and only by about 1 %. The rise comes as the centre settles onto the edge
(x 0.597 → 0.600): the table's footprint mass falls toward ½ and the unmodelled surface gains (r_unm 0.0080 → 0.0084). σ_b
cannot grow *from* the first staging. That staging is prior-only, the widest mixture the candidates allow at that xy, and the
first frame's top of 0.855 removes the floor at once.

**(8) Bit identity.** The objects_replay1 dumps (bed_1, nightstand_1..4) were replayed with the bed_replay_pin flags (with and
without `--seed-h-rule`), comparing the branch head's `replay` (0acee0e4) against main's (`mm`, b3aa84ee; main's countable and
common code is unchanged up to 4122b267). Of the 10 stdout pairs, **9 are byte-identical under `cmp`.** The exception is
**bed_1 without `--seed-h-rule`, which differs from update 11 on.** HEAD's output equals the SF1 branch's binary byte for byte
(209a2905, SF1 on main). So the difference is SF1's (the owner-ruled removal of the 0.10 m size floor), not OF1's: on that
LiDAR-only update, main's state jumped w 1.578 → 0.679 and SF1's held w 1.204. With `--seed-h-rule`, the flag set
bed_replay_pin uses, bed_1 is identical.

## Known failure: the short-height hinge (one cause for (1b) and (3))

`CountableBelief::accumulate_short_height` is a one-sided hinge. On violation (deficit = HeightPlausibleMin − own_height(H) > 0)
it adds precision PlausHeightPriorGain = 2000 /m² on H. On the persistent path it is re-entered **on every update**, through
the θ-only, unsaturated channel (`CountableEngineModel::accumulate_extra`). OF1 Task 7 made it score own_height(H) = H − b̄,
where b̄ is the staged base.

- **(1b):** one seed drew b_cam on H of −0.072 m (−2.5σ). Its observed own height fell to 0.0499, at HeightPlausibleMin = 0.05.
  From then on the hinge adds 2000 /m² per frame: σ_H went 0.028 → 0.005 = 1/√(2000 · 20), the error was −0.065, and that seed's
  NEES was 164. That one seed carries the 50-seed mean from 0.93 to 4.19.
- **(3):** the first update runs at the prior-only base. The table's footprint holds the centre, so b̄ = 0.73 ± 0.13. There
  own_height(H) = H − 0.73 < 0 (deficit about 0.23), and the hinge pins H near the table top. Its information is absorbed into
  the persistent posterior and stays after the base has moved to the floor (b̄ ≈ 0.027 from the second staging on).
- **Experiment (not shipped):** with the gain set to 0, (1b) NEES = 1.03 (inside) and (3) H = 0.121 ± 0.028 (+1.3σ). All
  other cases were unchanged.

The model argument for a fix is not settled; it needs an owner ruling. The hinge is a class prior on the own height, and on the
persistent path a class prior is counted once (Σ₀). The OF1 own-height prior N(0.10, 0.03²), truncated at 0, already carries
"too short is implausible" in Σ₀ and in the readout. Re-entering the hinge on every frame counts it N times. Its input H − b̄
also uses a moment-matched base that may belong to the wrong support. Two candidate fixes:

- drop the hinge on the persistent path for `rests_on`. This keeps floor classes bit-identical, but it is a special case;
- evaluate the hinge once, per support hypothesis.

Either changes the shared engine's class-prior handling, so it was not done here. Both checks are registered as
`of1_end_to_end_test_known_failing` (WILL_FAIL, label known_failing). No bound was moved.

## Other findings

- **The fitter's divergence step bound sums the H step.** A move from a table to the floor drops the top by about 0.77 m. Here
  the step was 0.73 m, under MaxStepM = 1.0, and was not rejected. A taller table, or a larger xy step on the same update,
  would cross the bound and be rejected as an "outlier frame".
- **Birth came after 2–3 detections at 1 s spacing** (BirthFrames 8 nominal looks under the mask ACF).

## Tests

countable_concept/tests ctest (LANG=es_ES.UTF-8, -j2): 81/83 pass. The two failures are the pre-existing known failures
motion_weight_spin and motion_weight_rho0. The new everyday test passes, and its known-failing twin fails as registered
(WILL_FAIL). support_top_test, support_parent_test and the two cabinet kitchen tests all pass.

## HP1 addendum (12-10): the short-height prior enters once

Owner ruling 12-10: "enter once, all classes". On the persistent path `CountableEngineModel::accumulate_extra` now enters
`accumulate_short_height` only while `first_update_done()` is false, i.e. with the class prior on the update that enters it, the
same rule as the size mixture (TB1). The one-sided form, `HeightPlausibleMin` and the gain are unchanged. New test
`short_height_once_test`: with no data on H, the prior's share of the posterior H information is 1999.87 after 1 update and
1999.86 after 20 (it was 39815, ratio 19.9, before the fix).

- **(1b) NEES 4.19 → 1.026**, inside [0.647, 1.428]. Now checked in the everyday test (worst seed 6.29, the other 49 0.92).
- **(3) unchanged: H 0.5175 ± 0.0176 against 0.085, +24.6σ.** The single entry is at the first update, staged at the table's
  prior-only base (b̄ 0.73 ± 0.13), and the hinge treats b̄ as exact. Still a known failure. Two experiments, not shipped: hinge
  precision 1/(1/gain + σ_b²) (the base marginalised, as `height_prior_var()` already does for the Gaussian) gives +2.3σ; the rest is
  the class H prior, also entered once at the table's base (Task 7 concern 1, no prior swap when the base moves). Hinge off: +1.3σ.
- The legacy (flag-off) path is untouched: it re-adds every class anchor per camera frame by design, and no shipped class runs it.
- engine_golden_test, engine_golden_base_continuity (WILL_FAIL as registered), replay_test, tracker_replay_test, bed_replay_pin
  pass; objects_replay1 (5 dumps × both flag sets) is byte-identical to cacb0aa8. Their fixtures stay above HeightPlausibleMin,
  so the hinge never fired there.

## Addendum 12-10: one engine per support hypothesis (spec 2026-12-10-of1-per-support-engines.md)

Owner's choice (replacing the PS1 prior swap, discarded): a resting body carries one persistent posterior per support hypothesis
(floor, unmodelled, each support node), each entering its own class prior once at its own base; r_k = π̂_k · p(c | k) · Π_t p(y_t | y_<t, k)
from the engine's Laplace evidence; the published belief is the mixture's moments on a copy of the MAP engine.

- Found while building it: the per-point bottom-face variance (R + g²σ_b²) is a usable fit but not a likelihood. Without its ½ log R
  normaliser the unmodelled surface (σ 0.4 m) won every case; with it a republished table top (0.78) lost to the floor in 10 frames
  (≈ 20 nats/frame of per-point normalisers). The base is one common-mode unknown: the evidence now re-scores the camera points at the
  sensor's R as a quadratic in β (rc::BaseQuad), marginalised ONCE against each hypothesis's current top.
- of1_end_to_end_test (everyday) passes: (1a) 50/50 r_table > 0.99; (2) floor; (3) the cup under the table H 0.0938 ± 0.0208 vs 0.085,
  +0.4σ (was +24.6σ: out of the known failures); (4) republish: published base 0.7800 = Σ r_k · current top_k, ΔH 0.0000; (6) tray
  r 1.0000, base 0.79; (7) table MAP, σ_b 0.17 (prior-only birth) → 0.03; NEW (9) 50/50 floor/table prior, truth on each: every
  hypothesis kept exactly its own top on every update, r → 1.000 on the truth; (10) a bank of {table} is the single engine at the
  table bit for bit; (11) recalled posterior: r_table 0.954 → 0.986 in 10 updates, H −0.1σ.
- Two regressions against the pre-redesign branch, fixed in the model (coordinator ruling 12-10, no bound moved):
  (1b) the camera's persistent error displaces the whole solid, bottom included; the base quadratic is now scored at the base the
  camera sees (β + b_H). Was 13/50 seeds to the floor, NEES 8.14; now |b̄ − 0.77| ≤ σ_b in 50/50, NEES 0.883 (inside [0.647, 1.428]).
  (5) the support moves at the class permanence rate (forward recursion with a stayed / freshly-arrived branch per hypothesis).
  Predicted from the model before the run: leaves the table and the floor most responsible at n = 1; measured n = 1 and n = 1,
  published xy (0.799, −0.001) ± 0.031 against the true (0.80, 0).
- CPU (of1_end_to_end_test, -O2): a bank of 3 hypotheses ≈ 4.9 ms per update (1.6 ms before the move model: each hypothesis now
  also runs its arrived branch's fresh engine on the frame); a bank of one 1.5 ms vs the plain engine 0.48 ms. Classes with move
  rate 0 build no fresh branch. Cost scales with the candidate count (2 + support nodes in the room).
- Regression (after the 12-10 ruling fixes): tbuild ctest 84/86 (the 2 failures are motion_weight_spin/rho0_known_failing, as on main); engine_golden_test,
  engine_golden_base_continuity, replay_test, tracker_replay_test, bed_replay_pin pass, nothing re-recorded; the countable_concept agent builds; objects_replay1 (5 dumps,
  bed_replay_pin's flags) stdout byte-identical to the branch's earlier merged baseline. The engine's evidence is read-only.
- Parked: Task 9 (per-hypothesis approach offers weighted by r_k) is NOT small: ApproachOption feeds the shared
  common/pragmatic_affordance/object_approach.h (ranking, option names, the graph affordance per option) used by several agents, and
  approach_options takes the standoff in expectation over r_k today; estimate ≈ ½ day (weight field, one option per hypothesis × side,
  ranking by value·r_k, publication, test_object_approach cases). Also parked: per-hypothesis frame staging, replay streams for
  resting instances, the arrived branch's GPB1 argmax collapse (a full IMM state mix would compose with the engine-level moved mixture).
