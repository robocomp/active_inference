# VO1 report: volatility hyperprior from permanence + singleton inhibition replaced

Branch fix/vo1-volatility-singleton (from main 64985590). Not committed report; code committed by explicit paths.

## Part A: volatility
Cause (reproduced): hood permanence 1.96e-4/day, 0.05 m. After 52 updates and 2 surprising frames, 60 s unobserved gave
cx sd 3.4 -> 30 cm (added var 8.9e-2), cy 3.3 -> 6.2 cm, H/w/h sd doubled+, yaw 2.6 -> 7.1 (volatility_unobserved_test on BASE).
Mechanism: hyperprior n0 = 1/sigma_omega^2 = 0.25 periods, so one "moved" update set Q for ever; size DOFs had jump variance = class size prior variance.

Changes:
* persistent_engine.h: VolatilityConfig::n0 (periods; > 0 overrides 1/sigma_omega^2).
* countable_belief.cpp (jump-variance lines only): jump_var() size entries = 0 (rigid size is not volatile; "different instance" is an association question); volatility().n0 = 1/jump_prob.
* Argument for n0: rate r is "one move per 1/r"; Gamma(1) prior on the Poisson move rate, i.e. ONE pseudo-move worth 1/(r T0) = 1/jump_prob periods. Then n0*q0 = M exactly and Q = (M + S)/(n0 + n) is the Gamma-Poisson posterior-mean rate. Nothing tuned (hood n0 = 4.4e9 periods; chair 2.9e5 = 8 h at 10 Hz).
* Manifest sources of bed/hood/refrigerator permanence: "size changes by class size std" replaced by "size does not change".

Test (new): countable_concept/tests/volatility_unobserved_test.cpp. Prediction computed, not fitted: added variance <= steps*(jp*M + (n_upd+1)*M/n0); sizes add exactly 0.
NEW: cx added var 1.3e-8 (bound 1.8e-8), cy 3.5e-10, yaw 1.2e-10 (bound 2.9e-9), H/w/h 0. sd 3.2 cm stays 3.2 cm. Moved 0.40 m object re-acquired: error 0.8 cm after 100 looks, within 3 cm after 25 looks.

## Part B: singleton inhibition
Replaced class_factor_step's sum_j p_j over stronger siblings by:
* exclusion only between hypotheses on the same data: L_i += sum_j log(1 - p_j w_ij), w_ij = P(one object) from merge's rc::one_or_two (computed in SpecificWorker::apply_class_factor);
* cardinality: per-room count zero-truncated Poisson(lambda); expected log(lambda/(m+1)) over the Poisson-binomial count m of stronger distinct siblings.
* Rates in manifests, [prior.cardinality] (common/concept_manifest/cardinality.h, mandatory source, all "uncited convention", not Webots): hood 0.05, chair 4, bed 0.1, nightstand 1.5, toilet 0.05, table 1.0, refrigerator 0.1.
* Config: Model.SingletonInhibition retired from countable class tomls (config_migration_test lists it as removed); legacy hood_concept/refrigerator_concept config.toml untouched (their own loaders).
Tests (class_factor_test): five separated chairs: weakest loses 0.18 nats (old 3.8), p_cls 0.96, none argued against; two hypotheses on one cloud (w 0.98): weaker L_cls 3.05 -> -0.27 and argued against, stronger unchanged; second hood loses 3.50 nats, argued against.

## Suite (LANG=es_ES.UTF-8 ctest -j4, countable_concept/tests/build)
Pass except: motion_weight_spin / rho0 (known), and the items below.
* config_migration_test: fixed (SingletonInhibition added to `removed`). persistent_belief_test: 3 asserts encoded old model (Q>0 on size, omega finite on size, n0 = 1/sigma^2); updated to the new model, now OK.
* engine_golden_test FAILS (not re-recorded): 42 of 43 records differ; worst relative deviation 0.271, max |delta| free energy 1.73e-3, theta 3.10e-3, P diagonal 3.27e-5, GnTrace rows 1.87, first moved record 1. Expected: size Q 0 and n0 change every predict.
* bed_replay_pin and bed_replay_pin_known_failure_h_frame FAIL: final |cy - 3.074| = 0.2544 m vs 2 sigma 0.0493 (BASE passed this check), final h 1.9377 (BASE 2.147). min back gap +0.7255 ok. Isolation: restoring size jump variance alone gives cy 0.2681 off, h 1.9168, so the n0 change (learned Q no longer follows the data on that in-sample replay) is the cause, not the size change. This is a real regression on a recorded pin; it needs the review's complement (the "moved" verdict mixed into the update as a moment-matched mixture of the two predicts) or an owner decision; I did not implement it.
* Worker (specificworker_lifecycle.cpp) change: the TU compiles (countable_concept agent object built OK); not run live.

## Follow-up: why the bed replay needed the learned Q (coordinator ruling)
Verdict: MISSPECIFICATION, not a physical move. Do not hide it with Q; no moved-mixture implemented.
Evidence (replay of bed_1_1795512057_0001.bin, run with each VO1 change toggled by a temporary env switch, since removed):
* The bed is static: the pin's truth is one fixed cy = 3.074 for the whole run.
* On BASE the pin "passed" vacuously: final 2 sigma_cy was 0.65 m, error 0.095 m. NEW has error 0.25 m at sigma 0.03: an honest failure of calibration that BASE's Q-inflated sigma was hiding. (base toggles: N0 off + size jump: cy err 0.3715 sd bound 0.5853 ok; N0 off only: 0.0949 / 0.6512 ok.)
* Where BASE's Q came from: p(moved) = 1 on only 14 of 395 updates: update 49 (the first camera frame after 48 LiDAR-only updates: the seed collapsing onto data) and updates 156-175, all gated=1 / lidar_only / GN hit its 25-step cap without converging, with theta swinging 1.3 m in cx within 20 frames and h 1.92 -> 3.09. That is a non-converged LiDAR-only fit with an unobserved depth DOF, not motion. BASE absorbed it into omega_cy (-20 -> -0.8, Q ~ 0.45 m^2 per step), after which cy wandered 2.7-3.4 and happened to end near truth.
* The bias is born before any volatility effect: at update 50 (first camera frame) BASE and NEW are identical: cy 3.28, h 1.90, w 1.60, sd_cy 0.038 (truth cy 3.074, h in [2.04, 2.13]); update 100 onwards NEW holds 3.30 +- 0.03 with sd 0.03. The h underestimate / cy bias at the first camera frame is the known WD3 h_frame failure plus the depth-unobserved and class pulls.
Dependencies: (1) the first-camera-frame h/cy bias and overconfidence: class pulls / depth anchors (ae1 worktree). (2) the gated LiDAR-only GN-cap divergences (updates 156-175): the gates (gf1 worktree). The pin should pass honestly only after (1); (2) no longer corrupts NEW, only BASE.

## Engine golden: fully explained by VO1
Toggling each change back (42/43 records fail with both on): both reverted -> 0 failing, all deltas exactly 0. n0 reverted alone (size jump zero kept): 42 fail, FE max 3.8e-6, theta 1.2e-3, P diag 3.2e-5; size jump restored alone (n0 kept): 41 fail, FE max 1.73e-3, theta 3.10e-3. So no other change contributes; both do.
