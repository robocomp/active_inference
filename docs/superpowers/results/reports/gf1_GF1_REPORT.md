# GF1 report (branch fix/gf1-gates-and-total-fe)

Part A: be-still gate deleted (motion = interaction-matrix variance in R); truncation gate replaced by a censored top (CountableFrame::top_censor);
MaxStepM guard replaced by a per-frame innovation chi-square under Pbar+R feeding the outlier mixture weight (countable_frame_fe.h, weigh_frame),
weight multiplied by (1 - P(moved)) so a real slow move is followed. STABLE needs information gained (Model.StableMinInfoNats).
Six old config keys are refused; new keys Model.FrameOutlierRate/Inflation, StableMinInfoNats.
Part B: free_energy = per-update variational FE in nats (data + prior + complexity of the Laplace step) + existence surprise. Defined in CONCEPT_AGENT_LIFECYCLE.md 2.2.
Reaches the six engine agents that run through the countable binary; legacy per-agent binaries (own fitters) are NOT touched.

Tests: new gf1_gates_fe_test passes (4 cases). Full ctest: 81 tests, only motion_weight_spin/rho0 (known) failed after fixing config_migration_test and its pr1c_old fixtures (retired keys). Goldens did not change in ctest (no golden compare failed; none re-recorded).
Limitations: top_censor binary contact indicator; 0.99 rerun shortcut; unmeasured FE = 0 before first measurement; existence term lags one tick; capped updates give k=0 so w=1; fast-spin overconfidence risk without the gate.
Not done: mutation checks (build queue too slow); red-first only shown after implementation.

Follow-up: StableMinInfoNats dropped (STABLE written to the graph; test is now info > 0, sign only, flagged: how many nats suffice is the consumers' decision, state_eps/K_stable carry convergence). FrameOutlierRate/Inflation dropped: pi_o = clutter/(clutter+P_D) from the detection table (generic prior if absent), outlier spread = Tracker.GateFallbackM (0.5 m) added on the metre DOFs. Fast-spin NEES test (2 rad/s): physical variance NEES 0.96 vs 95% interval [1.35, 2.78] = conservative, never over-confident; shipped default 0.00 (very conservative). Mutations: top_censor off -> test (2) red; w forced 1 -> test (3) red. Suite: only the 2 known failures.
