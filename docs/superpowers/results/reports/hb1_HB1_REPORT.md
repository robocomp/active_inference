# HB1 — wall prior of 1 must not ignore the cloud

Model argument. Review 4.1 / item 8: WallFlushPrior = 1 hit `if (p >= 1) return birth_on_priors(...)` in seed_birth, so the placement
mixture {against the wall, free in the room} never ran; the free hypothesis (weight 1-p = 0) was deleted from the model and the wall-prior
MAP was the seed whatever the cloud said (tour5 hood_30/31: 2.27 m from their cloud). A prior of exactly 1 is a degenerate model, not a
strong one. Fix, in the model: (1) the short-cut is removed, so the hood is the same mixture as bed/nightstand/toilet, weighted by its
class prior and by the per-wall likelihood of the cloud's distance to the wall (cloud_distance_placement); (2) the hood's declared prior
is 0.98 (manifest flush_prior and etc/countable.toml WallFlushPrior): the 2 % is the fraction of "hood" detections not flush on a wall
(island/ceiling-hung hoods, mislabelled detections) — a stated physical quantity, not a fitted bound. The same pi feeds the belief's
attachment factor, so the tracker also stops treating the wall as certain. A declared pi of exactly 1 still runs the mixture but its
free term is -inf (documented in the code comment): the manifest, not a gate, must say how often the class is off a wall.
No threshold, clamp or floor added.

Diff: countable_birth_seed.h (short-cut removed, comment), hood.concept.toml + hood_concept/etc/countable.toml (1.0 -> 0.98),
tests: new hood_wall_prior_birth_test (+CMake), birth_seed_rule_test (the "hood = birth_on_priors bit for bit" assertion encoded the
defect; now asserts pi < 1), config_load_test (hood flush 1.0 -> 0.98).

Tests. hood_wall_prior_birth_test: (a) hood cloud 3 m from the only wall, room span 6 m: RED before (born at (0, 0.25), 2.75 m off its
cloud, wall-placed), GREEN after (seed exactly at the cloud, P(wall) 1e-64 — log lw -152.7 vs free -5.4); tolerance exact because the free
hypothesis wins and s0 is untouched. (b) flush cloud: wall-seeded, centre cy = d/2 as before, P(wall) 0.999. Truth (mid-room) != prior MAP.
Full suite (-j4): all pass except the known motion_weight_spin/rho0 known-failing. config_load_test failed once (hood pi expectation 1.0),
fixed. pmb_calibration_known_failure is a very slow known-failure test (>12 min) — see handback for its final status.
Golden/replay: engine_golden_test PASS, engine_golden_base_continuity PASS, lidar_golden_test PASS, replay_test PASS, tracker_replay_test PASS,
bed_replay_pin PASS (+ _known_failure_h_frame PASS). No golden re-recorded, none changed.

Not done (review 4.1 b-e: multi-modal births, pose-marginalised occupancy, explaining-away, LTOM never-measured gate) — out of scope.
