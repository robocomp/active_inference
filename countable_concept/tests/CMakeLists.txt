cmake_minimum_required(VERSION 3.16)
project(countable_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

# Perception card: make_card() against <class folder>/etc/config.toml; header-only, no Qt/DSR. Built ONCE, run per class
# folder (the agent dir is argv[1]). Run: LANG=es_ES.UTF-8 ./countable_card_test ../../bed_concept [--json]
add_executable(countable_card_test countable_card_test.cpp)
target_include_directories(countable_card_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(countable_card_test PRIVATE -O2)
target_link_libraries(countable_card_test PRIVATE Eigen3::Eigen)   # the I4 end-to-end case runs the evaluator
foreach(cls nightstand bed toilet)
  add_test(NAME countable_card_test_${cls} COMMAND countable_card_test ${CMAKE_CURRENT_LIST_DIR}/../../${cls}_concept)
  set_tests_properties(countable_card_test_${cls} PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
endforeach()
# K1: refrigerator and hood run as countable classes from etc/countable.toml (their etc/config.toml is the legacy agent's).
foreach(cls refrigerator hood)
  add_test(NAME countable_card_test_${cls} COMMAND countable_card_test ${CMAKE_CURRENT_LIST_DIR}/../../${cls}_concept etc/countable.toml)
  set_tests_properties(countable_card_test_${cls} PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
endforeach()

# Task 4 config migration: every pre-countable value survives the section/key rename (old text read from git at BASE_REV,
# the commit before the migration), and a config with a [<X>Model]/[<X>Concept] section is refused. Compiles RoboComp's
# ConfigLoader (as generated/ does) so the check runs on the real loader. Run: LANG=es_ES.UTF-8 ./config_migration_test
if ("$ENV{ROBOCOMP}" STREQUAL "")
  set(ENV{ROBOCOMP} "/home/robocomp/robocomp/")
endif()
add_executable(config_migration_test config_migration_test.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(config_migration_test PRIVATE ../src ../../common/concept_manifest $ENV{ROBOCOMP}/classes)
target_compile_definitions(config_migration_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../.." BASE_REV="476000a8")
target_compile_options(config_migration_test PRIVATE -O2)
target_link_libraries(config_migration_test PRIVATE Eigen3::Eigen)   # countable_beam_config.h (beam_config_problem) includes beam_ray.h
add_test(NAME config_migration_test COMMAND config_migration_test)
set_tests_properties(config_migration_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# The class manifests load through the agent's own calls (load_geometry, adopt_span, layer_spread) from the agent's cwd,
# under es_ES, on the real ConfigLoader.cpp (genericworker.h stubbed to it). Run: LANG=es_ES.UTF-8 ./manifest_load_test
add_executable(manifest_load_test manifest_load_test.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(manifest_load_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report $ENV{ROBOCOMP}/classes)
target_compile_definitions(manifest_load_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(manifest_load_test PRIVATE -O2)
add_test(NAME manifest_load_test COMMAND manifest_load_test)
set_tests_properties(manifest_load_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# K1: every countable class's config loads through the agent's own rc::load_countable_config (refrigerator / hood from
# etc/countable.toml), from the class folder, under es_ES, on the real ConfigLoader.cpp. Run: LANG=es_ES.UTF-8 ./config_load_test
add_executable(config_load_test config_load_test.cpp ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(config_load_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(config_load_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(config_load_test PRIVATE -O2)
target_link_libraries(config_load_test PRIVATE Eigen3::Eigen)
add_test(NAME config_load_test COMMAND config_load_test)
set_tests_properties(config_load_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# Which mask slices are this class's: Concept.Label. Run: ./label_claim_test
add_executable(label_claim_test label_claim_test.cpp ../src/countable_belief.cpp)
target_include_directories(label_claim_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(label_claim_test PRIVATE -O2)
target_link_libraries(label_claim_test PRIVATE Eigen3::Eigen)
add_test(NAME label_claim_test COMMAND label_claim_test)

# A person's open answers about a class: denied places, claimed places, the object each one is about. Run: ./class_reports_test
add_executable(class_reports_test class_reports_test.cpp ../src/countable_belief.cpp)
target_include_directories(class_reports_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(class_reports_test PRIVATE -O2)
target_link_libraries(class_reports_test PRIVATE Eigen3::Eigen)
add_test(NAME class_reports_test COMMAND class_reports_test)

# The bed's compound SDF: box ∪ headboard panel (2026-11-14). Run: ./headboard_sdf_test
add_executable(headboard_sdf_test headboard_sdf_test.cpp ../src/countable_belief.cpp)
target_include_directories(headboard_sdf_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(headboard_sdf_test PRIVATE -O2)
target_link_libraries(headboard_sdf_test PRIVATE Eigen3::Eigen)
add_test(NAME headboard_sdf_test COMMAND headboard_sdf_test)

# Task 5 (cylinder primitive): CylinderBelief on the persistent engine. Run: ./cylinder_belief_test
add_executable(cylinder_belief_test cylinder_belief_test.cpp ../src/countable_belief.cpp ../src/cylinder_belief.cpp)
target_include_directories(cylinder_belief_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(cylinder_belief_test PRIVATE -O2)
target_link_libraries(cylinder_belief_test PRIVATE Eigen3::Eigen)
add_test(NAME cylinder_belief_test COMMAND cylinder_belief_test)

# K1: a HANGING countable class (the hood): span, SDF, beam part, birth height evidence, select box. Run: ./hanging_box_test
add_executable(hanging_box_test hanging_box_test.cpp ../src/countable_belief.cpp)
target_include_directories(hanging_box_test PRIVATE ../src ../../common ../../common/media_transport ../../common/concept_manifest)
target_compile_options(hanging_box_test PRIVATE -O2)
target_link_libraries(hanging_box_test PRIVATE Eigen3::Eigen)
add_test(NAME hanging_box_test COMMAND hanging_box_test)


# K2a: one parts table (common/ai_belief/parts_geometry.h) gives the camera SDF, the beam parts and the carve; the toilet is a
# bowl and a tank; a solid = "box" class stays bit-identical. Run: ./parts_geometry_test ../../../common/concept_manifest
add_executable(parts_geometry_test parts_geometry_test.cpp ../src/countable_belief.cpp)
target_include_directories(parts_geometry_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(parts_geometry_test PRIVATE -O2)
target_link_libraries(parts_geometry_test PRIVATE Eigen3::Eigen)
add_test(NAME parts_geometry_test COMMAND parts_geometry_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)

# K2a-L: the class shape proportion as a rho = 1 latent — its prior (Delta^2/12), the Jq column, the box classes' engine without the
# slot, and the cliff gone (a prior-mean sweep on a synthetic stepped object moves the fit smoothly). Run: ./proportion_latent_test DIR
add_executable(proportion_latent_test proportion_latent_test.cpp ../src/countable_belief.cpp)
target_include_directories(proportion_latent_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(proportion_latent_test PRIVATE -O2)
target_link_libraries(proportion_latent_test PRIVATE Eigen3::Eigen)
add_test(NAME proportion_latent_test COMMAND proportion_latent_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)

# The back panel comes from the class manifest ([prior.headboard]); textual reader, no Qt. Run: LANG=es_ES.UTF-8 ./back_panel_test
add_executable(back_panel_test back_panel_test.cpp ../src/countable_belief.cpp)
target_include_directories(back_panel_test PRIVATE ../src ../../common ../../common/concept_manifest ../../common/media_transport)
target_compile_definitions(back_panel_test PRIVATE MANIFEST_DIR="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest")
target_compile_options(back_panel_test PRIVATE -O2)
target_link_libraries(back_panel_test PRIVATE Eigen3::Eigen)
add_test(NAME back_panel_test COMMAND back_panel_test)

# Furniture priors (owner 2026-11-14), moved from nightstand_concept/tests; built with nightstand's parameters (no back panel).
add_executable(furniture_prior_test furniture_prior_test.cpp ../src/countable_belief.cpp)
target_include_directories(furniture_prior_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(furniture_prior_test PRIVATE -O2)
target_link_libraries(furniture_prior_test PRIVATE Eigen3::Eigen)
add_test(NAME furniture_prior_test COMMAND furniture_prior_test)
# WD3: the legacy path's side-on flush (review I7) without the parallel term; exact failing set pinned (see the test).
add_test(NAME furniture_prior_known_failure_legacy_side_on COMMAND furniture_prior_test --known-failure legacy_side_on)
set_tests_properties(furniture_prior_known_failure_legacy_side_on PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded")

# Display assets by class-folder convention: nightstand publishes its basecolor texture, bed/toilet none. Run: ./assets_test
add_executable(assets_test assets_test.cpp)
target_include_directories(assets_test PRIVATE ../src)
target_compile_definitions(assets_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
add_test(NAME assets_test COMMAND assets_test)

# Class evidence (spec 2026-11-14 countable class existence): shape log-evidence ratio + birth height density; header-only.
add_executable(class_evidence_test class_evidence_test.cpp ../src/countable_belief.cpp)
target_include_directories(class_evidence_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(class_evidence_test PRIVATE -O2)
target_link_libraries(class_evidence_test PRIVATE Eigen3::Eigen)
add_test(NAME class_evidence_test COMMAND class_evidence_test)

# Likelihood-only (H, w, h) summary beside the posterior (spec 2026-11-14 countable class existence §9: the class size
# prior is counted once). Same synthetic clouds as CountableBelief::self_test, bed parameters. Run: ./size_likelihood_test
add_executable(size_likelihood_test size_likelihood_test.cpp ../src/countable_belief.cpp)
target_include_directories(size_likelihood_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(size_likelihood_test PRIVATE -O2)
target_link_libraries(size_likelihood_test PRIVATE Eigen3::Eigen)
add_test(NAME size_likelihood_test COMMAND size_likelihood_test)

# CM1 class mixups (tour6: a bed born on an armchair, a chair on a sofa): an object of another class repeatedly labelled as this
# class must not become a confident member through the class factor, a real member stays one. Run: LANG=es_ES.UTF-8 ./class_mixup_test
add_executable(class_mixup_test class_mixup_test.cpp ../src/countable_belief.cpp)
target_include_directories(class_mixup_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(class_mixup_test PRIVATE -O2)
target_link_libraries(class_mixup_test PRIVATE Eigen3::Eigen)
add_test(NAME class_mixup_test COMMAND class_mixup_test)
set_tests_properties(class_mixup_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
# CF1 round 2: KNOWN-FAILING, out of the everyday set (label known_failing; no bound moved). An armchair labelled bed keeps P(bed) 0.97:
# the posterior-based size summary sees no (w, h) data at the bed-sized box; the missing term is negative evidence (mask silhouette /
# free space bounding the box from outside), the parked AE1 work (AE1_REPORT.md, worktree ae1).
add_test(NAME class_mixup_armchair_known_failing COMMAND class_mixup_test --armchair)
set_tests_properties(class_mixup_armchair_known_failing PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" LABELS "known_failing")

# CF1: four real dining chairs round one table are not penalised for being chairs among chairs (VO1's cardinality prior, chair
# lambda = 4, replaces SingletonInhibition), and a duplicate hypothesis on one chair's data resolves to one (exclusion weighted by
# the merge sweep's own P(one object)). Synthetic, red before CF1. Run: LANG=es_ES.UTF-8 ./dining_set_class_test
add_executable(dining_set_class_test dining_set_class_test.cpp ../src/countable_belief.cpp)
target_include_directories(dining_set_class_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(dining_set_class_test PRIVATE CHAIR_MANIFEST="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest/chair.concept.toml")
target_compile_options(dining_set_class_test PRIVATE -O2)
target_link_libraries(dining_set_class_test PRIVATE Eigen3::Eigen)
add_test(NAME dining_set_class_test COMMAND dining_set_class_test)
set_tests_properties(dining_set_class_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# The class factor of existence (spec 2026-11-14 countable class existence §3, §9): class_factor_step, apply_class_step and the
# product p_exists() = occupancy x class. Run: ./class_factor_test
add_executable(class_factor_test class_factor_test.cpp ../src/countable_belief.cpp)
target_include_directories(class_factor_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(class_factor_test PRIVATE -O2)
target_link_libraries(class_factor_test PRIVATE Eigen3::Eigen)
add_test(NAME class_factor_test COMMAND class_factor_test)

# [[shape.part]] of the class manifests + the countable layout on a fitted box (feeds the 3-D LiDAR existence carve).
# Run: LANG=es_ES.UTF-8 ./shape_parts_test
add_executable(shape_parts_test shape_parts_test.cpp)
target_include_directories(shape_parts_test PRIVATE ../src ../../common ../../common/concept_manifest)
target_compile_definitions(shape_parts_test PRIVATE MANIFEST_DIR="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest")
target_compile_options(shape_parts_test PRIVATE -O2)
target_link_libraries(shape_parts_test PRIVATE Eigen3::Eigen)
add_test(NAME shape_parts_test COMMAND shape_parts_test)

# Offline carve replay (tools/carve_replay_rays.py -> RAYS.bin): scores simulated LiDAR sweeps with the agent's own
# carve_box and carve_parts through solid_delta. Run: ./carve_replay RAYS.bin ../../common/concept_manifest
add_executable(carve_replay ../tools/carve_replay.cpp)
target_include_directories(carve_replay PRIVATE ../src ../../common)
target_compile_options(carve_replay PRIVATE -O2)
target_link_libraries(carve_replay PRIVATE Eigen3::Eigen)

# Golden 40-frame fit trajectory (hex floats, bit-exact at -O2 for this compiler): the lidar-measures change must not move it.
add_executable(lidar_golden_test lidar_golden_test.cpp ../src/countable_belief.cpp)
target_include_directories(lidar_golden_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(lidar_golden_test PRIVATE -O2)
target_link_libraries(lidar_golden_test PRIVATE Eigen3::Eigen)
add_test(NAME lidar_golden_test COMMAND lidar_golden_test)

# Per-ray membership weights on the ray factor + the weighted LiDAR selection (spec 2026-11-15 lidar-measures G2).
add_executable(lidar_weights_test lidar_weights_test.cpp ../src/countable_belief.cpp)
target_include_directories(lidar_weights_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(lidar_weights_test PRIVATE -O2)
target_link_libraries(lidar_weights_test PRIVATE Eigen3::Eigen)
add_test(NAME lidar_weights_test COMMAND lidar_weights_test)

# The LiDAR-only frame (spec 2026-11-15 lidar-measures §7b, C1 = A): rays + one-sided constraints, no re-added class anchors.
add_executable(lidar_only_update_test lidar_only_update_test.cpp ../src/countable_belief.cpp)
target_include_directories(lidar_only_update_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(lidar_only_update_test PRIVATE -O2)
target_link_libraries(lidar_only_update_test PRIVATE Eigen3::Eigen)
add_test(NAME lidar_only_update_test COMMAND lidar_only_update_test)

# The persistent shared-error latents (spec 2026-11-15 lidar-measures §7c.2): header-only common/ai_belief/persistent_update.h.
add_executable(persistent_update_test persistent_update_test.cpp)
target_include_directories(persistent_update_test PRIVATE ../../common)
target_compile_options(persistent_update_test PRIVATE -O2)
target_link_libraries(persistent_update_test PRIVATE Eigen3::Eigen)
add_test(NAME persistent_update_test COMMAND persistent_update_test)

# Mask membership m = pi_mask * Phi(s/sigma_px) (spec 2026-11-15 lidar-measures G2); OpenCV only for the distance transform.
find_package(OpenCV REQUIRED)
add_executable(mask_membership_test mask_membership_test.cpp ../src/countable_mask_membership.cpp)
target_include_directories(mask_membership_test PRIVATE ../src ${OpenCV_INCLUDE_DIRS})
target_compile_options(mask_membership_test PRIVATE -O2)
target_link_libraries(mask_membership_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME mask_membership_test COMMAND mask_membership_test)

# The countable belief with persistent shared errors and the class prior counted once (spec 2026-11-15 lidar-measures §7c.1–7c.2).
add_executable(persistent_belief_test persistent_belief_test.cpp ../src/countable_belief.cpp)
target_include_directories(persistent_belief_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(persistent_belief_test PRIVATE GOLDEN_BIN="$<TARGET_FILE:lidar_golden_test>")
target_compile_options(persistent_belief_test PRIVATE -O2)
target_link_libraries(persistent_belief_test PRIVATE Eigen3::Eigen)
add_dependencies(persistent_belief_test lidar_golden_test)
add_test(NAME persistent_belief_test COMMAND persistent_belief_test)

# First-crossing LiDAR hits + fixed-precision one-sided constraints on the persistent path (spec 2026-11-15 lidar-measures
# §7c.6): factor unit cases + the 16-case creep set. Run: ./creep_set_test [sweeps=4000]
add_executable(creep_set_test creep_set_test.cpp ../src/countable_belief.cpp)
target_include_directories(creep_set_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(creep_set_test PRIVATE -O2)
target_link_libraries(creep_set_test PRIVATE Eigen3::Eigen)
add_test(NAME creep_set_test COMMAND creep_set_test)

# live9 nightstand_9: b_chain absorbs 0.45 m on the second persistent update (root-cause brief bchain-jump, 2026-11-18).
add_executable(bchain_jump_test bchain_jump_test.cpp ../src/countable_belief.cpp)
target_include_directories(bchain_jump_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(bchain_jump_test PRIVATE -O2)
target_link_libraries(bchain_jump_test PRIVATE Eigen3::Eigen)
add_test(NAME bchain_jump_test COMMAND bchain_jump_test)

# GF1: the be-still gate, the truncation gate and the step guard replaced by model terms (ego-motion variance, a censored top, the
# per-frame innovation likelihood), and the published free energy in nats whose parts sum. Run: ./gf1_gates_fe_test
add_executable(gf1_gates_fe_test gf1_gates_fe_test.cpp ../src/countable_belief.cpp)
target_include_directories(gf1_gates_fe_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(gf1_gates_fe_test PRIVATE -O2)
target_link_libraries(gf1_gates_fe_test PRIVATE Eigen3::Eigen)
add_test(NAME gf1_gates_fe_test COMMAND gf1_gates_fe_test)

# A phantom sliver labelled "bed" is not reset to the bare class prior when capped updates leave the prior pending (tourDYw/tourEAw).
add_executable(bed_prior_reset_test bed_prior_reset_test.cpp ../src/countable_belief.cpp)
target_include_directories(bed_prior_reset_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(bed_prior_reset_test PRIVATE -O2)
target_link_libraries(bed_prior_reset_test PRIVATE Eigen3::Eigen)
add_test(NAME bed_prior_reset_test COMMAND bed_prior_reset_test)

# Per-tick transform memo (tick_memo.h): same key -> one call, new tick -> recompute. Header-only, no graph.
add_executable(tick_memo_test tick_memo_test.cpp)
target_include_directories(tick_memo_test PRIVATE ../src)
target_compile_options(tick_memo_test PRIVATE -O2)
add_test(NAME tick_memo_test COMMAND tick_memo_test)

# The smooth beam likelihood in one dimension (spec 2026-11-15 lidar-measures §7c.8 a): header-only common/ai_belief/beam_ray.h.
add_executable(beam_ray_test beam_ray_test.cpp)
target_include_directories(beam_ray_test PRIVATE ../../common)
target_compile_options(beam_ray_test PRIVATE -O2)
target_link_libraries(beam_ray_test PRIVATE Eigen3::Eigen)   # Task 17: oriented-box parts, 6x6 curvature
add_test(NAME beam_ray_test COMMAND beam_ray_test)

# Ray staging for the smooth beam model + the persistent label (spec 2026-11-15 lidar-measures §7c.8): header-only lidar_select.h.
add_executable(beam_staging_test beam_staging_test.cpp ../src/countable_belief.cpp)
target_include_directories(beam_staging_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(beam_staging_test PRIVATE -O2)
target_link_libraries(beam_staging_test PRIVATE Eigen3::Eigen)
add_test(NAME beam_staging_test COMMAND beam_staging_test)

# The countable belief on the smooth beam model (spec 2026-11-15 lidar-measures §7c.8 a, b; flag on): kappa, reduction to
# 7c.7, occlusion, depth basin, silhouettes, parked floors, cost. Run: ./beam_belief_test
add_executable(beam_belief_test beam_belief_test.cpp ../src/countable_belief.cpp)
target_include_directories(beam_belief_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(beam_belief_test PRIVATE -O2)
target_link_libraries(beam_belief_test PRIVATE Eigen3::Eigen)
add_test(NAME beam_belief_test COMMAND beam_belief_test)

# The persistent path's rays as the fitter stages them (spec 7c.8 Pass "live staging"): a rendered mask, the agent's
# make_persistent_label and stage_beam_cycle (countable_beam_staging.h). Run: ./beam_live_staging_test
add_executable(beam_live_staging_test beam_live_staging_test.cpp ../src/countable_belief.cpp
               ../src/countable_mask_membership.cpp)
target_include_directories(beam_live_staging_test PRIVATE ../src ../../common ../../common/media_transport ${OpenCV_INCLUDE_DIRS})
target_compile_options(beam_live_staging_test PRIVATE -O2)
target_link_libraries(beam_live_staging_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME beam_live_staging_test COMMAND beam_live_staging_test)

# spec 7c.8 rev 3.3.14: birth size at the class means, position covariance from the cloud's spread. Run: ./birth_footprint_test
add_executable(birth_footprint_test birth_footprint_test.cpp)
target_include_directories(birth_footprint_test PRIVATE ../src)
target_compile_options(birth_footprint_test PRIVATE -O2)
target_link_libraries(birth_footprint_test PRIVATE Eigen3::Eigen)
add_test(NAME birth_footprint_test COMMAND birth_footprint_test)

# Shared-engine extraction (Task 3, spec 2026-11-23 shared-engine): a 40-update persistent trajectory (birth with the birth
# position covariance, camera / LiDAR / both, parked and moving, a mode rotation, GnTrace) recorded BEFORE the extraction in
# golden/engine_golden.bin and compared after it at 1e-9 relative. Run: ./engine_golden_test [--record]
add_executable(engine_golden_test engine_golden_test.cpp ../src/countable_belief.cpp)
target_include_directories(engine_golden_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(engine_golden_test PRIVATE GOLDEN_FILE="${CMAKE_CURRENT_LIST_DIR}/golden/engine_golden.bin"
                           BASE_GOLDEN_FILE="${CMAKE_CURRENT_LIST_DIR}/golden/engine_golden_base_w1_ruling.bin")
target_compile_options(engine_golden_test PRIVATE -O2)
target_link_libraries(engine_golden_test PRIVATE Eigen3::Eigen)
add_test(NAME engine_golden_test COMMAND engine_golden_test)
# WD1 (3): the σ_φ → 0 limit is the W = 1 engine's trajectory within 1e-9 — the reference golden/engine_golden_base_w1_ruling.bin
# was recorded by bafca781's engine with only the 12-03 ruling's parallel residual applied (engine_golden_test.cpp header).
add_test(NAME engine_golden_base_continuity COMMAND engine_golden_test --base)
# KNOWN FAILURE since 8b36768a (coordinator ruling 12-08, TB1 round 3): the Marquardt damping by the full GN Hessian diagonal
# (W_ii + 1/P_bar_ii) deliberately changes the DAMPED path, so the pre-v2 W = 1 base trajectory this reference holds (a scratch
# bafca781 tree, not rebuilt by ruling) no longer applies. Bit-identity on the undamped updates was proven in 5c712d3e's isolation
# run (the new damping only on updates with no LM step reproduced the old golden at 0.0 and --base at 2.2e-13). Pinned on the
# test's own failure line, never on a magnitude; WILL_FAIL inverts it, so the day it passes again this entry fails: retire it.
set_tests_properties(engine_golden_base_continuity PROPERTIES WILL_FAIL TRUE FAIL_REGULAR_EXPRESSION "FAIL record [0-9]+")
# (WD3: engine_golden_pre_ruling retired with the parallel term it pinned.)

# ET1: every per-step quantity on elapsed time — process noise, posterior, volatility, existence and birth at 5 / 10 / 20 Hz over the
# same time; span 1 and dt_s = T0 are BASE bit for bit. Synthetic. Run: ./elapsed_time_test
add_executable(elapsed_time_test elapsed_time_test.cpp ../src/countable_belief.cpp)
target_include_directories(elapsed_time_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(elapsed_time_test PRIVATE ACF_CSV="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest/mask_acf_by_time.csv"
                           LIDAR_ACF_CSV="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest/lidar_acf_by_time.csv")
target_compile_options(elapsed_time_test PRIVATE -O2)
target_link_libraries(elapsed_time_test PRIVATE Eigen3::Eigen)
add_test(NAME elapsed_time_test COMMAND elapsed_time_test)

# The flag-on fitter's persistent latent inputs (rc::persistent_latent_inputs, countable_latent_inputs.h): sig2_cam = the
# common-mode stds squared at every range / obliquity, the chain carried by e, not here (shared-engine Task 5). Run: ./latent_inputs_test
add_executable(latent_inputs_test latent_inputs_test.cpp)
target_include_directories(latent_inputs_test PRIVATE ../src)
target_compile_options(latent_inputs_test PRIVATE -O2)
add_test(NAME latent_inputs_test COMMAND latent_inputs_test)

# The replay tap (shared-engine plan revision 2, Task R1; src/countable_replay.h): a short persistent sequence dumped with the
# tap on replays bit-identically (θ and the joint P), every recorded struct member has a fields() line (Boost.PFR), the
# by-name reader keeps defaults for missing fields, and the bytes of one bed-sized update. Run: ./replay_test
find_package(Boost REQUIRED)   # header-only Boost.PFR, test only (the agent does not use it)
# countable_mask_membership.cpp (OpenCV): the camera mask complement is staged by the test and rebuilt by the replay (Task 1b).
add_executable(replay_test replay_test.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
target_include_directories(replay_test PRIVATE ../src ../../common ../../common/media_transport ${Boost_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_compile_options(replay_test PRIVATE -O2)
target_link_libraries(replay_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME replay_test COMMAND replay_test)
set_tests_properties(replay_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# Two live recordings on which one update turned the class factor against a good object (12-27): the support of a channel's shared
# offset, and the mean a capped update keeps. Run: ./class_flip_replay_test fixtures/class_flip
add_executable(class_flip_replay_test class_flip_replay_test.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
target_include_directories(class_flip_replay_test PRIVATE ../src ../../common ../../common/media_transport ${Boost_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_compile_options(class_flip_replay_test PRIVATE -O2)
target_link_libraries(class_flip_replay_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME class_flip_replay_test COMMAND class_flip_replay_test ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/class_flip)
set_tests_properties(class_flip_replay_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# Offline replay of a Model.ReplayDump dump through the current engine, one ai2-style row per update.
# Run: ./replay ../../../bed_concept/etc/replay/<node>_<run>_<serial>.bin > rows.csv
add_executable(replay ../tools/replay/replay.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp ../src/cylinder_belief.cpp)
# -O3 as the agent builds countable_belief.cpp (build/generated flags.make): the same code at the same optimisation, so on an
# unchanged engine the tool's dth_live / dP_live against the agent's recorded results read 0.
target_include_directories(replay PRIVATE ../src ../../common ../../common/media_transport ${OpenCV_INCLUDE_DIRS})
target_compile_options(replay PRIVATE -O3)
target_link_libraries(replay PRIVATE Eigen3::Eigen ${OpenCV_LIBS})   # the mask complement's rebuild (MaskMembership)

# TR1: the tracker tape (src/countable_tracker_tape.h) and its replay (src/countable_tracker_replay.h): a synthetic closed loop run
# through the agent's lifecycle sequence (the same core functions + rc::InstanceTracker + the engine with its replay dumps) must
# replay bit for bit, a moved slice must not, old records decode by name. With TR1_FIXTURE set (a tape cut from a live run, dumps
# beside it) the fixture must reproduce too. -O3 as the agent. LABELS slow (the brief); it takes seconds.
# Run: ./tracker_replay_test [TAPE.bin [DUMP_DIR]]
set(RC_BUILD_ID_DIR "${CMAKE_CURRENT_BINARY_DIR}/rc_build_id")
add_custom_target(rc_build_id ALL
  COMMAND ${CMAKE_COMMAND} -DREPO=${CMAKE_CURRENT_LIST_DIR}/../.. -DOUT=${RC_BUILD_ID_DIR}/rc_build_id.h
          -P ${CMAKE_CURRENT_LIST_DIR}/../cmake/build_id.cmake
  BYPRODUCTS ${RC_BUILD_ID_DIR}/rc_build_id.h)
add_executable(tracker_replay_test tracker_replay_test.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
add_dependencies(tracker_replay_test rc_build_id)
target_include_directories(tracker_replay_test PRIVATE ../src ../../common ../../common/media_transport ${RC_BUILD_ID_DIR} ${OpenCV_INCLUDE_DIRS})
target_compile_options(tracker_replay_test PRIVATE -O3)
target_link_libraries(tracker_replay_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
set(TR1_FIXTURE "${CMAKE_CURRENT_LIST_DIR}/fixtures/tr1/tracker.bin")
if (EXISTS ${TR1_FIXTURE})
  add_test(NAME tracker_replay_test COMMAND tracker_replay_test ${TR1_FIXTURE})
else()
  add_test(NAME tracker_replay_test COMMAND tracker_replay_test)
endif()
set_tests_properties(tracker_replay_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" LABELS slow)

# Fable step 1 instrument (2026-12-20): the existence step on the tracker tape (ExistEv) and tracker_replay's re-decided removals —
# reproduction bit for bit, the phantom removed in both, teeth on a recorded value and a recorded input, an older tape.
# Run: ./existence_tape_test
add_executable(existence_tape_test existence_tape_test.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
add_dependencies(existence_tape_test rc_build_id)
target_include_directories(existence_tape_test PRIVATE ../src ../../common ../../common/media_transport ${RC_BUILD_ID_DIR} ${OpenCV_INCLUDE_DIRS})
target_compile_options(existence_tape_test PRIVATE -O2)
target_link_libraries(existence_tape_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME existence_tape_test COMMAND existence_tape_test)
set_tests_properties(existence_tape_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# LiDAR face observations (2026-12-20, task 4): the LiDAR channel through the camera's face likelihood, behind Model.LidarFaceObservations.
# Run: ./lidar_face_test
add_executable(lidar_face_test lidar_face_test.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
add_dependencies(lidar_face_test rc_build_id)
target_include_directories(lidar_face_test PRIVATE ../src ../../common ../../common/media_transport ${RC_BUILD_ID_DIR} ${OpenCV_INCLUDE_DIRS})
target_compile_options(lidar_face_test PRIVATE -O2)
target_link_libraries(lidar_face_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
add_test(NAME lidar_face_test COMMAND lidar_face_test)
set_tests_properties(lidar_face_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# TR1: replay a live run's tracker tape. Run: ./tracker_replay <bed_concept/etc/replay/tracker_bed_<run>.bin> [DUMP_DIR] [--verbose]
add_executable(tracker_replay ../tools/replay/tracker_replay.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp)
add_dependencies(tracker_replay rc_build_id)
target_include_directories(tracker_replay PRIVATE ../src ../../common ../../common/media_transport ${RC_BUILD_ID_DIR} ${OpenCV_INCLUDE_DIRS})
target_compile_options(tracker_replay PRIVATE -O3)
target_link_libraries(tracker_replay PRIVATE Eigen3::Eigen ${OpenCV_LIBS})

# CB1: the chair's birth placement from the first view (render-predicted cloud middle, derived σ, the free hypothesis's room-span
# prior) on reconstructed G1x first views, and the yaw-mode prior's wall-side face + adoption. Run: LANG=es_ES.UTF-8 ./birth_view_placement_test
add_executable(birth_view_placement_test birth_view_placement_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(birth_view_placement_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(birth_view_placement_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(birth_view_placement_test PRIVATE -O2)
target_link_libraries(birth_view_placement_test PRIVATE Eigen3::Eigen)
add_test(NAME birth_view_placement_test COMMAND birth_view_placement_test)
set_tests_properties(birth_view_placement_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# CB1: re-derive a countable birth from a replay dump's first camera frame (BASE vs view-conditional placement) and replay the
# belief from it through the current engine (COUNTERFACTUAL). Not a ctest test (it reads tour data).
# Run: ./birth_placement ../../../chair_concept etc/countable.toml ../../../common/concept_manifest DUMP.bin [DUMP.bin ...]
add_executable(birth_placement ../tools/replay/birth_placement.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               ../src/countable_mask_membership.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(birth_placement PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes ${OpenCV_INCLUDE_DIRS})
target_compile_options(birth_placement PRIVATE -O3)
target_link_libraries(birth_placement PRIVATE Eigen3::Eigen ${OpenCV_LIBS})

# F1.7 (plan rev 2): a neighbour's size std until the published attribute (S1) — its class from the node name, Δ_w/√12 and
# Δ_h/√12 from that class's manifest. Run: ./neighbour_size_test ../../../common/concept_manifest
add_executable(neighbour_size_test neighbour_size_test.cpp)
target_include_directories(neighbour_size_test PRIVATE ../src ../../common)
target_compile_options(neighbour_size_test PRIVATE -O2)
add_test(NAME neighbour_size_test COMMAND neighbour_size_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)

# F1.4 (plan rev 2): the wall enters once — a toilet 17 cm off its wall, parked; σ along the normal stays at the value the facts
# entered once imply (stated in the test), it does not shrink with the number of updates. Run: ./toilet_wall_test
add_executable(toilet_wall_test toilet_wall_test.cpp ../src/countable_belief.cpp)
target_include_directories(toilet_wall_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(toilet_wall_test PRIVATE -O2)
target_link_libraries(toilet_wall_test PRIVATE Eigen3::Eigen)
add_test(NAME toilet_wall_test COMMAND toilet_wall_test)

# BB2: the binary moving-frame gate replaced by a continuous weight on BIRTH (countable_motion.h); the UPDATE keeps BASE's gate and
# MotionCm common-mode by default (the split, round 3/4), the measured timing model only behind Model.BB2ContinuousUpdate.
# The harness has NO LiDAR: a gated frame only predicts here, while the agents run a LiDAR-only update on it (not graded).
# Synthetic acceptance: drive-and-turn and fast-spin routes at the bedpilot2 logged speeds, a low bed and a chair, birth +
# per-DOF NEES, NEW vs OLD (gate) vs NOMOT (no motion variance). Run: ./motion_weight_test [--quick]
add_executable(motion_weight_test motion_weight_test.cpp ../src/countable_belief.cpp)
target_include_directories(motion_weight_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(motion_weight_test PRIVATE -O2)
target_link_libraries(motion_weight_test PRIVATE Eigen3::Eigen)
add_test(NAME motion_weight_test COMMAND motion_weight_test)
set_tests_properties(motion_weight_test PROPERTIES LABELS slow)
add_test(NAME motion_weight_test_quick COMMAND motion_weight_test --quick)
# BB2 round 3/4: the default above is the SHIPPED split (continuous birth weight; BASE's update — the OLD gate and the OLD MotionCm
# common-mode, round 4), graded one-sided; the continuous update path (Model.BB2ContinuousUpdate, default OFF) is graded two-sided here, and the split on the spin.
add_test(NAME motion_weight_continuous_quick COMMAND motion_weight_test --quick --continuous)
add_test(NAME motion_weight_split_spin COMMAND motion_weight_test --spin)
set_tests_properties(motion_weight_split_spin PROPERTIES LABELS slow)
# BB2 round 2/3: KNOWN-FAILING, out of the everyday set (labels slow + known_failing; no bound moved). Route B (the fast spin) under
# the CONTINUOUS update path ends confidently wrong in 4-5 runs of 100 (round 3, after the ledger-3 energy fix): the clipped cloud's
# free far end; a camera visibility term was tried and rejected (task-BB2-report.md Round 3).
add_test(NAME motion_weight_spin_known_failing COMMAND motion_weight_test --spin --continuous)
set_tests_properties(motion_weight_spin_known_failing PROPERTIES LABELS "slow;known_failing")
# ... and ρ_cam = 0 (the static error fresh every frame, as staged): over-confident even parked (--static 2.5 --rho0), an engine
# latent-model item (task-BB2-report.md Round 2, N3).
add_test(NAME motion_weight_rho0_known_failing COMMAND motion_weight_test --rho0 --continuous)
set_tests_properties(motion_weight_rho0_known_failing PROPERTIES LABELS "slow;known_failing")

# BB2 review I1: the FITTER itself under ctest (its new code ran only at agent startup): countable_fitter.cpp and the agent sources
# it links, against libdsr + Qt (the agent's own deps; no Ice, no main). Runs CountableFitter::self_test and checks frame_weight
# against motion_weight_reference.h (a binary gate put back into the fitter turns it red). Run: ./fitter_self_test
find_package(Qt6 COMPONENTS Core Gui Widgets OpenGL OpenGLWidgets REQUIRED)
find_package(OpenCV REQUIRED)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../common ${CMAKE_CURRENT_BINARY_DIR}/ai_common EXCLUDE_FROM_ALL)
add_executable(fitter_self_test fitter_self_test.cpp
  ../src/countable_fitter.cpp ../src/countable_projection.cpp ../src/countable_mask_membership.cpp
  ../src/countable_lidar_range_channel.cpp ../src/countable_model.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
  ../src/countable_scene_graph.cpp ../src/countable_existence.cpp ../src/countable_support_stager.cpp
  ../../common/rgb_ingestor/rgb_ingestor.cpp ../../common/rgb_ingestor/depth_ingestor.cpp
  ../../common/contour_edge/contour_edge_check.cpp ../../common/contour_edge/contour_edge_project.cpp
  ../../common/contour_edge/contour_depth_check.cpp
  $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(fitter_self_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes)
target_compile_options(fitter_self_test PRIVATE -O2 -fno-char8_t)   # the agent's flags; NO -march=native (libdsr alignment)
target_link_libraries(fitter_self_test PRIVATE ai_common::media ai_common::perception ai_common::core ai_common::affordance
                      ai_common::geometry dsr_core dsr_api fastcdr fastdds Qt6::Core Qt6::Gui Qt6::Widgets ${OpenCV_LIBS}
                      Eigen3::Eigen)
add_test(NAME fitter_self_test COMMAND fitter_self_test)
set_tests_properties(fitter_self_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8;QT_QPA_PLATFORM=offscreen")

# OF1 Task 8: the agent-side sites of a RESTING body at b > 0 (LiDAR select box, published mesh / RT origin), the tracker's marginalised
# birth weighting and its claims expectation over the support responsibilities, the tape round trip of the support candidates, and
# the replay's SpanEv. Same agent sources and deps as fitter_self_test. Run: LANG=es_ES.UTF-8 ./of1_wiring_test
add_executable(of1_wiring_test of1_wiring_test.cpp
  ../src/countable_fitter.cpp ../src/countable_projection.cpp ../src/countable_mask_membership.cpp
  ../src/countable_lidar_range_channel.cpp ../src/countable_model.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
  ../src/countable_scene_graph.cpp ../src/countable_existence.cpp ../src/countable_support_stager.cpp
  ../../common/rgb_ingestor/rgb_ingestor.cpp ../../common/rgb_ingestor/depth_ingestor.cpp
  ../../common/contour_edge/contour_edge_check.cpp ../../common/contour_edge/contour_edge_project.cpp
  ../../common/contour_edge/contour_depth_check.cpp
  $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
add_dependencies(of1_wiring_test rc_build_id)
target_include_directories(of1_wiring_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes ${RC_BUILD_ID_DIR})
target_compile_options(of1_wiring_test PRIVATE -O2 -fno-char8_t)
target_link_libraries(of1_wiring_test PRIVATE ai_common::media ai_common::perception ai_common::core ai_common::affordance
                      ai_common::geometry dsr_core dsr_api fastcdr fastdds Qt6::Core Qt6::Gui Qt6::Widgets ${OpenCV_LIBS}
                      Eigen3::Eigen)
add_test(NAME of1_wiring_test COMMAND of1_wiring_test)
set_tests_properties(of1_wiring_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8;QT_QPA_PLATFORM=offscreen")

# CW1: the persistent containment (no footprint corner past a room wall; countable_containment.h) — side-on, back-on, room corner,
# mid-room, each with the term off (= BASE) and on. Run: ./containment_test
add_executable(containment_test containment_test.cpp ../src/countable_belief.cpp)
target_include_directories(containment_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(containment_test PRIVATE -O2)
target_link_libraries(containment_test PRIVATE Eigen3::Eigen)
add_test(NAME containment_test COMMAND containment_test)
# WD1: the wall latent is 2-D (offset δ and direction φ). Synthetic Monte-Carlo with every model error drawn from its prior: yaw NEES
# of the reported yaw inside its χ² interval (BASE fails it when σ_φ ≫ the 0.02-implied scale), the common mode of two boxes on one
# wall as the model predicts it, continuity as σ_φ → 0, and the containment under a turned edge. Run: ./wall_direction_test
add_executable(wall_direction_test wall_direction_test.cpp ../src/countable_belief.cpp)
target_include_directories(wall_direction_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(wall_direction_test PRIVATE -O2)
target_link_libraries(wall_direction_test PRIVATE Eigen3::Eigen)
add_test(NAME wall_direction_test COMMAND wall_direction_test)
# WD3: case (5)'s side-on requirement (the box not turned, phi within 3 sigma, every update converged), a recorded known failure
# (review I7: the stand-off acting through back_centre of a side-on body). Passes only on the exact "still failing as recorded" line.
add_test(NAME wall_direction_known_failure_side_on COMMAND wall_direction_test --known-failure side_on)
set_tests_properties(wall_direction_known_failure_side_on PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded")
# WD3 fix round 3 (re-review 1, Important): the GN-cap axis loss — a capped first update loses the room-axis prior for the instance's
# life (axis_prior_added_ set regardless of convergence). Owner list: fix together with the GN-capping work.
add_test(NAME wall_direction_known_failure_gn_cap_axis_loss COMMAND wall_direction_test --known-failure gn_cap_axis_loss)
set_tests_properties(wall_direction_known_failure_gn_cap_axis_loss PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded")
# CW1 fix round 3: the brief's side-on requirement (ii) on the parked items, registered as EXPECTED failures. WD1 fix round 2: they
# pass only on the program's own "still failing as recorded" line (the exact set of named checks that fails), so a crash, a different
# failure or a fix each FAIL the ctest entry — not WILL_FAIL's "any non-zero exit". Review I7 (M5 resolved; WD3 removed the parallel term).
# (WF1: the known failure a_isolated — review I7 — is fixed; its checks are active in containment_test case (a).)
# (a_production retired with the parallel term, WD3: its configuration is now a_isolated's.)
add_test(NAME containment_known_failure_m5_production COMMAND containment_test --known-failure m5_production)
# WF1 round 1 (review I5): case (e)'s label-invariant "not quartered", kept as written; see containment_test known_failure_e.
add_test(NAME containment_known_failure_e_near_square COMMAND containment_test --known-failure e_near_square)
set_tests_properties(containment_known_failure_e_near_square PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded")
set_tests_properties(containment_known_failure_m5_production PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded")

# F1 round 6.2: the birth seed's H is the class-prior MAP with the top of the points the BOX explains (box-vs-headboard shares),
# not the p95 of a cloud holding the headboard. Run: ./birth_seed_headboard_test
add_executable(birth_seed_headboard_test birth_seed_headboard_test.cpp ../src/countable_belief.cpp)
target_include_directories(birth_seed_headboard_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(birth_seed_headboard_test PRIVATE -O2)
target_link_libraries(birth_seed_headboard_test PRIVATE Eigen3::Eigen)
add_test(NAME birth_seed_headboard_test COMMAND birth_seed_headboard_test)

# F1 round 6.2: the bed_1 replay pin (gated on the objects_replay1 dump; SKIP without it). Bounds derived in the script.
add_test(NAME bed_replay_pin COMMAND python3 -I ${CMAKE_CURRENT_LIST_DIR}/bed_replay_pin.py $<TARGET_FILE:replay>
         ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)
# WD3: the final-h check of the pin (the frame envelope, in-sample) is a recorded known failure since the parallel term's removal.
add_test(NAME bed_replay_pin_known_failure_h_frame COMMAND python3 -I ${CMAKE_CURRENT_LIST_DIR}/bed_replay_pin.py $<TARGET_FILE:replay>
         ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest --known-failure h_frame)
set_tests_properties(bed_replay_pin_known_failure_h_frame PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded"
                     SKIP_REGULAR_EXPRESSION "SKIP \\(no dump")

# F1 round 6.3: the wall priors enter once per PHYSICAL wall (geometric identity; renumbering; A → B → A). Run: ./wall_identity_test
add_executable(wall_identity_test wall_identity_test.cpp ../src/countable_belief.cpp)
target_include_directories(wall_identity_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(wall_identity_test PRIVATE -O2)
target_link_libraries(wall_identity_test PRIVATE Eigen3::Eigen)
add_test(NAME wall_identity_test COMMAND wall_identity_test)
# (WF1: the known failure alternation_conv — review I7, case (3)'s first side-on B update capped — is fixed and its check active.)

# P1 follow-up (shared-engine plan rev 2): the engine's offer gain at a GIVEN standpoint — at the planner's own standpoint it is
# the proposal's promised_nats bit for bit; a seen standpoint promises less than an unseen one; request lines parse locale-free.
# Run: ./gain_query_test
add_executable(gain_query_test gain_query_test.cpp ../src/countable_belief.cpp ../src/epistemic_planner.cpp
               ../../common/robot_footprint/robot_footprint.cpp ../../common/robot_footprint/mesh_hull.cpp)
target_include_directories(gain_query_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(gain_query_test PRIVATE -O2)
target_link_libraries(gain_query_test PRIVATE Eigen3::Eigen)
add_test(NAME gain_query_test COMMAND gain_query_test)

# EG1 (2026-12-09): a look's existence value is I(E;Y) = H(p) − E_y[H(p|y)] at the face's P(detect) and the clutter rate, replacing
# the constant verification floor (Model.ExistenceVerifyGain): brute-force check of the term, the real planner's gain falling after
# one successful look (fresh and held+re-priced), two objects with different p / P(detect) not tied. Run: ./existence_look_info_test
add_executable(existence_look_info_test existence_look_info_test.cpp ../src/countable_belief.cpp ../src/epistemic_planner.cpp
               ../../common/robot_footprint/robot_footprint.cpp ../../common/robot_footprint/mesh_hull.cpp)
target_include_directories(existence_look_info_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(existence_look_info_test PRIVATE -O2)
target_link_libraries(existence_look_info_test PRIVATE Eigen3::Eigen)
add_test(NAME existence_look_info_test COMMAND existence_look_info_test)
set_tests_properties(existence_look_info_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# K2b: the chair's NBV face ranking on the countable binary (seat/backrest/legs on the seat_top proportion): seen only from the
# front, every other face promises more and the planner's offer is not the front. Run: LANG=es_ES.UTF-8 ./chair_face_ranking_test DIR
add_executable(chair_face_ranking_test chair_face_ranking_test.cpp ../src/countable_belief.cpp ../src/epistemic_planner.cpp
               ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp
               ../../common/robot_footprint/robot_footprint.cpp ../../common/robot_footprint/mesh_hull.cpp)
target_include_directories(chair_face_ranking_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(chair_face_ranking_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(chair_face_ranking_test PRIVATE -O2)
target_link_libraries(chair_face_ranking_test PRIVATE Eigen3::Eigen)
add_test(NAME chair_face_ranking_test COMMAND chair_face_ranking_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)
set_tests_properties(chair_face_ranking_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# K2c: the table's symmetry (no quotient chart needed): the manifest's c2v and its invariance check, the parts SDF invariant under
# the group, the symmetric belief's point-mass mode posterior and within-sheet yaw variance. Run: LANG=es_ES.UTF-8 ./table_symmetry_test
add_executable(table_symmetry_test table_symmetry_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(table_symmetry_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(table_symmetry_test PRIVATE MANIFEST_DIR="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest"
                           REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(table_symmetry_test PRIVATE -O2)
target_link_libraries(table_symmetry_test PRIVATE Eigen3::Eigen)
add_test(NAME table_symmetry_test COMMAND table_symmetry_test)
set_tests_properties(table_symmetry_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# K2c: the table's NBV face ranking on the countable binary (top + legs on the top_under proportion, symmetry c2v): seen only from
# the −y face, every other face promises more and the planner's offer is not the seen face. Run: LANG=es_ES.UTF-8 ./table_face_ranking_test DIR
add_executable(table_face_ranking_test table_face_ranking_test.cpp ../src/countable_belief.cpp ../src/epistemic_planner.cpp
               ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp
               ../../common/robot_footprint/robot_footprint.cpp ../../common/robot_footprint/mesh_hull.cpp)
target_include_directories(table_face_ranking_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(table_face_ranking_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(table_face_ranking_test PRIVATE -O2)
target_link_libraries(table_face_ranking_test PRIVATE Eigen3::Eigen)
add_test(NAME table_face_ranking_test COMMAND table_face_ranking_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)
set_tests_properties(table_face_ranking_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# F1 round 9 (a): which classes the birth seeds on a wall — only a declared back-face attachment, never c2v (rc::birth_on_wall),
# on every shipped countable config. Run: LANG=es_ES.UTF-8 ./birth_seed_rule_test
add_executable(birth_seed_rule_test birth_seed_rule_test.cpp ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(birth_seed_rule_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(birth_seed_rule_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(birth_seed_rule_test PRIVATE -O2)
target_link_libraries(birth_seed_rule_test PRIVATE Eigen3::Eigen)
add_test(NAME birth_seed_rule_test COMMAND birth_seed_rule_test)
set_tests_properties(birth_seed_rule_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# S1: the published size std (size_std_m) against the belief's covariance for a floor, a hanging and a c2v class, and the
# neighbour reader's mapping + fallback. Run: ./size_std_test
add_executable(size_std_test size_std_test.cpp ../src/countable_belief.cpp)
target_include_directories(size_std_test PRIVATE ../src ../../common ../../common/media_transport ../../common/concept_manifest)
target_compile_options(size_std_test PRIVATE -O2)
target_link_libraries(size_std_test PRIVATE Eigen3::Eigen)
add_test(NAME size_std_test COMMAND size_std_test)

# CS1(a): the published pose block IS the belief's Σ (off-diagonals, translation↔yaw) on the same scale as size_std_m. Run: ./pose_cov_test
add_executable(pose_cov_test pose_cov_test.cpp)
target_include_directories(pose_cov_test PRIVATE ../src ../../common)
target_compile_options(pose_cov_test PRIVATE -O2)
target_link_libraries(pose_cov_test PRIVATE Eigen3::Eigen)
add_test(NAME pose_cov_test COMMAND pose_cov_test)

# SF1: no size floor — a small object keeps its estimated size (both engine paths), weak data stays at the class prior, junk
# data that argues for a zero width never takes an extent <= 0 (the size's support, not a clamp). Run: ./size_support_test
add_executable(size_support_test size_support_test.cpp ../src/countable_belief.cpp ../src/countable_model.cpp)
target_include_directories(size_support_test PRIVATE ../src ../../common ../../common/media_transport ../../common/concept_manifest)
target_compile_options(size_support_test PRIVATE -O2)
target_link_libraries(size_support_test PRIVATE Eigen3::Eigen)
add_test(NAME size_support_test COMMAND size_support_test)

# PMB1: existence with undetected objects (countable_pmb.h) on synthetic rooms drawn from distributions the model was NOT
# told (misspecified density, false rate x2 and x1/2, sizes, unseen objects): reliability of r, churn vs BASE and BM1, latency. Run: ./pmb_test
add_executable(pmb_test pmb_test.cpp)
target_include_directories(pmb_test PRIVATE ../src ../../common)
target_compile_definitions(pmb_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(pmb_test PRIVATE -O2)
target_link_libraries(pmb_test PRIVATE Eigen3::Eigen)
# KNOWN FAILURE (PMB1, task-PMB1-report.md "Merge into shared-engine"): the specified-world calibration of pmb_test fails a recorded set
# of lowest-r bins (table c0; refrigerator c0; hood c0 c1 c2 p0; nightstand c0 c2; bed c0; toilet c0 c1, at 1000 visits). The entry
# passes ONLY while exactly that set fails; a crash, another failing row or a fix fails it. Lifted by the posterior-decision /
# long-memory task: then re-record the set or replace this entry with a plain `pmb_test --quick`. Runs ~20 min (1000 visits × 7 classes).
add_test(NAME pmb_calibration_known_failure COMMAND pmb_test --known-failure calibration)
# FX2: LABELS slow — it runs ~14-20 min, so the everyday run is `ctest -LE slow` (every other test, minutes); the full suite is
# plain `ctest` (or `ctest -L slow` for this one alone).
set_tests_properties(pmb_calibration_known_failure PROPERTIES PASS_REGULAR_EXPRESSION "still failing as recorded" TIMEOUT 3600
                     LABELS slow)

# EX1 (2026-12-10): the ONE existence model of a countable node (src/countable_existence_model.h) — occlusion holds, a phantom in
# view decays at the predicted rate and dies at underflow, far loses slower than near, calibration over a synthetic population
# (Wilson, family-wise 1e-3), the hazard bounds L, room containment. Chair's measured table/ACF/permanence. Run: ./existence_model_test
add_executable(existence_model_test existence_model_test.cpp)
target_include_directories(existence_model_test PRIVATE ../src ../../common ../../common/concept_manifest)
target_compile_definitions(existence_model_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(existence_model_test PRIVATE -O2)
target_link_libraries(existence_model_test PRIVATE Eigen3::Eigen)
add_test(NAME existence_model_test COMMAND existence_model_test)
set_tests_properties(existence_model_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# WF1 (owner 12-06): the staged-wall flush prior as the {attached, free} mixture on the wall SEGMENT, one back face (the state's),
# the birth's wall hypotheses scored by the first view (an L-shaped room), the capped update's honest covariance and merge by
# explanation — synthetic, truth from geometry. Run: LANG=es_ES.UTF-8 ./wall_attachment_test
add_executable(wall_attachment_test wall_attachment_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(wall_attachment_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(wall_attachment_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(wall_attachment_test PRIVATE -O2)
target_link_libraries(wall_attachment_test PRIVATE Eigen3::Eigen)
add_test(NAME wall_attachment_test COMMAND wall_attachment_test)
set_tests_properties(wall_attachment_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# PR1c: the sourced chair and toilet priors against truths DRAWN FROM THE SOURCED SPREAD (not the prior mean), including the +-2 sigma
# tails and both seat-slab modes: per-DOF NEES and coverage. Run: LANG=es_ES.UTF-8 ./sourced_prior_acceptance_test
add_executable(sourced_prior_acceptance_test sourced_prior_acceptance_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(sourced_prior_acceptance_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(sourced_prior_acceptance_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(sourced_prior_acceptance_test PRIVATE -O2)
target_link_libraries(sourced_prior_acceptance_test PRIVATE Eigen3::Eigen)
add_test(NAME sourced_prior_acceptance_test COMMAND sourced_prior_acceptance_test)
set_tests_properties(sourced_prior_acceptance_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# PR1c review I6: the chair's and the toilet's size priors (and Tracker.Birth*) equal the manifest's, or this fails.
add_executable(countable_manifest_drift_test countable_manifest_drift_test.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(countable_manifest_drift_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(countable_manifest_drift_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(countable_manifest_drift_test PRIVATE -O2)
target_link_libraries(countable_manifest_drift_test PRIVATE Eigen3::Eigen)
add_test(NAME countable_manifest_drift_test COMMAND countable_manifest_drift_test)
set_tests_properties(countable_manifest_drift_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# RO1: a birth in a room whose recall state is UNKNOWN waits for ltom's statement; offers that arrive one cycle after the birth
# would have happened are taken, no offers ever (a new room) is not a stall, an offer for another object does not capture.
add_executable(recall_order_test recall_order_test.cpp ../src/countable_belief.cpp)
target_include_directories(recall_order_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(recall_order_test PRIVATE -O2)
target_link_libraries(recall_order_test PRIVATE Eigen3::Eigen)
add_test(NAME recall_order_test COMMAND recall_order_test)
set_tests_properties(recall_order_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# RO5: the merge is a model comparison (one object vs two, on both tracks' beliefs and the latest look), and the owner offers its
# own in-room deaths until ltom's offer stands. Truth = the scene (two chairs 0.92 m apart stay two; one chair seen twice merges).
add_executable(merge_identity_test merge_identity_test.cpp ../src/countable_belief.cpp)
target_include_directories(merge_identity_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(merge_identity_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(merge_identity_test PRIVATE -O2)
target_link_libraries(merge_identity_test PRIVATE Eigen3::Eigen)
add_test(NAME merge_identity_test COMMAND merge_identity_test)
set_tests_properties(merge_identity_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# FM1: an in-room death stores the belief at death; a merged-away or never-measured node stores nothing.
add_executable(death_record_test death_record_test.cpp)
target_include_directories(death_record_test PRIVATE ../src ../../common)
target_compile_options(death_record_test PRIVATE -O2)
target_link_libraries(death_record_test PRIVATE Eigen3::Eigen)
add_test(NAME death_record_test COMMAND death_record_test)
set_tests_properties(death_record_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# AP1: the generic approach every countable class publishes — the options for a fitted object (truth != prior): front first at the
# true half-extent + clearance; a wall-blocked stand-point not offered; a c2v class offers its box faces. Pure, header-only.
# Run: ./approach_affordance_test
add_executable(approach_affordance_test approach_affordance_test.cpp)
target_include_directories(approach_affordance_test PRIVATE ../../common)
target_compile_options(approach_affordance_test PRIVATE -O2)
target_link_libraries(approach_affordance_test PRIVATE Eigen3::Eigen)
add_test(NAME approach_affordance_test COMMAND approach_affordance_test)

# OF1 Task 4: the pure support mixture (countable_support_mixture.h) — soft footprint × class-height likelihood, HMM switching
# hazard, moment-matched base. Synthetic cases (cup on table / floor / under the table, tray, vanishing support, huge centre
# covariance vs brute quadrature, switch timing vs the recursion). Run: ./support_mixture_test
add_executable(support_mixture_test support_mixture_test.cpp)
target_include_directories(support_mixture_test PRIVATE ../src ../../common)
target_compile_options(support_mixture_test PRIVATE -O2)
target_link_libraries(support_mixture_test PRIVATE Eigen3::Eigen)
add_test(NAME support_mixture_test COMMAND support_mixture_test)

# The vertical-span rule on the HEADER's own rc::manifest::Geometry::z_span() (OF1 fix round 1: it used to test a copy).
# concept_manifest.h needs genericworker.h for ConfigLoader: the manifest_stub + the real ConfigLoader.cpp, as manifest_load_test.
add_executable(z_span_test ../../common/concept_manifest/z_span_test.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(z_span_test PRIVATE manifest_stub ../../common ../../common/concept_manifest ../../common/config_report
                           $ENV{ROBOCOMP}/classes)
target_compile_options(z_span_test PRIVATE -O2)
add_test(NAME z_span_test COMMAND z_span_test)

# OF1 Task 6: the per-instance VerticalSpan (countable_vertical_span.h): floor and hanging spans bit-identical to the pre-OF1
# struct (float and double), a rests_on span's band [base, H], base 0 = the floor span, the RT z variance per support.
# Run: ./vertical_span_test
add_executable(vertical_span_test vertical_span_test.cpp)
target_include_directories(vertical_span_test PRIVATE ../src)
target_compile_options(vertical_span_test PRIVATE -O2)
target_link_libraries(vertical_span_test PRIVATE Eigen3::Eigen)
add_test(NAME vertical_span_test COMMAND vertical_span_test)

# TB1: the table on the countable engine — synthetic dining (long side only), round and desk-against-a-wall tables through the table's
# own config (size mixture, unpinned depth, top-only solid); NEES per scene. Run: LANG=es_ES.UTF-8 ./tb1_table_test
add_executable(tb1_table_test tb1_table_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(tb1_table_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(tb1_table_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(tb1_table_test PRIVATE -O2)
target_link_libraries(tb1_table_test PRIVATE Eigen3::Eigen)
add_test(NAME tb1_table_test COMMAND tb1_table_test)
set_tests_properties(tb1_table_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
# (round 1: the round-table known failure retired — tb1_table_test asserts (b) like the other scenes)
# (Round 2's tb1_table_known_failure_end_on retired 12-09: the end-on scene (d) passes since EC1 and runs in tb1_table_test.)

# UB1 (owner-approved 12-09): a FACE-ON view is not information about the extent along the line of sight. Truth off the prior and not
# square (w = μ + 1.5 sd, h = μ − 1.0 sd); the belief built by the AGENT's builder (countable_belief_params.h); three registrations
# (a lap and a half-arc that END face-on, a lap with a random end). Gates: per-dimension ANEES in the χ² 95 % band from dof and N, the
# line-of-sight extent moves ≤ its prior σ on every face-on update, no capped update, one birth. Run: LANG=es_ES.UTF-8 ./face_on_extent_test <manifest>
add_executable(face_on_extent_test face_on_extent_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(face_on_extent_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(face_on_extent_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(face_on_extent_test PRIVATE -O2)
target_link_libraries(face_on_extent_test PRIVATE Eigen3::Eigen)
# The class is a TEST fixture (fixtures/ub1_box: one solid box, camera visibility on and RUNNING — rays staged as the fitter does —,
# truth taller than the camera), so the truth is the model's own solid. UB1 (owner rulings 12-09): the per-frame footprint pull STAYS
# until NE1 (negative evidence for an over-wide outline + the visibility path's orbit convergence) lets it go. With it:
#   face_on_extent_test (gates (2)+(4) only): PASSES — the pull holds the line-of-sight extent on face-on views (0 moves > prior sd).
#   face_on_extent_test_known_failing (every gate): KNOWN FAILURE (WILL_FAIL) — ANEES 187 / 417 / 192 (the class mean re-counted every
#   frame) and ~65 % capped updates. Without the pull it fails differently (face-on moves up to 16 prior sd, extents to 4.8 m).
#   task-UB1-report.md, task-NE1-brief.md.
add_test(NAME face_on_extent_test COMMAND face_on_extent_test ${CMAKE_CURRENT_LIST_DIR}/fixtures/ub1_box/ub1_box.concept.toml --gates face-on)
set_tests_properties(face_on_extent_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
add_test(NAME generic_pmb_prior_test COMMAND face_on_extent_test ${CMAKE_CURRENT_LIST_DIR}/fixtures/ub1_box/ub1_box.concept.toml --generic-pmb)
set_tests_properties(generic_pmb_prior_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
add_test(NAME face_on_extent_test_known_failing COMMAND face_on_extent_test ${CMAKE_CURRENT_LIST_DIR}/fixtures/ub1_box/ub1_box.concept.toml)
set_tests_properties(face_on_extent_test_known_failing PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" WILL_FAIL TRUE LABELS "known_failing")

# OF1 Task 7: the belief reads the BASE of a rests_on body — a synthetic cup (fixtures/of1_cup, the agent's loader and params builder) on a
# synthetic table, first-hit camera clouds, truth off every prior (table published 0.74 ± 0.03, true top 0.77; cup own height 0.10 ± 0.03,
# true 0.085): the height prior N(b̄ + h̄, σ_h² + σ_b²), H within 2σ, data-only height_evidence() within 2σ of the true top, the bottom face's
# σ_b² + σ_c², b > 0 SDF / beam part, the birth plausibility marginalised over the support candidates, and a floor span bit-identical to
# a rests_on span at b = 0, σ_b² = 0. Run: LANG=es_ES.UTF-8 ./of1_belief_test
add_executable(of1_belief_test of1_belief_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(of1_belief_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(of1_belief_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(of1_belief_test PRIVATE -O2)
target_link_libraries(of1_belief_test PRIVATE Eigen3::Eigen)
add_test(NAME of1_belief_test COMMAND of1_belief_test)
set_tests_properties(of1_belief_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# OF1 Task 10: the end-to-end synthetic suite — rendered clouds of the of1_cup fixture driven through the agent's tracker cycle
# (trk::run_cycle) and the fitter's staging + update, graph-free: on the table (50-seed NEES), on the floor in the open and under the
# table, the table top republished, the cup moved table → floor (switch latency predicted vs measured, one track), a tray on the
# table, the overhang; a 50/50 prior, the bank {B} vs the single engine at B, a recalled posterior (per-support engines).
# Run: LANG=es_ES.UTF-8 ./of1_end_to_end_test
add_executable(of1_end_to_end_test of1_end_to_end_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               ../src/countable_mask_membership.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(of1_end_to_end_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes ${OpenCV_INCLUDE_DIRS})
target_compile_definitions(of1_end_to_end_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(of1_end_to_end_test PRIVATE -O2)
target_link_libraries(of1_end_to_end_test PRIVATE Eigen3::Eigen ${OpenCV_LIBS})   # the replay's mask-complement rebuild (MaskMembership)
add_test(NAME of1_end_to_end_test COMMAND of1_end_to_end_test)
set_tests_properties(of1_end_to_end_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")
# (3) the cup under the table left the known failures with the per-support engines (12-10: each hypothesis enters its own prior
# once, at its own base; the floor's engine never saw the table's base). Checked in the everyday test. No bound moved.

# HP1 (owner ruling 12-10, "enter once, all classes"): the short-height prior enters the persistent posterior once.
add_executable(short_height_once_test short_height_once_test.cpp ../src/countable_belief.cpp)
target_include_directories(short_height_once_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(short_height_once_test PRIVATE -O2)
target_link_libraries(short_height_once_test PRIVATE Eigen3::Eigen)
add_test(NAME short_height_once_test COMMAND short_height_once_test)
set_tests_properties(short_height_once_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# HB1: a wall prior of 1 must not make the cloud irrelevant — the hood is born at its data when no wall explains it.
# Run: LANG=es_ES.UTF-8 ./hood_wall_prior_birth_test
add_executable(hood_wall_prior_birth_test hood_wall_prior_birth_test.cpp ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(hood_wall_prior_birth_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(hood_wall_prior_birth_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(hood_wall_prior_birth_test PRIVATE -O2)
target_link_libraries(hood_wall_prior_birth_test PRIVATE Eigen3::Eigen)
add_test(NAME hood_wall_prior_birth_test COMMAND hood_wall_prior_birth_test)
set_tests_properties(hood_wall_prior_birth_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# PH1 (2026-12-10): each mask is explained once — a duplicate next to a real chair, both in view, must lose existence because the
# real one explains the masks (the association share of a neighbour's masks enters P(hit | ¬E)), and a phantom decays at the model's
# predicted rate. Association by the agent's tracker. Run: ./phantom_association_test
add_executable(phantom_association_test phantom_association_test.cpp)
target_include_directories(phantom_association_test PRIVATE ../src ../../common ../../common/concept_manifest)
target_compile_definitions(phantom_association_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(phantom_association_test PRIVATE -O2)
target_link_libraries(phantom_association_test PRIVATE Eigen3::Eigen)
add_test(NAME phantom_association_test COMMAND phantom_association_test)
set_tests_properties(phantom_association_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# NI1: penetration of two unions of upright boxes + (v2, ruling R12) the published pose as the estimate projection of the data-only belief (countable_interpenetration.h).
# Run: ./interpenetration_test ../../../common/concept_manifest
# + the projection on the persistent belief (each class's belief from its own config through the agent's loader, as
# chair_face_ranking_test), spec tests 1–9.
add_executable(interpenetration_test interpenetration_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(interpenetration_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(interpenetration_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(interpenetration_test PRIVATE -O2)
target_link_libraries(interpenetration_test PRIVATE Eigen3::Eigen)
add_test(NAME interpenetration_test COMMAND interpenetration_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)
set_tests_properties(interpenetration_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# NI1 follow-ups (owner 12-13): round outlines (the table top's outline-variant part), per-part shape error σ_s, the [NI] log's move
# uncertainty. Header-level (countable_interpenetration.h + the manifest loaders). Run: ./ni_followup_test ../../../common/concept_manifest
add_executable(ni_followup_test ni_followup_test.cpp)
target_include_directories(ni_followup_test PRIVATE ../src ../../common ../../common/concept_manifest)
target_compile_options(ni_followup_test PRIVATE -O2)
target_link_libraries(ni_followup_test PRIVATE Eigen3::Eigen)
add_test(NAME ni_followup_test COMMAND ni_followup_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)
set_tests_properties(ni_followup_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# Dining free space (owner 12-13; the dining-set misfit, diagnosis 12-12 item 3): a ray-cast dining set (table + chair behind it, the
# table's mask bled onto the chair at the measured 11 %) through the table's and the chair's own configs. The far face must stay
# within 3.29 σ; a clean table and a chair alone move by less than their own σ with the mask-complement term. Run: LANG=es_ES.UTF-8 ./dining_freespace_test
add_executable(dining_freespace_test dining_freespace_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(dining_freespace_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(dining_freespace_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(dining_freespace_test PRIVATE -O2)
target_link_libraries(dining_freespace_test PRIVATE Eigen3::Eigen)
add_test(NAME dining_freespace_test COMMAND dining_freespace_test)
set_tests_properties(dining_freespace_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# The per-update track log writer (common/track_log/track_log.h): columns, locale, robot pose, rotation. Header-only.
add_executable(track_log_test track_log_test.cpp)
target_include_directories(track_log_test PRIVATE ../../common)
target_compile_options(track_log_test PRIVATE -O2)
target_link_libraries(track_log_test PRIVATE Eigen3::Eigen)
add_test(NAME track_log_test COMMAND track_log_test)

# GF2 (spec 2026-12-14 instability-raises-look-value, rev 1): the three-way split (noise λ / moved / outlier), the capped-update move
# term, the replace share, self-body and size-aware association — each case run BASE (red) and GF2. Run: ./instability_precision_test
add_executable(instability_precision_test instability_precision_test.cpp ../src/countable_belief.cpp
               ../../common/robot_footprint/robot_footprint.cpp ../../common/robot_footprint/mesh_hull.cpp)
target_include_directories(instability_precision_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(instability_precision_test PRIVATE -O2)
target_link_libraries(instability_precision_test PRIVATE Eigen3::Eigen)
add_test(NAME instability_precision_test COMMAND instability_precision_test)
# KNOWN FAILING (spec rev 3, the parked gap): a parked robot watching an object rock — nothing widens σ (λ̂ is logged only).
add_test(NAME instability_sigma_parked_known_failing COMMAND instability_precision_test sigma)

# Fable plan step 0 (2026-12-20): synthetic reproductions of the cap (footprint-boost energy jump) and the look-history saturation.
# A REPRODUCTION, not a guard: it exits non-zero while the faults are present, so it is not registered with add_test.
add_executable(step0_cap_repro_test step0_cap_repro_test.cpp ../src/countable_belief.cpp)
target_include_directories(step0_cap_repro_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(step0_cap_repro_test PRIVATE -O2)
target_link_libraries(step0_cap_repro_test PRIVATE Eigen3::Eigen)

# Step 3b (2026-12-20): the face-observation camera term on a synthetic sofa (seen = measured, cut/hidden = bounded, smooth, exact GN gradient).
add_executable(face_obs_test face_obs_test.cpp)
target_include_directories(face_obs_test PRIVATE ../src)
target_compile_options(face_obs_test PRIVATE -O2)
target_link_libraries(face_obs_test PRIVATE Eigen3::Eigen)
add_test(NAME face_obs_test COMMAND face_obs_test)

# Step 3 (2026-12-20): visible_part, the visibility renderer (planes measured under border cut + occluders, predicted mask moments).
add_executable(visible_part_test visible_part_test.cpp)
target_include_directories(visible_part_test PRIVATE ../src ../../common)
target_compile_options(visible_part_test PRIVATE -O2)
target_link_libraries(visible_part_test PRIVATE Eigen3::Eigen)
add_test(NAME visible_part_test COMMAND visible_part_test)

# Step 3c (2026-12-20): birth with censored extents (a cut end bounds the width; the seed anchors at the uncut end).
add_executable(birth_censored_test birth_censored_test.cpp)
target_include_directories(birth_censored_test PRIVATE ../src)
target_compile_options(birth_censored_test PRIVATE -O2)
add_test(NAME birth_censored_test COMMAND birth_censored_test)

# Multi-viewpoint mask experiment (spec 2026-12-21-multiview-mask-experiment-design.md): the UNMODIFIED fitter on synthetic views.
# countable_projection.cpp is NOT linked (the tool answers for the camera); -fPIC keeps the fitter's own calls interposable and
# --allow-multiple-definition lets the tool's object (first on the link line) answer the three DSR-graph lookups. Not a ctest.
add_library(multiview_fitter OBJECT ../src/countable_fitter.cpp)
target_include_directories(multiview_fitter PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes)
target_compile_options(multiview_fitter PRIVATE -O2 -fno-char8_t -fPIC -fsemantic-interposition)
target_link_libraries(multiview_fitter PRIVATE ai_common::media ai_common::perception ai_common::core ai_common::affordance
                      ai_common::geometry Qt6::Core Qt6::Gui Qt6::Widgets Eigen3::Eigen)
add_executable(multiview ../tools/multiview/multiview.cpp $<TARGET_OBJECTS:multiview_fitter> ../src/countable_mask_membership.cpp
  ../src/countable_lidar_range_channel.cpp ../src/countable_model.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
  ../src/countable_scene_graph.cpp ../src/countable_existence.cpp ../src/countable_support_stager.cpp ../src/cylinder_belief.cpp
  ../../common/rgb_ingestor/rgb_ingestor.cpp ../../common/rgb_ingestor/depth_ingestor.cpp
  ../../common/contour_edge/contour_edge_check.cpp ../../common/contour_edge/contour_edge_project.cpp
  ../../common/contour_edge/contour_depth_check.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(multiview PRIVATE . manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes)
target_compile_options(multiview PRIVATE -O2 -fno-char8_t)
target_link_options(multiview PRIVATE -Wl,--allow-multiple-definition)
target_link_libraries(multiview PRIVATE ai_common::media ai_common::perception ai_common::core ai_common::affordance
                      ai_common::geometry dsr_core dsr_api fastcdr fastdds Qt6::Core Qt6::Gui Qt6::Widgets ${OpenCV_LIBS} Eigen3::Eigen)

# The Webots test (spec 2026-12-21-webots-masks-boxer-design.md): the same harness on recorded looks. Not a ctest.
add_executable(webots_masks ../tools/multiview/webots_masks.cpp $<TARGET_OBJECTS:multiview_fitter> ../src/countable_mask_membership.cpp
  ../src/countable_lidar_range_channel.cpp ../src/countable_model.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
  ../src/countable_scene_graph.cpp ../src/countable_existence.cpp ../src/countable_support_stager.cpp ../src/cylinder_belief.cpp
  ../../common/rgb_ingestor/rgb_ingestor.cpp ../../common/rgb_ingestor/depth_ingestor.cpp
  ../../common/contour_edge/contour_edge_check.cpp ../../common/contour_edge/contour_edge_project.cpp
  ../../common/contour_edge/contour_depth_check.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(webots_masks PRIVATE . manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes)
target_compile_options(webots_masks PRIVATE -O2 -fno-char8_t)
target_link_options(webots_masks PRIVATE -Wl,--allow-multiple-definition)
target_link_libraries(webots_masks PRIVATE ai_common::media ai_common::perception ai_common::core ai_common::affordance
                      ai_common::geometry dsr_core dsr_api fastcdr fastdds Qt6::Core Qt6::Gui Qt6::Widgets ${OpenCV_LIBS} Eigen3::Eigen)

# Task 6 (cylinder primitive): the card's shape = "cylinder" and its radius/height priors. Run: LANG=es_ES.UTF-8 ./cylinder_card_test
# params_dump records the box cards' CountableBeliefParams as text (data/<class>.params.txt, built at the PRE-change commit);
# the test loads every card through load_countable_config + countable_belief_params and compares field by field.
foreach(t params_dump cylinder_card_test)
  add_executable(${t} ${t}.cpp ../src/countable_config.cpp ../src/countable_belief.cpp ../src/countable_mask_membership.cpp
                 $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
  target_include_directories(${t} PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest ../../common/config_report
                             ../../common/media_transport ${OpenCV_INCLUDE_DIRS} $ENV{ROBOCOMP}/classes)
  target_compile_options(${t} PRIVATE -O2)
  target_link_libraries(${t} PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
endforeach()
target_compile_definitions(cylinder_card_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
add_test(NAME cylinder_card_test COMMAND cylinder_card_test)
set_tests_properties(cylinder_card_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")

# Cylinder primitive, Task 7: the synthetic scene's vertical cylinder (first_hit_cyl) against bisection. Run: ./test_scene_cyl_test
add_executable(test_scene_cyl_test test_scene_cyl_test.cpp)
target_include_directories(test_scene_cyl_test PRIVATE .)
target_compile_options(test_scene_cyl_test PRIVATE -O2)
target_link_libraries(test_scene_cyl_test PRIVATE Eigen3::Eigen)
add_test(NAME test_scene_cyl_test COMMAND test_scene_cyl_test)

# The shape gate's solid may be the belief's envelope (whole box + panel) instead of its parts (spec 2026-12-25 shape-statistic-envelope).
# Run: ./shape_envelope_test ../../../common/concept_manifest ../data
add_executable(shape_envelope_test shape_envelope_test.cpp ../src/countable_belief.cpp)
target_include_directories(shape_envelope_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(shape_envelope_test PRIVATE -O2)
target_link_libraries(shape_envelope_test PRIVATE Eigen3::Eigen)
add_test(NAME shape_envelope_test COMMAND shape_envelope_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest ${CMAKE_CURRENT_LIST_DIR}/data)

# Task 2 (spec one-question-same-object §4.1): the tracker's explain-before-birth hook (TrackerParams::one_object) and its
# per-detection record (explained, p_one, assign_T, assign_k); hook empty = bit for bit. Run: ./one_question_tracker_test
add_executable(one_question_tracker_test one_question_tracker_test.cpp)
target_include_directories(one_question_tracker_test PRIVATE ../src ../../common ../../common/concept_manifest)
target_compile_options(one_question_tracker_test PRIVATE -O2)
target_link_libraries(one_question_tracker_test PRIVATE Eigen3::Eigen)
add_test(NAME one_question_tracker_test COMMAND one_question_tracker_test)

# Task 3 (spec one-question-same-object §4.1): countable's wiring of the hook (shared seed + P(one), the closure's lifetime, the switch).
# Run: ./one_question_wiring_test
add_executable(one_question_wiring_test one_question_wiring_test.cpp ../src/countable_belief.cpp)
target_include_directories(one_question_wiring_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(one_question_wiring_test PRIVATE -O2)
target_link_libraries(one_question_wiring_test PRIVATE Eigen3::Eigen)
add_test(NAME one_question_wiring_test COMMAND one_question_wiring_test)

# Ask when unsure, step 1 (spec 2026-12-27): an object's history of views, wandering and unexplained births. Run: ./belief_history_test
add_executable(belief_history_test belief_history_test.cpp)
target_compile_options(belief_history_test PRIVATE -O2)
add_test(NAME belief_history_test COMMAND belief_history_test)

# Ask when unsure, step 2: a person's answer and the evidence against it. Run: ./answers_test
add_executable(answers_test answers_test.cpp)
target_compile_options(answers_test PRIVATE -O2)
add_test(NAME answers_test COMMAND answers_test)

# The camera's information never goes negative on a dense cloud (double sums). Run: ./dense_cloud_test DIR
add_executable(dense_cloud_test dense_cloud_test.cpp ../src/countable_belief.cpp)
target_include_directories(dense_cloud_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(dense_cloud_test PRIVATE -O2)
target_link_libraries(dense_cloud_test PRIVATE Eigen3::Eigen)
add_test(NAME dense_cloud_test COMMAND dense_cloud_test ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest)

# Owner rule 12-28: the shape given out changes only while the robot stands still. Run: ./given_shape_test
add_executable(given_shape_test given_shape_test.cpp)
target_include_directories(given_shape_test PRIVATE ../src ../../common)
target_link_libraries(given_shape_test PRIVATE Eigen3::Eigen)
add_test(NAME given_shape_test COMMAND given_shape_test)

# Ask when unsure, step 2: the belief holds an answered DOF. Run: ./answered_belief_test
add_executable(answered_belief_test answered_belief_test.cpp ../src/countable_belief.cpp)
target_include_directories(answered_belief_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(answered_belief_test PRIVATE -O2)
target_link_libraries(answered_belief_test PRIVATE Eigen3::Eigen)
add_test(NAME answered_belief_test COMMAND answered_belief_test)

# ... and the answers in the agent: class, existence, pose, merges, denied places. Run: ./answers_wiring_test
add_executable(answers_wiring_test answers_wiring_test.cpp ../src/countable_belief.cpp)
target_include_directories(answers_wiring_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(answers_wiring_test PRIVATE -O2)
target_link_libraries(answers_wiring_test PRIVATE Eigen3::Eigen)
add_test(NAME answers_wiring_test COMMAND answers_wiring_test)
# class_gen: a STAGED class manifest (tools/class_gen/assemble_manifest.py) is read by the agent's own manifest calls, under es_ES.
# Run: LANG=es_ES.UTF-8 ./staged_manifest_test <path-to-<class>.concept.toml>. The ctest case assembles the toilet roundtrip first.
add_executable(staged_manifest_test staged_manifest_test.cpp ../src/countable_config.cpp $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(staged_manifest_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(staged_manifest_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(staged_manifest_test PRIVATE -O2)
target_link_libraries(staged_manifest_test PRIVATE Eigen3::Eigen)
set(STAGED_ASSEMBLE "python3 -I ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/assemble_manifest.py ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/gemma_toilet_ok.json ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/toilet_roundtrip.tsv --out ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet --agent-id 99")
add_test(NAME staged_manifest_toilet
         COMMAND sh -c "${STAGED_ASSEMBLE} && ./staged_manifest_test ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet/toilet.concept.toml")
# K2c: a c2v (no front) class goes through the same loaders: [shape] symmetry = "c2v" makes load_shape_symmetry check the parts'
# invariance, and load_countable_config runs symmetric_config_violation on the staged config. Hand-written centred round fixture.
add_test(NAME staged_manifest_planter_c2v
         COMMAND sh -c "python3 -I ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/assemble_manifest.py ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/planter_c2v_ok.json ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/planter_c2v.tsv --out ${CMAKE_CURRENT_BINARY_DIR}/staged_planter --agent-id 99 && ./staged_manifest_test ${CMAKE_CURRENT_BINARY_DIR}/staged_planter/planter.concept.toml")
set_tests_properties(staged_manifest_planter_c2v PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
# NEGATIVE control: the same manifest with comma decimals (what a locale-bound writer would emit) must be REJECTED, with the
# test's own "FAILED" message (exit 1), not by some other crash. The inverted check is explicit.
add_test(NAME staged_manifest_toilet_comma_decimals_rejected
         COMMAND sh -c "${STAGED_ASSEMBLE} && ${CMAKE_CURRENT_LIST_DIR}/staged_comma_control.sh ./staged_manifest_test ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet/toilet.concept.toml ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet_comma")
set_tests_properties(staged_manifest_toilet staged_manifest_toilet_comma_decimals_rejected PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Class-card generation, Task 4: the synthetic-fit gate. One synthetic instance of a class (every graded size = prior mean + 1.5 sd) is born by
# the agent's own tracker cycle and fitted by the engine; pass = one birth, converged, every size closer
# to the truth than the prior was (owner 12-28). Calibration (ANEES) is the engine's: printed, not a gate.
# Run: LANG=es_ES.UTF-8 ./staged_class_fit_test <path-to-<class>.concept.toml>
add_executable(staged_class_fit_test staged_class_fit_test.cpp ../src/countable_belief.cpp ../src/countable_config.cpp
               $ENV{ROBOCOMP}/classes/ConfigLoader/ConfigLoader.cpp)
target_include_directories(staged_class_fit_test PRIVATE manifest_stub ../src ../../common ../../common/concept_manifest
                           ../../common/config_report ../../common/media_transport $ENV{ROBOCOMP}/classes)
target_compile_definitions(staged_class_fit_test PRIVATE REPO_DIR="${CMAKE_CURRENT_LIST_DIR}/../..")
target_compile_options(staged_class_fit_test PRIVATE -O2)
target_link_libraries(staged_class_fit_test PRIVATE Eigen3::Eigen)
set(HANDMADE_TOILET ${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest/toilet.concept.toml)
set(STAGED_TOILET ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet/toilet.concept.toml)
# The gate registration is the half-arc (the robot's own side of the object).
add_test(NAME staged_fit_handmade_toilet_halfarc COMMAND staged_class_fit_test ${HANDMADE_TOILET} --half-arc)
add_test(NAME staged_fit_toilet_halfarc COMMAND sh -c "${STAGED_ASSEMBLE} && ./staged_class_fit_test ${STAGED_TOILET} --half-arc")
# A class that hangs on a wall (mirror, 12-28; synthetic numbers): the card loads, and the gate accepts it.
set(STAGED_MIRROR "python3 -I ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/assemble_manifest.py ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/mirror_hangs_ok.json ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/no_sources.tsv --class-prior ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/mirror_hangs_class_prior.json --agent-id 99")
add_test(NAME staged_manifest_mirror COMMAND sh -c "${STAGED_MIRROR} --out ${CMAKE_CURRENT_BINARY_DIR}/staged_mirror && ./staged_manifest_test ${CMAKE_CURRENT_BINARY_DIR}/staged_mirror/mirror.concept.toml")
add_test(NAME staged_fit_mirror_halfarc COMMAND sh -c "${STAGED_MIRROR} --out ${CMAKE_CURRENT_BINARY_DIR}/staged_mirror_fit && ${CMAKE_CURRENT_LIST_DIR}/staged_looks_used.sh ./staged_class_fit_test ${CMAKE_CURRENT_BINARY_DIR}/staged_mirror_fit/mirror.concept.toml staged_mirror_fit.log --half-arc")
# Classes that rest on other objects (12-29; synthetic numbers): the card only. Their fit gate waits for an engine that
# decides the support (docs/superpowers/results/2026-12-29-one-summary-for-all-supports.md); create_concept refuses such a class until then.
foreach(C crate mug)
  set(STAGED_${C} "python3 -I ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/assemble_manifest.py ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/${C}_rests_ok.json ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/no_sources.tsv --class-prior ${CMAKE_CURRENT_LIST_DIR}/../../tools/class_gen/tests/fixtures/${C}_rests_class_prior.json --agent-id 99")
  add_test(NAME staged_manifest_${C} COMMAND sh -c "${STAGED_${C}} --out ${CMAKE_CURRENT_BINARY_DIR}/staged_${C} && ./staged_manifest_test ${CMAKE_CURRENT_BINARY_DIR}/staged_${C}/${C}.concept.toml")
  set_tests_properties(staged_manifest_${C} PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endforeach()
# The full lap passes the same gate. The engine is over-confident there on H (ANEES ~2.8 when it was a gate, 12-08): an ENGINE finding, in the printed report.
add_test(NAME staged_fit_handmade_toilet_fullorbit COMMAND staged_class_fit_test ${HANDMADE_TOILET})
add_test(NAME staged_fit_toilet_fullorbit COMMAND sh -c "${STAGED_ASSEMBLE} && ./staged_class_fit_test ${STAGED_TOILET}")
# KNOWN LIMIT (owner 12-29): the gate does NOT see a card that claims its sizes ten times too exactly, because it draws the truth from the card's
# own spreads. Such a card is left to the card review and to the developer's validation. Passes only while the gate accepts it for that reason.
add_test(NAME staged_fit_overclaimed_card_known_limit COMMAND ${CMAKE_CURRENT_LIST_DIR}/staged_overclaimed_control.sh ./staged_class_fit_test
         ${HANDMADE_TOILET} ${CMAKE_CURRENT_LIST_DIR}/../../toilet_concept/etc/config.toml ${CMAKE_CURRENT_BINARY_DIR}/staged_toilet_overclaimed)
# A truth 4 sd off the card is NOT refused any more (12-28: the pipeline draws the truth from the card, so it never meets that fault; the developer
# judges the real sizes). The printed calibration must still show it.
add_test(NAME staged_fit_4sd_shows_in_the_report COMMAND staged_class_fit_test ${HANDMADE_TOILET} --half-arc --offset-sd 4)
set_tests_properties(staged_fit_overclaimed_card_known_limit PROPERTIES PASS_REGULAR_EXPRESSION "still accepted as recorded")
set_tests_properties(staged_fit_4sd_shows_in_the_report PROPERTIES PASS_REGULAR_EXPRESSION "overall ANEES OUTSIDE the band")
set_tests_properties(staged_fit_handmade_toilet_halfarc staged_fit_toilet_halfarc staged_fit_handmade_toilet_fullorbit staged_fit_toilet_fullorbit
                     staged_fit_overclaimed_card_known_limit staged_fit_4sd_shows_in_the_report
                     staged_manifest_mirror staged_fit_mirror_halfarc PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# 12-28: the own height of a hanging object (mirror) is learned per object. Run: ./own_height_test
add_executable(own_height_test own_height_test.cpp)
target_include_directories(own_height_test PRIVATE ../src)
target_link_libraries(own_height_test PRIVATE Eigen3::Eigen)
add_test(NAME own_height_test COMMAND own_height_test)

# 12-29: the room's say in a birth; a class that hangs flush on a wall belongs at the wall. Run: LANG=es_ES.UTF-8 ./wall_birth_support_test
add_executable(wall_birth_support_test wall_birth_support_test.cpp)
target_include_directories(wall_birth_support_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(wall_birth_support_test PRIVATE -O2)
target_link_libraries(wall_birth_support_test PRIVATE Eigen3::Eigen)
add_test(NAME wall_birth_support_test COMMAND wall_birth_support_test)
set_tests_properties(wall_birth_support_test PROPERTIES ENVIRONMENT "LANG=es_ES.UTF-8")


# view_area(): the room points are found once per outline; the area must stay the same float as testing every point every time.
add_executable(view_area_test view_area_test.cpp)
target_include_directories(view_area_test PRIVATE ../src ../../common)
target_compile_options(view_area_test PRIVATE -O2)
target_link_libraries(view_area_test PRIVATE Eigen3::Eigen)
add_test(NAME view_area_test COMMAND view_area_test)
