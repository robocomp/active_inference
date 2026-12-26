cmake_minimum_required(VERSION 3.16)
project(ai_belief_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

# Sensor-variance helpers (header-only common/ai_belief/sensor_var.h). Run: ./sensor_var_test
add_executable(sensor_var_test sensor_var_test.cpp)
target_include_directories(sensor_var_test PRIVATE ../..)
target_compile_options(sensor_var_test PRIVATE -O2)
target_link_libraries(sensor_var_test PRIVATE Eigen3::Eigen)   # the degenerate-geometry cases include viewpoint.h
add_test(NAME sensor_var_test COMMAND sensor_var_test)

# Viewpoint rho from the odometry path relative to the object (spec 2026-11-15 lidar-measures §7c.2), moved from
# countable_concept/tests. Header-only common/ai_belief/viewpoint.h; pure Eigen. Run: ./viewpoint_rho_test
add_executable(viewpoint_rho_test viewpoint_rho_test.cpp)
target_include_directories(viewpoint_rho_test PRIVATE ../..)
target_compile_options(viewpoint_rho_test PRIVATE -O2)
target_link_libraries(viewpoint_rho_test PRIVATE Eigen3::Eigen)
add_test(NAME viewpoint_rho_test COMMAND viewpoint_rho_test)

# The shared persistent engine (common/ai_belief/persistent_engine.h) on the minimal toy model (toy_model.h; shared-engine
# Task 4, Review Focus 1, 2): an unready BeamConfig is refused once and the camera still converges; an update that measures
# nothing leaves θ bit-identical and moves P only by the latents' prediction. Run: ./engine_no_beam_test, ./engine_predict_only_test
# Task 5: the shape latent (G4) cannot be averaged away; the parked test (G1) — σ stops shrinking at one standpoint, and a
# new one adds the analytic two-view drop. Run: ./engine_shape_latent_test, ./parked_synthetic_test
# Task 6: a neighbour's published belief as a foreign density (G3, Review Focus 5). Run: ./engine_neighbour_test
# Task 7: offers under the same cap (G5, Review Focus 4) — a return view promises little, a new one a lot; promised vs delivered;
# the face ranking. Run: ./offer_return_view_test
# F1.2: the inferred process noise is the EM statistic (a wide prior corrected is not motion; a shove is). Run: ./engine_volatility_test
# task-F1 review I2: the offer promises the ρ the update then applies (staged view -> update -> predicted_gain).
# Run: ./engine_offer_f1_test
# WF1: the wall-attachment factor in isolation (no engine): r, energy, gradient vs FD, the segment, the bound. Run: ./wall_attachment_factor_test
# WF1 round 4 (re-review 3 N2): what the engine combines when the factor enters (first update), against quadrature. Run: ./engine_wall_report_test
# F1 round 6c: the move evidence is continuous in an uninformed direction (a biased gradient there is not a move). Run: ./jump_evidence_test
# 12-21: DOFs the model only considers (Schmidt-Kalman, considered_dofs()). Run: ./engine_considered_dofs_test
# 12-23: kYaw = -1 under the outlier volatility, and the optional model LiDAR hook (beam_accumulate). Run: ./engine_no_yaw_test
foreach(t engine_no_beam_test engine_predict_only_test engine_shape_latent_test parked_synthetic_test engine_neighbour_test
          offer_return_view_test engine_volatility_test jump_evidence_test engine_cap_cov_test engine_offer_f1_test
          wall_attachment_factor_test engine_wall_report_test engine_considered_dofs_test engine_no_yaw_test)
    add_executable(${t} ${t}.cpp)
    target_include_directories(${t} PRIVATE ../..)
    target_compile_options(${t} PRIVATE -O2)
    target_link_libraries(${t} PRIVATE Eigen3::Eigen)
    add_test(NAME ${t} COMMAND ${t})
endforeach()

# 12-23: the primitive interface (primitive.h): Cyl and Box, sdf / ray entry + margin / support with gradients in p. Run: ./primitive_test
add_executable(primitive_test primitive_test.cpp)
target_include_directories(primitive_test PRIVATE ../..)
target_compile_options(primitive_test PRIVATE -O2)
target_link_libraries(primitive_test PRIVATE Eigen3::Eigen)
add_test(NAME primitive_test COMMAND primitive_test)

# 12-23: the beam kernel for any convex primitive (beam_convex.h) on Cyl and Box: reference quadrature, gradient vs FD, far/underflow = 0,
# accumulate adds, and the report-only comparison with the box path. Run: ./beam_convex_test
add_executable(beam_convex_test beam_convex_test.cpp)
target_include_directories(beam_convex_test PRIVATE ../..)
target_compile_options(beam_convex_test PRIVATE -O2)
target_link_libraries(beam_convex_test PRIVATE Eigen3::Eigen)
add_test(NAME beam_convex_test COMMAND beam_convex_test)

# 12-24: beam kernel bias diagnosis (spec 2026-12-24-beam-kernel-bias): noise-free valley minimum, reference, normaliser, sigma sweep.
# NOT in ctest — it asserts nothing (except `selftest`). Run: ./beam_bias_test <D1|D2|D3|D4> <bottle|floor|box> <range> <sigma_s> <out.tsv>
foreach(t beam_bias_test beam_bias_test_n24)
    add_executable(${t} ${t}.cpp)
    target_include_directories(${t} PRIVATE ../..)
    target_compile_options(${t} PRIVATE -O2)
    target_link_libraries(${t} PRIVATE Eigen3::Eigen)
endforeach()
