cmake_minimum_required(VERSION 3.16)
project(door_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

# Perception card: make_card() against etc/config.toml; header-only, no Qt/DSR. Run: LANG=es_ES.UTF-8 ./door_card_test
add_executable(door_card_test door_card_test.cpp)
target_include_directories(door_card_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(door_card_test PRIVATE AGENT_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
target_compile_options(door_card_test PRIVATE -O2)
target_link_libraries(door_card_test PRIVATE Eigen3::Eigen)
add_test(NAME door_card_test COMMAND door_card_test)

# Door memory codec: IdentityRow <-> door-node attributes; header-only, no Qt/DSR. Run: ./test_door_memory_note
add_executable(test_door_memory_note test_door_memory_note.cpp)
target_include_directories(test_door_memory_note PRIVATE ../src)
target_compile_options(test_door_memory_note PRIVATE -O1)
target_link_libraries(test_door_memory_note PRIVATE Eigen3::Eigen)
add_test(NAME door_memory_note COMMAND test_door_memory_note)

# Door memory on the node: write_memory_attrs read back from a standalone DSRGraph (private DDS domain). Run: ./test_door_memory_graph
find_package(Qt6 COMPONENTS Core REQUIRED)
add_executable(test_door_memory_graph test_door_memory_graph.cpp)
target_include_directories(test_door_memory_graph PRIVATE ../src)
target_compile_definitions(test_door_memory_graph PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
target_compile_options(test_door_memory_graph PRIVATE -O0)
target_link_libraries(test_door_memory_graph PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)
add_test(NAME door_memory_graph COMMAND test_door_memory_graph)

# Timing only (prints us/cycle): the per-cycle memory publish, serialise-always vs write-on-change. Run: ./bench_door_memory_publish
add_executable(bench_door_memory_publish bench_door_memory_publish.cpp)
target_include_directories(bench_door_memory_publish PRIVATE ../src ../src/core ../../common ../../common/media_transport)
target_compile_options(bench_door_memory_publish PRIVATE -O2)
target_link_libraries(bench_door_memory_publish PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)

# Restore from ltsm notes: note rows vs CSV rows through plan_restore/restored_belief, and read_notes on a standalone DSRGraph. Run: ./test_door_restore_from_notes
add_executable(test_door_restore_from_notes test_door_restore_from_notes.cpp)
target_include_directories(test_door_restore_from_notes PRIVATE ../src ../src/core ../../common)
target_compile_definitions(test_door_restore_from_notes PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
target_compile_options(test_door_restore_from_notes PRIVATE -O0 -w)
target_link_libraries(test_door_restore_from_notes PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)
add_test(NAME door_restore_from_notes COMMAND test_door_restore_from_notes)

# Private phantom memory: file round trip under a comma locale, forgetting, and the glass partition not reborn from an injected removed row.
# The source lives with the module. Run: ./test_phantom_memory
add_executable(test_phantom_memory ../../common/phantom_memory/tests/test_phantom_memory.cpp)
target_include_directories(test_phantom_memory PRIVATE ../src ../src/core ../../common)
target_compile_options(test_phantom_memory PRIVATE -O1 -w)
target_link_libraries(test_phantom_memory PRIVATE Eigen3::Eigen)
add_test(NAME phantom_memory COMMAND test_phantom_memory)

# Per-wall rates and room door-count prior learned from LTSM's remembered rooms: pure counts + read_remembered_rooms on a standalone DSRGraph.
# Run: ./test_door_memory_rooms
add_executable(test_door_memory_rooms test_door_memory_rooms.cpp)
target_include_directories(test_door_memory_rooms PRIVATE ../src ../src/core ../../common)
target_compile_definitions(test_door_memory_rooms PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
target_compile_options(test_door_memory_rooms PRIVATE -O0 -w)
target_link_libraries(test_door_memory_rooms PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)
add_test(NAME door_memory_rooms COMMAND test_door_memory_rooms)

# ── DR1 (2026-12-08): the DSR-free door core as one static library, so the core / belief / place-table tests build through
#    CMake (mem_make) instead of the per-file g++ lines in their headers. The tests run from door_concept/ (they read tests/data).
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_library(ZSTD_LIB zstd REQUIRED)
add_library(door_core_lib STATIC
    ../src/core/door_core.cpp ../src/core/door_fit.cpp ../src/core/door_existence.cpp ../src/core/door_visibility.cpp
    ../src/core/existence_update.cpp ../src/core/door_cycle_io.cpp ../src/door_belief.cpp ../src/door_model.cpp
    ../src/door_frame_evidence.cpp ../../common/contour_edge/contour_edge_check.cpp ../../common/contour_edge/contour_edge_project.cpp
    ../../common/contour_edge/contour_depth_check.cpp)
target_include_directories(door_core_lib PUBLIC ../src ../src/core ../../common ${OpenCV_INCLUDE_DIRS})
target_compile_options(door_core_lib PRIVATE -O2 -w)
target_link_libraries(door_core_lib PUBLIC Eigen3::Eigen ${OpenCV_LIBS} ${ZSTD_LIB})
foreach(t test_door_core_fit test_door_core_existence test_door_open_leaf test_door_visibility test_door_leaf_recess
          test_door_phi_stability test_door_phi_sides test_door_slide test_door_leaf_evidence test_door_leaf_freespace
          test_place_table test_carried_door test_door_identity_table test_door_restore_idonly
          test_door_recessed_shut test_door_passage_proof test_door_geo_view_bound test_view_ledger test_door_dr3 test_door_approach_pose
          test_door_phi_field_reach test_door_report test_door_volatility test_door_slide_prior test_door_swing_memory test_door_leaf_depth test_door_mask_extent test_door_view_rate test_door_object_confusion test_door_passage_occupancy)
    add_executable(${t} ${t}.cpp)
    target_compile_options(${t} PRIVATE -O1 -w)
    target_link_libraries(${t} PRIVATE door_core_lib)
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/..)
endforeach()
target_compile_definitions(test_door_slide_prior PRIVATE DOOR_FIT_CPP="${CMAKE_CURRENT_SOURCE_DIR}/../src/core/door_fit.cpp")
# the passage proof reads ltsm's topology summary (QJson)
target_link_libraries(test_door_passage_proof PRIVATE Qt6::Core)
# DR3 fix round 1: test_door_dr3 reads ltsm's topology (QJson); restore_rows' flags on a real DSR graph (F2). Run: ./test_door_restore_facts
target_link_libraries(test_door_dr3 PRIVATE Qt6::Core)
# DN1: door names stable across tours — a cold run and a warm run through the mirror name plan, the allocator and ltsm's topology
#    encoder/decoder. Run: ./test_door_face_names
add_executable(test_door_face_names test_door_face_names.cpp)
target_compile_options(test_door_face_names PRIVATE -O1)
target_link_libraries(test_door_face_names PRIVATE Eigen3::Eigen Qt6::Core)
add_test(NAME test_door_face_names COMMAND test_door_face_names)
add_executable(test_door_restore_facts test_door_restore_facts.cpp)
target_include_directories(test_door_restore_facts PRIVATE ../src)
target_compile_definitions(test_door_restore_facts PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
target_compile_options(test_door_restore_facts PRIVATE -O0)
target_link_libraries(test_door_restore_facts PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)
add_test(NAME door_restore_facts COMMAND test_door_restore_facts)
# ── DR3 round 4 (re-review: "add every hand-built door test to ctest"): the tests whose headers carried a per-file g++ line. Each links
#    the door core, the epistemic planner, Qt Core and the DSR libraries (a superset of what any one of them needs). Tools that are not
#    tests (replay_anchor_frames, wall_gap_replay) and test_door_config_load (it needs robocomp_core's ConfigLoader source) stay out.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
add_library(door_extra_lib STATIC ../src/epistemic_planner.cpp)
target_include_directories(door_extra_lib PUBLIC ../src)
target_compile_options(door_extra_lib PRIVATE -O2 -w)
target_link_libraries(door_extra_lib PUBLIC door_core_lib)
set(DOOR_HAND_BUILT_TESTS
    test_bernoulli_filter test_camera_model test_claim_hold test_decision_log test_detector_model test_door_along_wall_extent
    test_door_anchor_leaf_plane test_door_anchor_open test_door_anchor_update test_door_beyond_frontier test_door_body_evidence
    test_door_body_wire test_door_close_clear test_door_config_retired test_door_core_tracker test_door_cross_exec test_door_cycle_io
    test_door_decision test_door_epistemic_belief test_door_frame_evidence test_door_hull_midpoint test_door_hypothesis_look
    test_door_leaf_birth test_door_leaf_memory test_door_lookalike test_door_look test_door_look_site test_door_look_vs_approach
    test_door_mask_association test_door_mask_causes test_door_phi_partition test_door_proto_wall_extent test_door_provider_faces
    test_door_reach_view test_door_report_fold test_door_remembered_height test_door_restored_refuted test_door_ricoh_look test_door_ricoh_windows
    test_door_room_swap test_door_rt_publish test_door_rt_reseat test_door_stale_hinge_mask test_door_standpoint
    test_door_swing_stability test_door_wall_line test_door_width_error_diag test_input_recorder test_open_attempt_llr
    test_place_prior test_room_door_count test_wall_base_rate test_scene_obstacles test_foreign_claims_data_solid)
foreach(t ${DOOR_HAND_BUILT_TESTS})
    add_executable(${t} ${t}.cpp)
    target_compile_options(${t} PRIVATE -O1 -w)
    target_compile_definitions(${t} PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
    target_link_libraries(${t} PRIVATE door_extra_lib Qt6::Core dsr_api dsr_core fastcdr fastdds ${OpenCV_LIBS})
    add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/..)
endforeach()
target_compile_options(test_door_anchor_update PRIVATE -O2)   # its timing bound is stated for an optimised build (header g++ line: -O2)
set_tests_properties(test_door_anchor_update PROPERTIES RUN_SERIAL TRUE)   # wall-clock bound: not alongside the -j siblings
# PF3: the DoorCore replay (tools/door_replay.cpp) built through CMake/mem_make, not a test. Run from door_concept/:
#   tests/build/door_replay <door_inputs.bin> <door_decisions.bin> [--room-from-tape] [--timing FILE] ...
add_executable(door_replay ../tools/door_replay.cpp)
target_compile_options(door_replay PRIVATE -O2 -w)
target_link_libraries(door_replay PRIVATE door_extra_lib ${OpenCV_LIBS})
# PF3 bench (timing only, not a test): per-cycle graph traffic on a door node vs the number of writes it has taken. Run: ./bench_graph_write_growth [cycles]
add_executable(bench_graph_write_growth bench_graph_write_growth.cpp)
target_compile_options(bench_graph_write_growth PRIVATE -O2)
target_compile_definitions(bench_graph_write_growth PRIVATE SHADOW_JSON="${CMAKE_CURRENT_LIST_DIR}/../../robot_concept/shadow.json")
target_link_libraries(bench_graph_write_growth PRIVATE Eigen3::Eigen Qt6::Core dsr_api dsr_core fastcdr fastdds)
