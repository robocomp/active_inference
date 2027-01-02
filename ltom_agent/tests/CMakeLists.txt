# Offline test of ltom_agent's pure repertory model (no DSR, no fleet).
#   cmake -S ltom_agent/tests -B ltom_agent/tests/build && make -C ltom_agent/tests/build -j8
#   ltom_agent/tests/build/test_repertory
cmake_minimum_required(VERSION 3.10)
project(ltom_agent_tests CXX)

# NO -march=native, NO -DEIGEN_MAX_ALIGN_BYTES=0 (house rule).
add_compile_options(-O2 -fmax-errors=1 -Wall -Wextra)
find_package(Qt6 REQUIRED COMPONENTS Core)

add_executable(test_repertory test_repertory.cpp ../src/repertory.cpp)
set_target_properties(test_repertory PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(test_repertory_io test_repertory_io.cpp ../src/repertory_io.cpp ../src/repertory.cpp ../src/human.cpp)
set_target_properties(test_repertory_io PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(test_repertory_io PRIVATE Qt6::Core)

add_executable(test_repertory_links test_repertory_links.cpp ../src/repertory.cpp ../src/recall_select.cpp ../src/repertory_io.cpp ../src/human.cpp)
set_target_properties(test_repertory_links PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(test_repertory_links PRIVATE Qt6::Core)

add_executable(test_human test_human.cpp ../src/human.cpp ../src/repertory.cpp)
set_target_properties(test_human PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# DSR-linked: the live-graph reader on a private DDS domain (63), modelled on episodic_agent/tests/CMakeLists.txt.
if ("$ENV{ROBOCOMP}" STREQUAL "")
  set(ENV{ROBOCOMP} "/home/robocomp/robocomp/")
endif ()
include($ENV{ROBOCOMP}/cmake/robocomp.cmake)
include($ENV{ROBOCOMP}/cmake/modules/qt.cmake)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
add_definitions("-DICE_CPP11_MAPPING")
find_package(Ice REQUIRED COMPONENTS Ice++11 IceStorm++11)
add_definitions(-fno-char8_t)

add_executable(test_graph_sightings test_graph_sightings.cpp ../src/graph_sightings.cpp ../src/repertory.cpp)
target_compile_definitions(test_graph_sightings PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_graph_sightings PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_graph_sightings
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_graph_sightings PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(test_recall_select test_recall_select.cpp ../src/recall_select.cpp ../src/repertory.cpp)
set_target_properties(test_recall_select PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(test_recall_publisher test_recall_publisher.cpp ../src/recall_publisher.cpp ../src/recall_select.cpp ../src/repertory.cpp)
target_compile_definitions(test_recall_publisher PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_recall_publisher PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_recall_publisher
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_recall_publisher PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# The reading side: recall candidates off ltom's recall nodes (common/recall_match/recall_candidates.h). Private DDS domain 65.
add_executable(recall_candidates_test recall_candidates_test.cpp)
target_compile_definitions(recall_candidates_test PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(recall_candidates_test PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(recall_candidates_test
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(recall_candidates_test PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

add_executable(test_pref_publisher test_pref_publisher.cpp ../src/pref_publisher.cpp ../src/human.cpp ../src/repertory.cpp)
target_compile_definitions(test_pref_publisher PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_pref_publisher PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_pref_publisher
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_pref_publisher PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# Reported evidence: open reports on the working graph, scored by the robot's own evidence, folded into a memory.
add_executable(test_report_publisher test_report_publisher.cpp ../src/report_publisher.cpp ../src/human.cpp ../src/recall_select.cpp ../src/repertory.cpp)
target_compile_definitions(test_report_publisher PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_report_publisher PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_report_publisher
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_report_publisher PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# The repertory projected onto the memory graph: DSR-linked, private DDS domain 63.
add_executable(test_memory_graph test_memory_graph.cpp ../src/memory_graph.cpp ../src/recall_publisher.cpp ../src/recall_select.cpp ../src/repertory.cpp)
target_compile_definitions(test_memory_graph PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_memory_graph PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_memory_graph
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_memory_graph PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# The human at the chat on the memory graph + the chat's claim: DSR-linked, private DDS domain 63.
add_executable(test_human_graph test_human_graph.cpp ../src/human_graph.cpp ../src/human.cpp ../src/memory_graph.cpp ../src/recall_publisher.cpp ../src/recall_select.cpp ../src/repertory.cpp)
target_compile_definitions(test_human_graph PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_human_graph PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_human_graph
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_human_graph PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# A left-drag pans the viewer on a quiet graph: the real GraphViewer, offscreen.
add_executable(test_graph_pan test_graph_pan.cpp)
target_compile_definitions(test_graph_pan PRIVATE LTOM_ROOT_JSON="${CMAKE_CURRENT_LIST_DIR}/ltom_root.json")
target_include_directories(test_graph_pan PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_graph_pan
  ${LIBS} dsr_core dsr_gui dsr_api fastcdr fastdds osgDB OpenThreads Eigen3::Eigen QGLViewer-qt6 Qt6OpenGLWidgets
  ${STATIC_LIBS} ${SPECIFIC_LIBS} ${QT_LIBRARIES} ${Ice_LIBRARIES})
set_target_properties(test_graph_pan PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# What "View data" shows for a retained object: real widgets, offscreen.
add_executable(test_thumbnail_view test_thumbnail_view.cpp ../src/thumbnail_view.cpp)
target_include_directories(test_thumbnail_view PRIVATE ../../common $ENV{ROBOCOMP}/classes)
target_link_libraries(test_thumbnail_view ${QT_LIBRARIES})
set_target_properties(test_thumbnail_view PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# K2b fix round 1: the one-time chair yaw migration (src/yaw_migration.h) and its tool, tested on a SYNTHETIC repertory only.
#   ltom_agent/tests/build/test_yaw_migration      (the tool itself: ltom_agent/tests/build/chair_yaw_migrate <file> <legacy_until_ms>)
add_executable(chair_yaw_migrate ../tools/chair_yaw_migrate.cpp ../src/repertory_io.cpp ../src/repertory.cpp ../src/human.cpp)
set_target_properties(chair_yaw_migrate PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(chair_yaw_migrate PRIVATE Qt6::Core)
add_executable(test_yaw_migration test_yaw_migration.cpp ../src/repertory_io.cpp ../src/repertory.cpp ../src/human.cpp)
set_target_properties(test_yaw_migration PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(test_yaw_migration PRIVATE Qt6::Core)
target_compile_definitions(test_yaw_migration PRIVATE TOOL_PATH="$<TARGET_FILE:chair_yaw_migrate>")
add_dependencies(test_yaw_migration chair_yaw_migrate)

# RO3: what a remembered object is worth when a newborn appears on its spot (repertory -> select_recalls -> rc::recall::decide).
add_executable(test_recall_prior test_recall_prior.cpp ../src/repertory.cpp ../src/recall_select.cpp ../src/repertory_io.cpp ../src/human.cpp)
set_target_properties(test_recall_prior PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(test_recall_prior PRIVATE ../../countable_concept/src)
target_compile_definitions(test_recall_prior PRIVATE MANIFEST_DIR="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest")
target_link_libraries(test_recall_prior PRIVATE Qt6::Core Eigen3::Eigen)

# RO2: every agent that reads recall offers in its birth cycle feeds rc::births_may_proceed into its tracker hold (source-level guard).
enable_testing()
add_test(NAME recall_gate_wiring COMMAND python3 -I ${CMAKE_CURRENT_LIST_DIR}/../../common/recall_match/recall_gate_wiring_test.py)
add_test(NAME recall_prior COMMAND test_recall_prior)

# FM1: stored duplicates collapse under the live engine's one-vs-two comparison.
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
add_executable(test_entry_merge test_entry_merge.cpp ../src/repertory.cpp)
add_test(NAME test_entry_merge COMMAND test_entry_merge)
set_target_properties(test_entry_merge PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(test_entry_merge PRIVATE ../../countable_concept/src)
target_compile_definitions(test_entry_merge PRIVATE MANIFEST_DIR="${CMAKE_CURRENT_LIST_DIR}/../../common/concept_manifest")
target_link_libraries(test_entry_merge PRIVATE Eigen3::Eigen)
