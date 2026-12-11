set(ACTIVE_INFERENCE_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../../common")

# Shared ai_common::* libraries (see common/CMakeLists.txt). Placed FIRST, so these targets carry
# their own explicit flags instead of silently inheriting the ones set further down this file.
add_subdirectory(${ACTIVE_INFERENCE_COMMON_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ai_common EXCLUDE_FROM_ALL)
LIST(APPEND LIBS
  ai_common::media        # zero-copy media plane (was 10 spliced IDL paths + an include_directories)
  ai_common::presence     # agent presence monitor + coordinator
  ai_common::perception   # mask_ingestor
  ai_common::ui           # TimeSeriesPlot (compiled Q_OBJECT)
  ai_common::ui_headers   # custom_widget.h / evidence_monitor.h / belief_inspector.h (header-only)
  ai_common::core         # header-only beliefs (ai_belief/dof_spec.h, …)
  ai_common::affordance   # affordance protocol, producer side
  ai_common::geometry     # rc::RobotFootprint — the robot's own silhouette (self-body birth term)
)

# TR1 round 1 (review I3): the build id (git sha [+ -dirty-<hash>]) the tracker tape records, regenerated at BUILD time.
set(RC_BUILD_ID_DIR "${CMAKE_CURRENT_BINARY_DIR}/rc_build_id")
add_custom_target(rc_build_id ALL
  COMMAND ${CMAKE_COMMAND} -DREPO=${CMAKE_CURRENT_LIST_DIR}/../.. -DOUT=${RC_BUILD_ID_DIR}/rc_build_id.h
          -P ${CMAKE_CURRENT_LIST_DIR}/../cmake/build_id.cmake
  BYPRODUCTS ${RC_BUILD_ID_DIR}/rc_build_id.h)
include_directories(${RC_BUILD_ID_DIR})
cmake_language(DEFER CALL add_dependencies countable_concept rc_build_id)

# Sources set
LIST(APPEND SOURCES
  ../src/specificworker.cpp
  ../src/specificworker_presence.cpp
  ../src/specificworker_lifecycle.cpp
  ../src/specificworker_consumers.cpp
  ../src/specificworker_dashboard.cpp
  ../src/countable_config.cpp
  ../src/countable_scene_graph.cpp
  ../src/countable_existence.cpp
  ../src/countable_fitter.cpp
  ../src/countable_support_stager.cpp
  ../src/countable_projection.cpp
  ../src/countable_mask_membership.cpp
  ../../common/rgb_ingestor/rgb_ingestor.cpp
  ../../common/rgb_ingestor/depth_ingestor.cpp
  ../../common/contour_edge/contour_edge_check.cpp
  ../../common/contour_edge/contour_edge_project.cpp
  ../../common/contour_edge/contour_depth_check.cpp
  ../src/countable_lidar_range_channel.cpp
  ../src/countable_model.cpp
  ../src/countable_belief.cpp
  ../src/epistemic_planner.cpp
)

# no-char8_t to avoid a problem with ICE Connection lib.
# NEITHER -march=native NOR -DEIGEN_MAX_ALIGN_BYTES=0: both change sizeof(optional<Eigen::Transform>)
# away from libdsr's default alignment (144) → get_transformation_matrix overruns the caller's stack
# slot → 0x17ff… SIGBUS in whatever agent shares the graph. Match libdsr's default. (See crash notes.)
add_definitions(-O3 -fmax-errors=1 -fno-char8_t)

# OpenCV — appearance-based FRONT (door) detection (CountableProjection::detect_front + the ZED RGB ingestor).
# Confined to countable_projection.cpp, the shared rgb/depth ingestors and common/contour_edge; the
# pure-Eigen belief stays OpenCV-free. ⚠common/contour_edge DOES include <opencv2/...>, which breaks the old
# "nothing under common/ includes OpenCV" invariant — any component linking it must pull OpenCV in, as here.
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
LIST(APPEND LIBS ${LIBS} ${OpenCV_LIBS})
