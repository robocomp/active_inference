set(ACTIVE_INFERENCE_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../../common")

find_package(Qt6 COMPONENTS OpenGL OpenGLWidgets QUIET)

# Shared ai_common::* libraries (see common/CMakeLists.txt).
# robot_concept is the only consumer of ai_common::status_overlay — it is the agent that shows the
# complete graph. That .cpp confines the dsr_gui includes to one TU (their AbstractGraphicViewer
# collides with the component-local one), and dsr_gui is a bare link name with no interface include
# dirs, so linking the target does not leak those headers into this component's own TUs.
# (The stratified 3D graph view moved to its own agent: active_inference/scene_graph_viewer.)
add_subdirectory(${ACTIVE_INFERENCE_COMMON_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ai_common EXCLUDE_FROM_ALL)
LIST(APPEND LIBS
  ai_common::media           # zero-copy media plane for RGBD payloads outside the DSR graph
  ai_common::presence        # agent presence monitor + coordinator
  ai_common::status_overlay  # agent-health node tinting (the only dsr_gui consumer under common/)
  ai_common::obj             # obj_loader for the display meshes
  ai_common::ui_headers      # common/viewers/gl_*.h — header-only, mocced by OUR autogen
  ai_common::core            # agent_state_publisher/agent_status.h (header-only)
  # The robot's silhouette from its own mesh. robot_concept is the one agent that KNOWS which robot this
  # is (Agent.robot_name / configFile), so it is the right place to turn the mesh into the dimensions the
  # rest of the fleet reads off the body node. Pure Eigen — no new heavyweight dependency.
  ai_common::geometry
  # Only for RC_HAVE_ROBOT_DEADBAND_ATTRS (common/CMakeLists.txt): whether cortex carries robot_min_* yet, so the
  # producer and the consumers switch the deadband channel on together.
  ai_common::robot
)

# Sources set
LIST(APPEND SOURCES
  ../src/sensor_media_publisher.cpp
  ../src/specificworker.cpp
  ../src/specificworker_presence.cpp
  ../src/specificworker_battery.cpp
)

# no-char8_t to avoid a problem with ICE Connection lib.
# CRITICAL — match the prebuilt libdsr's Eigen ABI: use DEFAULT alignment (alignof(Transform)=16).
# NEITHER -march=native (→32) NOR -DEIGEN_MAX_ALIGN_BYTES=0 (→8): either changes
# sizeof(std::optional<Eigen::Transform>) vs libdsr's 144 → get_transformation_matrix overruns the
# caller's stack slot (stack smash) or misaligns it (SIGBUS). libdsr uses default Eigen alignment; match it.
add_definitions(-O3 -fmax-errors=1 -fno-char8_t)

# The battery's NEW attributes (battery_charging, battery_source) are written only once cortex carries them;
# re-detected when the installed header changes, so a cortex reinstall switches them on by itself.
find_file(RC_DSR_ATTR_NAME_H dsr/core/types/type_checking/dsr_attr_name.h)
if(RC_DSR_ATTR_NAME_H)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RC_DSR_ATTR_NAME_H}")
  file(STRINGS "${RC_DSR_ATTR_NAME_H}" _rc_battery_attrs REGEX "REGISTER_TYPE\\(battery_(charging|source),")
  list(LENGTH _rc_battery_attrs _rc_battery_n)
  if(_rc_battery_n EQUAL 2)
    add_definitions(-DRC_HAVE_BATTERY_ATTRS=1)
  else()
    message(STATUS "robot_concept: cortex has no battery_charging/battery_source yet — those two attributes OFF until cortex is reinstalled")
  endif()
endif()

# ── battery_sim_test ──────────────────────────────────────────────────────────
# The simulated battery's integrator, charger pad and /proc/stat parser. Header-only, no DSR.
#   make -C build battery_sim_test && bin/battery_sim_test
add_executable(battery_sim_test EXCLUDE_FROM_ALL ../tests/battery_sim_test.cpp)
target_include_directories(battery_sim_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
set_target_properties(battery_sim_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../bin)

# ── mount_overlay_test ────────────────────────────────────────────────────────
# Pure functions of the mount overlay (parse, world check, nominal∘correction, inverse, format).
# Header-only + Eigen, no DSR. EXCLUDE_FROM_ALL. Build and run with:
#   make -C build mount_overlay_test && bin/mount_overlay_test
add_executable(mount_overlay_test EXCLUDE_FROM_ALL ../tests/mount_overlay_test.cpp)
target_include_directories(mount_overlay_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(mount_overlay_test Eigen3::Eigen)
set_target_properties(mount_overlay_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../bin)
