set(ACTIVE_INFERENCE_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/../../common")

# Shared ai_common::* libraries (see common/CMakeLists.txt). Placed FIRST, so these targets carry
# their own explicit flags instead of silently inheriting the ones set further down this file.
add_subdirectory(${ACTIVE_INFERENCE_COMMON_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ai_common EXCLUDE_FROM_ALL)
LIST(APPEND LIBS
  ai_common::media        # zero-copy media plane (was 10 spliced IDL paths + an include_directories)
  ai_common::presence     # agent presence monitor + coordinator
  ai_common::geometry     # robot_footprint + robust_metrics (pure Eigen; also used by tools/)
  ai_common::affordance   # affordance_manager
  ai_common::perception   # mask_ingestor — the shared "masks" node parse, for the affordance panel
  ai_common::robot        # base CAPABILITY off the robot node — what the hardware can do, vs our policy
  ai_common::ui           # TimeSeriesPlot (compiled Q_OBJECT)
  ai_common::core         # header-only geometry/beliefs
)

# Sources set
LIST(APPEND SOURCES
  ../src/specificworker.cpp
  ../src/specificworker_presence.cpp
  ../src/specificworker_mission.cpp
  ../src/mission_node.cpp
  ../src/journal_node.cpp
  ../src/controller_display.cpp
  # the status column: the session's read-only snapshot + its words (GUI side)
  ../src/controller_status_snapshot.cpp
  ../src/controller_status_text.cpp
  ../src/controller_camera_masks.cpp
  ../src/controller_motion_commander.cpp
  ../src/controller_obstacle_model.cpp
  ../src/controller_obstacle_tracker.cpp
  ../src/controller_session.cpp
  # controller_session.cpp split into 7 TUs (same class, one internal header)
  ../src/controller_session_planning.cpp
  ../src/controller_session_route.cpp
  ../src/controller_session_execute.cpp
  ../src/controller_session_door_cross.cpp
  ../src/controller_session_affordance.cpp
  ../src/controller_session_diagnostics.cpp
  # Task 8: the local look-ahead motion policy drives the base ([Policy] Enabled) — the session's drive + the pure policy.
  ../src/controller_policy_drive.cpp
  ../src/local_policy/local_policy.cpp
  ../src/local_policy/contact.cpp
  ../src/local_policy/cost_to_go.cpp
  ../src/local_policy/navigator.cpp
  # the chain's model-based monitors (shared with tests/test_policy_scenarios.cpp), logging-only hook
  ../src/chain_monitor/chain_monitor.cpp
  ../src/controller_chain_monitor.cpp
    ../src/controller_chain_hybrid.cpp
  ../src/controller_world_model.cpp
  # This robot's body, from the mesh the graph names — see controller_robot_body.h.
  ../src/controller_robot_body.cpp
  ../src/controller_mission.cpp
  ../src/controller_mission_panel.cpp
  # language_agent's command channel (intention node, polled on the control thread).
  ../src/chat_inbox.cpp
  ../src/route_spline.cpp
  ../src/route_follower.cpp
  ../src/route_optimizer.cpp
  ../src/grid_planner.cpp
  ../src/trajectory_controller.cpp
  ../src/trackers/plain_tracker.cpp
  ../src/trackers/pd_tracker.cpp
  ../src/viewer_2d.cpp
  # Reads the robot-relative anchor an executing affordance names (read_affordance_anchor).
  ../../common/interaction_anchor/interaction_anchor.cpp
)

# no-char8_t to avoid a problem with ICE Connection lib.
# NEITHER -march=native NOR -DEIGEN_MAX_ALIGN_BYTES=0: both change sizeof(optional<Eigen::Transform>)
# away from libdsr's default alignment (144) → get_transformation_matrix overruns the caller's stack
# slot → 0x17ff… SIGBUS in whatever agent shares the graph. Match libdsr's default. (See crash notes.)
add_definitions(-O3 -fmax-errors=1 -fno-char8_t)
