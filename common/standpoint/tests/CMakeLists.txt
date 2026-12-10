cmake_minimum_required(VERSION 3.16)
project(standpoint_tests LANGUAGES CXX)

# The shared standpoint oracle (K3). Run:
#   cmake -S common/standpoint/tests -B common/standpoint/tests/build && make -C common/standpoint/tests/build -j8 \
#     && /usr/bin/ctest --test-dir common/standpoint/tests/build
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

set(CTRL ${CMAKE_CURRENT_SOURCE_DIR}/../../../controller)
add_library(standpoint_test_footprint STATIC ../../robot_footprint/robot_footprint.cpp ../../robot_footprint/mesh_hull.cpp)
target_link_libraries(standpoint_test_footprint PUBLIC Eigen3::Eigen)

add_executable(standpoint_oracle_test standpoint_oracle_test.cpp)
target_compile_options(standpoint_oracle_test PRIVATE -O1 -Wall -Wextra)
target_link_libraries(standpoint_oracle_test PRIVATE Eigen3::Eigen standpoint_test_footprint)
add_test(NAME standpoint_oracle_test COMMAND standpoint_oracle_test)

# The controller's decisions against the golden recorded at BASE, and the oracle against the controller (controller/tests).
add_executable(standpoint_oracle_parity ${CTRL}/tests/test_standpoint_oracle_parity.cpp ${CTRL}/src/grid_planner.cpp
               ${CTRL}/src/local_policy/cost_to_go.cpp)
target_include_directories(standpoint_oracle_parity PRIVATE ${CTRL}/src)
target_compile_options(standpoint_oracle_parity PRIVATE -O2 -Wall -Wextra)
target_link_libraries(standpoint_oracle_parity PRIVATE Eigen3::Eigen standpoint_test_footprint)
add_test(NAME standpoint_oracle_parity COMMAND standpoint_oracle_parity ${CTRL}/tests/data/standpoint_oracle_golden.txt)

# Task 8's object-side mirror (the reference the countables' p_stand switch is measured against) and its own pins.
add_executable(task8_mirror_test task8_mirror_test.cpp)
target_compile_options(task8_mirror_test PRIVATE -O1 -Wall)
target_link_libraries(task8_mirror_test PRIVATE Eigen3::Eigen standpoint_test_footprint)
add_test(NAME task8_mirror_test COMMAND task8_mirror_test)

# p_stand: the shared oracle vs the Task 8 mirror (and, for the record, vs the controller at its live config).
add_executable(p_stand_parity_test p_stand_parity_test.cpp ${CTRL}/src/grid_planner.cpp ${CTRL}/src/local_policy/cost_to_go.cpp)
target_include_directories(p_stand_parity_test PRIVATE ${CTRL}/src)
target_compile_options(p_stand_parity_test PRIVATE -O2 -Wall -Wextra)
target_link_libraries(p_stand_parity_test PRIVATE Eigen3::Eigen standpoint_test_footprint)
add_test(NAME p_stand_parity_test COMMAND p_stand_parity_test)

# CS1(b): the footprint convolved with the object's pose Gaussian (ObjectObstacle::pos_cov) — conserved integral, wider and softer
# with sigma, sigma -> 0 is the old hard footprint, anisotropy decides the smeared side.
add_executable(pose_uncertain_object_test pose_uncertain_object_test.cpp)
target_compile_options(pose_uncertain_object_test PRIVATE -O1 -Wall -Wextra)
target_link_libraries(pose_uncertain_object_test PRIVATE Eigen3::Eigen standpoint_test_footprint)
add_test(NAME pose_uncertain_object_test COMMAND pose_uncertain_object_test)
