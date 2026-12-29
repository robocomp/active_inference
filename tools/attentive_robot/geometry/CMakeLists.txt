cmake_minimum_required(VERSION 3.20)
project(depth_tap CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Match the prebuilt libdsr's Eigen alignment. See common/CMakeLists.txt.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../common ${CMAKE_CURRENT_BINARY_DIR}/ai_common EXCLUDE_FROM_ALL)
add_executable(depth_tap depth_tap.cpp)
target_link_libraries(depth_tap PRIVATE ai_common::media ai_common::core)
