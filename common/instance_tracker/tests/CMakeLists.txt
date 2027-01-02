cmake_minimum_required(VERSION 3.16)
project(instance_tracker_tests LANGUAGES CXX)
# Run: cmake -S common/instance_tracker/tests -B build && make -C build && ctest --test-dir build
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

# A birth candidate keeps its evidence while births are held (no room outline yet).
add_executable(tracker_defer_test tracker_defer_test.cpp)
target_include_directories(tracker_defer_test PRIVATE ../..)
target_compile_options(tracker_defer_test PRIVATE -O2)
target_link_libraries(tracker_defer_test PRIVATE Eigen3::Eigen)
add_test(NAME tracker_defer_test COMMAND tracker_defer_test)
