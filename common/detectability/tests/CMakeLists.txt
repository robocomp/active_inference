cmake_minimum_required(VERSION 3.16)
project(detectability_tests LANGUAGES CXX)
# Run: cmake -S common/detectability/tests -B build && make -C build && ctest --test-dir build
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

# The learned blind-spot map: visit pooling, class and instance levels, files that survive any locale.
add_executable(blind_spot_test blind_spot_test.cpp)
target_compile_options(blind_spot_test PRIVATE -O2)
add_test(NAME blind_spot_test COMMAND blind_spot_test)
