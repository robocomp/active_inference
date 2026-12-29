cmake_minimum_required(VERSION 3.16)
project(cabinet_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()
find_package(Eigen3 REQUIRED)

# Perception card: make_card() against etc/config.toml; header-only, no Qt/DSR. Run: LANG=es_ES.UTF-8 ./cabinet_card_test
add_executable(cabinet_card_test cabinet_card_test.cpp)
target_include_directories(cabinet_card_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_definitions(cabinet_card_test PRIVATE AGENT_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
target_compile_options(cabinet_card_test PRIVATE -O2)
target_link_libraries(cabinet_card_test PRIVATE Eigen3::Eigen)
add_test(NAME cabinet_card_test COMMAND cabinet_card_test)

# Kitchen model released on a room change (cabinet_kitchen_room.h); pure rules, no Qt/DSR. Run: ./kitchen_room_test
add_executable(kitchen_room_test kitchen_room_test.cpp)
target_include_directories(kitchen_room_test PRIVATE ../src)
target_compile_options(kitchen_room_test PRIVATE -O2)
add_test(NAME kitchen_room_test COMMAND kitchen_room_test)

# Places a person took from this agent (cabinet_denied_places.h). Run: ./denied_places_test
add_executable(denied_places_test denied_places_test.cpp)
target_include_directories(denied_places_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(denied_places_test PRIVATE -O2)
target_link_libraries(denied_places_test PRIVATE Eigen3::Eigen)
add_test(NAME denied_places_test COMMAND denied_places_test)

# No run over a place a person gave to another class (cabinet_kitchen.h, keep_free_side). Run: ./taken_place_test
add_executable(taken_place_test taken_place_test.cpp)
target_include_directories(taken_place_test PRIVATE ../src ../../common ../../common/media_transport)
target_compile_options(taken_place_test PRIVATE -O2)
target_link_libraries(taken_place_test PRIVATE Eigen3::Eigen)
add_test(NAME taken_place_test COMMAND taken_place_test)
