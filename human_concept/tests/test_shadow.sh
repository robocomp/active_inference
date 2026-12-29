#!/usr/bin/env bash
# Run after building both agents with CMake.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
obj=human_concept/build/generated/CMakeFiles/human_concept.dir/__
g++ -std=c++23 -Wno-deprecated-literal-operator -O2 -fPIC -Ihuman_concept/src -Ihuman_concept/cpp/core -I/usr/include/eigen3 \
    $(pkg-config --cflags Qt6Core Qt6Sql) human_concept/tests/shadow.cpp \
    "$obj"/src/shadow_{engine,geometry}.cpp.o "$obj"/cpp/core/{human_kinematic_model,vfe_inference}.cpp.o \
    lthm_agent/build/generated/CMakeFiles/lthm_cli.dir/__/src/memory.cpp.o \
    $(pkg-config --libs Qt6Sql Qt6Core) -o "$work/test"
"$work/test"
