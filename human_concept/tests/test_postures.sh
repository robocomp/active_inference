#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
g++ -std=c++23 -O2 -Wno-deprecated-literal-operator -fPIC -Ihuman_concept/src -Ihuman_concept/cpp/core -I/usr/include/eigen3 \
    $(pkg-config --cflags Qt6Core) human_concept/tests/posture_rules.cpp \
    human_concept/src/{posture_rules,recognition}.cpp $(pkg-config --libs Qt6Core) -o "$work/check"
"$work/check" < "${1:-/dev/null}"
