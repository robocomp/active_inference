#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
g++ -std=c++23 -O2 -Ihuman_concept/src -I/usr/include/eigen3 human_concept/tests/viewpoint_test.cpp human_concept/src/epistemic_planner.cpp -o "$work/check"
"$work/check"
