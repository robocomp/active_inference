#!/usr/bin/env bash
# Offline checks for common/preferences (pure, no DSR).
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
g++ -std=c++23 -O0 -g -Wall -Wextra -o "$out/test_place_preferences" test_place_preferences.cpp
"$out/test_place_preferences"
g++ -std=c++23 -O0 -g -Wall -Wextra -o "$out/test_motion_preferences" test_motion_preferences.cpp
"$out/test_motion_preferences"
