#!/usr/bin/env bash
# Offline checks for common/reported (pure, no DSR).
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
g++ -std=c++23 -O0 -g -Wall -Wextra -o "$out/test_reported" test_reported.cpp
"$out/test_reported"
