#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
g++ -std=c++23 -O0 -Wall -Wextra -o "$out/test_label_names" test_label_names.cpp && "$out/test_label_names"
