#!/usr/bin/env bash
# Live check of the Qt Claude client (costs a few cents; needs `ant auth login` or ANTHROPIC_API_KEY).
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d)
g++ -std=c++23 -O1 -fPIC -Wall -Wno-deprecated-literal-operator -o "$out/test_claude_client" test_claude_client.cpp ../src/claude_client.cpp \
    $(pkg-config --cflags --libs Qt6Network Qt6Core)
"$out/test_claude_client" "${1:-claude-sonnet-5-5}"
rm -rf "$out"
