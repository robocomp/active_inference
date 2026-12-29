#!/usr/bin/env bash
set -euo pipefail
data=$(realpath "${1:-$HOME/avatar-tests/orientation-20261228/novel}")
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
obj=human_concept/build/generated/CMakeFiles/human_concept.dir/__
g++ -std=c++23 -Wno-deprecated-literal-operator -O2 -fPIC -Ihuman_concept/src -Ihuman_concept/cpp/core -I/usr/include/eigen3 \
    $(pkg-config --cflags Qt6Core) human_concept/tests/replay_shadow.cpp \
    "$obj"/src/shadow_{engine,geometry}.cpp.o "$obj"/cpp/core/{human_kinematic_model,vfe_inference}.cpp.o \
    $(pkg-config --libs Qt6Core) -o "$work/replay"
python3 human_concept/tests/replay_shadow.py "$data" | "$work/replay" > "$work/rows"
python3 - "$data" "$work/rows" >&2 <<'PY'
import json, sys, numpy as np
ids = np.load(sys.argv[1] + '/inputs.npz')['ids']
with open(sys.argv[2]) as stream:
    rows = list(map(json.loads, stream))
assert rows and [r["frame"] for r in rows] == [400*i+j for i,j,*_ in ids]
assert all(r["depth"] for r in rows)
print("rows", len(rows), "multiple layers", sum(r["layers"] > 1 for r in rows))
for key in ("valid", "resolved", "swap", "choice"):
    print(key, sum(bool(r[key]) for r in rows))
PY
cat "$work/rows"
