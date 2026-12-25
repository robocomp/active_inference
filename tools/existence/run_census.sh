#!/usr/bin/env bash
# Removal census over live tours (plan docs/superpowers/plans/2026-12-25-removal-census.md, Task 3).
# Replays every tracker tape of each tour (existence CSV with stamp_ms, rho, run0, L_pred), then runs the census.
# Read-only on the runs; everything is written under OUT (default /tmp/census).
#
# usage: tools/existence/run_census.sh CROSSING_DIR REPLAY_BIN [OUT] -- tourEN tourEO ...
#   CROSSING_DIR  holds <tour>_p1/ (logs, tracklogs, replay/<agent>/tracker_*.bin) and score_stability/<tour>/<tour>_nodes.csv
#   REPLAY_BIN    countable_concept/tests/build/tracker_replay (built at or after 5f664588)
set -euo pipefail
CROSS=$1; BIN=$2; shift 2
OUT=/tmp/census
if [[ ${1:-} != "--" ]]; then OUT=$1; shift; fi
[[ ${1:-} == "--" ]] && shift
TOURS=("$@")
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

jobs=$OUT/jobs.txt
mkdir -p "$OUT"
: > "$jobs"
for t in "${TOURS[@]}"; do
  mkdir -p "$OUT/$t"
  for f in "$CROSS/${t}_p1"/replay/*_concept/tracker_*.bin; do
    cls=$(basename "$f" | sed 's/^tracker_\(.*\)_[0-9]*\.bin$/\1/')
    echo "$t $f $(dirname "$f") $cls" >> "$jobs"
  done
done
xargs -P 16 -L 1 bash -c 'timeout 900 '"$BIN"' "$1" "$2" --existence-csv '"$OUT"'/$0/tracker_$3.csv > '"$OUT"'/$0/tracker_$3.log 2>&1 || true' < "$jobs"

# fidelity: every tape's existence line, live vs replay removals
for t in "${TOURS[@]}"; do
  for lg in "$OUT/$t"/tracker_*.log; do
    printf '%s %s %s | %s\n' "$t" "$(basename "$lg" .log)" "$(grep -h '^existence:' "$lg" | grep -o 'removals live [0-9]* replay [0-9]* ([0-9]* differ)')" "$(tail -1 "$lg")"
  done
done | tee "$OUT/fidelity.txt"

for t in "${TOURS[@]}"; do
  (cd "$ROOT" && python3 -E -s -m tools.existence.census --run "$CROSS/${t}_p1" \
     --nodes "$CROSS/score_stability/$t/${t}_nodes.csv" --exist-dir "$OUT/$t" --out "$OUT/out/$t")
done
