#!/bin/bash
# size_prior_matrix.sh TAPE_DIR SENSOR_FILE CARD OUT_DIR — step 3.1 (Fable rethink 2026-12-21): camera faces + the LiDAR beam, on the
# corrected room-axis prior. ax: nothing else | ls: + CARD's layer spread | held: + size from the prior | heldlf: held with LiDAR faces.
tapes=$1; export SENSOR=$2 CARD=$3 OUT=$4
export REPLAY="$(cd "$(dirname "$0")/../.." && pwd)/countable_concept/tests/build/replay"
mkdir -p "$OUT"; : > "$OUT/done.log"
job() { n=$(basename "$1" .bin); "$REPLAY" "$1" --face-obs --axis-quarter --lidar-sensor-model "$SENSOR" ${3//CARD/$CARD} > "$OUT/${n}_$2.csv" 2> "$OUT/${n}_$2.err"; echo "$n $2 exit $?" >> "$OUT/done.log"; }
export -f job
for t in "$tapes"/sofa_*.bin; do
  printf '%s|ax|\n%s|ls|--layer-spread CARD\n%s|held|--layer-spread CARD --size-from-prior\n%s|heldlf|--layer-spread CARD --size-from-prior --lidar-face-obs\n' "$t" "$t" "$t" "$t"
done | xargs -P 12 -I{} bash -c 'IFS="|" read -r t a f <<< "{}"; job "$t" "$a" "$f"'
