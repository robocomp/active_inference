#!/bin/bash
# lidar_face_matrix.sh TAPE_LIST SENSOR_FILE OUT_DIR   (TAPE_LIST: one .bin path per line)
# Four arms per tape, all on today's --face-obs and the Helios SensorModel file: base | fr (--face-resolved) | lf (--lidar-face-obs) | both.
list=$1; sensor=$2; out=$3
here=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
export REPLAY="$here/countable_concept/tests/build/replay" SENSOR="$sensor" OUT="$out"
job() {
  tape=$1; arm=$2; flags=$3
  n=$(basename "$tape" .bin)
  "$REPLAY" "$tape" --face-obs --lidar-sensor-model "$SENSOR" $flags --lidar-face-diag "$OUT/${n}_${arm}.faces" \
      > "$OUT/${n}_${arm}.csv" 2> "$OUT/${n}_${arm}.err"
  echo "$n $arm exit $?" >> "$OUT/done.log"
}
export -f job
: > "$out/done.log"
while read -r t; do
  [ -z "$t" ] && continue
  printf '%s base --face-obs\n%s fr --face-resolved\n%s lf --lidar-face-obs\n%s both --face-resolved --lidar-face-obs\n' "$t" "$t" "$t" "$t"
done < "$list" | xargs -P 16 -L 1 bash -c 'job "$0" "$1" "${*:2}"'
