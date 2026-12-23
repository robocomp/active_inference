#!/usr/bin/env bash
# Sets B (bottle on a table) and C (floor cylinder) of the cylinder-primitive spec (2026-12-23), 20 draws each, 10 shards each.
# Usage: cyl_gen.sh OUT_ROOT      -> OUT_ROOT/dumps_bottle, OUT_ROOT/dumps_cyl (+ truth.txt in each), OUT_ROOT/syn_*/shard_N.log
# Paths come from this script's location (the worktree it sits in). The binary is countable_concept/tests/build/multiview.
# The config is configs/sofa_tour.config.toml without the keys a cylinder card derives (AI2PriorHeight*), and with the birth-seed footprint
# at the set's own radius (a harness stand-in: the cylinder belief starts from r = (w + h) / 4 of the box's seed).
# truth.txt is truncated before the shards start (they append to it concurrently) and sorted by stem, unique, when they are done.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); CC=$(cd "$HERE/../.." && pwd); V=$(cd "$CC/.." && pwd)
OUT=$(realpath -m "$1")
M=$CC/tests/build/multiview; MAN=$V/common/concept_manifest
BASE=$HERE/configs/sofa_tour.config.toml; SENS=$CC/tools/replay/helios_sensor_model_webots.txt
SIDE=$HERE/configs/side_table.csv   # unread by the cylinder path, but --run opens it
mkdir -p "$OUT"
cfg() { sed -E "/^AI2PriorHeight(M|Std) *=/d; s/^AI2PriorFootprintM *=.*/AI2PriorFootprintM = $1/; s/^AI2PriorFootprintStd *=.*/AI2PriorFootprintStd = $2/; s/^AI2PriorDepthM *=.*/AI2PriorDepthM = $1/; s/^AI2PriorDepthStd *=.*/AI2PriorDepthStd = $2/" "$BASE" > "$3"; }
cfg 0.062 0.010 "$OUT/cfg_bottle.toml"; cfg 0.45 0.087 "$OUT/cfg_floor.toml"
run_set() {   # set mode card cfg
  local set=$1 mode=$2 card=$3 cfgf=$4
  mkdir -p "$OUT/dumps_$set" "$OUT/syn_$set"; cp "$SIDE" "$OUT/syn_$set/side_table.csv"
  : > "$OUT/dumps_$set/truth.txt"
  for s in $(seq 0 9); do
    MV_CYL=$mode MV_DUMP_DIR=$OUT/dumps_$set $M --run $MAN "$cfgf" "$card" $SENS "$OUT/syn_$set" $s 10 > "$OUT/syn_$set/shard_$s.log" 2>&1 &
  done
  wait
  sort -u -o "$OUT/dumps_$set/truth.txt" "$OUT/dumps_$set/truth.txt"
}
run_set bottle bottle $MAN/bottle.concept.toml "$OUT/cfg_bottle.toml"
run_set cyl floor $HERE/cards/cyl_floor.concept.toml "$OUT/cfg_floor.toml"
echo GEN_DONE > "$OUT/gen.done"
