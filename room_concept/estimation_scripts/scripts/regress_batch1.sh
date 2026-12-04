#!/usr/bin/env bash
# Re-run the batch-1 (G1x, S01..S12) grade of AuRo test (a) from nothing but the repo and the run folders, and diff it against the
# committed tables. No scratchpad, no cache from another session.
#
#   regress_batch1.sh build   [DIR]   build the replay binary that scored batch 1 into DIR (default /tmp/replay_b2068830)
#   regress_batch1.sh first   [DIR]   first-visit table  = first_visit_nees.py AS AT f2d456a3          vs crossing/g1x_tour_nees.txt
#   regress_batch1.sh last    [DIR]   last-visit  table  = last_visit_nees.py --scorer (f2d456a3 copy)  vs crossing/g1x_tour_last_nees.txt
#
# THE BINARY. The first-visit table's header names a build of 2026-11-26 19:54 in the g1x worktree (HEAD 2e99e74e, working tree = the
# commit b2068830 not yet made); that file was overwritten by later builds. The last-visit table was scored with a build of 2026-11-27
# 09:57 (a scratchpad copy; its header says "HEAD ?"). Both are the engine as of b2068830: no file under countable_concept/src,
# countable_concept/tools/replay, common/ai_belief or common/concept_manifest differs between b2068830 and 474eb11e (the commit before
# F1, the first one that changes the engine's arithmetic), and the replay rows of the 11-27 build are byte-identical to the rows the
# 11-26 build wrote, on all 75 dumps the two share. So the recipe is: source tree b2068830, target `replay` of countable_concept/tests,
# the target's own -O3 (add_compile_options in tests/CMakeLists.txt), CMAKE_BUILD_TYPE empty, no -march=native.
# NOT PROVEN: that a fresh build is bit-for-bit the old binary. The scorer's own gate is the proof: every row must read dth_live = dP_live
# = 0 against the dumps the agents wrote, and a build that does not will turn visits into "no full P" -- do not trust a table then.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CROSSING=${CROSSING:-/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing}
SRC_COMMIT=b2068830
SCORER_COMMIT=f2d456a3
mode=${1:?build|first|last}; DIR=${2:-/tmp/replay_b2068830}
RUNS=$(for i in 01 02 03 04 05 06 07 08 09 10 11 12; do echo -n "g1x_tour_S$i "; done)

case $mode in
build)
  rm -rf "$DIR"; mkdir -p "$DIR/src"
  git -C "$REPO" archive $SRC_COMMIT countable_concept common | tar -x -C "$DIR/src"
  cmake -S "$DIR/src/countable_concept/tests" -B "$DIR/build" >/dev/null
  make -C "$DIR/build" -j4 replay          # one target; -j4 on this box (CLAUDE.md: -j32 can OOM it)
  echo "built $DIR/build/replay"
  ;;
first|last)
  BIN="$DIR/build/replay"; [ -x "$BIN" ] || { echo "no $BIN: run '$0 build $DIR' first"; exit 2; }
  T=$(mktemp -d /tmp/regress_batch1.XXXXXX)
  git -C "$REPO" archive $SCORER_COMMIT room_concept/estimation_scripts/scripts tools/gt_mesh | tar -x -C "$T"
  OLD=$T/room_concept/estimation_scripts/scripts/first_visit_nees.py
  cd "$CROSSING"
  if [ $mode = first ]; then
    python3 -I "$OLD" --replay "$BIN" --cache "$T/cache" $RUNS > "$T/out.txt"; ref=g1x_tour_nees.txt
  else
    python3 -I "$REPO/room_concept/estimation_scripts/scripts/last_visit_nees.py" --scorer "$OLD" --replay "$BIN" --cache "$T/cache" $RUNS > "$T/out.txt"; ref=g1x_tour_last_nees.txt
  fi
  # line 1 (first) / lines 1-2 (last) name the binary and the scorer path: they differ by construction. Everything after is the table.
  skip=1; [ $mode = last ] && skip=2
  if diff <(tail -n +$((skip+1)) "$T/out.txt") <(tail -n +$((skip+1)) "$CROSSING/$ref") > "$T/diff.txt"; then echo "$mode: table BYTE-IDENTICAL to $ref ($(wc -l < "$T/out.txt") lines, header excluded)"
  else echo "$mode: DIFFERS from $ref, see $T/diff.txt"; head -20 "$T/diff.txt"; exit 1; fi
  ;;
*) echo "usage: $0 build|first|last [DIR]"; exit 2;;
esac
