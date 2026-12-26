#!/usr/bin/env bash
# R3: the frontal joint-solve rows of 4 stems must reproduce bit for bit against frontdiag/run/D0 (row E, theta = columns 5-10).
# usage: r3_rows.sh [replay-binary] [outdir]    exit 0 only on 4/4 identical
set -u
here="$(cd "$(dirname "$0")" && pwd)"
replay="${1:-$here/../../countable_concept/tests/build/replay}"
out="${2:-/tmp/r3_rows}"
tapes="$HOME/replay_tapes/webots_masks"
truth="$tapes/frontdiag/truth.txt"
ref="$tapes/frontdiag/run/D0"
mkdir -p "$out"
dump_of() {
    case "$1" in
        syn_fridge*) echo "$tapes/frontdiag/dumps_fridge/$1.bin" ;;
        syn_*)       echo "$tapes/stationary/dumps_syn/$1.bin" ;;
        *)           echo "$tapes/stationary/dumps_webots/$1.bin" ;;
    esac
}
stems=(syn_wall00_live syn_fridge00_live sofa_wall1_true_live armchair_free1_true_live)
for s in "${stems[@]}"; do
    rm -f "$out/$s.csv"
    FRONT_DIAG_LAT_ONLY=1 "$replay" "$(dump_of "$s")" --allow-defaults --front-diag "$truth" "$out/$s.csv" \
        > "$out/$s.log" 2>&1 &
done
wait
row_theta() { awk -F, '$2=="E"{print $5","$6","$7","$8","$9","$10; exit}' "$1" 2>/dev/null; }
same=0; bad=()
for s in "${stems[@]}"; do
    a="$(row_theta "$out/$s.csv")"; b="$(row_theta "$ref/$s.csv")"
    if [ -n "$a" ] && [ "$a" = "$b" ]; then same=$((same+1)); else bad+=("$s"); fi
done
echo "$same/4 identical"
[ ${#bad[@]} -gt 0 ] && echo "differing: ${bad[*]}"
[ "$same" -eq 4 ]
