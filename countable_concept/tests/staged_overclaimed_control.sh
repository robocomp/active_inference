#!/bin/sh
# Negative control for staged_class_fit_test: the hand-made toilet card claiming its sizes TEN TIMES more exactly than it does. The camera cannot
# improve on that, so no size ends closer to the truth and the gate itself must refuse the card, for that reason and not by some other crash.
# The spreads are in the card AND in the agent config (what the engine reads), so both are changed.
# usage: staged_overclaimed_control.sh <staged_class_fit_test> <toilet.concept.toml> <toilet config.toml> <scratch dir>
set -u
exe=$1; good=$2; cfg=$3; dir=$4
mkdir -p "$dir/etc"
sed -E 's/^(std_m|depth_std_m) = 0\.0/\1 = 0.00/' "$good" > "$dir/toilet.concept.toml"
[ "$(diff "$good" "$dir/toilet.concept.toml" | grep -c '^>')" -eq 3 ] || { echo "control is vacuous: the three size sds were not changed"; exit 2; }
sed -E 's/^(AI2PriorFootprintStd|AI2PriorDepthStd|AI2PriorHeightStd) = 0\.0/\1 = 0.00/' "$cfg" > "$dir/etc/config.toml"
[ "$(diff "$cfg" "$dir/etc/config.toml" | grep -c '^>')" -eq 3 ] || { echo "control is vacuous: the config's three size sds were not changed"; exit 2; }
out=$("$exe" "$dir/toilet.concept.toml" --half-arc 2>&1); rc=$?
echo "$out"
[ "$rc" -eq 1 ] && echo "$out" | grep -q "NOT CLOSER" && echo "$out" | grep -q " 0 failed (convergence" && { echo "over-claimed card refused, as required"; exit 0; }
echo "over-claimed card was NOT refused for its sizes (rc=$rc)"; exit 1
