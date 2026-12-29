#!/bin/sh
# Known limit of staged_class_fit_test (owner 12-29): the hand-made toilet card claiming its sizes TEN TIMES more exactly than it does is ACCEPTED.
# The gate draws the true object from the card's own spreads, so an over-claimed card is tested against an equally narrow truth. A gate that starts
# to refuse it, or that fails in another way, fails this check: then the limit is gone and this file must say so.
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
[ "$rc" -eq 0 ] && echo "$out" | grep -q " 0 failed (births" && { echo "over-claimed card still accepted as recorded"; exit 0; }
echo "the recorded limit has changed (rc=$rc): the gate refused the over-claimed card, or failed"; exit 1
