#!/bin/sh
# Negative control for staged_manifest_test: the toilet roundtrip manifest rewritten with COMMA decimals (what a locale-bound
# writer emits under es_ES) must be REJECTED by the test itself (exit 1 and its own "FAILED" line), not by some other crash.
# usage: staged_comma_control.sh <staged_manifest_test> <good toilet.concept.toml> <scratch dir>
set -u
exe=$1; good=$2; dir=$3
mkdir -p "$dir"
sed -E 's/^([A-Za-z_0-9]+ = -?[0-9]+)\.([0-9])/\1,\2/' "$good" > "$dir/toilet.concept.toml"
cmp -s "$good" "$dir/toilet.concept.toml" && { echo "control is vacuous: sed changed nothing"; exit 2; }
out=$("$exe" "$dir/toilet.concept.toml" 2>&1); rc=$?
echo "$out"
[ "$rc" -eq 1 ] && echo "$out" | grep -q "staged_manifest_test FAILED" && { echo "comma-decimal manifest rejected, as required"; exit 0; }
echo "comma-decimal manifest was NOT rejected by the test (rc=$rc)"; exit 1
