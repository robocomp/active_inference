#!/bin/sh
# The fit gate on a card, and the engine must have USED most of the object's looks: a card once passed on 23 of 1,440 (mirror, 12-28).
# Usage: staged_looks_used.sh GATE MANIFEST LOG [gate options]
gate=$1; manifest=$2; log=$3; shift 3
"$gate" "$manifest" "$@" > "$log" 2>&1; rc=$?
cat "$log"
[ $rc -eq 0 ] || exit $rc
set -- $(sed -n 's/^looks used \([0-9]*\) of \([0-9]*\)$/\1 \2/p' "$log")
[ $# -eq 2 ] && [ $((2 * $1)) -gt "$2" ] || { echo "FAILED: the engine used half of the looks or fewer"; exit 1; }
