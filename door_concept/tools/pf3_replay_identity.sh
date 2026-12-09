#!/usr/bin/env bash
# PF3 (review I1): the reach prefilter of DoorBelief::phi_field_loglik leaves a replay's beliefs unchanged.
#
# Replays ONE door_concept input tape twice with the same binary and the same stand-ins: once with the leaf field scored
# by its reference path (door_replay --phi-exhaustive => FieldNuisance::exhaustive_leaf, the pre-PF3 per-(hypothesis,
# cell, ray) evaluation) and once by the production fast path. Then `cmp`s the belief outputs:
#   ai2_log.csv (pose/aperture), ai2_log_phi.csv (leaf angle), door_existence_log.csv (P(exists)),
#   door_views_log.csv (views / offers), stdout_diag.log (the core's diag stream).
# Exit 0 iff four are byte-identical and ai2_log_phi.csv agrees numerically (see the tolerance note below). Also prints the DoorCore::step cost line of each run.
#
# Usage (from anywhere): tools/pf3_replay_identity.sh <door_inputs.bin> [door_concept.log for --restores] [OUTDIR]
#   The replay binary is tests/build/door_replay (build: ~/.local/bin/mem_make -C door_concept/tests/build door_replay).
#   The decisions file is an empty DDEC stream (the tape run follows rooms from the inputs: --room-from-tape), so
#   door_replay's own decision diff exits 1 — expected, ignored here.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"          # door_concept/
tape="${1:?usage: $0 <door_inputs.bin> [door_concept.log] [outdir]}"
restores="${2:-}"
out="${3:-$(mktemp -d -t pf3_identity.XXXXXX)}"
bin="$here/tests/build/door_replay"
[ -x "$bin" ] || { echo "missing $bin (build it first)"; exit 2; }
[ -r "$tape" ] || { echo "cannot read $tape"; exit 2; }
mkdir -p "$out/exhaustive" "$out/fast"
printf 'DDEC\x01\x00\x00\x00' > "$out/empty.ddec"
extra=(--room-from-tape --mirror)
[ -n "$restores" ] && extra+=(--restores "$restores")
cd "$here"   # door_replay reads etc/ relative to door_concept/
for mode in exhaustive fast; do
    flag=(); [ "$mode" = exhaustive ] && flag=(--phi-exhaustive)
    echo "== $mode: $bin $tape $out/empty.ddec ${extra[*]} ${flag[*]} --csv $out/$mode --stdout"
    "$bin" "$tape" "$out/empty.ddec" "${extra[@]}" "${flag[@]}" --csv "$out/$mode" --stdout > "$out/$mode/out.log" 2>&1
    grep "cost:" "$out/$mode/out.log" || { echo "$mode: no cost line (replay failed?)"; tail -5 "$out/$mode/out.log"; exit 2; }
done
rc=0
# NUMERICAL tolerance, ai2_log_phi.csv only (controller ruling): |a-b| <= 1e-12 nats per value, every other output stays
# byte-identical. The fast path sums base + sum(v - base) over the candidate rays, while the exhaustive path sums every
# ray's own value; the terms differ, so the last bit of a cell log-likelihood can differ (observed ~7e-15). The belief
# solve (beta) reads those sums, so the logged curve inherits that last-bit difference. It is a rounding difference, not
# a model difference. LC_ALL=C: awk must read the decimal points the replay wrote (the es_ES locale has a comma).
phi_tol=1e-12
phi_close() {   # same shape (rows, fields; the loglik column is a ;-separated list), non-numeric fields equal, numeric fields within phi_tol
    LC_ALL=C awk -v tol="$phi_tol" -v maxfile="$out/phi_maxdiff.txt" '
        NR == FNR { n1 = NR; a[FNR] = $0; next }
        { n2 = FNR; if (FNR > n1) next; m = split(a[FNR], x, /[ ,;\t]+/); k = split($0, y, /[ ,;\t]+/)
          if (m != k) { bad = 1; next }
          for (i = 1; i <= k; i++) {
              if (x[i] == y[i]) continue
              if (x[i] !~ /^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$/ || y[i] !~ /^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$/) { bad = 1; continue }
              d = x[i] - y[i]; if (d < 0) d = -d
              if (d > mx) mx = d
              if (d > tol) bad = 1
          } }
        END { if (n1 != n2) bad = 1; printf "%.3g\n", mx > maxfile; exit bad }' "$1" "$2"
}
for f in ai2_log.csv ai2_log_phi.csv door_existence_log.csv door_views_log.csv stdout_diag.log; do
    if [ ! -s "$out/fast/$f" ]; then echo "$f MISSING/EMPTY"; rc=1
    elif cmp -s "$out/exhaustive/$f" "$out/fast/$f"; then echo "$f IDENTICAL ($(wc -l < "$out/fast/$f") lines)"
    elif [ "$f" = ai2_log_phi.csv ] && phi_close "$out/exhaustive/$f" "$out/fast/$f"; then
        echo "$f NUMERICALLY EQUAL (max |diff| $(cat "$out/phi_maxdiff.txt") nats <= $phi_tol, $(wc -l < "$out/fast/$f") lines)"
    else echo "$f DIFFERS"; rc=1; fi
done
echo "outputs in $out"
exit $rc
