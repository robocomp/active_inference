#!/bin/bash
# Step 1 of the beam-kernel-bias spec (2026-12-24): every case of plan Task 3 through xargs -P, then one concatenated TSV.
# usage: bash tools/beam_bias/run.sh [OUT_TSV]   (cases in /tmp/beam_bias/<case>.tsv)
set -u
WT=$(cd "$(dirname "$0")/../.." && pwd); B=$WT/common/ai_belief/tests/build
OUT=${1:-$WT/docs/superpowers/results/2026-12-24-beam-kernel-bias-step1.tsv}; D=/tmp/beam_bias; rm -rf $D; mkdir -p $D
{
  for bin in beam_bias_test beam_bias_test_n24; do for b in bottle floor box; do for r in 1.2 2.4 4.0; do echo "$bin D1 $b $r 0.010"; done; done; done
  for b in bottle floor box; do echo "beam_bias_test D2 $b 2.4 0.010"; done
  for b in bottle floor box; do for r in 1.2 2.4 4.0; do for s in 0.0025 0.005 0.010 0.020; do echo "beam_bias_test D3 $b $r $s"; done; done; done
  for r in 1.2 2.4 4.0; do for s in 0.0025 0.005 0.010 0.020; do echo "beam_bias_test D4 box $r $s"; done; done
} > $D/cases.txt
N=$(wc -l < $D/cases.txt)
xargs -P 16 -L 1 bash -c 'f='"$D"'/$0_$1_$2_$3_$4.tsv; '"$B"'/$0 $1 $2 $3 $4 $f > $f.log 2>&1; echo "$0 $1 $2 $3 $4 rc $?"' < $D/cases.txt > $D/rc.txt
head -1 $(ls $D/*.tsv | head -1) > $OUT
for f in $D/*.tsv; do tail -n +2 $f >> $OUT; done
echo "cases $N  rc!=0: $(grep -vc 'rc 0$' $D/rc.txt)  rows $(($(wc -l < $OUT)-1))"
