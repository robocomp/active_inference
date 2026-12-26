#!/bin/bash
# job.sh TAG TAPE VAR ARGS...
t=$1; f=$2; v=$3; shift 3
/home/pbustos/robocomp/components/active_inference.worktrees/view-information/countable_concept/tests/build/replay "$f" "$@" > /tmp/step0/${t}_${v}.csv 2> /tmp/step0/${t}_${v}.err
echo "$t $v exit $?" >> /tmp/step0/done.log
