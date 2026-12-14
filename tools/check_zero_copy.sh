#!/usr/bin/env bash
# check_zero_copy.sh — is the media plane really zero-copy in this run?
#
# usage: tools/check_zero_copy.sh <logs_dir> [extra.log ...]
#   <logs_dir>  a run's logs directory (run_crossing.sh writes $OUT/logs/<agent>.log); every *.log in it is read
#   extra.log   more agent logs, e.g. robot_concept's, which run_crossing.sh does not start or capture
#
# Reads the one line every media endpoint prints at init (common/media_transport/media_transport.cpp,
# zero_copy_possible()):
#   [media] data-sharing ACTIVE   writer|reader '<topic>' (<type>)
#   [media] data-sharing inactive writer|reader '<topic>' (<type>): <reason>
#   [media] ★ ZERO-COPY IMPOSSIBLE on ...            (stderr; logs captured with 2>&1 carry it)
# and then lists /dev/shm/fast_datasharing* segments, split into LIVE (mapped by a running process, named)
# and STALE (mapped by nobody: left by a SIGKILLed or crashed process; FastDDS never reaps them).
#
# Per agent verdict: ACTIVE (every endpoint active) | MIXED | INACTIVE | NO-LINES (no media endpoint, or a
# binary built before this logging existed). Exit status 1 if any IMPOSSIBLE line or any INACTIVE/MIXED agent.
set -u
dir=${1:?usage: check_zero_copy.sh <logs_dir> [extra.log ...]}
shift
logs=()
[[ -d $dir ]] && for f in "$dir"/*.log; do [[ -f $f ]] && logs+=("$f"); done
[[ -f $dir ]] && logs+=("$dir")
for f in "$@"; do [[ -f $f ]] && logs+=("$f"); done
(( ${#logs[@]} )) || { echo "no *.log files found in '$dir' $*"; exit 2; }

status=0
printf '%-22s %-9s %6s %8s  %s\n' agent verdict active inactive "inactive endpoints (reason)"
for f in "${logs[@]}"; do
  a=$(basename "$f" .log)
  act=$(grep -a -c '\[media\] data-sharing ACTIVE' "$f")
  ina=$(grep -a -c '\[media\] data-sharing inactive' "$f")
  if   (( act == 0 && ina == 0 )); then v=NO-LINES
  elif (( ina == 0 ));             then v=ACTIVE
  elif (( act == 0 ));             then v=INACTIVE; status=1
  else                                  v=MIXED;    status=1
  fi
  why=$(grep -a -o "\[media\] data-sharing inactive .*" "$f" \
        | sed -E "s/^\[media\] data-sharing inactive (writer|reader) '([^']*)' \([^)]*\): (.*)/\1 \2 (\3)/" \
        | sort -u | paste -sd ';' -)
  printf '%-22s %-9s %6d %8d  %s\n' "$a" "$v" "$act" "$ina" "${why:-}"
done

echo
imp=$(grep -a -H 'ZERO-COPY IMPOSSIBLE' "${logs[@]}" 2>/dev/null | sort -u)
if [[ -n $imp ]]; then
  echo "★ ZERO-COPY IMPOSSIBLE lines:"; echo "$imp"; status=1
else
  echo "no ZERO-COPY IMPOSSIBLE lines"
fi

echo
segs=(/dev/shm/fast_datasharing*)
if [[ ! -e ${segs[0]} ]]; then
  echo "/dev/shm: no fast_datasharing segments (nothing is using data sharing right now)"
  exit $status
fi
# segment name -> owning processes, from every readable /proc/<pid>/maps (own processes need no root)
declare -A owner
for m in /proc/[0-9]*/maps; do
  pid=${m#/proc/}; pid=${pid%/maps}
  names=$(grep -a -o 'fast_datasharing[^ ]*' "$m" 2>/dev/null | sort -u) || continue
  [[ -z $names ]] && continue
  comm=$(cat /proc/$pid/comm 2>/dev/null)
  while read -r n; do owner[$n]="${owner[$n]:-}${owner[$n]:+,}$comm($pid)"; done <<< "$names"
done
live=0; stale=0; live_b=0; stale_b=0; oldest=
echo "/dev/shm fast_datasharing segments:"
for s in "${segs[@]}"; do
  n=$(basename "$s"); read -r b t <<< "$(stat -c '%s %Y' "$s")"
  if [[ -n ${owner[$n]:-} ]]; then
    live=$((live+1)); live_b=$((live_b+b))
    printf '  LIVE  %10d B  %s  <- %s\n' "$b" "$n" "${owner[$n]}"
  else
    stale=$((stale+1)); stale_b=$((stale_b+b))
    [[ -z $oldest || $t -lt $oldest ]] && oldest=$t
  fi
done
mb(){ awk -v b="$1" 'BEGIN{printf "%.1f", b/1048576}'; }
echo "live:  $live segments, $(mb $live_b) MB"
printf 'stale: %d segments, %s MB (mapped by no live process)' $stale "$(mb $stale_b)"
(( stale )) && printf ' — left by SIGKILLed/crashed processes, oldest %s' "$(date -d @$oldest '+%F %T')"
echo
exit $status
