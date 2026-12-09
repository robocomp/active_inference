#!/bin/bash
# Print-only test of concept_agents.sh's binary choice (shared-engine final fix wave F1): which binary each class resolves to
# under the defaults, COUNTABLE_AGENTS and LEGACY_AGENTS. Builds a fake checkout (no agent runs): legacy bin/<a> for
# bottle/chair/table/hood/refrigerator, a countable link <a>/countable/<a> + etc/countable.toml for chair/table/hood/refrigerator, and bin/<a> as a
# countable link for nightstand/bed/toilet.  Usage: bash test_concept_agents_resolve.sh   (exit 0 = all pass)
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf $T' EXIT
mkdir -p $T/countable_concept/bin; printf '#!/bin/sh\n' > $T/countable_concept/bin/countable_concept; chmod +x $T/countable_concept/bin/countable_concept
for a in bottle_concept chair_concept table_concept hood_concept refrigerator_concept; do
  mkdir -p $T/$a/bin $T/$a/etc; printf '#!/bin/sh\n' > $T/$a/bin/$a; chmod +x $T/$a/bin/$a
done
for a in chair_concept table_concept hood_concept refrigerator_concept; do
  mkdir -p $T/$a/countable; ln -s ../../countable_concept/bin/countable_concept $T/$a/countable/$a; : > $T/$a/etc/countable.toml
done
for a in nightstand_concept bed_concept toilet_concept; do
  mkdir -p $T/$a/bin $T/$a/etc; ln -s ../../countable_concept/bin/countable_concept $T/$a/bin/$a
done
ALLA="bottle_concept chair_concept table_concept hood_concept refrigerator_concept nightstand_concept bed_concept toilet_concept"
fail=0
check() {  # check <label> "<expected: agent=mode ...>" [env assignments...]
  local label=$1 want=$2; shift 2
  local got; got=$(env "$@" CONCEPT_WT=$T CONCEPT_AGENTS="$ALLA" bash $S/concept_agents.sh resolve 2>$T/err)
  echo "--- $label"; echo "$got" | awk -F'\t' '{printf "  %-22s %-9s %s\n", $1, $2, $4}'
  [ -s $T/err ] && sed 's/^/  stderr: /' $T/err
  for kv in $want; do
    local a=${kv%=*} m=${kv#*=} line
    line=$(echo "$got" | awk -F'\t' -v a=$a '$1==a')
    local gm cfg; gm=$(echo "$line" | cut -f2); cfg=$(echo "$line" | cut -f4)
    local wc=config.toml; [ $m = countable ] && [ -L $T/$a/countable/$a ] && wc=countable.toml
    if [ "$gm" != "$m" ] || [ "$(basename "$cfg")" != $wc ]; then echo "  FAIL $a: want $m ($wc), got $gm ($(basename "$cfg"))"; fail=1; fi
  done
}
DEF="bottle_concept=legacy nightstand_concept=countable bed_concept=countable toilet_concept=countable"
# WD3 fix round 2 (controller ruling 2026-12-05): hood and refrigerator default to their countable link + countable.toml; TB1: the table too
check "defaults" "$DEF chair_concept=legacy table_concept=countable hood_concept=countable refrigerator_concept=countable"
check "LEGACY_AGENTS=table (the way back)" "$DEF chair_concept=legacy table_concept=legacy hood_concept=countable refrigerator_concept=countable" \
  LEGACY_AGENTS="table_concept"
check "COUNTABLE_AGENTS= (explicitly empty: all opt-in classes legacy)" "$DEF chair_concept=legacy table_concept=legacy hood_concept=legacy refrigerator_concept=legacy" \
  COUNTABLE_AGENTS=
check "LEGACY_AGENTS=hood fridge (override of the default)" "$DEF chair_concept=legacy hood_concept=legacy refrigerator_concept=legacy" \
  LEGACY_AGENTS="hood_concept refrigerator_concept"
check "COUNTABLE_AGENTS=chair hood fridge" "$DEF chair_concept=countable table_concept=legacy hood_concept=countable refrigerator_concept=countable" \
  COUNTABLE_AGENTS="chair_concept hood_concept refrigerator_concept"
check "COUNTABLE_AGENTS=table (TB1: no longer refused)" "$DEF table_concept=countable chair_concept=legacy" COUNTABLE_AGENTS="table_concept"
grep -q "CUT from part 1" $T/err && { echo "  FAIL: the retired table refusal still fires"; fail=1; }
check "COUNTABLE_AGENTS=chair hood fridge + LEGACY_AGENTS=hood (override)" \
  "$DEF chair_concept=countable hood_concept=legacy refrigerator_concept=countable table_concept=legacy" \
  COUNTABLE_AGENTS="chair_concept hood_concept refrigerator_concept" LEGACY_AGENTS="hood_concept"
# WD3 closing item: a checkout WITHOUT the hood/fridge countable links (as phase0) falls back to legacy LOUDLY, naming the class
# and the fallback; one with the link but no countable.toml (the fridge here) too.
rm $T/hood_concept/countable/hood_concept $T/refrigerator_concept/etc/countable.toml 2>/dev/null
check "no hood link, no fridge countable.toml (loud legacy fallback)" "$DEF chair_concept=legacy hood_concept=legacy refrigerator_concept=legacy"
grep -q "★★ hood_concept: COUNTABLE_AGENTS names it but .* has no hood_concept/countable/hood_concept .*FALLING BACK to the LEGACY binary .*hood_concept/bin/hood_concept" $T/err \
  || { echo "  FAIL: no loud fallback line for hood_concept"; fail=1; }
grep -q "★★ refrigerator_concept: COUNTABLE_AGENTS names it but .* has no refrigerator_concept/etc/countable.toml .*FALLING BACK" $T/err \
  || { echo "  FAIL: no loud fallback line for refrigerator_concept"; fail=1; }
[ $fail = 0 ] && echo "ALL PASS" || echo "FAILED"
exit $fail
