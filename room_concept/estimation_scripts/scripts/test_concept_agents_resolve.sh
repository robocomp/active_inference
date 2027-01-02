#!/bin/bash
# Print-only test of concept_agents.sh's binary choice: every class of the shared engine resolves to it, also where a binary of a
# retired old program is still in bin/. Builds a fake checkout (no agent runs).  Usage: bash test_concept_agents_resolve.sh   (exit 0 = all pass)
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf $T' EXIT
mkdir -p $T/countable_concept/bin; printf '#!/bin/sh\n' > $T/countable_concept/bin/countable_concept; chmod +x $T/countable_concept/bin/countable_concept
for a in bottle_concept chair_concept table_concept; do   # bottle has its own program; chair and table a leftover of the retired one
  mkdir -p $T/$a/bin $T/$a/etc; printf '#!/bin/sh\n' > $T/$a/bin/$a; chmod +x $T/$a/bin/$a
done
for a in chair_concept table_concept hood_concept; do
  mkdir -p $T/$a/countable $T/$a/etc; ln -s ../../countable_concept/bin/countable_concept $T/$a/countable/$a; : > $T/$a/etc/countable.toml
done
for a in refrigerator_concept nightstand_concept bed_concept toilet_concept; do   # the bin/ link alone is enough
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
    [ $m = missing ] && wc=-
    if [ "$gm" != "$m" ] || [ "$(basename "$cfg")" != $wc ]; then echo "  FAIL $a: want $m ($wc), got $gm ($(basename "$cfg"))"; fail=1; fi
  done
}
WANT="bottle_concept=own chair_concept=countable table_concept=countable hood_concept=countable refrigerator_concept=countable nightstand_concept=countable bed_concept=countable toilet_concept=countable"
check "defaults" "$WANT"
check "LEGACY_AGENTS no longer brings an old program back, and says so" "$WANT" LEGACY_AGENTS="table_concept" COUNTABLE_AGENTS=
grep -q "LEGACY_AGENTS=\"table_concept\" ignored" $T/err || { echo "  FAIL: LEGACY_AGENTS was ignored silently"; fail=1; }
rm $T/countable_concept/bin/countable_concept
check "shared engine not built: every class is missing, no fallback to a leftover" "bottle_concept=own $(echo "$WANT" | tr ' ' '\n' | sed '1d;s/countable$/missing/' | tr '\n' ' ')"
[ $fail = 0 ] && echo "ALL PASS" || echo "FAILED"
exit $fail
