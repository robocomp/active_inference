#!/bin/bash
# OBJECTS WARM-START FIXTURE (owner 2026-11-22): "store all objects in the rooms so we can warm start other tests".
# A fixture = the ltom repertory of a store pass + every concept agent's instance counter (etc/instance_identity.csv).
# The counters are part of the memory: recall drops a remembered uid whose number is above the agent's last issued one
# (recall_candidates.h, max_n = identity_last()), so a repertory installed without them is silently half-forgotten.
# usage: make_objects_fixture.sh <run_name> <fixture_name>     (run = an ltom_recall_test.sh run whose pass 1 stored objects)
# ★Run it RIGHT AFTER the store tour: the counters are read from the checkout NOW, and any later run advances them.
# Writes crossing/fixtures/<fixture_name>/{ltom_repertory.json, identity/<agent>.csv, gt_objects.tsv, README}.
set -eu
RUN=${1:?usage: make_objects_fixture.sh <run_name> <fixture_name>}; FIXN=${2:?fixture name}
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
B=/home/pbustos/robocomp/components/active_inference; E=$B/room_concept/estimation_scripts
R=$E/crossing/$RUN; F=$E/crossing/fixtures/$FIXN
[ -f $R/repertory_after_p1.json ] || { echo "no $R/repertory_after_p1.json"; exit 1; }
[ -f ${R}_p1/agents.txt ] || { echo "no ${R}_p1/agents.txt (which checkout each agent ran from)"; exit 1; }
[ -e $F ] && { echo "$F exists — choose another name"; exit 1; }
mkdir -p $F/identity
cp $R/repertory_after_p1.json $F/ltom_repertory.json
# A fixture holds OBJECTS only: the "humans" section (the owner's name and owned things) is private and never goes into a
# fixture (fixtures are committed). ltom_recall_test.sh takes the humans from the live memory at install time.
python3 -I -c "import json,sys;p=sys.argv[1];d=json.load(open(p));d['humans']=[];json.dump(d,open(p,'w'))" $F/ltom_repertory.json
# A fixture is WHAT and WHERE, not what the store tour came to believe about it: unconfirmed identity links (a belief, not the
# owner's word — calib1 linked chair_1 to chair_3 by mistake) and the tour's permanence Betas are dropped (absent = no evidence,
# the prior). A confirmed link stays. KEEP_BELIEFS=1 keeps everything.
[ "${KEEP_BELIEFS:-0}" = 1 ] || python3 -I - $F/ltom_repertory.json <<'STRIP' | tee $F/stripped.txt
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for e in d["entries"]:
    conf = bool(e.get("moves")) and e["moves"][-1].get("confirmed", False)
    if "continued_by" in e and not conf:
        print(f"{e['name']}: unconfirmed link -> {e['continued_by']} dropped"); del e["continued_by"]; e["moves"] = e["moves"][:-1] if e.get("moves") else []
        if not e["moves"]: del e["moves"]
    for k in ("perm_a", "perm_b", "perm_t_ms"):
        if k in e: e.pop(k); print(f"{e['name']}: {k} dropped") if k == "perm_t_ms" else None
for e in d["entries"]:
    if "continues" in e and e["continues"] not in {x["uid"] for x in d["entries"] if x.get("continued_by") == e["uid"]}:
        print(f"{e['name']}: dangling 'continues' dropped"); del e["continues"]
json.dump(d, open(p, "w"))
STRIP
# each agent's counter from the checkout it ran from (agents.txt: agent, exe, commit, real exe)
while IFS=$'\t' read -r a exe _ _; do
  [ "$a" = ltom_agent ] && continue
  c=$(dirname "$(dirname "$exe")")/etc/instance_identity.csv
  [ -f "$c" ] && cp "$c" $F/identity/$a.csv && echo "$a: $(tr '\n' ' ' < $c) ($c)"
done < ${R}_p1/agents.txt
# every remembered uid must be at or below its agent's counter, or recall would drop it
python3 -I - $F <<'PY'
import json, glob, os, sys
F = sys.argv[1]
last = {}
for p in glob.glob(os.path.join(F, "identity", "*.csv")):
    kv = dict(l.split() for l in open(p) if l.strip())
    last[int(kv["agent_id"])] = (int(kv["last"]), os.path.basename(p))
bad = 0
for e in json.load(open(os.path.join(F, "ltom_repertory.json")))["entries"]:
    uid = int(e["uid"]); aid, n = uid >> 40, uid & ((1 << 40) - 1)
    if aid not in last: print(f"WARN {e['name']}: no counter for agent {aid}"); bad += 1
    elif n > last[aid][0]: print(f"WARN {e['name']}: n={n} above {last[aid][1]} last={last[aid][0]}"); bad += 1
print(f"{len(last)} counters, {bad} problems")
sys.exit(1 if bad else 0)
PY
# Webots ground truth of every tagged object (DEFs added to threerooms-piso.wbt 2026-11-22; a DEF the world lacks is skipped)
# threerooms-piso-living.wbt (webots-shadow 1dbe4ea, 2026-12-08) adds the furniture after CLOSET_0; the base world lacks them (skipped).
for c in CHAIR_0 CHAIR_1 CHAIR_2 CHAIR_3 CHAIR_4 CHAIR_5 TABLE_1 TABLE_1B TABLE_ROUND FRIDGE_0 CABINET_0 CABINET_1 CABINET_2 CABINET_3 HOOD_0 NIGHTSTAND_L NIGHTSTAND_R BED_1 TOILET_1 BATHTUB_0 CLOSET_0 \
         SOFA_0 ARMCHAIR_0 TV_STAND_0 TV_0 DESK_0 MONITOR_0 KEYBOARD_0 CHARGER_0 PLANT_BED PLANT_BATH SINK_0 FAUCET_0 NIGHTLAMP_L NIGHTLAMP_R; do p=$(timeout 10 python3 $S/webots_object.py get $c 2>/dev/null) && echo "$c $p" >> $F/gt_objects.tsv; done
python3 -I -c "
import json,collections;d=json.load(open('$F/ltom_repertory.json'))
c=collections.Counter(e['cls'] for e in d['entries']);print(len(d['entries']),'entries:',dict(sorted(c.items())))" > $F/contents.txt
{ echo "objects warm-start fixture $FIXN, made $(date -Iseconds)"
  echo "  from run: $RUN (pass 1 store, nothing moved), room fixture: $(grep -m1 -o 'fixtures/[a-z0-9_]*' $R/tour_p1.txt 2>/dev/null || echo ?)"
  echo "  $(cat $F/contents.txt)"
  [ -s $F/stripped.txt ] && echo "  beliefs dropped (unconfirmed links, permanence): see stripped.txt"
  echo "  install: LTOM_SEED=$F (ltom_recall_test.sh) — the repertory AND identity/<agent>.csv into the checkout each agent runs from; restored at exit"; } > $F/README
(cd $F && sha256sum ltom_repertory.json identity/*.csv > SHA256SUMS)
cat $F/README
