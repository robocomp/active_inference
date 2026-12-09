#!/bin/bash
# tour2 = tour1's live tour, same LIT9 living world, same start set (D04 default) and the same two passes, with EVERY pinned agent
# moved to the int7 integration build (integ/int7 9a1b52e3 = merge of fix/ds1-door-swing [DU1 + DN1 + DS1] into feat/xp1-exist-recall
# [XP1 exist-recall, on main df976713]). Built in worktree active_inference.worktrees/int7, bins in live-bins/int7-9a1b52e.
#   pass 1 (tour2, EMPTY object memory): room fixture three_rooms_door0, default plan, start D04
#   -> cut BOTH raw fixtures: three_rooms_objects_tour2 + three_rooms_doors_tour2 (same scripts as tour1)
#   -> pass 2 (tour2w) = the full warm start from both fixtures (LTOM_SEED + the new room/door fixture), same plan.
# PINS (live-bins/int7-9a1b52e/SHA256SUMS; every sum is checked, any mismatch refuses):
#   CONCEPT AGENTS + LTOM : int7 bins; trees FROZEN with git archive 9a1b52e3 (never the live checkout). Fleet as tour1:
#                           nightstand/bed/toilet/refrigerator/hood/chair COUNTABLE, table LEGACY. NO monitor. NO potted_plant.
#   door_concept          : int7 bin + config.toml + ../common/concept_manifest frozen from 9a1b52e3 (DU1 reviewer rule kept: it runs
#                           with the overlay as cwd so the manifest's [prior.permanence] is read; etc -> main's door_concept/etc).
#   controller + ltsm_agent: int7 bins, configs from 9a1b52e3 (DU1's controller change comes in through the merge).
#   SCRIPTS               : main's working tree (checked identical to 9a1b52e3 for the five tour scripts), concept_agents.sh from
#                           9a1b52e3, run_crossing.sh patched for WT_CWD_AGENTS exactly as tour1.
# usage: bash tour2_runner.sh              (the real thing)        PREFLIGHT=1 bash tour2_runner.sh   (checks + "== resolve", then STOPS)
set -u
B=/home/pbustos/robocomp/components/active_inference; E=$B/room_concept/estimation_scripts; X=$E/crossing; MS=$E/scripts
W=$B.worktrees; I=$W/int7
LI=$W/live-bins/int7-9a1b52e
INTC=9a1b52e3; LM=$LI; LD=$LI; MAINC=$INTC; DUC=$INTC
T=$W/engine-v2/docs/superpowers/results/2026-12-04-start-sets.tsv
LIVING=/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt   # 12-09: 9 lights (was 26 grid lights; speed 0.6x -> 1.0x)
NAME=tour2; NAME2=tour2w; FIX_OBJ=three_rooms_objects_tour2; FIX_DOOR=three_rooms_doors_tour2
refuse() { echo "REFUSE: $*"; exit 2; }
(cd $LI && sha256sum --quiet -c SHA256SUMS) || refuse "int7-9a1b52e sums"
for a in controller door_concept ltsm_agent ltom_agent countable_concept chair_concept table_concept; do [ -x $LI/$a ] || refuse "no $a in $LI"; done
git -C $I cat-file -e $INTC 2>/dev/null || refuse "commit $INTC unknown"
[ "$(git -C $I rev-parse HEAD)" = "$(git -C $B rev-parse $INTC)" ] || refuse "int7 worktree is not at $INTC"
[ "$(sha256sum $T | cut -c1-16)" = da5ffc33d1d49849 ] || refuse start-set sha
(cd $X/fixtures/three_rooms_door0 && sha256sum --quiet -c SHA256SUMS) || refuse door0 sums
git -C $B diff --quiet $MAINC -- room_concept/estimation_scripts/scripts/run_crossing.sh room_concept/estimation_scripts/scripts/ltom_recall_test.sh \
    room_concept/estimation_scripts/scripts/concept_agents.sh room_concept/estimation_scripts/scripts/make_objects_fixture.sh \
    room_concept/estimation_scripts/scripts/make_warm_fixture.sh || refuse "main scripts differ from $MAINC"
pgrep -x webots-bin >/dev/null && pgrep -x robot_concept >/dev/null || refuse Webots/robot_concept down
# the world must be the LIVING one: a DEF only it has (SOFA_0) sits at a non-zero pose, and a DEF it dropped (TABLE_1) is absent (all zeros)
sofa=$(timeout 10 python3 $MS/webots_object.py get SOFA_0 2>/dev/null | awk '{print $1}'); t1=$(timeout 10 python3 $MS/webots_object.py get TABLE_1 2>/dev/null | awk '{print $1}')
[ -n "$sofa" ] && [ "$sofa" != "0.0000" ] || refuse "Webots does not have SOFA_0: the living world is not loaded"
[ "$t1" = "0.0000" ] || refuse "Webots still has TABLE_1: this is the base world, not the living one"
for d in $X/$NAME $X/${NAME}_p1 $X/$NAME2 $X/${NAME2}_p2 $X/fixtures/$FIX_OBJ $X/fixtures/$FIX_DOOR $X/tour2_pins.txt; do [ -e $d ] && refuse "$d exists"; done
pgrep -x language_agent >/dev/null && refuse "language_agent is running (it would grab the GPU before retina)"
CONCEPT_AGENTS_LIST="nightstand_concept bed_concept toilet_concept refrigerator_concept hood_concept chair_concept table_concept"
# POTTED PLANT HOOK (owner approval pending, class not installed): to add it later, append potted_plant_concept to CONCEPT_AGENTS_LIST and
# to CONCEPT_AGENTS / COUNTABLE_AGENTS below, and add its dir + a bin link to CONCEPT_DIRS and the cwt build. Left OFF.
# CONCEPT_AGENTS_LIST="$CONCEPT_AGENTS_LIST potted_plant_concept"
OV=$X/tour2_ov; rm -rf $OV
# ---- fleet overlay: controller + ltsm_agent (int7 bins; configs 9a1b52e3), door_concept (int7 bin; config + manifest from 9a1b52e3)
for a in controller ltsm_agent; do mkdir -p $OV/fleet/$a/bin $OV/fleet/$a/etc; ln -s $LD/$a $OV/fleet/$a/bin/$a; git -C $I show $INTC:$a/etc/config.toml > $OV/fleet/$a/etc/config.toml || refuse "no $a config at $INTC"; done
mkdir -p $OV/fleet/door_concept/bin $OV/fleet/common
ln -s $LD/door_concept $OV/fleet/door_concept/bin/door_concept
git -C $I show $DUC:door_concept/etc/config.toml > $OV/fleet/door_concept/config.toml || refuse "no door config at $DUC"
git -C $I archive $DUC common/concept_manifest | tar -x -C $OV/fleet || refuse "git archive $DUC manifest"
ln -s $B/door_concept/etc $OV/fleet/door_concept/etc
grep -q '^\[prior.permanence\]' $OV/fleet/common/concept_manifest/door.concept.toml || refuse "int7 manifest has no [prior.permanence]"
grep -q '^VolatilityPeriodS' $OV/fleet/door_concept/config.toml && ! grep -q '^AI2AgeNominalDtS\|^AI2ProcessStd' $OV/fleet/door_concept/config.toml || refuse "door config is not DU1's (retired keys / no VolatilityPeriodS)"
# ---- concept overlay: FROZEN git archive of int7 9a1b52e3 + the int7 binaries
CONCEPT_DIRS="countable_concept $CONCEPT_AGENTS_LIST common"
mkdir -p $OV/cwt; git -C $B archive $MAINC $CONCEPT_DIRS | tar -x -C $OV/cwt || refuse "git archive $MAINC"
mkdir -p $OV/cwt/countable_concept/bin $OV/cwt/table_concept/bin $OV/cwt/chair_concept/bin
cp $LM/countable_concept $OV/cwt/countable_concept/bin/countable_concept; cp $LM/table_concept $OV/cwt/table_concept/bin/table_concept
cp $LM/chair_concept $OV/cwt/chair_concept/bin/chair_concept
# each agent's identity counter: the main checkout's, as it is now (store3 copied them from its tree the same way)
for a in $CONCEPT_AGENTS_LIST; do f=$B/$a/etc/instance_identity.csv; [ -f $f ] && cp $f $OV/cwt/$a/etc/; done
# ltom_agent: whole dir from 9a1b52e3 + the pin; ONLY the repertory paths are rewritten to MAIN's etc (ltom_recall_test.sh grades main's repertory)
git -C $B archive $MAINC ltom_agent | tar -x -C $OV/cwt || refuse "archive ltom"
mkdir -p $OV/cwt/ltom_agent/bin; cp $LM/ltom_agent $OV/cwt/ltom_agent/bin/ltom_agent
sed -i "s#^repertory_path *= *\"etc/ltom_repertory.json\"#repertory_path  = \"$B/ltom_agent/etc/ltom_repertory.json\"#; s#^csv_path *= *\"etc/ltom_repertory.csv\"#csv_path        = \"$B/ltom_agent/etc/ltom_repertory.csv\"#" $OV/cwt/ltom_agent/etc/config.toml
[ $(grep -c "^repertory_path  = \"$B/ltom_agent/etc/ltom_repertory.json\"\|^csv_path        = \"$B/ltom_agent/etc/ltom_repertory.csv\"" $OV/cwt/ltom_agent/etc/config.toml) = 2 ] || refuse "ltom repertory path rewrite"
# ---- scripts overlay: main's, + concept_agents.sh from 9a1b52e3, + run_crossing.sh patched so WT_CWD_AGENTS run from their $WT dir
mkdir -p $OV/scripts; for f in $MS/*; do ln -s $f $OV/scripts/; done; rm $OV/scripts/concept_agents.sh $OV/scripts/run_crossing.sh
git -C $B show $MAINC:room_concept/estimation_scripts/scripts/concept_agents.sh > $OV/scripts/concept_agents.sh
python3 -I - $MS/run_crossing.sh $OV/scripts/run_crossing.sh <<'PY' || refuse "run_crossing.sh patch did not apply"
import sys
s = open(sys.argv[1]).read()
a = "  if [[ -n \"$WT\" && \" $WT_AGENTS \" == *\" $a \"* ]]; then exe=$WT/$a/bin/$a; cfg=$WT/$a/etc/config.toml; fi\n"
b = a + "  wd=$B/$a; [[ \" ${WT_CWD_AGENTS:-} \" == *\" $a \"* ]] && { wd=$WT/$a; cfg=$WT/$a/config.toml; log \"$a runs from $wd (DU1: manifest ../common)\"; }\n"
c = "(cd $B/$a && DISPLAY=:0 setsid nohup stdbuf"; d = "(cd $wd && DISPLAY=:0 setsid nohup stdbuf"
assert s.count(a) == 1 and s.count(c) == 1
open(sys.argv[2], "w").write(s.replace(a, b).replace(c, d))
PY
trap 'rm -rf $OV' EXIT
export WT=$OV/fleet WT_AGENTS="controller door_concept ltsm_agent" WT_CWD_AGENTS="door_concept" CONCEPT_WT=$OV/cwt
export CONCEPT_AGENTS="$CONCEPT_AGENTS_LIST"
export COUNTABLE_AGENTS="refrigerator_concept hood_concept chair_concept" LEGACY_AGENTS="table_concept"
START_ID=${START_ID:-D04}; IFS=$'\t' read -r _ room x y yaw legs < <(awk -F'\t' -v i=$START_ID '$1==i' $T); export START="$x $y $yaw" START_ROOM=$room
echo "== resolve"; LTOM=1 bash $OV/scripts/concept_agents.sh resolve | sed "s#$B##g"
echo "door_concept cwd: $OV/fleet/door_concept ; manifest $(ls $OV/fleet/common/concept_manifest/door.concept.toml | sed "s#$B##") ; start $START_ID ($START) $START_ROOM legs: $legs"
[ -n "${PREFLIGHT:-}" ] && { echo "PREFLIGHT ONLY: stopping before pass 1"; exit 0; }
# pins record for the post-run report
{ echo "tour2 pins $(date -Iseconds)"; echo "ALL pinned agents: int7 $INTC via $LI"; (cd $LI && cat SHA256SUMS)
  echo "concept+ltom: tree git archive $INTC; door_concept: cwd = overlay, config + manifest frozen from $INTC"
  echo "controller+ltsm: configs $INTC"
  echo "scripts: main $(git -C $B rev-parse --short HEAD) working tree; concept_agents.sh $MAINC; run_crossing.sh patched (WT_CWD_AGENTS)"
  echo "world: $LIVING $(sha256sum $LIVING | cut -c1-16)"; } > $X/tour2_pins.txt
echo "== $NAME pass 1 $(date '+%F %T') start $START_ID ($START)"
PASSES=1 bash $OV/scripts/ltom_recall_test.sh $NAME $X/fixtures/three_rooms_door0
cp -a $B/ltsm_agent/etc/ltsm_history $X/$NAME/ltsm_history_p1
grep -a "^=== \|^leg \|landing\|VOID" $X/$NAME/tour_p1.txt
grep -a -q "^=== 4/4" $X/$NAME/tour_p1.txt || { echo "PASS 1 NOT 4/4: no fixtures, no pass 2"; exit 1; }
grep -q "ltom_agent: NOT RUNNING" $X/$NAME/agents_p1.txt && { echo "PASS 1 VOID: ltom_agent was not running"; exit 1; }
n=$(python3 -I -c "import json;print(len(json.load(open('$X/$NAME/repertory_after_p1.json'))['entries']))")
[ "$n" -gt 0 ] || { echo "PASS 1 VOID: ltom stored 0 objects"; exit 1; }; echo "pass 1 stored $n objects"
echo "== fixtures $(date +%T)"
bash $MS/make_objects_fixture.sh $NAME $FIX_OBJ 2>&1 | tail -12
GEN=$(ls $X/$NAME/ltsm_history_p1/ltsm_*[0-9].json | sort | tail -1); HWM=$(cat $B/room_concept/etc/room_name_hwm.txt)
echo "rooms+doors from $GEN, door table ${NAME}_p1/door_identities.csv, hwm $HWM"
bash $MS/make_warm_fixture.sh $FIX_DOOR $GEN $X/${NAME}_p1/door_identities.csv $HWM | head -3
(cd $X/fixtures/$FIX_DOOR && sha256sum --quiet -c SHA256SUMS && echo doors-fixture sums OK)
cp $B/door_concept/etc/door_world_registration.csv $X/${NAME}_p1/ 2>/dev/null
echo "== $NAME2 pass 2 (full warm start) $(date +%T)"
LTOM_SEED=$X/fixtures/$FIX_OBJ PASSES=2 bash $OV/scripts/ltom_recall_test.sh $NAME2 $X/fixtures/$FIX_DOOR
cp $B/door_concept/etc/door_world_registration.csv $X/${NAME2}_p2/ 2>/dev/null
grep -a "^=== \|^leg \|landing\|VOID" $X/$NAME2/tour_p2.txt
for r in ${NAME}_p1 ${NAME2}_p2; do f=$X/$r/logs/controller.log; [ -f $f ] && echo "$r [CTRL] fps $(grep -a "\[CTRL\] fps" $f | sed 's/.*fps=\([0-9.]*\).*/\1/' | sort -n | awk '{a[NR]=$1} END{if(NR) print "min",a[1],"p10",a[int(NR*.1)+1],"median",a[int(NR/2)+1]}')"; done
echo "DONE $(date +%T) — now: bash $X/tour1_report.sh ${NAME}_p1 ${NAME2}_p2   (tour1_report.sh still prints tour1_pins.txt; read tour2_pins.txt)"
