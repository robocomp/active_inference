#!/bin/bash
# tour2c = tour2 pass 2 (tour2w) pins/overlay/fixtures/D04 start, but HOLD=1 CHAT=1: fleet + language_agent up, robot parked. Stop: touch crossing/tour2c_p2/stop
set -u
B=/home/pbustos/robocomp/components/active_inference; E=$B/room_concept/estimation_scripts; X=$E/crossing; MS=$E/scripts
W=$B.worktrees; I=$W/int7
LI=$W/live-bins/int7-9a1b52e
INTC=9a1b52e3; LM=$LI; LD=$LI; MAINC=$INTC; DUC=$INTC
T=$W/engine-v2/docs/superpowers/results/2026-12-04-start-sets.tsv
LIVING=/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt   # 12-09: 9 lights (was 26 grid lights; speed 0.6x -> 1.0x)
NAME=tour2c; NAME2=tour2c; FIX_OBJ=three_rooms_objects_tour2; FIX_DOOR=three_rooms_doors_tour2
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
for d in $X/$NAME $X/${NAME}_p2; do [ -e $d ] && refuse "$d exists"; done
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
echo "== $NAME HOLD+CHAT $(date +%T) start $START_ID ($START) $START_ROOM"
HOLD=1 CHAT=1 LTOM_SEED=$X/fixtures/$FIX_OBJ PASSES=2 bash $OV/scripts/ltom_recall_test.sh $NAME $X/fixtures/$FIX_DOOR
echo "EXIT $? $(date +%T)"
