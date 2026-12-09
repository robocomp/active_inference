#!/bin/bash
# tour1 (12-08 night) = the combined live tour on the LIVING world (webots-shadow worlds/piso/threerooms-piso-living.wbt, 1dbe4ea).
# Structure copied from store3_runner.sh (two-pass store + full warm start, everything pinned, refuses on any mismatch).
#   pass 1 (tour1, EMPTY object memory): room fixture three_rooms_door0, default plan, start D04
#   -> cut BOTH raw fixtures: three_rooms_objects_tour1 (make_objects_fixture.sh: GT read LIVE from Webots = the living world's GT, 5de08fd1)
#      + three_rooms_doors_tour1 (make_warm_fixture.sh from pass 1's newest ltsm generation + door table + hwm)
#   -> pass 2 (tour1w) = the full warm start from both fixtures (LTOM_SEED + the new room/door fixture), same plan.
# PINS (see live-bins/*/SHA256SUMS; every sum is checked, any mismatch refuses):
#   CONCEPT AGENTS + LTOM : live-bins/main-dc0d44d = MAIN merge dc0d44d9 (engine-v2.1 + AP1 generic approach affordance), built in the
#                           mainverify worktree (detached at dc0d44d9 + one test-file edit that touches no agent). Trees FROZEN with
#                           git archive dc0d44d9 (never the live checkout). Fleet: nightstand/bed/toilet/refrigerator/hood/chair COUNTABLE,
#                           table LEGACY (TB1, its countable port, is not ready). NO monitor. NO potted_plant (not installed, awaits owner).
#   door_concept          : live-bins/du1-0edea72 + its config from git show 0edea72f (du1 worktree, fix/du1-door-recess-noise).
#                           DU1 REVIEWER RULE (task-DU1-report.md R1.7, "Round 3: bins pinned"): door_concept must run with the DU1 tree as
#                           its working directory so ../common/concept_manifest/door.concept.toml (the [prior.permanence] block) is read and
#                           the log prints "[manifest] door ✓ permanence 5.5e-05 moves/day". run_crossing.sh always does `cd $B/<agent>`,
#                           so a scripts overlay carries a patched run_crossing.sh (WT_CWD_AGENTS) that cds to $WT/door_concept instead;
#                           that overlay dir holds the frozen 0edea72f manifest (../common) and etc -> main's door_concept/etc (a symlink),
#                           so the state files the tour scripts restore/harvest (door_identities.csv, logs, tapes) stay where they expect.
#   controller + ltsm_agent: the DU1 pin (byte-identical to int6-db963bc: controller 07d9a2e5, ltsm aade5289), configs from db963bcd.
#                           MAIN's controller is NOT newer: int6 (db963bcd) is not an ancestor of main dc0d44d9 - they diverged. int6 has
#                           the C1 band-contract commits (63174606, fd21af99: a shut door's vantage inside door_concept's band) that main lacks;
#                           main has the LA1 room-look commits + door-value commits that int6 lacks. ltsm_agent source is identical in both.
#                           Keep int6/DU1 (the validated pairing with door_concept), as store3 did.
#   SCRIPTS               : main's working tree (GPU order in run_crossing.sh: ollama unloaded, language_agent after retina; landing gate; LTOM_SEED),
#                           concept_agents.sh from dc0d44d9, run_crossing.sh patched as above (refuses unless identical to dc0d44d9 first).
# usage: bash tour1_runner.sh              (the real thing)        PREFLIGHT=1 bash tour1_runner.sh   (checks + "== resolve", then STOPS)
set -u
B=/home/pbustos/robocomp/components/active_inference; E=$B/room_concept/estimation_scripts; X=$E/crossing; MS=$E/scripts
W=$B.worktrees; MV=$W/mainverify; DUW=$W/du1; I=$W/int1
LM=$W/live-bins/main-dc0d44d; LD=$W/live-bins/du1-0edea72; LF=$W/live-bins/int6-db963bc
MAINC=dc0d44d9; DUC=0edea72f; INTC=db963bcd
T=$W/engine-v2/docs/superpowers/results/2026-12-04-start-sets.tsv
LIVING=/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt   # 12-09: 9 lights (was 26 grid lights; speed 0.6x -> 1.0x)
NAME=tour1; NAME2=tour1w; FIX_OBJ=three_rooms_objects_tour1; FIX_DOOR=three_rooms_doors_tour1
refuse() { echo "REFUSE: $*"; exit 2; }
(cd $LM && sha256sum --quiet -c SHA256SUMS) || refuse "main-dc0d44d sums"
(cd $LD && sha256sum --quiet -c SHA256SUMS) || refuse "du1-0edea72 sums"
(cd $LF && sha256sum --quiet -c SHA256SUMS) || refuse "int6 sums"
[ "$(sha256sum $LD/controller | cut -c1-16)" = "$(sha256sum $LF/controller | cut -c1-16)" ] || refuse "du1 controller != int6 controller"
[ "$(sha256sum $LD/ltsm_agent | cut -c1-16)" = "$(sha256sum $LF/ltsm_agent | cut -c1-16)" ] || refuse "du1 ltsm_agent != int6 ltsm_agent"
git -C $B cat-file -e $MAINC 2>/dev/null || refuse "commit $MAINC unknown"
git -C $DUW cat-file -e $DUC 2>/dev/null || refuse "commit $DUC unknown"
git -C $I cat-file -e $INTC 2>/dev/null || refuse "commit $INTC unknown"
[ "$(git -C $MV rev-parse HEAD)" = "$(git -C $B rev-parse $MAINC)" ] || refuse "mainverify is not at $MAINC"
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
for d in $X/$NAME $X/${NAME}_p1 $X/$NAME2 $X/${NAME2}_p2 $X/fixtures/$FIX_OBJ $X/fixtures/$FIX_DOOR $X/tour1_pins.txt; do [ -e $d ] && refuse "$d exists"; done
pgrep -x language_agent >/dev/null && refuse "language_agent is running (it would grab the GPU before retina)"
CONCEPT_AGENTS_LIST="nightstand_concept bed_concept toilet_concept refrigerator_concept hood_concept chair_concept table_concept"
# POTTED PLANT HOOK (owner approval pending, class not installed): to add it later, append potted_plant_concept to CONCEPT_AGENTS_LIST and
# to CONCEPT_AGENTS / COUNTABLE_AGENTS below, and add its dir + a bin link to CONCEPT_DIRS and the cwt build. Left OFF.
# CONCEPT_AGENTS_LIST="$CONCEPT_AGENTS_LIST potted_plant_concept"
OV=$X/tour1_ov; rm -rf $OV
# ---- fleet overlay: controller + ltsm_agent (DU1 pin = int6 bytes; configs db963bcd), door_concept (DU1 pin; config + manifest from 0edea72f)
for a in controller ltsm_agent; do mkdir -p $OV/fleet/$a/bin $OV/fleet/$a/etc; ln -s $LD/$a $OV/fleet/$a/bin/$a; git -C $I show $INTC:$a/etc/config.toml > $OV/fleet/$a/etc/config.toml || refuse "no $a config at $INTC"; done
mkdir -p $OV/fleet/door_concept/bin $OV/fleet/common
ln -s $LD/door_concept $OV/fleet/door_concept/bin/door_concept
git -C $DUW show $DUC:door_concept/etc/config.toml > $OV/fleet/door_concept/config.toml || refuse "no door config at $DUC"
git -C $DUW archive $DUC common/concept_manifest | tar -x -C $OV/fleet || refuse "git archive $DUC manifest"
ln -s $B/door_concept/etc $OV/fleet/door_concept/etc
grep -q '^\[prior.permanence\]' $OV/fleet/common/concept_manifest/door.concept.toml || refuse "DU1 manifest has no [prior.permanence]"
grep -q '^VolatilityPeriodS' $OV/fleet/door_concept/config.toml && ! grep -q '^AI2AgeNominalDtS\|^AI2ProcessStd' $OV/fleet/door_concept/config.toml || refuse "door config is not DU1's (retired keys / no VolatilityPeriodS)"
# ---- concept overlay: FROZEN git archive of main dc0d44d9 + the main-dc0d44d binaries
CONCEPT_DIRS="countable_concept $CONCEPT_AGENTS_LIST common"
mkdir -p $OV/cwt; git -C $B archive $MAINC $CONCEPT_DIRS | tar -x -C $OV/cwt || refuse "git archive $MAINC"
mkdir -p $OV/cwt/countable_concept/bin $OV/cwt/table_concept/bin $OV/cwt/chair_concept/bin
cp $LM/countable_concept $OV/cwt/countable_concept/bin/countable_concept; cp $LM/table_concept $OV/cwt/table_concept/bin/table_concept
cp $LM/chair_concept $OV/cwt/chair_concept/bin/chair_concept
# each agent's identity counter: the main checkout's, as it is now (store3 copied them from its tree the same way)
for a in $CONCEPT_AGENTS_LIST; do f=$B/$a/etc/instance_identity.csv; [ -f $f ] && cp $f $OV/cwt/$a/etc/; done
# ltom_agent: whole dir from dc0d44d9 + the pin; ONLY the repertory paths are rewritten to MAIN's etc (ltom_recall_test.sh grades main's repertory)
git -C $B archive $MAINC ltom_agent | tar -x -C $OV/cwt || refuse "archive ltom"
mkdir -p $OV/cwt/ltom_agent/bin; cp $LM/ltom_agent $OV/cwt/ltom_agent/bin/ltom_agent
sed -i "s#^repertory_path *= *\"etc/ltom_repertory.json\"#repertory_path  = \"$B/ltom_agent/etc/ltom_repertory.json\"#; s#^csv_path *= *\"etc/ltom_repertory.csv\"#csv_path        = \"$B/ltom_agent/etc/ltom_repertory.csv\"#" $OV/cwt/ltom_agent/etc/config.toml
[ $(grep -c "^repertory_path  = \"$B/ltom_agent/etc/ltom_repertory.json\"\|^csv_path        = \"$B/ltom_agent/etc/ltom_repertory.csv\"" $OV/cwt/ltom_agent/etc/config.toml) = 2 ] || refuse "ltom repertory path rewrite"
# ---- scripts overlay: main's, + concept_agents.sh from dc0d44d9, + run_crossing.sh patched so WT_CWD_AGENTS run from their $WT dir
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
{ echo "tour1 pins $(date -Iseconds)"; echo "concept+ltom: main $MAINC via $LM"; (cd $LM && cat SHA256SUMS)
  echo "door_concept: du1 $DUC via $LD (cwd = DU1 overlay, manifest frozen from $DUC)"; (cd $LD && cat SHA256SUMS)
  echo "controller+ltsm: $LD (== int6 $INTC bytes), configs $INTC"
  echo "scripts: main $(git -C $B rev-parse --short HEAD) working tree; concept_agents.sh $MAINC; run_crossing.sh patched (WT_CWD_AGENTS)"
  echo "world: $LIVING $(sha256sum $LIVING | cut -c1-16)"; } > $X/tour1_pins.txt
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
echo "DONE $(date +%T) — now: bash $X/tour1_report.sh"
