#!/bin/bash
# Door-crossing test (plan 2026-10-11, Phases 0-1): estimate room 1 from a start pose, then hand over for a joystick
# crossing; the fleet keeps running until `run_crossing.sh <dir> stop`.
# usage: run_crossing.sh <out_dir> [x y theta]        (world: tworooms-piso-door1open.wbt loaded in Webots)
#        NORUN=1 run_crossing.sh <out_dir> x y theta  (teleport, controller left STOPPED)
#        run_crossing.sh <out_dir> here                (no teleport, controller left STOPPED: the robot stays put)
#        run_crossing.sh <out_dir> run|stop|collect   (controller run / controller stop / copy logs + stop the fleet)
#        CHAT=1 run_crossing.sh ...                    (also start/stop language_agent, the robot chat window; pass CHAT=1
#                                                        to `collect` too so it is stopped — SIGTERM only, never -9)
S=$(dirname "$(readlink -f "$0")"); B=/home/pbustos/robocomp/components/active_inference; R=$B/room_concept
OUT=$(readlink -f "${1:?usage: run_crossing.sh <out_dir> [x y theta | run | stop | collect]}"); mkdir -p $OUT/logs
FLEET=${FLEET:-"retina room_concept residual_concept controller door_concept ltsm_agent"}   # override: FLEET="..." run_crossing.sh ...
[[ -n "$CHAT" ]] && FLEET="$FLEET language_agent"
log(){ echo "$(date +%T) $*" | tee -a $OUT/crossing.log; }
stop_fleet(){ pkill -TERM -x door_concept; pkill -TERM -x controller; pkill -TERM -x residual_concep; pkill -TERM -x room_concept; pkill -TERM -x retina; pkill -TERM -x ltsm_agent
  # the object agents (table, chair, …) are NOT the tour's: run_objects.sh starts and stops them (user 2026-11-01)
  [[ -n "$CHAT" ]] && pkill -TERM -x language_agent
  for i in $(seq 1 30); do sleep 1
    pgrep -x room_concept >/dev/null || pgrep -x controller >/dev/null || pgrep -x residual_concep >/dev/null \
      || pgrep -x door_concept >/dev/null || pgrep -x retina >/dev/null \
      || { [[ -n "$CHAT" ]] && pgrep -x language_agent >/dev/null; } || return 0; done
  log "WARN fleet did not stop in 30 s"; }
collect(){
  cp $R/tmp/reloc_doorway.csv $R/tmp/reloc_doorway_points.csv $R/tmp/proto_room.csv $R/tmp/door_filter.csv $R/tmp/promotion_select.csv $R/tmp/map_layout.csv $R/tmp/layout_refine.csv \
     $R/tmp/slam_shadow.csv $R/tmp/refine_input.bin $OUT/ 2>/dev/null
  cp $R/tmp/sdf_localizer/gt_error.csv $OUT/ 2>/dev/null
  cp $(ls -t $R/etc/scan_tape_*.bin 2>/dev/null | head -1) $OUT/ 2>/dev/null   # the relocaliser's scan tape (see room_concept/src/scan_tape.h)
  [[ -d $R/tmp/snapshots ]] && cp -r $R/tmp/snapshots $OUT/
  cp $(ls -t $R/tmp/agent_events_*.jsonl | head -1) $OUT/events.jsonl 2>/dev/null
  cp $B/door_concept/etc/door_events.csv $B/door_concept/etc/door_existence_log.csv $B/door_concept/etc/ai2_log.csv $B/door_concept/etc/ai2_log_phi.csv $B/door_concept/etc/anchor_log.csv $B/door_concept/etc/anchor_frames.bin $OUT/ 2>/dev/null
  # the object agents' per-update track logs (common/track_log; <agent>/etc/track_log.csv, key Concept.TrackLogPath), from the tree each ran in
  for d in $B/*_concept; do a=$(basename $d); t=$d/etc/track_log.csv; [[ -n "$WT" && -f $WT/$a/etc/track_log.csv ]] && t=$WT/$a/etc/track_log.csv
    [[ -s $t && $t -nt $OUT/teleport.txt ]] && cp $t $OUT/track_log_$a.csv; done
  find $B/layouts/learnt -maxdepth 1 -name '*.svg' -newer $OUT/teleport.txt -exec cp -p {} $OUT/ \;   # every SVG THIS run wrote: teleport.txt is touched just before the fleet starts
}
# door_concept's DoorCore tapes (DoorConcept.RecordInputs / DecisionLog): copied AFTER the fleet stops, so the SIGTERM
# path has flushed and closed them. The glob takes this run's files only (rotated runs end in .<stamp>, not .bin).
collect_tapes(){
  # Only a tape THIS run wrote (newer than teleport.txt, touched just before the fleet starts), from the tree door_concept
  # ran in ($WT when set, else $B). With recording off no tape is written, and a stale one left from an earlier run was
  # copied into every run before (2 GB each, 57 copies filled the disk on 11-16).
  local d=$B/door_concept/etc; [[ -n "$WT" ]] && d=$WT/door_concept/etc
  for f in $d/door_inputs*.bin $d/door_decisions*.bin; do
    [[ -f $f && $f -nt $OUT/teleport.txt ]] && cp $f $OUT/ && log "tape $(basename $f): $(stat -c %s $f) bytes"
  done
  return 0   # a missing tape (recording off) is not a failure
}
case "$2" in
  run)     echo run  > $B/controller/remote_cmd.txt; log "controller RUN"; exit 0;;
  stop)    echo stop > $B/controller/remote_cmd.txt; log "controller STOP"; exit 0;;
  collect) echo stop > $B/controller/remote_cmd.txt; collect; stop_fleet; collect_tapes; log "collected + fleet stopped"; exit 0;;
esac
stop_fleet
if [[ "$2" == "here" ]]; then
  python3 $S/tp.py get >> $OUT/teleport.txt 2>&1; log "start HERE (no teleport): $(tail -1 $OUT/teleport.txt)"
else
  x=${2:--5.187}; y=${3:-8.441}; th=${4:-2.496}   # apartment start 1: the one nearest DOOR_1
  # Re-teleport while the landed yaw is off the requested one (try72: a robot still wedged from the previous run
  # landed at yaw -0.64 instead of 0, faced away from the door, and the door was never born).
  for k in 1 2 3; do
    python3 $S/tp.py set $x $y $th >> $OUT/teleport.txt 2>&1; sleep 4
    python3 $S/tp.py get >> $OUT/teleport.txt 2>&1
    yaw=$(tail -1 $OUT/teleport.txt | awk '{for(i=1;i<=NF;i++) if($i=="yaw") print $(i+1)}')
    python3 -c "import math,sys; d=abs(math.remainder(float('$yaw')-float('$th'),2*math.pi)); sys.exit(0 if d<0.1 else 1)" 2>/dev/null && break
  done
  log "start ($x,$y,$th) landed: $(tail -1 $OUT/teleport.txt)"
fi
rm -rf $R/tmp/snapshots; rm -f $R/tmp/refine_input.bin $R/tmp/promotion_select.csv $R/tmp/proto_room.csv $R/tmp/map_layout.csv \
      $R/tmp/layout_refine.csv $R/tmp/door_filter.csv
# WT=<worktree> WT_AGENTS="controller door_concept ...": run those agents' binaries (and config) from a worktree,
# still from the main agent directory so data files and controller/remote_cmd.txt stay where the scripts expect them.
# GPU ORDER (owner 2026-12-08): retina's YOLO/semantic models must claim the shared 16 GB GPU BEFORE any ollama model
# (gemma4:26b alone is 18 GB). Loaded first, ollama leaves retina "CUDA failure 2: out of memory" and the robot blind
# (pf2diag_01, 12-08 17:35). Loaded after retina, ollama fits what is left on the GPU and runs the rest on the CPU.
# So: unload every ollama model before the fleet, and start language_agent only once retina has loaded its models.
if command -v ollama >/dev/null; then
  for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do ollama stop "$m" 2>/dev/null && log "GPU order: unloaded ollama model $m before the fleet"; done
fi
retina_models_up(){ grep -a -c -E "\] Loaded: models/|\] disabled — failed to load model" $OUT/logs/retina.log 2>/dev/null; }
for a in $FLEET; do
  if [[ $a == language_agent && " $FLEET " == *" retina "* ]]; then
    for i in $(seq 1 60); do (( $(retina_models_up) >= 2 )) && break; sleep 2; done
    grep -a -q "disabled — failed to load model" $OUT/logs/retina.log && log "WARN GPU order: retina could NOT load a model (see retina.log)"
    log "GPU order: retina models settled ($(retina_models_up) load lines) — starting language_agent"
  fi
  exe=bin/$a; cfg=etc/config.toml
  if [[ -n "$WT" && " $WT_AGENTS " == *" $a "* ]]; then exe=$WT/$a/bin/$a; cfg=$WT/$a/etc/config.toml; fi
  # stdbuf -oL: LINE-buffered logs (2026-11-01, warm17: stdout to a file is block-buffered, so "[mission] … failed" reached
  # controller.log ~10 s late and the tour — which reads the log to learn a leg has ended — left the robot idle that long)
  (cd $B/$a && DISPLAY=:0 setsid nohup stdbuf -oL -eL $exe $cfg > $OUT/logs/$a.log 2>&1 < /dev/null &) ; sleep 4
done
if [[ "$2" == "here" || -n "$NORUN" ]]; then log "fleet up: $FLEET; controller left STOPPED"
else sleep 6; echo run > $B/controller/remote_cmd.txt; log "fleet up: $FLEET; controller RUN"; fi
