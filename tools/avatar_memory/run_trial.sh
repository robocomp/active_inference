#!/bin/bash
# run_trial.sh OUT_DIR BEHAVIOUR.toml [MISSION_TEXT] : one trial with the agents already running. Writes robot.txt (true robot pose),
# belief.jsonl (what the robot believes), truth.csv (the person's true pose) and stills/ (camera, for the reviewer).
# MISSION_TEXT (e.g. $'mission "track"\n  track person_0') goes to the controller 3 s before the person starts; "stop" when they end.
# CONTROLLER_DIR = the directory the controller runs in, CAMERA=0 = no pictures.
set -u; H=$(cd "$(dirname "$0")" && pwd); O=$(readlink -f "$1"); BEH=$(readlink -f "$2"); mkdir -p "$O/stills"
A=$H/../..; MISSION=${3:-}; C=${CONTROLLER_DIR:-$A/controller}; W=${WEBOTS_SHADOW:-$A/../webots-shadow}
python3 "$A/room_concept/estimation_scripts/scripts/tp.py" get > "$O/robot.txt"
python3 "$H/record.py" "$O/belief.jsonl" > "$O/record.log" 2>&1 & REC=$!
G=${FRAME_GRAB:-$(ls "$A"/utils/frame_grab/build/frame_grab "$A"/utils/frame_grab/bin/frame_grab 2>/dev/null | head -1)}
( [ "${CAMERA:-1}" = 1 ] && [ -x "$G" ] && while kill -0 $REC 2>/dev/null; do t=$(date +%s%3N); timeout 10 "$G" zed >/dev/null 2>&1 \
    && cp /tmp/frame_grab/zed_rgb.jpg "$O/stills/$t.jpg"; done ) & STILLS=$!
# The score aligns the world with the room by the robot's pose in the FIRST recorded line: the robot must not turn before it.
for i in $(seq 100); do [ "$(cat "$O/belief.jsonl" 2>/dev/null | wc -l)" -gt 5 ] && break; sleep .1; done
[ -n "$MISSION" ] && { date +%s%3N > "$O/ordered_ms.txt"; printf '%b\n' "$MISSION" > "$C/remote_cmd.txt"; }; sleep 3
python3 "$W/worlds/avatar/behaviours/run_behaviour.py" "$BEH" --log "$O/truth.csv"; RC=$?
[ -n "$MISSION" ] && { date +%s%3N > "$O/stopped_ms.txt"; echo stop > "$C/remote_cmd.txt"; }
sleep 2; kill -TERM $REC; wait $REC; wait $STILLS 2>/dev/null
python3 "$A/room_concept/estimation_scripts/scripts/tp.py" get >> "$O/robot.txt"; cat "$O/record.log" | tail -1; exit $RC
