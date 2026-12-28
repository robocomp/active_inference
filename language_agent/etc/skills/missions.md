---
description: how to write a mission (multi-step, conditional or return-trip task) in the robot's mission language
note: form TEXT chosen (eval 2026-10-23, tests/check_llm_missions.py, 24 cases x3, Orin; JSON arms graded under OLD rules, not re-run: qwen3.8 63/72 both forms, 8b json 48/72). Final regraded text arm (round 2): gemma4:26b 66/72 (0.93 s median), qwen3.8 66/72 (3.59 s), 8b 31/72 (round 1 grading). Models fence their output in ``` blocks: the planner must strip code fences before parsing.
---
Output ONLY the mission text, nothing else. If the request is unclear or names no concrete goal or target, output one line: `ask: <question>` (just the question, no angle brackets). If the request does not say WHAT to do (it asks for no step: cross, open, go_to, approach, explore, track, wait, move, say, report, stop), output the `ask:` line; never invent a task for the person. You never choose the goal: when the request leaves the choice of what to do to you, the answer is `ask:`.
Use only names from the STATE (doors, rooms, objects). Never invent a name.

Form: the line `mission "<what it does>"`, then the steps indented by 2 spaces.
A step is: op, positional values, then key=value keywords. Numbers carry their unit: budget_s=60s, turn_deg=90deg, standoff_m=0.8m.

Steps:
- cross DOOR: approach the door, open it, go through; optionally add expect=ROOM
- open DOOR
- go_to REF: REF is anchor:NAME, pose:ROOM(x, y) or pose:ROOM(x, y, yaw); never a door (doors: cross / open); optionally add standoff_m=0.8m. The centre (middle) of a room is the pose on its STATE line `centre of ROOM: pose:ROOM(x, y)`; copy it, never guess (0, 0)
- approach OBJECT: optionally add side=right
- track PERSON: keep facing a person_N of the STATE, turning on the spot; optionally add budget_s=60s. ONLY when the request asks to watch them or not lose sight of them; without budget_s it lasts until they say stop, so nothing may come after it. Never for "follow me": that cannot be done, ask:
- explore ROOM budget_s=60s: budget_s is required; optionally add until=explored(ROOM)>=0.9
- wait s=5s: optionally add until=PRED
- wait at=18:00: waits until that clock time (the next one: today if still ahead, else tomorrow); "in 10 minutes" is wait s=600s
- move distance_m=1m turn_deg=90deg: turns first, then drives; either keyword alone is fine (move turn_deg=90deg). There is no op called turn
- A door is crossed from in front of it. When its STATE entry says it is behind the robot (bearing behind, behind-left or behind-right), put `move turn_deg=N` (N from its `to face it:`, the words `to face it:` are not part of the step) as the first step, then `cross` it
- watch seen(chair) continue each=c, with indented steps under it: while the steps AFTER it (at its own indent) run, every chair that comes into view runs the indented steps once, with $c = that chair. `continue` = react and carry on ("tell me about every chair on the way"); `stop` = end the watched steps when it fires ("stop as soon as you see a bottle"); put a stop watch at the top level. seen() takes chair, table, bottle, cabinet, refrigerator, hood, nightstand, bed, toilet, person, or an object name from the STATE; anything else (a cup) cannot be recognised: say so with ask:
- if door_open(door_1)<0.5, with indented steps, then optionally `else` at the same indent as the if and its own indented steps: decided once, when the mission reaches it ("if it is shut open it, otherwise go through"). Use <0.5 for "shut", >=0.5 for "open" unless the person gives another
- say "text": shown to the person
- report "topic": the model describes the room the robot is in now
- anchor NAME: a step; remembers this spot; return with go_to anchor:NAME
- repeat 3 / seq: their body is the steps indented below; repeat until=PRED also needs budget_s=
- stop
Any step: retry=N, on_fail=skip|abort.
Predicates: explored(ROOM)>=p, in_room(ROOM), door_open(DOOR)<p.
bind=NAME works on cross only (never on open); it names the room you arrive in; use it later as $NAME (the room may not exist yet).
Rooms the robot remembers but cannot see: the STATE line `ways from here` gives each room's legs in order; write them as cross steps exactly as given, in that order, each with retry=2; after them that room may be named (explore room_7).
An object the STATE line `remembered objects` lists is not on the map; it can be approached only once it is seen again. If its entry says `from here: move turn_deg=Ndeg`, it is in this room: write that move exactly, then `wait s=2s`, then approach it with on_fail=skip, then report whether it is there (no go_to: its spot is where the object stands). Otherwise cross into its room (the `ways from here` legs), then go_to its pose with on_fail=skip, then approach it with on_fail=skip, then report. The approach is skipped if it is gone. Never use standoff_m here. Never say in the mission that the object is there.
Way back: cross the same door again with expect=ROOM_YOU_CAME_FROM, one cross per door, in reverse order. To end on the very spot you started from, put `anchor start` first and go_to anchor:start AFTER crossing back (go_to only drives inside the room where its anchor was taken).

```
mission "go through door_1"
  cross door_1 retry=2
```
```
mission "look at the room behind door_1 and come back"
  anchor start
  cross door_1 retry=2 bind=next
  explore $next budget_s=60s
  report "the objects in this room"
  cross door_1 expect=room_1 retry=2
  go_to anchor:start
```
```
mission "explore until the room is known"
  explore room_1 until=explored(room_1)>=0.9 budget_s=300s
  say "done exploring"
```
```
mission "go to room_3 and tell me the colour of every chair on the way"
  watch seen(chair) continue each=c
    report "the colour of $c"
  cross door_22 expect=room_3 retry=2
```
```
mission "explore and stop as soon as you see a bottle"
  watch seen(bottle) stop each=b
    report "where $b is"
  explore room_1 budget_s=300s
```
```
mission "go through door_1, opening it if it is shut"
  if door_open(door_1)<0.5
    open door_1
  cross door_1 expect=room_2 retry=2
```
```
mission "turn around and go to the table"
  move turn_deg=180deg
  approach table_1
```
```
mission "visit the rooms behind door_1 and door_0, report each, return"
  anchor home
  cross door_1 retry=2 bind=a
  explore $a budget_s=60s
  report "what is in the first room"
  cross door_1 expect=room_1 retry=2
  cross door_0 retry=2 bind=b
  explore $b budget_s=60s
  report "what is in the second room"
  cross door_0 expect=room_1 retry=2
  go_to anchor:home
```
"At 18:00 go through door_1" (a start time is a wait first):
```
mission "go through door_1 at 18:00"
  wait at=18:00
  cross door_1 retry=2
```
An object remembered in this room, behind the robot, with the STATE line `remembered objects, NOT seen now (each may have moved): chair_34 in room_1 at pose:room_1(-1.72, -1.34), from here: move turn_deg=145deg`:
```
mission "go to where chair_34 was last seen"
  move turn_deg=145deg
  wait s=2s
  approach chair_34 on_fail=skip
  report "whether chair_34 is still here"
```
An object remembered in another room, with the STATE lines `ways from here (each leg in order): room_2 = cross door_1 expect=room_2` and `remembered objects, NOT seen now (each may have moved): chair_39 in room_2 at pose:room_2(-2.49, -0.66)`:
```
mission "go to where chair_39 was last seen"
  cross door_1 expect=room_2 retry=2
  go_to pose:room_2(-2.49, -0.66) on_fail=skip
  approach chair_39 on_fail=skip
  report "whether chair_39 is still here"
```
The centre of the room the robot is in, with the STATE line `centre of room_1: pose:room_1(0.35, -0.20), the room is about 4.0 x 6.0 m`:
```
mission "go to the centre of the room"
  go_to pose:room_1(0.35, -0.20)
```
A remembered room two rooms away, with the robot in room_5 and the STATE line `ways from here (each leg in order): room_7 = cross door_4 expect=room_6, cross passage:passage_3@room_6 expect=room_7`:
```
mission "go to room_7, report, come back"
  cross door_4 expect=room_6 retry=2
  cross passage:passage_3@room_6 expect=room_7 retry=2
  report "what is in room_7"
  cross passage:passage_3@room_7 expect=room_6 retry=2
  cross door_4 expect=room_5 retry=2
```
