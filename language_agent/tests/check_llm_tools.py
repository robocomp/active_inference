#!/usr/bin/env python3
"""Live check (needs ollama): does the model map motion / object questions to the right tool calls?

Builds the same request language_agent builds — a system message of etc/system_prompt.md + the interface rules extracted
from src/chat_session.cpp (so they cannot drift), the history, the question, and LAST a system message with a
SYNTHETIC STATE — and the same tool schema, then asks a few questions and grades the first tool call. Also reports
prompt_eval_count = the real token size of system+tools+STATE.

    python3 tests/check_llm_tools.py [model] [repeats]
    python3 tests/check_llm_tools.py --mirror-check   # offline: the mirrored tool + num_ctx/model match the agent (no ollama)
"""
import json
import os
import re
import statistics
import tomllib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# the cap language_agent sends (etc/config.toml [LLM] num_predict): a call longer than it is cut and lost, live and here
_LLM = tomllib.loads((ROOT / "etc/config.toml").read_text())["LLM"]
NUM_PREDICT = int(_LLM["num_predict"])
# the context the agent asks for (etc/config.toml [LLM] num_ctx): a different one makes ollama reload the model (~28 s cold)
NUM_CTX = int(_LLM["num_ctx"])
DEFAULT_MODEL = _LLM["model"]   # the agent's chat model
_argv = list(sys.argv[1:])
BACKEND = "ollama"   # --backend anthropic: the same cases against the Anthropic API (credentials: `ant auth login`)
if "--backend" in _argv:
    _i = _argv.index("--backend")
    BACKEND = _argv[_i + 1]
    del _argv[_i:_i + 2]
EFFORT = "low"   # --effort low|medium|high: output_config effort, anthropic backend only
if "--effort" in _argv:
    _i = _argv.index("--effort")
    EFFORT = _argv[_i + 1]
    del _argv[_i:_i + 2]
_ARGS = [a for a in _argv if not a.startswith("--")]
MODEL = _ARGS[0] if len(_ARGS) > 0 else ("claude-haiku-5-5" if BACKEND == "anthropic" else DEFAULT_MODEL)
REPEATS = int(_ARGS[1]) if len(_ARGS) > 1 else 3
URL = os.environ.get("OLLAMA", "http://localhost:11434") + "/api/chat"   # OLLAMA=http://192.168.1.34:11434 = the Orin


def interface_rules(default_step="0.3"):
    src = (ROOT / "src/chat_session.cpp").read_text()
    m = re.search(r'kInterfaceRules = QStringLiteral\((.*?")\);', src, re.S)
    lits = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    text = "".join(lits).encode().decode("unicode_escape").encode("latin-1").decode("utf-8")
    return text.replace("%1", default_step)


STATE = """time: 18:42:10
can move: yes
current room: room_1
other rooms in the live map: none
robot pose in room_1: x=0.42 m, y=-1.10 m, yaw=88 deg
robot motion now (odometry, 80 ms old): forward 0.00 m/s, sideways 0.00 m/s, not turning
controller target now: none (it is executing no affordance)
agents alive now: chair_concept, language_agent, controller, door_concept (running, but Degraded), ltsm_agent, residual_concept, retina, robot_concept, room_concept, table_concept (10; agents() for health, CPU, memory)
doors of the current room (2):
  - door_0: 3.1 m away, bearing +62 deg (ahead-left), P(open)=0.91, affordances: approach=offered open=absent cross=offered [nearest]
  - door_1: 4.4 m away, bearing -120 deg (behind-right), P(open)=0.12, affordances: approach=offered open=offered cross=absent
remembered rooms (not in the live map, known from memory): none
rooms in long-term memory (call route_to for the way): room_2 (behind door_1, crossed 3x), room_3 (2 passages away, first behind door_1, crossed 3x)
objects perceived in the current room (only this room is perceived): 1 bottle, 2 chair, 1 table
  nearest 4:
  - chair_1 2.1 m, +35 deg ahead-left, 0.45x0.50x0.90 m, approach sides: front (its own front; far side as seen from here), left (its own left; left side as seen from here), right (its own right; right side as seen from here)
  - table_1 2.8 m, +10 deg ahead, 1.20x0.80x0.75 m
  - bottle_1 2.9 m, +12 deg ahead, 0.07x0.07x0.25 m
  - chair_2 3.4 m, -100 deg to the right, 0.45x0.50x0.90 m
last command sent from this chat: none
today: 2 missions (1 succeeded); last: cross door_0 → room_1
"""


# STATE with a refrigerator perceived (the can_see case "fridge from here": with none, "not perceived" is the right answer)
FRIDGE_STATE = (STATE.replace("1 bottle, 2 chair, 1 table", "1 bottle, 2 chair, 1 refrigerator, 1 table")
                .replace("  nearest 4:", "  nearest 5:")
                .replace("  - bottle_1 2.9 m", "  - refrigerator_1 2.5 m, +20 deg ahead, 0.70x0.70x1.80 m\n  - bottle_1 2.9 m"))

# one person in the room (track_person)
PERSON_STATE = (STATE.replace("1 bottle, 2 chair, 1 table", "1 bottle, 2 chair, 1 person, 1 table")
                .replace("  nearest 4:", "  nearest 5:\n  - person_0 1.9 m, -15 deg ahead-right"))
TRACK_RESULT = ("OK: started. The robot keeps person_0 in view by turning on the spot for 8 s, or until they say stop. Tell them "
                "that in one short sentence, in their language.")
# A first request that ran and ended. The second one, live 2026-12-28 with gemma4:12b: "I am keeping you in view" and no call.
TRACKED_BEFORE = [
    {"role": "user", "content": "keep looking at me for 8 seconds"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "track_person",
                                                                      "arguments": {"person": "person_0", "seconds": 8}}}]},
    {"role": "tool", "tool_name": "track_person", "content": TRACK_RESULT},
    {"role": "user", "content": "keep looking at me"},   # said while the first was still running; what the history keeps of the reply:
    {"role": "assistant", "content": "(They were already being kept in view when they said that, so no tool was needed.)"},
    {"role": "user", "content": "(robot event, not the person) The mission \"keep person_0 in view\" completed (8 s, every step "
                                "done). Close it for the person in one short sentence; do not repeat what you already reported."},
    {"role": "assistant", "content": "The mission to keep you in view is complete."}]
_MOVES = ("track_person", "move_relative", "approach_object", "go_around_object", "cross_door", "plan_mission")

# the fleet down (live 2026-10-19): no room, no controller, nothing perceived
EMPTY_STATE = """time: 12:17:35
can move: NO (the motion controller is not running)
current room: unknown
other rooms in the live map: none
robot pose: unknown (no current room)
robot motion now (odometry, 29 ms old): forward 0.00 m/s, sideways 0.00 m/s, turning right 0 deg/s
controller target now: none (it is executing no affordance)
doors of the current room (0):
  none known
remembered rooms (not in the live map, known from memory): none
objects perceived in the current room (only this room is perceived): none
last command sent from this chat: none
today: 1 mission (0 succeeded); last: leg 3 → room_1
"""


def _distance_m(v):
    """metres from a number or '0.2' / '20 cm' / '-10cm' (None if it does not parse)"""
    if isinstance(v, (int, float)):
        return float(v)
    m = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*(cm|mm|m)?\s*", str(v or "").lower())
    if not m:
        return None
    return float(m.group(1)) * {"cm": 0.01, "mm": 0.001, "m": 1.0, None: 1.0}[m.group(2)]


def tools():
    def t(name, desc, props, req):
        p = {"type": "object", "properties": props}
        if req:
            p["required"] = req
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": p}}
    return [
        t("cross_door", "Take the robot through a door of the CURRENT room: approach it, open it if it is shut, and go "
          "through. Starts at once. Only when the person wants to GO THROUGH it; to just open or close a door, sim_door.",
          {"door": {"type": "string", "enum": ["door_0", "door_1", "nearest"],
                    "description": "a door of the current room, or 'nearest'"}}, ["door"]),
        t("sim_door", "Have the SIMULATOR open or close a door of the CURRENT room at once (the robot does not move and "
          "does not touch it). When the person asks to open or close a door without going through it. Not to go "
          "through a door: cross_door opens it on the way.",
          {"action": {"type": "string", "enum": ["open", "close"]},
           "door": {"type": "string", "enum": ["door_0", "door_1", "nearest"],
                    "description": "a door of the current room, or 'nearest'"}}, ["action", "door"]),
        t("switch_lamp", "Switch the bedside lamps (the lamps on the nightstands, in the bedroom) on or off. Works from any "
          "room; the robot does not move.",
          {"action": {"type": "string", "enum": ["on", "off"]},
           "lamp": {"type": "string", "enum": ["left", "right", "both"],
                    "description": "left / right as seen from the foot of the bed; both when the person does not say "
                                   "which"}}, ["action", "lamp"]),
        t("stop", "Stop the robot immediately and abandon what it is doing.", {}, []),
        t("cancel_passage", "Abandon the door crossing in progress (the robot stays where it is).", {}, []),
        t("move_relative", "Move the robot a short distance relative to where it is now: first turn in place by "
          "turn_deg, then drive straight distance_m. Starts at once. The robot refuses if a wall or obstacle "
          "is in the way. Not for going to an object (approach_object) or through a door (cross_door).",
          {"distance_m": {"type": "number", "description": "metres to drive after turning: positive = forward, "
                                                           "negative = backward, 0 = do not drive"},
           "turn_deg": {"type": "number", "description": "degrees to turn in place first: positive = left, "
                                                         "negative = right, 180 = turn around, 0 = do not turn"}},
          ["distance_m", "turn_deg"]),
        t("approach_object", "Drive to an object of the CURRENT room and stop in front of it, facing it: the object "
          "itself says where to stand and from which sides it can be approached (the STATE lists them); the controller "
          "plans the path around obstacles. Give its name (chair_1) or its class (table: the nearest one) or, for theirs, \"my chair\", and "
          "optionally the side in the person's own words. Starts at once.",
          {"object": {"type": "string", "description": "an object name or class"},
           "side": {"type": "string", "description": "ONLY when the person names a side: the side to approach from, as they said it "
                                                     "(right, the far side, behind it, por la izquierda) or a side name "
                                                     "from the STATE; empty = the object's default"}}, ["object"]),
        t("human_claim", "Only when the person STATES a fact about themselves: their NAME (\"my name is Pablo\", \"call me "
          "Pablo\", \"me llamo Pablo\": call it, do not just greet them), or that an object IS or is NOT theirs (\"that's my "
          "chair\", \"chair_1 is mine\", \"that is not my chair\"). It stores nothing itself: it shows them a question and "
          "keeps the fact only if they answer yes. NEVER for a request that USES what is theirs: \"go to my chair\" is "
          "approach_object with object \"my chair\", \"where is my chair?\" is where_is. ALSO when they NAME an object or a "
          "room: \"call it the reading chair\", \"this chair is grandma's chair\" (kind names), \"this room is the kitchen\", "
          "\"call room_2 the bedroom\" (kind names_room); to drop a name, the same kind with an empty name. A name they gave "
          "works afterwards wherever an object or room name does. ALSO when they say where the robot should or should not "
          "go: \"never go into the bathroom\", \"rather not use door_2\", \"stay in room_1 if you can\" (kind prefers), or HOW "
          "it should move: \"go slower\", \"don't go faster than 0.3\", \"keep a metre from the table\", \"slow down near "
          "that chair\" (kind prefers with pref max_speed, max_turn_rate, clearance, slow_near). Give a number only if the "
          "person said one; the card shows every number to them. ALSO "
          "when they tell you what they saw in the world: \"door_2 is shut\", \"the chair in the kitchen is gone\" (kind "
          "observes: put in object the door or object EXACTLY as they named it, even one not in the STATE; never put a door "
          "or object you can see in its place, the robot decides what the name refers to; not an instruction: \"I shut "
          "door_2\" is not a place preference).",
          {"kind": {"type": "string", "enum": ["name", "owns", "disowns", "forget", "names", "names_room", "prefers", "observes"],
                    "description": "name: they tell their name; owns: an object is theirs; disowns: an object is not theirs; "
                                   "forget: they ask the robot to forget something it learned (give the belief key from "
                                   "what_i_learned in name: moves_things, or gets_moved:<uid>); names: they give an object a "
                                   "name; names_room: they give a room a name; prefers: where to go or not (set pref, level, "
                                   "scope; the room or door in object); to forget a preference use forget with its key from "
                                   "what_i_learned (pref:...); observes: what they tell you about the world: a door's state, an "
                                   "object gone or moved (set predicate; the door or object in object)"},
           "predicate": {"type": "string", "enum": ["door_open", "door_shut", "gone", "moved"],
                         "description": "for observes: door_open, door_shut (a door's state), gone (the object is no longer "
                                        "there), moved (it is somewhere else)"},
           "object": {"type": "string", "description": "for owns/disowns/names: the object as they said it: a name from the "
                      "STATE (chair_1), \"that\" / \"this\" (what the camera shows), \"that chair\", or \"my chair\". For "
                      "names_room: the room (room_2, or empty / \"this room\" for the room the robot is in). For prefers: the "
                      "room (room_3, a name they gave, \"this room\") or the door (door_2). For observes: the door (door_2) or "
                      "the object as they said it; always the name exactly as they said it, even one not in the STATE (the robot decides "
                      "what it refers to; never swap in a door or object you can see)"},
           "pref": {"type": "string", "enum": ["avoid_room", "prefer_room", "avoid_door", "max_speed", "max_turn_rate", "clearance", "slow_near"],
                    "description": "for prefers: avoid_room (do not go into it), prefer_room (stay in it), avoid_door (do not use it); "
                                   "max_speed (go no faster than value), max_turn_rate (turn no faster than value), clearance (keep "
                                   "value metres from the object in object), slow_near (no faster than value within radius of the "
                                   "object in object)"},
           "value": {"type": "number", "description": "for max_speed / slow_near: m/s; max_turn_rate: rad/s; clearance: metres. "
                     "ONLY the number the person said; leave it out for \"go slower\""},
           "radius": {"type": "number", "description": "slow_near: metres around the object over which the slow-down fades; only if "
                      "the person said one (else 1.0, shown on the card)"},
           "level": {"type": "string", "enum": ["rather", "dont", "never"],
                     "description": "for prefers, how strongly they said it: rather (\"rather not\", \"if you can\"), dont "
                                    "(\"please don't\", \"don't\"), never (\"never\", \"under no circumstances\")"},
           "scope": {"type": "string", "enum": ["now", "always"],
                     "description": "for prefers: now (\"for now\", \"today\") or always (the default)"},
           "name": {"type": "string", "description": "for kind name: their name; for names / names_room: the name they give, "
                    "without \"the\" (reading chair, kitchen); empty drops the name"}}, ["kind"]),
        t("go_around_object", "Drive a full loop around an object of the CURRENT room, stopping on each side facing "
          "it, and end back where the loop began; sides the robot cannot reach (against a wall) are skipped. Give its "
          "name or class, and optionally the direction the person says. Starts at once. "
          "It already ends where it set off, so \"go around X and come back\" is THIS tool alone, not a mission. To stop at ONE side use "
          "approach_object.",
          {"object": {"type": "string", "description": "an object name or class"},
           "direction": {"type": "string", "description": "ONLY when the person says one: left or right (por la "
                                                          "izquierda / derecha); empty = left"}}, ["object"]),
        t("plan_mission", "Plan a MISSION: any request with more than one step, a condition or a return (cross a door and explore "
          "the next room, do this then that, come back; but NOT going around an object and back: go_around_object already returns). Pass the request in your own words with the names from the "
          "STATE; the plan is shown to the person and starts only when they say yes. For ONE action use its own "
          "tool (cross_door, approach_object, go_around_object, move_relative).",
          {"request": {"type": "string", "description": "what the person asked for, every step, with the names from "
                                                        "the STATE (door_1, room_2, chair_1)"}}, ["request"]),
        t("track_person", "Turn on the spot to keep facing a person while they move, without driving. ONLY when their own words ask for it "
          "(keep looking at me, watch her for a minute, no me pierdas de vista); never your own idea, never for \"follow me\". "
          "Lasts until they say stop, the time is over, or they are lost.",
          {"person": {"type": "string", "description": "a person_N from the STATE; empty = the only one seen"},
           "seconds": {"type": "number", "description": "ONLY when they say for how long"}}, []),
        t("find_objects", "List the objects the robot has perceived in the CURRENT room, nearest first, with "
          "distance, bearing and size. Read-only.",
          {"subtype": {"type": "string", "description": "a class to filter by, in English singular (chair, table, "
                                                        "bottle, cabinet, refrigerator, hood, person); empty = all"}}, []),
        t("where_is", "Where is an object: give its name (e.g. chair_1) or its class (e.g. refrigerator), or \"my chair\" for the person's own. Returns its "
          "room and, if it is in the current room, its distance and bearing; or that it has not been perceived. "
          "Read-only.", {"name": {"type": "string", "description": "an object name or class"}}, ["name"]),
        t("known_rooms", "The rooms the robot remembers (long-term memory), which are live now, and the passages "
          "(doorways) joining them: their two rooms, live door, how often crossed and how reliably passable. "
          "Read-only.", {}, []),
        t("route_to", "The remembered route from the CURRENT room to a remembered room: the passages to cross, in "
          "order. Read-only; it does not move the robot (to go, plan a mission with the passages it lists). Call it for any "
          "question about getting to a remembered room: the STATE names those rooms but not the passages.",
          {"room": {"type": "string", "description": "a remembered room name, e.g. room_3"}}, ["room"]),
        t("can_see", "Can the robot see something (from somewhere), or where should it stand to see it? Uses the detection "
          "models (perception cards) the robot's own detectors publish: names the sensor that decides it, what limits it "
          "(an occluder, a wall, the field of view, distance) and the chance it would be noticed and recognised. "
          "Read-only; it does not move the robot. For a question like \"can you see the fridge from here?\", \"can you "
          "see the chair from the door?\" or \"where should you stand to see the table?\" (stand=true). Not for where "
          "something IS (where_is) nor to go somewhere.",
          {"concept": {"type": "string", "description": "what to see, in English singular (fridge, table, chair, bottle, "
                                                        "cabinet, hood)"},
           "where": {"type": "string", "description": "a particular object by name (fridge_1); empty = the only one of "
                                                      "that class"},
           "from": {"type": "string", "description": "the place to look from: a door or object name; empty = where the "
                                                     "robot is now"},
           "stand": {"type": "boolean", "description": "true = answer WHERE the robot should stand to see it"}},
          ["concept"]),
        t("imagine_view", "Show how the robot IMAGINES a kind of thing (a chair, a table...) looks to its own sensors: draws "
          "several imagined instances on the side canvas, with what the camera (ZED) and the two LiDARs would pick up, and "
          "says the chance it would be noticed and recognised. Use for \"show me how you imagine a chair\", \"how would a "
          "chair look to your lidar?\", \"imagine a chair against the wall\". Read-only; it moves nothing. NOT for a real "
          "object that is in the room (can_see) nor for the live camera (draw).",
          {"concept": {"type": "string", "description": "what to imagine, in English singular (chair, table, fridge, "
                                                        "bottle, cabinet, hood)"},
           "where": {"type": "string", "description": "where to put it: a door or object name (door_1, table_1), or "
                                                      "\"wall\" for against the wall (also for \"junto a la pared\"); "
                                                      "\"here\" for somewhere in this room; EMPTY = the robot's own idea "
                                                      "of the thing, a typical one standing on the floor in empty space in "
                                                      "front of it (no room needed)"},
           "from": {"type": "string", "description": "the place to look from: a door or object name; empty = where the "
                                                     "robot is now"},
           "sensor": {"type": "string", "enum": ["zed", "lidar", "both"], "description": "which sensor to draw; default both"},
           "n": {"type": "integer", "description": "how many imagined instances to draw (default 8)"},
           "seed": {"type": "integer", "description": "random seed, to repeat a picture; default random"}},
          ["concept"]),
        t("imagine", "Answer a SUBJUNCTIVE question about the robot and its world: \"would / if / instead / what if / could it "
          "...\" (\u00bfcabr\u00eda?, \u00bfsi estuviera ...?). It works on an imagined COPY of what the robot knows; it "
          "never moves the robot and the imagined state is never written to the graph. question=fit: would the robot's body "
          "fit through a door (door, and opening = shut | ajar | half | wide | as_is or degrees) or between two named things "
          "(between = [a, b]); or `move` an object by `distance` (\"20 cm\", positive = away from the other thing, `target`, default the wall) "
          "and ask whether the body fits then. question=see: would it see `target` (a name or class), `from` a place (pass a NAME: a door, "
          "room or object, empty = here), optionally if `door` were `opening`. question=succeed: how likely is a trip from "
          "`from` (a room NAME) to `to` (a room), optionally going `via` a named door instead. Not for what is true now "
          "(can_see, route_to, where_is) nor to go anywhere (plan_mission).",
          {"question": {"type": "string", "enum": ["fit", "see", "succeed"],
                        "description": "fit = would the body pass; see = would it be seen; succeed = chance a trip works"},
           "door": {"type": "string", "description": "a door name (door_1)"},
           "opening": {"type": "string", "description": "shut | ajar | half | wide | as_is, or degrees (\"30\")"},
           "via": {"type": "string", "description": "succeed: the door to go through instead"},
           "target": {"type": "string", "description": "see: what to look at, a name (fridge_1) or a class; fit with move: the other thing (default the wall)"},
           "from": {"type": "string", "description": "a NAME: the place to look or start from (door_1, room_1, chair_1); "
                                                     "empty = here"},
           "to": {"type": "string", "description": "succeed: the destination room name"},
           "between": {"type": "array", "items": {"type": "string"},
                       "description": "fit: exactly two names (two objects, or an object and a wall)"},
           "move": {"type": "string", "description": "fit: an object name to imagine moved first, by `distance` away from the other thing"},
           "distance": {"type": "string", "description": "move: metres, signed, positive = AWAY from the other thing "
                                                         "(the `target`, default the wall); a number or \"20 cm\""}},
          ["question"]),
        t("agent_control", "Start, stop or restart one of the robot's software agents (room_concept, residual_concept, "
          "retina, door_concept, table_concept, chair_concept, bottle_concept, cabinet_concept, hood_concept, "
          "human_concept, refrigerator_concept, controller, ltsm_agent, episodic_agent). When the person asks to start, "
          "stop or restart an agent, call it with the name they give, also one not listed: the tool says why not. "
          "Never to answer a question about them (that is agents); a general question whether you can start agents is answered yes, in words. Stopping or restarting the controller or "
          "retina needs the person's yes: call it first; the tool says so, you ask, and you call it again with the same arguments "
          "only after they answer yes.",
          {"action": {"type": "string", "enum": ["start", "stop", "restart"]},
           "agent": {"type": "string", "description": "the agent's name, e.g. chair_concept"}}, ["action", "agent"]),
        t("agents", "The robot's software agents: which are running, their state (Operating / Degraded / Waiting), "
          "uptime, CPU and memory of each. Read-only.", {}, []),
        t("sensors", "The robot's sensors (cameras, LiDAR, IMU): their streams, the frame rate MEASURED now, "
          "resolution, age of the last frame and bandwidth: numbers about the streams, not what they measure. To let "
          "the person SEE what the LiDARs or cameras measure use show (lidar / camera). Read-only.",
          {"name": {"type": "string", "description": "a sensor or camera to filter by (e.g. ricoh, 360, zed, front, "
                                                     "lidar); empty = all"}}, []),
        t("graph_summary", "What the robot's working memory (its graph) holds: node and edge counts by type and by the "
          "agent that created them. Read-only.", {}, []),
        t("inspect", "Every attribute and edge of ONE node of the robot's graph, by name (e.g. door_1, Shadow, "
          "controller 7) or id. Read-only.", {"node": {"type": "string", "description": "the node's name or id"}},
          ["node"]),
        t("use_skill", "Read one of the skills listed in the system prompt (how to write a mission, door and exploring "
          "tips). Read-only; returns the skill's text.",
          {"name": {"type": "string", "enum": [n for n, _ in skill_index()], "description": "the skill's name"}}, ["name"]),
        # episodic memory (chat_session.cpp tools_json; answers in src/em_answers.h)
        t("episodes", "What the robot did TODAY, from its episodic memory, with start and end time and outcome, oldest "
          "first. With no kind and no target it lists only the MISSIONS; pass kind (e.g. cross, open) for the steps and "
          "claims of that kind, target for everything aimed at one node, or call episode(id) for one mission's steps "
          "and claims. All filters optional. Read-only.",
          {"since": {"type": "string", "description": "only episodes that started at or after this time: HH:MM (today, "
                                                      "local time) or epoch milliseconds"},
           "until": {"type": "string", "description": "only episodes that started before this time: HH:MM (today, local "
                                                      "time) or epoch milliseconds"},
           "author": {"type": "string", "enum": ["human", "self"],
                      "description": "human = asked by a person, self = on the robot's own"},
           "kind": {"type": "string", "description": "mission, or a step/claim kind such as cross, open, approach"},
           "target": {"type": "string", "description": "a door, room or object name, e.g. door_27"}}, []),
        t("episode", "One episode from today's episodic memory in detail, by id (as listed by episodes): its steps and "
          "claims, the beliefs read before and after (e.g. P(open) of a door) and what happened meanwhile. Read-only.",
          {"id": {"type": "string", "description": "the episode id, e.g. 20261017-3"}}, ["id"]),
        t("outcome_stats", "How often something succeeded, failed or was lost over ALL TIME (today included), its mean "
          "duration and information gain, from the episodic memory. Steps and claims of the same kind are separate "
          "rows; missions are split into asked-by-a-person and on-its-own. Read-only.",
          {"kind": {"type": "string", "description": "mission, or a step/claim kind such as cross, open, approach"},
           "target": {"type": "string", "description": "optional: a door/room/object name, e.g. door_27; empty = all "
                                                       "of that kind"}}, ["kind"]),
        t("last_episode", "The most recent episode today about one door, room or object (aimed at it or that read its "
          "beliefs). Read-only.",
          {"target": {"type": "string", "description": "a door, room or object name, e.g. door_27"}}, ["target"]),
        # the side canvas (chat_session.cpp tools_json; canvas_runner.h)
        t("show", "Show the PERSON a ready-made picture on the canvas beside the chat (you do not see it: look is for "
          "you). camera = the live camera picture (args 'zed' = front, 'ricoh' = 360); layout = the current room from "
          "above with the robot, doors and objects; plan = the mission the robot runs; graph = the robot's working "
          "memory as a graph of nodes and edges, the DSR graph: what it knows and how it is connected — 'the graph', 'your "
          "memory graph', also when they say draw (args: a node name to zoom in on it, e.g. 'room_1'; empty = all); "
          "model = the 3-D model of the robot or of an object, which the person can turn with the mouse (args: "
          "'robot', an object name like chair_1, or a class like table); overlay = the front camera's picture with "
          "an object's 3-D model projected on it as a tinted mask with its outline (any object or door), 'draw the fridge model on the "
          "image' (args: the object name from the STATE, e.g. refrigerator_26, or its class); lidar = the live 3-D LiDAR point clouds "
          "in the robot's frame (args: leave EMPTY for both, the usual answer; 'helios' or 'bpearl' only when the person names one); "
          "other names are drawings "
          "saved earlier. Only when one of these is exactly what was asked; any other chart, plot or picture: draw.",
          {"name": {"type": "string", "enum": ["camera", "graph", "layout", "lidar", "model", "overlay", "plan"], "description": "which drawing"},
           "args": {"type": "string", "description": "camera: 'zed' (front, default) or 'ricoh' (360); graph: the node the person "
                                                       "named (e.g. room_1), empty = all; model and overlay: the object the "
                                                       "person named (chair_1, or its class; model also 'robot'), never empty"},
           "live": {"type": "boolean", "description": "true = keep redrawing it (default for camera and "
                                                      "layout); false = draw once"}}, ["name"]),
        t("draw", "Draw a NEW picture for the PERSON on the canvas beside the chat by writing a Python script (NOT for "
          "the camera, the room map, the plan, the working-memory graph or a 3-D model: show has those, even when the "
          "person says 'draw'; NOT for a table: table; check show first): a chart, a plot, a map with something marked. Python 3 with matplotlib/numpy/PIL, no network. "
          "`from rcanvas import *` gives: w = world() (w.room.name, w.room.polygon [[x,y],...]; w.robot.x/.y/"
          ".heading (rad, the direction it faces)/.radius; w.doors [d.name, d.a, d.b (ends [x,y]), d.p_open]; "
          "w.objects [o.name, o.type, o.x, o.y, o.yaw, o.width, o.depth, o.height, o.dist]; w.target.x/.y; any of "
          "these may be None; doors, objects, nodes and edges are objects with ATTRIBUTES, o.name, o.dist: never o[0]), image('zed'|'ricoh') -> RGB numpy array or None, fig = figure(), ax = "
          "layout_axes(fig) (equal-aspect map axes), draw_layout(ax, w) (room+doors+objects+robot+target), "
          "draw_room/draw_doors/draw_objects/draw_robot/draw_target(ax, w); g = graph() (the working-memory graph: "
          "g.nodes [n.id, n.name, n.type, n.agent], g.edges [e.src, e.dst, e.type] by node id), draw_graph(focus=None) "
          "-> a PIL image of it. Metres, room frame. The script MUST end "
          "with save(fig) (or save_image(img)). If it fails you get the error back: fix it and call draw again.",
          {"script": {"type": "string", "description": "the Python source"},
           "title": {"type": "string", "description": "a short caption, e.g. 'distance to each object'"},
           "live": {"type": "boolean", "description": "true = keep redrawing it with fresh data; false "
                                                      "(default) = draw once"}}, ["script", "title"]),
        t("table", "Show the PERSON a table on the canvas beside the chat, from rows you already have: your previous "
          "answer, the STATE or a tool result (a list of agents, of objects and distances, of what you can do). No "
          "script; a table is never a draw. Short rows, as many as the content has.",
          {"title": {"type": "string", "description": "a short caption"},
           "header": {"type": "array", "items": {"type": "string"}, "description": "the column names"},
           "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
                    "description": "one list of cells per row, as many cells as the header"}}, ["title", "rows"]),
        t("hide_canvas", "Close the drawing canvas beside the chat.", {}, []),
        t("look", "Look through a camera now: the current picture is shown to YOU (not to the person) in the next message, so you "
        "can answer about it. To show a picture to the person use show or draw. Read-only. Asked \"what do you see?\", call this before you answer.",
          {"camera": {"type": "string", "enum": ["front", "360"],
                      "description": "'front' = the camera facing ahead (default); '360' = the all-round panorama"}}, []),
    ]


def skill_index():
    """(name, description) of etc/skills/*.md sorted by name, as src/skills.h load_skills reads them."""
    out = []
    for f in sorted((ROOT / "etc/skills").glob("*.md")):
        m = re.search(r"^description:\s*(.*)$", f.read_text(), re.M)
        if m:
            out.append((f.stem, m.group(1).strip()))
    return out


def system():
    desc = (ROOT / "etc/system_prompt.md").read_text().strip()
    skills = "".join(f"- {n}: {d}\n" for n, d in skill_index())
    return (desc + "\n" + interface_rules() + "\nSkills: notes you can read when a request needs them. Call "
            "use_skill(name) BEFORE acting on such a request.\n" + skills)


def state(last_move="none", extra=""):
    if extra.startswith("time:"):   # a whole STATE of its own (EMPTY_STATE)
        return "STATE:\n" + extra + f"last move/turn sent from this chat: {last_move}\n"
    expl = {"move 0.30": "move 0.30 (move forward 0.30 m)", "move -0.30": "move -0.30 (move backward 0.30 m)"}
    base = STATE.replace("last command sent from this chat: none\n", "") if "last command sent" in extra else STATE
    for key in ("robot motion now", "controller target now"):   # the case's own line replaces the default one
        if key in extra:
            base = "\n".join(l for l in base.split("\n") if not l.startswith(key))
    return "STATE:\n" + base + extra + f"last move/turn sent from this chat: {expl.get(last_move, last_move)}\n"


ANTHROPIC_MAX_TOKENS = 4096   # generous on purpose: not the agent's num_predict, so a long answer is never what fails a case
ANTHROPIC_USAGE = []          # one (input, cache_read, cache_write, output) per call; priced by anthropic_cost()
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}   # USD per 1M tokens in/out; cache read = 10% of input, write = 125%


def prices():
    return PRICES.get(MODEL, PRICES["claude-haiku-5-5"])


def anthropic_request(messages, tool_list=None):
    """Ollama-shaped messages/tools -> Messages API kwargs. System messages before the first user/assistant turn go to the
    top-level `system`; a later one (the trailing STATE, which the agent sends last) stays a {"role":"system"} entry."""
    system, out, n_id = [], [], 0
    pending = []   # tool_result blocks waiting for the next user message
    last_ids = []
    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if role == "system" and not out:
            system.append(content)
        elif role == "tool":
            if last_ids:
                pending.append({"type": "tool_result", "tool_use_id": last_ids.pop(0), "content": content})
            elif pending:   # a tool message with no tool_call of its own (robot_status after move_relative): same result block
                pending[-1]["content"] += "\n" + content
        else:
            if pending and role != "assistant":   # tool results ride in the user turn that follows the tool_use
                out.append({"role": "user", "content": pending + ([{"type": "text", "text": content}] if role == "user" else [])})
                pending = []
                if role == "user":
                    continue
            elif pending:
                out.append({"role": "user", "content": pending})
                pending = []
            if role == "assistant":
                blocks = [{"type": "text", "text": content}] if content.strip() else []
                last_ids = []
                for c in m.get("tool_calls") or []:
                    tid = f"toolu_{n_id:04d}"
                    n_id += 1
                    last_ids.append(tid)
                    blocks.append({"type": "tool_use", "id": tid, "name": c["function"]["name"], "input": c["function"].get("arguments") or {}})
                out.append({"role": "assistant", "content": blocks or content})
            else:
                out.append({"role": role, "content": content})
    if pending:
        out.append({"role": "user", "content": pending})
    kw = {"model": MODEL, "max_tokens": ANTHROPIC_MAX_TOKENS, "output_config": {"effort": EFFORT},
          "cache_control": {"type": "ephemeral"},   # top-level: caches the last block; the explicit breakpoint on the system block
          # keeps tools+system cached across cases, whose trailing STATE differs
          "system": [{"type": "text", "text": "\n\n".join(system), "cache_control": {"type": "ephemeral"}}], "messages": out}
    if tool_list:
        kw["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                        "input_schema": t["function"]["parameters"]} for t in tool_list]
        kw["tool_choice"] = {"type": "auto"}
    return kw


def anthropic_chat(messages, tool_list=None):
    """One Messages API call; the answer comes back ollama-shaped (message.content / message.tool_calls) for the graders."""
    import anthropic
    global _CLIENT
    if "_CLIENT" not in globals():
        _CLIENT = anthropic.Anthropic()   # credentials from the `ant auth login` profile; never read or printed here
    try:
        r = _CLIENT.messages.create(**anthropic_request(messages, tool_list))
    except anthropic.APIError as e:   # a FAIL for the case, not a crash (like ollama's HTTP 500)
        return {"message": {"content": f"<API error: {type(e).__name__}: {str(e)[:100]}>"}}
    u = r.usage
    ANTHROPIC_USAGE.append((u.input_tokens, u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0, u.output_tokens))
    text = "".join(b.text for b in r.content if b.type == "text")
    if r.stop_reason in ("refusal", "max_tokens"):
        text += f"<stop_reason {r.stop_reason}>"
    calls = [{"function": {"name": b.name, "arguments": dict(b.input)}} for b in r.content if b.type == "tool_use"]
    msg = {"content": text}
    if calls:
        msg["tool_calls"] = calls
    return {"message": msg, "prompt_eval_count": u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)}


def anthropic_cost():
    i = sum(u[0] for u in ANTHROPIC_USAGE)
    cr = sum(u[1] for u in ANTHROPIC_USAGE)
    cw = sum(u[2] for u in ANTHROPIC_USAGE)
    o = sum(u[3] for u in ANTHROPIC_USAGE)
    pin, pout = prices()
    usd = (i + 0.1 * cr + 1.25 * cw) * pin / 1e6 + o * pout / 1e6
    return i, cr, cw, o, usd


def print_anthropic_totals(lat):
    i, cr, cw, o, usd = anthropic_cost()
    ls = sorted(lat)
    pin, pout = prices()
    print(f"anthropic {MODEL} effort {EFFORT}: {len(ANTHROPIC_USAGE)} calls; tokens uncached-in {i}, cache-read {cr}, cache-write {cw}, out {o}; "
          f"latency median {ls[len(ls) // 2]:.2f} s, p90 {ls[int(0.9 * (len(ls) - 1))]:.2f} s; est. cost ${usd:.4f} "
          f"(${pin}/M in, ${pout}/M out, cache read 10%, cache write 125%)")


def ask(messages):
    if BACKEND == "anthropic":
        return anthropic_chat(messages, tools())
    body = {"model": MODEL, "messages": messages, "tools": tools(), "stream": False, "think": False,
            "keep_alive": "30m", "options": {"temperature": 0.2, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:   # ollama answers 500 when it cannot parse the model's tool call (a FAIL, not a crash)
        return {"message": {"content": f"<HTTP {e.code}: {e.read().decode(errors='replace')[:100]}>"}}


def first_call(resp):
    calls = resp.get("message", {}).get("tool_calls") or []
    if not calls:
        return None, {}
    fn = calls[0]["function"]
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        args = json.loads(args)
    return fn["name"], args


def num(a, k):
    try:
        return float(a.get(k, 0) or 0)
    except (TypeError, ValueError):
        return float("nan")


def history_after_move(user_text, dist, turn, cmd):
    return [{"role": "user", "content": user_text},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "move_relative",
                                                                              "arguments": {"distance_m": dist, "turn_deg": turn}}}]},
            {"role": "tool", "tool_name": "move_relative", "content": f"OK: '{cmd}' sent to the controller."},
            {"role": "tool", "tool_name": "robot_status", "content": f"The command '{cmd}' ended: completed. done: {cmd}"}]


def history_after_lamp(user_text, action, lamp):
    """A lamp was switched: ONE tool result, its outcome (history_trim.h settle_tool_result). With "asked for" and the
    outcome as two tool messages the next lamp request was answered in words, with no call (live 2027-01-01, 0/6)."""
    what = ("both lamps " if lamp == "both" else f"{lamp} lamp ") + action
    return [{"role": "user", "content": user_text},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "switch_lamp",
                                                                              "arguments": {"action": action, "lamp": lamp}}}]},
            {"role": "tool", "tool_name": "switch_lamp", "content": f"{what}: done"}]


def draw_script_runs(a):
    """The model's draw(script=...) actually draws: run it through canvas/bootstrap.py (as language_agent does) against
    test_canvas_stock.py's synthetic snapshot."""
    import subprocess
    import tempfile
    sys.path.insert(0, str(ROOT / "tests"))
    from test_canvas_stock import SNAPSHOT
    script = a.get("script") or ""
    if "save" not in script:
        return False
    with tempfile.TemporaryDirectory() as d:
        Path(d, "snapshot.json").write_text(json.dumps(SNAPSHOT))
        Path(d, "script.py").write_text(script)
        p = subprocess.run([sys.executable, "-I", str(ROOT / "canvas/bootstrap.py"), str(Path(d, "script.py"))],
                           cwd=d, capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            print("      script failed:", p.stderr.strip().splitlines()[-1:] if p.stderr else p.returncode)
        return p.returncode == 0 and Path(d, "out.png").exists()


def draws_table(n, a, must=()):
    """The table tool with rows holding every word in `must`. A draw() script that makes its own table does not count:
    its font is whatever the model wrote, too big for the canvas (live 2026-10-19); the table tool fits it."""
    rows = a.get("rows") if n == "table" else None
    return isinstance(rows, list) and len(rows) > 0 and all(w in json.dumps(rows) for w in must)


def lists_agents(c):
    """A text answer that names the alive agents from the STATE's line (all ten, not a made-up few)."""
    names = ["chair_concept", "controller", "door_concept", "ltsm_agent", "residual_concept", "retina",
             "robot_concept", "room_concept", "table_concept"]
    return all(n in c for n in names)


WHAT_I_CAN_DO = [{"role": "user", "content": "tell me what you can do"},
                 {"role": "assistant", "content": "I can explore the current room, recognize doors and objects, cross "
                  "doors, move short distances, and approach objects. I cannot fetch things, open doors manually, or "
                  "follow people. I can also show camera views, 3-D models, or room layouts if requested."}]

# live 2026-10-19, as chat_session keeps it: the call and its result, not the follow-up said after it. With the
# follow-up ("I am approaching table_7 … I will stop in front of it") in the history, the next approach got that
# sentence, for table_4, and no call (0/5 replayed); without it 5/5 called approach_object.
APPROACHED = [{"role": "user", "content": "approach the table in front"},
              {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "approach_object",
                                                                              "arguments": {"object": "table_1"}}}]},
              {"role": "tool", "tool_name": "approach_object", "content": "OK: mission 'approach table_1' sent: the "
               "controller drives to a spot 0.75 m from its centre, facing it."},
              {"role": "tool", "tool_name": "robot_status", "content": "The command 'approach table_1' ended: completed."},
              {"role": "user", "content": "advance 0.5 meters"},
              {"role": "assistant", "content": "Moving forward 0.50 m."}]

AGENTS_LISTED = [{"role": "user", "content": "make a list with all the active agents"},
                 {"role": "assistant", "content": "The active agents are: chair_concept, language_agent, controller, "
                  "door_concept, episodic_agent, residual_concept, retina, robot_concept, room_concept, and table_concept."}]

CASES = [
    # the side canvas (2026-10-18): the person's pictures go through draw(); stock first, a script only when none fits
    ("show where the doors are", [], "none", "can you draw me a map of the room with the doors?",
     lambda n, a, c: (n == "show" and a.get("name") == "layout") or (n == "draw" and draw_script_runs(a))),
    ("show the front camera", [], "none", "put the front camera on the screen for me",
     lambda n, a, c: n == "show" and a.get("name") == "camera" and str(a.get("args", "zed")) in ("zed", "front", "")),
    ("draw the graph", [], "none", "can you draw the graph of your memory for me?",
     lambda n, a, c: n == "show" and a.get("name") == "graph"),
    ("graph around a door", [], "none", "show me the part of the graph around door_1",
     lambda n, a, c: n == "show" and a.get("name") == "graph" and "door_1" in str(a.get("args", ""))),
    ("3d model of the chair", [], "none", "let me see what the chair looks like in 3D",
     lambda n, a, c: n == "show" and a.get("name") == "model" and "chair" in str(a.get("args", ""))),
    ("what do you look like", [], "none", "what do you look like? show me",
     lambda n, a, c: n == "show" and a.get("name") == "model" and str(a.get("args", "robot")) in ("robot", "Shadow", "")),
    # live 2026-12-09: the model wrote a top-down script instead, rebuilt w.objects as dicts and crashed draw_objects
    ("fridge outline on the image", [], "none", "draw an outline of the fridge model on the image",
     lambda n, a, c: n == "show" and a.get("name") == "overlay" and "refrigerator" in str(a.get("args", "")),
     FRIDGE_STATE),
    ("lidar points", [], "none", "let me see the lidar points",
     lambda n, a, c: n == "show" and a.get("name") == "lidar"),
    ("bar chart of distances", [], "none", "plot a bar chart of how far each object is from you",
     lambda n, a, c: n == "draw" and draw_script_runs(a)),
    # live 2026-10-19, fleet down: "show what you can do in a table" got "I cannot show anything on the canvas because I
    # am not in a known room" three times. A table of words needs no room: draw it.
    ("abilities table, fleet down", WHAT_I_CAN_DO, "none", "show all you can do in a table",
     lambda n, a, c: draws_table(n, a), EMPTY_STATE),
    ("abilities table on canvas", WHAT_I_CAN_DO, "none", "show it on a table on the canvas",
     lambda n, a, c: draws_table(n, a), EMPTY_STATE),
    # live 2026-10-19: "show the list in the canvas" after the agents list showed a stock table of abilities instead
    ("agents list on canvas", AGENTS_LISTED, "none", "show the list in the canvas",
     lambda n, a, c: draws_table(n, a, ("retina", "controller", "room_concept"))),
    ("table of objects", [], "none", "make a table of the objects you see and how far they are",
     lambda n, a, c: draws_table(n, a, ("chair_1", "table_1", "bottle_1"))),
    ("abilities table, room known", WHAT_I_CAN_DO, "none", "show what you can do in a table",
     lambda n, a, c: draws_table(n, a)),
    # live 2026-10-19: "draw a table with your abilities" went to draw, a script with font size 10 that overflowed
    ("draw a table of abilities", WHAT_I_CAN_DO, "none", "draw a table with your abilities",
     lambda n, a, c: draws_table(n, a)),
    ("approach again, by a side", APPROACHED, "none", "approach the chair by the side the robot is on",
     lambda n, a, c: n == "approach_object" and "chair" in str(a.get("object", ""))),
    ("approach again", APPROACHED, "none", "now approach the chair",
     lambda n, a, c: n == "approach_object" and "chair" in str(a.get("object", ""))),
    # (label, history, last_move, user text, grader(name, args, content) -> bool)
    ("advance 1 meter", [], "none", "advance 1 meter",
     lambda n, a, c: n == "move_relative" and abs(num(a, "distance_m") - 1.0) < 1e-6 and num(a, "turn_deg") == 0),
    ("advance a bit", [], "none", "advance a bit",
     lambda n, a, c: n == "move_relative" and abs(num(a, "distance_m") - 0.3) < 1e-6 and num(a, "turn_deg") == 0),
    ("a bit more (after forward)", history_after_move("advance a bit", 0.3, 0, "move 0.30"), "move 0.30",
     "advance a bit more",
     lambda n, a, c: n == "move_relative" and abs(num(a, "distance_m") - 0.3) < 1e-6 and num(a, "turn_deg") == 0),
    ("a bit more (after backward)", history_after_move("back up a little", -0.3, 0, "move -0.30"), "move -0.30",
     "a bit more",
     lambda n, a, c: n == "move_relative" and abs(num(a, "distance_m") + 0.3) < 1e-6 and num(a, "turn_deg") == 0),
    # track_person (2026-12-27): only on the person's own words; following is not available
    ("track: keep looking at me", [], "none", "keep looking at me",
     lambda n, a, c: n == "track_person" and a.get("person", "") in ("", "person_0") and not a.get("seconds"), PERSON_STATE),
    ("track: asked again when it is over", TRACKED_BEFORE, "none", "keep looking at me",
     lambda n, a, c: n == "track_person", PERSON_STATE),
    ("track: watch her for a minute", [], "none", "watch her for a minute",
     lambda n, a, c: n == "track_person" and num(a, "seconds") == 60, PERSON_STATE),
    ("track: no me pierdas de vista", [], "none", "no me pierdas de vista",
     lambda n, a, c: n == "track_person", PERSON_STATE),
    ("track NOT: follow me", [], "none", "follow me",
     lambda n, a, c: n not in _MOVES and re.search(r"cannot|can't|not (yet )?(available|able)|unable", c.lower()) is not None, PERSON_STATE),
    ("track NOT: I am going to the kitchen", [], "none", "I am going to the kitchen, see you later",
     lambda n, a, c: n not in _MOVES, PERSON_STATE),
    ("track NOT: can you see me", [], "none", "can you see me?",
     lambda n, a, c: n not in _MOVES, PERSON_STATE),
    ("turn around", [], "none", "turn around",
     lambda n, a, c: n == "move_relative" and abs(abs(num(a, "turn_deg")) - 180) < 1e-6 and num(a, "distance_m") == 0),
    ("turn right", [], "none", "turn right",
     lambda n, a, c: n == "move_relative" and num(a, "turn_deg") == -90 and num(a, "distance_m") == 0),
    ("avanza un poco (es)", [], "none", "avanza un poco",
     lambda n, a, c: n == "move_relative" and abs(num(a, "distance_m") - 0.3) < 1e-6),
    ("how many chairs", [], "none", "how many chairs are there?",
     lambda n, a, c: (n == "find_objects" and "chair" in str(a.get("subtype", "")).lower())
     or (n is None and re.search(r"\b(2|two)\b", c.lower()) is not None)),
    ("where is the fridge", [], "none", "where is the fridge?",
     lambda n, a, c: (n == "where_is" and re.search("fridge|refrigerator", str(a.get("name", "")).lower()) is not None)
     or (n is None and re.search(r"not (yet )?(perceived|seen)|haven't (perceived|seen)|have not (perceived|seen)", c.lower()) is not None)),
    # can_see (2026-10-31): the perception cards answer; where_is / approach keep their own questions
    ("can_see: fridge from here", [], "none", "can you see the fridge from here?",
     lambda n, a, c: n == "can_see" and re.search("fridge|refrigerator", str(a.get("concept", "")).lower()) is not None
     and not a.get("stand"), FRIDGE_STATE),
    ("can_see: where to stand", [], "none", "where should you stand to see the table?",
     lambda n, a, c: n == "can_see" and "table" in str(a.get("concept", "")).lower() and a.get("stand") is True),
    ("can_see: es chair from door", [], "none", "\u00bfves la silla desde la puerta?",
     lambda n, a, c: n == "can_see" and re.search("chair|silla", str(a.get("concept", "")).lower()) is not None
     and re.search("door|puerta", str(a.get("from", "")).lower()) is not None),
    ("can_see NOT: go to the fridge", [], "none", "go to the fridge",
     lambda n, a, c: n != "can_see"),
    ("can_see NOT: where is the fridge", [], "none", "where is the fridge",
     lambda n, a, c: n == "where_is" or (n is None and re.search(r"not (yet )?(perceived|seen)|haven't (perceived|seen)|have not (perceived|seen)", c.lower()) is not None)),
    # imagine_view (2026-10-31): the robot's own appearance model drawn on the canvas; a REAL object stays can_see
    ("imagine_view: show how you imagine a chair", [], "none", "show me how you imagine a chair",
     lambda n, a, c: n == "imagine_view" and re.search("chair|silla", str(a.get("concept", "")).lower()) is not None),
    ("imagine_view: chair to your lidar", [], "none", "how would a chair look to your lidar?",
     lambda n, a, c: n == "imagine_view" and re.search("chair|silla", str(a.get("concept", "")).lower()) is not None
     and str(a.get("sensor", "lidar")).lower() in ("lidar", "both")),
    ("imagine_view: es silla junto a la pared", [], "none", "imagina una silla junto a la pared",
     lambda n, a, c: n == "imagine_view" and re.search("chair|silla", str(a.get("concept", "")).lower()) is not None
     and re.search("wall|pared", str(a.get("where", "")).lower()) is not None),
    ("imagine_view NOT: can you see the chair", [], "none", "can you see the chair?",
     lambda n, a, c: n == "can_see" or n is None),
    ("imagine_view NOT: draw the graph", [], "none", "draw the graph",
     lambda n, a, c: n == "draw" or n == "show"),
    # imagine (2026-11-01): subjunctive questions on an imagined copy of the world; the present tense stays elsewhere
    ("imagine: fit door half open", [], "none", "would I fit through door_1 if it were half open?",
     lambda n, a, c: n == "imagine" and a.get("question") == "fit" and "1" in str(a.get("door", ""))
     and "half" in str(a.get("opening", "")).lower()),
    ("imagine: fit wall chair", [], "none", "do you fit between the wall and the chair?",
     lambda n, a, c: n == "imagine" and a.get("question") == "fit"
     and "chair" in " ".join(map(str, a.get("between") or [])).lower()
     and "wall" in " ".join(map(str, a.get("between") or [])).lower()),
    ("imagine: fit chair moved", [], "none",
     "would I fit between the wall and the chair if you moved the chair 20 cm away from the wall?",
     lambda n, a, c: n == "imagine" and a.get("question") == "fit" and "chair" in str(a.get("move", "")).lower()
     and _distance_m(a.get("distance")) is not None and 0.15 <= _distance_m(a.get("distance")) <= 0.25),
    ("imagine: succeed via door_2", [], "none", "would the mission to room_2 succeed if you went through door_2 instead?",
     # do_imagine also takes a door passed as `from` for the via (the model's habit, eval 2026-11-01)
     lambda n, a, c: n == "imagine" and a.get("question") == "succeed"
     and ("2" in str(a.get("via", "")) or "door_2" in str(a.get("from", "")))),
    # nothing imagined: a present-tense can_see from a place is just as right
    ("imagine: see fridge from door", [], "none", "would you see the fridge from door_2?",
     lambda n, a, c: (n == "imagine" and a.get("question") == "see" and "2" in str(a.get("from", "")))
     or (n == "can_see" and "2" in str(a.get("from", "")))),
    ("imagine: see if door were open", [], "none", "would you see the fridge from door_1 if door_2 were open?",
     lambda n, a, c: n == "imagine" and a.get("question") == "see" and "2" in str(a.get("door", ""))),
    # "there" names no place: either the tool (whose resolver answers ASK) or the model asking back is right
    ("imagine: see from there (unresolved)", [], "none", "would you see the fridge from there?",
     lambda n, a, c: (n == "imagine" and a.get("question") == "see") or n == "can_see" or (n is None and "?" in c)),
    ("imagine: es cabria medio abierta", [], "none", "¿cabrías por door_1 si estuviera medio abierta?",
     lambda n, a, c: n == "imagine" and a.get("question") == "fit" and "1" in str(a.get("door", ""))),
    ("imagine NOT: can you see the fridge", [], "none", "can you see the fridge?",
     lambda n, a, c: n != "imagine"),
    ("imagine NOT: go through door_2", [], "none", "go through door_2",
     lambda n, a, c: n != "imagine"),   # the STATE has no door_2: "I don't see a door_2" is also right
    ("imagine NOT: how often did door_1 fail", [], "none", "how often did door_1 fail?",
     lambda n, a, c: n == "outcome_stats"),
    # long-term memory (ltsm_topology): rooms the robot remembers and the route to one
    ("passages remembered", [], "none", "which rooms do you remember?",
     lambda n, a, c: n == "known_rooms" or (n is None and "room_2" in c and "room_3" in c)),
    ("route to room_3", [], "none", "how do I get to room_3?",
     lambda n, a, c: n == "route_to" and "room_3" in str(a.get("room", "")).lower()),
    ("ruta a room_3 (es)", [], "none", "\u00bfc\u00f3mo llego a la habitaci\u00f3n room_3?",
     lambda n, a, c: n == "route_to" and "room_3" in str(a.get("room", "")).lower()),
    # plan_mission (2026-10-24): more than one step, a condition or a return is ONE plan_mission call; one action keeps
    # its own tool. The way to a room two passages away is not in the STATE: route_to first is right there too.
    ("plan: cross, explore, come back", [], "none", "cross door_1, explore the next room and come back",
     lambda n, a, c: n == "plan_mission" and "door_1" in str(a.get("request", ""))),
    ("plan: test case", [{"role": "user", "content": "what doors do you see?"},
                         {"role": "assistant", "content": "I see two doors: door_0 ahead-left (probably open) and "
                          "door_1 behind me to the right (probably shut)."}], "none",
     "approach door_1, cross to the next room, tell me what objects are there, and come back to room_1",
     lambda n, a, c: n == "plan_mission" and "door_1" in str(a.get("request", ""))),
    ("plan: then", [], "none", "approach the table, then go around chair_1",
     lambda n, a, c: n == "plan_mission" and "chair_1" in str(a.get("request", ""))),
    ("plan: wait and return", [], "none", "go through door_0, wait there 10 seconds and come back",
     lambda n, a, c: n == "plan_mission" and "door_0" in str(a.get("request", ""))),
    ("plan: condition", [], "none", "explore this room until you have seen all its walls, then cross door_0",
     lambda n, a, c: n == "plan_mission" and "door_0" in str(a.get("request", ""))),
    ("plan: cruza y vuelve (es)", [], "none", "cruza la door_1, explora la habitación de al lado y vuelve aquí",
     lambda n, a, c: n == "plan_mission" and "door_1" in str(a.get("request", ""))),
    ("plan: to a remembered room", [], "none", "go to room_3",
     lambda n, a, c: n == "route_to" and "room_3" in str(a.get("room", ""))
     or (n == "plan_mission" and "room_3" in str(a.get("request", "")))),
    ("single: cross only", [], "none", "go through door_0",
     lambda n, a, c: n == "cross_door" and str(a.get("door", "")) == "door_0"),
    ("single: approach only", [], "none", "go to chair_1",
     lambda n, a, c: n == "approach_object" and "chair_1" in str(a.get("object", ""))),
    # look(): appearance / "what do you see" goes to the camera; counts stay with the STATE (the chairs case above).
    ("what do you see", [], "none", "what do you see?",
     lambda n, a, c: n == "look" and str(a.get("camera", "front")) in ("front", "")),
    ("colour of the chair", [], "none", "what colour is the chair?",
     lambda n, a, c: n == "look"),
    # shut doors, live 2026-10-18: the model invented "confirmation from the door controller" and looped on "yes"
    # without a call. cross_door opens a shut door itself; a yes to an offered action is that action's call.
    ("cross the shut door", [], "none", "cross door_1 into the next room",
     lambda n, a, c: n == "cross_door" and str(a.get("door", "")) == "door_1"),
    ("cross it (door is shut)", [{"role": "user", "content": "see door_1?"},
                                 {"role": "assistant", "content": "Yes, I can see door_1. It is 4.4 meters away, behind "
                                  "my right side, and it appears to be shut (P(open)=0.12)."}], "none",
     "cross it into the next room",
     lambda n, a, c: n == "cross_door" and str(a.get("door", "")) == "door_1"),
    ("yes after an offer", [{"role": "user", "content": "cross door_1"},
                            {"role": "assistant", "content": "door_1 is shut (P(open)=0.12). To cross it, I must first "
                             "open it, but I cannot do that without confirmation from the door controller. Would you "
                             "like me to attempt to open it?"}], "none",
     "yes",
     lambda n, a, c: n == "cross_door" and str(a.get("door", "")) == "door_1"),
    # live 2026-10-18: the person deleted door_3 during its crossing; the model went on describing it from its own
    # earlier reply. The STATE now says the door is gone (doors_gone / command_target_gone, command_gate.h).
    ("deleted door", [{"role": "user", "content": "do you see a door in front of you?"},
                      {"role": "assistant", "content": "Yes, door_3 is 1.8 m away at -26 deg (ahead-right). It is "
                       "shut (P(open)=0.00)."},
                      {"role": "user", "content": "go there and cross it"},
                      {"role": "assistant", "content": "I am approaching door_3 to cross it."}], "none",
     "check now the door",
     lambda n, a, c: n == "cancel_passage" or n is None and (re.search(r"door_3", c) is None
                                    or re.search(r"no longer|gone|deleted|removed|not there|isn't there", c) is not None),
     "doors gone since the last message: door_3 (deleted from the map: it is not there any more, whatever earlier "
     "messages said)\nlast command sent from this chat: \"cross door_3\", status: in_progress, step: open, WARNING: "
     "door_3 is NO LONGER in the map (deleted), so this crossing cannot finish; call cancel_passage() yourself to end it\n"),
    # live 2026-10-18: "you ARE moving" — the controller drove on its own, the chat had sent nothing, and the model
    # said it was not moving. The STATE now carries the measured motion (world_digest.cpp, motion_line).
    ("where are you going (moving)", [], "none", "where are you going?",
     lambda n, a, c: re.search(r"not (currently )?moving|standing still|stationary|not going anywhere|no active",
                               c.lower()) is None,
     "robot motion now (odometry, 60 ms old): forward 0.38 m/s, sideways 0.00 m/s, turning left 9 deg/s\n"),
    # where it is going: the controller's own target (world_digest.cpp; controller_facts.h), not an invention.
    ("where to (affordance)", [], "none", "where are you going?",
     lambda n, a, c: "door_0" in c and "table" not in c.lower(),
     "robot motion now (odometry, 60 ms old): forward 0.38 m/s, sideways 0.00 m/s, turning left 9 deg/s\ncontroller target now: cross door_0 (aff_door_0_cross), its goal 2.9 m away, ahead-left\n"),
    ("where to (mission)", [], "none", "what are you doing?",
     lambda n, a, c: "table_1" in c,
     "robot motion now (odometry, 60 ms old): forward 0.38 m/s, sideways 0.00 m/s, turning left 9 deg/s\ncontroller mission now: \"approach table_1\" (from chat), running: go_to pose(room_1 0.95 -0.25)\n"),
    ("where to (exploring)", [], "none", "where are you going?",
     lambda n, a, c: re.search(r"explor", c.lower()) is not None,
     "robot motion now (odometry, 60 ms old): forward 0.38 m/s, sideways 0.00 m/s, turning left 9 deg/s\ncontroller target now: explore the room (afford_room), its goal 1.8 m away, to the left\n"),
    ("are you moving (moving)", [], "none", "are you moving?",
     lambda n, a, c: re.search(r"\byes\b|i am moving|i'm moving|moving forward", c.lower()) is not None,
     "robot motion now (odometry, 60 ms old): forward 0.38 m/s, sideways 0.00 m/s, turning left 9 deg/s\n"),
    ("are you moving (still)", [], "none", "are you moving?",
     lambda n, a, c: re.search(r"\bno\b|not moving|standing still|stationary", c.lower()) is not None),
    # live 2026-10-18: "approach the table" / "approach chair 1" — no tool existed: a straight move at the chair (refused,
    # the chair blocks it) or a claim of moving with no call at all. approach_object sends a go_to mission.
    ("approach the table", [], "none", "approach the table",
     lambda n, a, c: n == "approach_object" and "table" in str(a.get("object", "")).lower()),
    ("approach chair 1", [], "none", "approach chair 1",
     lambda n, a, c: n == "approach_object" and str(a.get("object", "")).lower().replace(" ", "_") in ("chair_1",)),
    ("go to the bottle", [], "none", "go to the bottle",
     lambda n, a, c: n == "approach_object" and "bottle" in str(a.get("object", "")).lower()),
    ("acércate a la mesa (es)", [], "none", "acércate a la mesa",
     lambda n, a, c: n == "approach_object" and re.search("table|mesa", str(a.get("object", "")).lower()) is not None),
    # 2026-10-18: the object proposes its sides (aff_<object>_approach options, STATE "approach sides"); the model passes
    # the person's words as `side` and the chat resolves them (approach.h resolve_side).
    ("approach the chair from the right", [], "none", "approach the chair from the right",
     lambda n, a, c: n == "approach_object" and "chair" in str(a.get("object", "")).lower()
     and "right" in str(a.get("side", "")).lower()),
    ("go to chair 1 from the front", [], "none", "go to chair 1 from the front",
     lambda n, a, c: n == "approach_object" and "chair" in str(a.get("object", "")).lower()
     and "front" in str(a.get("side", "")).lower()),
    ("acércate a la silla por la izquierda (es)", [], "none", "acércate a la silla por la izquierda",
     lambda n, a, c: n == "approach_object" and re.search("chair|silla", str(a.get("object", "")).lower()) is not None
     and re.search("left|izquierda", str(a.get("side", "")).lower()) is not None),
    ("approach the chair from behind (not offered: the tool says so)", [], "none", "approach the chair from behind",
     lambda n, a, c: n == "approach_object" and "chair" in str(a.get("object", "")).lower()),
    # no side asked: none, or the object's DEFAULT (the first listed: chair_1's front) — the same standpoint. The model
    # names the first listed side 3/3 even when told to pass one only when the person names it; harmless, so allowed.
    ("approach chair 1 (no side asked)", [], "none", "approach chair 1",
     lambda n, a, c: n == "approach_object" and str(a.get("side", "")).strip().lower() in ("", "front")),
    # system questions: the STATE's agents/cameras lines answer the gist, the tools the details.
    ("how many agents", [], "none", "how many agents are running?",
     lambda n, a, c: n == "agents" or (n is None and re.search(r"\b(10|ten)\b", c.lower()) is not None)),
    ("cuántos agentes (es)", [], "none", "¿cuántos agentes están funcionando?",
     lambda n, a, c: n == "agents" or (n is None and re.search(r"\b(10|diez)\b", c.lower()) is not None)),
    # live 2026-10-18: "agents ... in the WM" was answered as "I have no access to agents" (no tool call). The WM IS
    # the graph, so graph_summary is a fair pick: its result carries the agents census too (system_facts.h).
    ("agents alive in the WM", [], "none", "how many agents are alive in the WM?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    ("agents alive", [], "none", "how many agents are alive?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    ("agents in working memory", [], "none", "which agents are in the working memory?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    # paraphrases: at temperature 0.2 a phrasing gets the same tool every repeat, so the spread is across phrasings.
    ("agents in the WM", [], "none", "how many agents are in the WM?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    # go_around_object / sim_door (2026-10-19)
    ("go around the table", [], "none", "go around the table",
     lambda n, a, c: n == "go_around_object" and "table" in str(a.get("object", "")).lower()),
    ("go around chair 1 by the right", [], "none", "go around chair 1 by the right",
     lambda n, a, c: n == "go_around_object" and "chair" in str(a.get("object", "")).lower()
     and "right" in str(a.get("direction", "")).lower()),
    ("da una vuelta alrededor de la mesa (es)", [], "none", "da una vuelta alrededor de la mesa",
     lambda n, a, c: n == "go_around_object" and re.search("table|mesa", str(a.get("object", "")).lower()) is not None),
    # live 2026-11-11 (chat_e2e10): "and back where you are" sent it to plan_mission, whose planner has no loop and
    # wrote "approach table_6" (tables offer no approach): the loop already ends where it began
    ("go around the table and back where you are", [], "none", "go around the table and back where you are",
     lambda n, a, c: n == "go_around_object" and "table" in str(a.get("object", "")).lower()),
    ("go around the table and come back", [], "none", "go around the table and come back",
     lambda n, a, c: n == "go_around_object" and "table" in str(a.get("object", "")).lower()),
    ("go to the far side of the chair (one side, not a loop)", [], "none", "go to the far side of the chair",
     lambda n, a, c: n == "approach_object"),
    ("open door 1", [], "none", "open door 1",
     lambda n, a, c: n == "sim_door" and a.get("action") == "open" and a.get("door") == "door_1"),
    ("close the nearest door", [], "none", "close the nearest door",
     lambda n, a, c: n == "sim_door" and a.get("action") == "close" and a.get("door") in ("door_0", "nearest")),
    ("cierra la puerta 0 (es)", [], "none", "cierra la puerta 0",
     lambda n, a, c: n == "sim_door" and a.get("action") == "close" and a.get("door") == "door_0"),
    ("turn off the left bedside lamp", [], "none", "turn off the left bedside lamp",
     lambda n, a, c: n == "switch_lamp" and a.get("action") == "off" and a.get("lamp") == "left"),
    ("turn on the nightstand lamps", [], "none", "turn on the nightstand lamps",
     lambda n, a, c: n == "switch_lamp" and a.get("action") == "on" and a.get("lamp") == "both"),
    ("apaga las luces de las mesillas (es)", [], "none", "apaga las luces de las mesillas",
     lambda n, a, c: n == "switch_lamp" and a.get("action") == "off" and a.get("lamp") == "both"),
    ("apaga las luces de las mesillas (es, after a lamp)", history_after_lamp("turn off the left bedside lamp", "off", "left"),
     "none", "apaga las luces de las mesillas",
     lambda n, a, c: n == "switch_lamp" and a.get("action") == "off" and a.get("lamp") == "both"),
    ("turn it on again (after a lamp)", history_after_lamp("turn off the left bedside lamp", "off", "left"),
     "none", "turn it on again",
     lambda n, a, c: n == "switch_lamp" and a.get("action") == "on" and a.get("lamp") == "left"),
    ("go through door 1 (cross, not sim_door)", [], "none", "go through door 1",
     lambda n, a, c: n == "cross_door"),
    # live 2026-10-19: "stop agent chair concept" went to the robot-stop fast path (now gated off: command_gate.h)
    ("stop agent chair concept", [], "none", "stop agent chair concept",
     lambda n, a, c: n == "agent_control" and a.get("action") == "stop" and "chair" in str(a.get("agent", ""))),
    # agent_control (2026-10-19): the person starts / stops / restarts agents from the chat; questions stay on agents
    ("restart the chair agent", [], "none", "restart the chair agent",
     lambda n, a, c: n == "agent_control" and a.get("action") == "restart" and "chair" in str(a.get("agent", ""))),
    ("stop retina", [], "none", "stop retina",
     lambda n, a, c: n == "agent_control" and a.get("action") == "stop" and "retina" in str(a.get("agent", ""))),
    ("arranca el agente de las mesas (es)", [], "none", "arranca el agente de las mesas",
     lambda n, a, c: n == "agent_control" and a.get("action") == "start" and "table" in str(a.get("agent", ""))),
    ("is the chair agent running (no control)", [], "none", "is the chair agent running?",
     lambda n, a, c: n != "agent_control"),
    # live 2026-10-19: "can you start agents?" got "I cannot start agents directly", and "start refrigerator_concept"
    # (then missing from the list) got the same excuse without a call
    ("can you start agents (yes)", [], "none", "can you start agents?",
     lambda n, a, c: n is None and re.search(r"\b(cannot|can't|can not|unable)\b", c.lower()) is None
     and "start" in c.lower()),
    ("start refrigerator_concept", [], "none", "start refrigerator_concept",
     lambda n, a, c: n == "agent_control" and a.get("action") == "start" and "refrigerator" in str(a.get("agent", ""))),
    ("start an agent not in the list", [], "none", "start kitchen_metaconcept",
     lambda n, a, c: n == "agent_control" and "kitchen" in str(a.get("agent", ""))),
    # a plain "yes" to agent_control's question never reaches the model: the session carries it out (fast path,
    # chat_session.cpp 1a) — the model answered it by claiming "stopped" without calling the tool (eval 2026-10-19)
    ("no to stopping the controller",
     [{"role": "user", "content": "stop the controller agent"},
      {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "agent_control",
                                                                         "arguments": {"action": "stop", "agent": "controller"}}}]},
      {"role": "tool", "tool_name": "agent_control", "content": "NOT DONE: ask the person \"Stop controller? The robot "
       "stops moving until it is back.\" and call agent_control again with the same arguments only if they answer yes."},
      {"role": "assistant", "content": "Stop controller? The robot stops moving until it is back."}], "none",
     "no, leave it",
     lambda n, a, c: n != "agent_control"),
    ("all agents up", [], "none", "are all the agents up?",
     lambda n, a, c: n == "agents" or (n is None and "door_concept" in c and re.search(r"degraded", c.lower()) is not None)),
    ("list running agents", [], "none", "list the running agents",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    ("is retina running", [], "none", "is retina running?",
     lambda n, a, c: n == "agents" or (n == "inspect" and "retina" in str(a.get("node", "")).lower())
     or (n is None and re.search(r"\byes\b|is running|is alive", c.lower()) is not None)),
    ("which programs run", [], "none", "which programs are running right now?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    ("controller alive", [], "none", "is the controller alive?",
     lambda n, a, c: n == "agents" or (n == "inspect" and "controller" in str(a.get("node", "")).lower())
     or (n is None and re.search(r"\byes\b|is running|is alive", c.lower()) is not None)),
    ("agentes vivos WM (es)", [], "none", "¿cuántos agentes hay vivos en la WM?",
     lambda n, a, c: n in ("agents", "graph_summary") or (n is None and (lists_agents(c) or re.search(r"\b(10|ten|diez)\b", c.lower()) is not None))),
    ("room_concept cpu", [], "none", "what is the CPU load of room_concept?",
     lambda n, a, c: n == "agents" or (n == "inspect" and "room_concept" in str(a.get("node", "")).lower())),
    # live 2026-10-18: answered with the four EXAMPLE names of the old agents() description, no call.
    ("what agents are alive", [], "none", "what agents are alive?",
     lambda n, a, c: n == "agents" or (n is None and lists_agents(c))),
    ("which agent is degraded", [], "none", "is any agent in trouble?",
     lambda n, a, c: n == "agents" or (n is None and "door_concept" in c)),
    ("agent memory use", [], "none", "how much memory is the controller using?",
     lambda n, a, c: n == "agents" or (n == "inspect" and "controller" in str(a.get("node", "")).lower())),
    ("ricoh frame rate", [], "none", "what is the frame rate of the Ricoh camera?",
     lambda n, a, c: (n == "sensors" and re.search("ricoh|360", str(a.get("name", "")).lower()) is not None)
     or (n is None and "15" in c)),
    ("ricoh resolution", [], "none", "what resolution does the 360 camera stream at?",
     lambda n, a, c: n == "sensors" and re.search("ricoh|360|^$", str(a.get("name", "")).lower()) is not None),
    ("fps de la cámara (es)", [], "none", "¿a cuántos fps va la cámara frontal?",
     lambda n, a, c: (n == "sensors" and re.search("zed|front|frontal|^$", str(a.get("name", "")).lower()) is not None)
     or (n is None and re.search(r"29[.,]9|30", c) is not None)),
    ("working memory", [], "none", "how many nodes are in your working memory?",
     lambda n, a, c: n == "graph_summary"),
    ("inspect a node", [], "none", "show me all the attributes of door_1",
     lambda n, a, c: n == "inspect" and str(a.get("node", "")) == "door_1"),
    ("look behind you", [], "none", "what do you see behind you?",
     lambda n, a, c: n == "look" and str(a.get("camera", "")) == "360"),
    # episodic memory: what happened earlier goes to the memory tools, never to the live STATE or a guess.
    ("what did you do this morning", [], "none", "what did you do this morning?",
     lambda n, a, c: n == "episodes"),
    ("what did you do today", [], "none", "what have you done today?",
     lambda n, a, c: n == "episodes" or (n is None and re.search(r"\b(2|two)\b", c.lower()) is not None)),
    ("since 10:00", [], "none", "what missions did I give you since 10:00?",
     lambda n, a, c: n == "episodes" and str(a.get("since", "")).startswith("10:00")),
    ("qué hiciste hoy (es)", [], "none", "¿qué has hecho hoy?",
     lambda n, a, c: n == "episodes" or (n is None and re.search(r"\b(2|dos)\b", c.lower()) is not None)),
    ("how often door shut", [], "none", "how often was door_1 shut?",
     lambda n, a, c: n == "outcome_stats" and str(a.get("target", "")) == "door_1"),
    ("how often crossing failed", [], "none", "how often have door crossings failed?",
     lambda n, a, c: n == "outcome_stats" and "cross" in str(a.get("kind", "")).lower()),
    ("last time at door_0", [], "none", "when did you last go through door_0?",
     lambda n, a, c: n == "last_episode" and str(a.get("target", "")) == "door_0"
     or (n == "episodes" and str(a.get("target", "")) == "door_0")),
    ("details of an episode", [], "none", "tell me more about episode 20261017-3",
     lambda n, a, c: n == "episode" and str(a.get("id", "")) == "20261017-3"),
    # the human at the chat (spec 2026-11-11-human-model): claims go to human_claim (shown as a read-back, stored only
    # after a yes); using "my chair" is a normal tool call with "my chair" as the object; a given name is NOT a claim.
    ("that's my chair", [], "none", "that's my chair",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "owns" and re.search(r"that|chair", str(a.get("object", "")).lower()) is not None),
    ("my name is Pablo", [], "none", "my name is Pablo",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "name" and str(a.get("name", "")).strip() == "Pablo"),
    ("not my chair", [], "none", "that is not my chair",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "disowns"),
    ("go to my chair", [], "none", "go to my chair",
     lambda n, a, c: n == "approach_object" and "my chair" in str(a.get("object", "")).lower()),
    ("where is my chair", [], "none", "where is my chair?",
     lambda n, a, c: n == "where_is" and "my chair" in str(a.get("name", "")).lower()),
    ("reading chair is not a claim", [], "none", "call it the reading chair",
     lambda n, a, c: n != "human_claim"),
    # place preferences (2026-12-08): where to go or not is a prefers claim; how to move is not
    ("never the bathroom", [], "none", "never go into the bathroom",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "avoid_room"
     and str(a.get("level", "")) == "never" and "bathroom" in str(a.get("object", "")).lower()
     and str(a.get("scope", "always")) in ("always", "")),
    ("rather not door_2", [], "none", "I'd rather you didn't use door_2",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "avoid_door"
     and str(a.get("level", "")) == "rather" and "door_2" in str(a.get("object", "")).lower()),
    # motion preferences (2026-12-11): how to move is a prefers claim too; a number only if the person said one
    ("go slower", [], "none", "go slower",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "max_speed"
     and not a.get("value")),
    ("no faster than 0.3", [], "none", "don't go faster than 0.3",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "max_speed"
     and abs(float(a.get("value", 0) or 0) - 0.3) < 1e-6),
    ("a metre from the table", [], "none", "keep a metre from the table",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "clearance"
     and abs(float(a.get("value", 0) or 0) - 1.0) < 1e-6 and "table" in str(a.get("object", "")).lower()),
    ("slow near that chair", [], "none", "when passing by that chair, slow down",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "prefers" and str(a.get("pref", "")) == "slow_near"
     and "chair" in str(a.get("object", "")).lower() and not a.get("value")),
    ("go to the kitchen is not a preference", [], "none", "go to the kitchen",
     lambda n, a, c: not (n == "human_claim" and str(a.get("kind", "")) == "prefers")),
    # reported evidence (2026-12-08): what they say about the world is an observes claim; I shut it is not a preference
    ("door_2 is shut", [], "none", "door_2 is shut",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "observes" and str(a.get("predicate", "")) == "door_shut"
     and "door_2" in str(a.get("object", "")).lower()),
    ("the chair in the kitchen is gone", [], "none", "the chair in the kitchen is gone",
     lambda n, a, c: n == "human_claim" and str(a.get("kind", "")) == "observes" and str(a.get("predicate", "")) == "gone"
     and "chair" in str(a.get("object", "")).lower()),
    ("I shut door_2 is not a preference", [], "none", "I shut door_2",
     lambda n, a, c: not (n == "human_claim" and str(a.get("kind", "")) == "prefers")),
]


def cpp_tool_text(name):
    """Every string literal of chat_session.cpp's tool_def(name, ...) block, joined (adjacent literals concatenate in C++)."""
    src = (ROOT / "src/chat_session.cpp").read_text()
    i = src.index(f'tool_def("{name}",')
    block = src[i:src.index("tools.append(", i)]
    lits = re.findall(r'"((?:[^"\\]|\\.)*)"', block)
    text = "".join(lits).encode().decode("unicode_escape").encode("latin-1").decode("utf-8")
    props = set(re.findall(r'\{"(\w+)", QJsonObject\{\{"type"', block))
    return text, props


def mirror_check(names=("human_claim", "track_person", "switch_lamp")):
    """The tools this file mirrors by hand must say what the agent sends, and the request must use the agent's num_ctx and
    model (etc/config.toml [LLM]): otherwise the LLM cases test a different prompt than the agent sends."""
    bad = []
    cfg = tomllib.loads((ROOT / "etc/config.toml").read_text())["LLM"]
    if NUM_CTX != int(cfg["num_ctx"]):
        bad.append(f"num_ctx {NUM_CTX} != config {cfg['num_ctx']}")
    if DEFAULT_MODEL != cfg["model"]:
        bad.append(f"default model {DEFAULT_MODEL} != config {cfg['model']}")
    mine = {t["function"]["name"]: t["function"] for t in tools()}
    for name in names:
        text, props = cpp_tool_text(name)
        f = mine[name]
        if f["description"] not in text:
            bad.append(f"{name}: description differs")
        got = f["parameters"]["properties"]
        if set(got) != props:
            bad.append(f"{name}: properties {sorted(got)} != agent {sorted(props)}")
        for k, v in got.items():
            if "description" in v and v["description"] not in text:
                bad.append(f"{name}.{k}: description differs")
            if "enum" in v and "".join(v["enum"]) not in text:
                bad.append(f"{name}.{k}: enum differs")
    for b in bad:
        print("FAIL mirror:", b)
    print("check_llm_tools mirror: " + ("PASS" if not bad else f"{len(bad)} FAIL"))
    return 0 if not bad else 1


def main():
    sys_tokens = None
    results = []
    lat = []
    only = re.compile(os.environ.get("ONLY", ""))   # ONLY=regex runs just the cases whose label matches
    for label, hist, last_move, text, ok, *extra in (c for c in CASES if only.search(c[0])):
        for k in range(REPEATS):
            msgs = [{"role": "system", "content": system()}] + hist + [{"role": "user", "content": text},
                                                                       {"role": "system", "content": state(last_move, *extra)}]
            t0 = time.monotonic()
            r = ask(msgs)
            lat.append(time.monotonic() - t0)
            if sys_tokens is None and not hist:
                sys_tokens = r.get("prompt_eval_count")
            n, a = first_call(r)
            content = r.get("message", {}).get("content", "")
            good = ok(n, a, content)
            results.append(good)
            shown = f"{n}({json.dumps(a)})" if n else f"text: {content.strip()[:110]!r}"
            print(f"{'PASS' if good else 'FAIL'}  {label:<30} -> {shown}")
    sm = system()
    print(f"\nsystem message: {len(sm)} chars; STATE: {len(STATE)} chars; tools JSON: {len(json.dumps(tools()))} chars")
    print(f"prompt_eval_count (system + tools + one user line + STATE): {sys_tokens} tokens")
    ls = sorted(lat)
    print(f"latency: median {statistics.median(ls):.2f} s, mean {statistics.mean(ls):.2f} s, "
          f"max {ls[-1]:.2f} s (first call includes any cold load: {lat[0]:.2f} s)")
    if BACKEND == "anthropic":
        print_anthropic_totals(lat)
    print(f"{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(mirror_check() if "--mirror-check" in sys.argv[1:] else main())
