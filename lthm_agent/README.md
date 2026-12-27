# LTHM · Long-term human memory

LTHM uses the C++ RoboComp GenericWorker and SpecificWorker lifecycle,
GRAFCET states and shared presence coordinator used by LTSM and LTOM.
The native worker and offline CLI share the same SQLite implementation.
Python is only used by the test harness.

## Build

From this directory use the same RoboComp, DSR, Ice and Qt 6 environment
as LTOM, with Qt SQL and its QSQLITE driver installed.

    cmake -S . -B build
    cmake --build build -j4
    QT_QPA_PLATFORM=offscreen ./run.sh live --startup-check

The startup check runs without attaching to DDS. The generated worker
defers graph construction until initialize() for this reason. Preserve
this customization if regenerating the component from the CDSL.

## First live test

Start working memory, Retina with human pose enabled and human_concept.
Check that skeleton_frame_id advances on the semantic_grid node named
skeleton and that a person node has human_detection_alive set.

    ./run.sh live

The equivalent direct launch is `bin/lthm_agent etc/config.toml`.
Run one worker per deployment. The optional graph viewer is disabled by
default. Set graph to true under [Agent.lthm] to enable it. For a separate
experiment use `./run.sh --db /path/to/test.sqlite live` and pass the same
--db to inspection commands. The native binaries use LTHM_DB for this override.

Use Ctrl+C to stop. In another terminal in this directory run

    ./run.sh encounters
    ./run.sh surprises

Observe one person, then two in the same room for over three seconds.
Expect anonymous encounters, a co_presence event on stdout and a row in
surprises. Expect no automatically named profiles. Check the room RT parent
against the scene. The parent can lag behind room transitions.

Agent 39 owns only its presence node `lthm_agent 39` in WM domain 0.
It reads person and skeleton data and seeds domain 7 from lthm_root.json.
Check etc/config.toml for deployment conflicts. Only confirmed profile names
are mirrored as root → has → lthm_person_ID on domain 7 every two seconds.
Use an isolated, trusted DDS network since peers can read names.
LTOM human_1, chat claims and preferences remain independent.

## Offline walkthrough

    db=$(mktemp -d)/demo.sqlite
    ./run.sh --db "$db" replay tests/pair.jsonl
    ./run.sh --db "$db" encounters
    ./run.sh --db "$db" create Ana
    ./run.sh --db "$db" link 1 1
    ./run.sh --db "$db" history 1
    ./run.sh --db "$db" rename 1 Anna
    ./run.sh --db "$db" unlink 1
    ./run.sh --db "$db" edits

Link takes encounter ID then profile ID. Use actual IDs from encounters and
profiles in a populated database. Only link after independent confirmation.
Replay expects ordered epoch milliseconds and lists of [node ID, tracker ID,
room name or null]. Each invocation starts a new session.

## Interpretation and storage

* The first retained frame and repeated frame IDs are ignored. Each live
  observation uses local receipt time and requires a matching skeleton ID
  and live person node. Continuous observations share an encounter until a
  room change, gap over two seconds or process restart. Tracker swaps and
  detection index reuse within a gap can still mix people.
* A surprise is one candidate per pair of encounters with sustained
  same-room observations. Three people can yield three pairs. No distance
  test, VLM call or activity classification runs here.
* History lists linked encounters, then counts distinct local days by room
  and start hour for encounters with positive duration. observed_days counts
  linked days with any known room in that hour. These describe sampling
  coverage and possible routines. They cannot establish absence or habits
  during unobserved periods.
* Default storage is ~/.local/state/cortex/lthm.sqlite. No images or
  keypoints are stored. IDs, names, edits and times persist in plaintext
  indefinitely. Unlink preserves the audit trail. Use a disposable --db
  for experiments and remove it after stopping all users of that database.

## Verification

    python3 -m unittest discover tests
    python3 tests/smoke_dsr.py

The smoke test requires Python 3.11+, NumPy and pydsr and seeds DDS domains 87 and 88.
Reserve both for testing.

## Observations and trajectories

    ./run.sh encounters
    ./run.sh observations 1
    ./run.sh trajectory 1

Observations takes an encounter ID, including anonymous encounters. Trajectory
takes a profile ID and returns time-ordered samples from currently linked
encounters. Unlink removes the segment from that profile and preserves the
original evidence. Existing databases gain the observations table at startup.
Older encounters have no retroactive samples.

Each accepted poll records receipt time in epoch milliseconds, skeleton frame,
model generation, detection confidence, uncertainty trace, free energy, room RT
translation in metres and three fitted joint features. Missing values are null.
Encounter span includes brief detection gaps. Positions count samples with RT,
including repeated values. Split paths at nulls and encounter boundaries.
Never draw a line between rooms. Model and skeleton updates are asynchronous.
Repeated generations are correlated. RT has a horizontal dead band and may
miss height changes. Knee angles approach 180 degrees for straight legs.
Torso angle is measured from room +Z. These are fitted features, with no
posture or activity label attached. Replay rows accept an optional fourth
object with the same numeric fields, e.g. [10,1,"room_1",{"x_m":1,"y_m":2,"z_m":1}].

At 200 ms polling the database can grow by 18,000 rows per continuously
visible person per hour. Use a disposable database for trials. History and
trajectory queries currently load all matching rows into memory.
