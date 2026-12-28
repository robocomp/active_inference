# LTHM · Long-term human memory

LTHM uses the C++ RoboComp GenericWorker and SpecificWorker lifecycle,
GRAFCET states and shared presence coordinator used by LTSM and LTOM.
The native worker and offline CLI share the same SQLite implementation.
Python is only used by the test harness.
See [human estimation in shadow mode](../human_concept/SHADOW.md) for configuration, comparison reports and limb transfer.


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

## Persistent calibration and identity suggestions

Start the rebuilt human_concept and LTHM workers together. The former publishes
human_bones_m on WM person nodes. Each segment needs five accepted calibration
updates before publication. The seven values in metres are upper arm, forearm,
thigh, calf, full shoulder width, full hip width and torso length. Zero means
unavailable. Replay accepts a bones_m array in the optional metrics object.

    ./run.sh encounters
    ./run.sh create Ana
    ./run.sh link 1 1
    ./run.sh bones 1
    ./run.sh identify 2

Substitute real IDs. Enrol only a verified encounter. The bones command takes
a profile ID and reports means, population standard deviations and track counts.
Identify takes an encounter ID. The live agent also emits identity JSON to
stdout every two seconds for active tracks. The confirmed field reflects the
operator's link. The suggestion field is advisory and never changes identity,
trajectory or calibration. Use link or unlink to correct associations.

SQLite keeps the latest supported length per segment per encounter, including
anonymous encounters. Profile statistics are derived from current links using
one latest estimate per session, WM node and tracker for each segment. Profile
edits apply immediately. Identification excludes that entire query track within
the session. Restarting LTHM starts a new session even if WM remains live.
Older encounters without length measurements cannot be scored. The fitter
still initializes each new track from observations. A speculative identity
never feeds back into the measurements being scored.

The model compares each segment difference under two zero-mean Gaussian
models. Within-person variance is the measured profile variance plus the
square of a 15 mm + 2.5% noise floor. The alternative adds variance equal to
the square of 15% of mean length. Half the sum of log likelihood ratios
discounts correlated lengths. Unknown has half the prior mass. Eligible
profiles share the other half. At least five shared lengths are required.
Without eligible profiles unknown receives all mass. A suggestion requires
0.85 posterior weight. These are experimental assumptions, not empirically
calibrated probabilities. Similar bodies can be indistinguishable and tracks
are scored independently. Never use these scores for access control.

The database now includes physical measurements. Unlink removes their
contribution to the named profile but retains anonymous measurements and
audit records. Keep test databases and identity logs private.

## DINOv3 appearance atlas in shadow mode

Run the rebuilt Retina and LTHM from their component directories. Retina uses
the shared common/view_atlas ViewEncoder and make_crop with the ONNX model
and external data under retina/models/dinov3. HumanPose.dino in
retina/etc/config.toml enables extraction alongside HumanPose.enabled.
Set dino to false to skip extraction. Existing galleries remain available.

The ZED perception worker samples fresh poses at roughly one second intervals
and runs CPU inference inline on that worker. It requires a unique overlapping
person segmentation and at least five supported joints. It skips held poses,
ambiguous masks, small crops and severe clipping. The skeleton node carries
frame ID, tracker key, quality and 384 floats per accepted view. LTHM requires
a matching frame and unique tracker key. Because it polls WM, some views can
be missed. A detector index can be reused across frames when tracking is
unavailable. Check track continuity before confirming an encounter.

    ./run.sh atlas 1
    ./run.sh identify-bones 2
    ./run.sh identify 2

The first command lists view metadata for profile 1. The next two compare the
same encounter with and without appearance. Replay metrics may include a
384-component unit vector named dinov3 and view_quality in [0.45,1].

SQLite stores up to eight masked crop embeddings per encounter. Cosine
similarity of at least 0.96 counts as a repeat. Prefer higher quality views.
A profile gallery uses up to 24 recent views from confirmed links, with the
query track excluded when scoring. This is a set of exemplars without explicit
orientation or outfit labels. Unlink removes the encounter from the profile
gallery and preserves its anonymous views. No images are stored by the atlas.
Treat descriptors as sensitive data. They are present on working memory and
in the local database until removed.

For each query exemplar, find the highest cosine similarity to a gallery view.
The provisional appearance log weight is 14 times (cosine minus 0.8), clipped
to [-1.5, 2.5], scaled by the lower view quality and an exponential decay
with a seven-day time constant. Average these weights across query exemplars.
Add that average to the tempered bone log ratio. With fewer than five bone
dimensions a visual match alone can enter the ranking. Without comparable
views the original bone-only rules apply. This is a heuristic model requiring
validation on held-out people, viewpoints and outfit changes.

All identity output is advisory JSON with shadow=true. No suggestion modifies
links, trains a profile, changes WM identity or updates the fitter. Only explicit
link commands enroll encounters. A confident match does not establish identity.

Run retina/tests/run_human_appearance.sh for the real ONNX crop test, plus
the LTHM tests above for score fusion, gallery limits and isolated DDS checks.

## Regional clothing colour in shadow mode

Retina computes three colour histograms for each accepted DINOv3 view. The
torso uses the shoulder and hip polygon, the legs follow hip–knee–ankle
segments and footwear uses masked patches below the ankles. The footwear
region is approximate because the skeleton lacks toe points. Cropped feet,
low-confidence joints and regions with insufficient mask support may be absent.
All regions are intersected with the same person mask as the DINO crop.

The shared colour_hist function uses 16 hue by 4 saturation bins. It takes
square roots and normalizes to unit length. Brightness is omitted, so black,
grey and white may be hard to distinguish. The skeleton_region_hs attribute
carries frame, tracker and three consecutive 64-bin vectors. Replay accepts
the 192 values as region_hs alongside dinov3 and view_quality. An all-zero
region means missing. Atlas rows expose region_mask with bits 1 for upper
body, 2 for lower body and 4 for footwear. Existing DINO-only rows remain
usable. Regional vectors follow the same storage and deletion rules as the
corresponding DINO view.

Compare one anonymous encounter against the confirmed gallery with

    ./run.sh identify-bones 3
    ./run.sh identify-dino 3
    ./run.sh identify 3

The three commands score bones, bones plus DINO, and all three sources
respectively. The last reports upper_hs, lower_hs and footwear_hs for shared
regions and a separate colour_log_weight. Each probe uses the same gallery
view selected by DINO. Each shared region contributes (2 × similarity − 1)
weighted by quality and a one-day exponential decay. The provisional region
weights are 0.45, 0.40 and 0.15 respectively. Missing regions contribute zero.
Averaging across probes bounds the total colour contribution to ±1 in log
weight. Colour cannot create a candidate alone. These scores remain advisory
and require validation on real outfit, lighting and viewpoint changes.
