// door_core.h — DoorCore: door_concept's per-cycle DECISION logic with no DSR / Qt / Ice / media dependency, driven by
// one DoorCycleInput per compute() cycle (docs/superpowers/specs/2026-10-21-door-core-replay-design.md).
//
// ★WHAT IS IN IT NOW (Task 4 of .superpowers/sdd/2026-10-21-door-core-replay): the TRACKER slice — merge of duplicate
// instances, the shared InstanceTracker's birth/association bookkeeping, the evidence association (Pass 1 / Pass 2),
// and the birth decision with its four suppressions (outside the room, not door-height, explained by a live door's
// swept arc or aperture, claimed by a live door) and the name a stored identity restores. Moved, not rewritten:
// specificworker.cpp's run_instance_tracker / merge_overlapping_instances, plus the two pieces of DoorFitter the
// birth rule leans on (frame_admissible and the ego-motion it reads; point_in_room).
//
// ★AND THE FIT (Task 4b): observe → run_inference → estimate_phi for every door the world offers, after the births —
// where compute() ran process_door_node — then one Phi decision per door (door_fit.h). The beliefs it builds are the
// ones the tracker associates with on the next cycle: step() produces each door's belief from the input alone.
// ★AND EXISTENCE (Task 5): once per NEW mask frame, each door's existence belief from the silhouette, the image
// geometry, P(detect) and the two priors; the Existence decision rows; the shared removal decision and its REMOVE rows
// (door_existence.h). The removal's graph half (identity, affordances, node) stays the world's: before_remove /
// remove_door.
// ★WHAT IS NOT IN IT YET, AND HOW IT GETS IN. Identity / room following / carry / restore / look
// (Task 6), affordances and the anchor (Task 7). The tracker and the fit read the state those slices own (which room,
// the room polygon, identities) and act on it (retire a merged door, hand a slice to a door, create and adopt a
// newborn, publish a fitted door). They do both ONLY through TrackerWorld below: live, SpecificWorker implements it over
// its DSR-bound instances; in the replay tool, a world rebuilt from the recorded decision log does. ★THE INSTANCES' FIT
// STATE (rc::DoorFitState) is still STORED by the world (live: DoorFitter::instances_, whose rc::DoorInstance derives
// from it and adds the DSR-bound affordance handles) and lent to the core by pointer for the cycle; it moves into the
// core with the slices that still read the DSR members. As each slice moves in, its part of TrackerWorld becomes core
// state and the interface shrinks.
//
// ★ONE CALL, IN THE ORDER THE OLD CODE RAN. step() = merge → associate → TrackerWorld::after_association() (live: the
// semantic/image pumps) → the existence update (Task 5; it ran there, between association and birth) → births → the fit of each
// door (begin_fit / fit / after_fit: live, after_fit is the old publish_door_cycle) → the Phi decisions. Effects on the
// world are made SYNCHRONOUSLY at the point the old code made them (a newborn is created and adopted before the next
// birth is judged: a second birth in the same cycle is tested against the first one's swept arc), and decisions reach
// the sink at the same point, so the DDEC stream keeps its order (IdentityUpsert written by the old identity code
// inside adopt_birth still lands between REACQUIRE and BIRTH).
// ★NODE IDS. A door node gets its DSR id when the adapter inserts it. The core asks for it through create_door() and
// gets the answer in the same call — the ruling's NodeIdAssigned, delivered synchronously, because birth is ATOMIC in
// this agent (create → adopt → own the birth slice in one cycle; decoupling those steps was the 403-birth churn the
// birth block's own comment records). The replay answers create_door() with the id the recorded run got.
#pragma once
#include <array>
#include <chrono>
#include <deque>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>
#include "door_cycle_io.h"
#include "ricoh_door_birth.h"
#include "sensing.h"
#include "door_fit.h"
#include "door_existence.h"   // the existence slice (Task 5): probes, SemanticField, ImageSource
#include "existence_update.h" // Task 8: one frame of evidence into one place belief
#include "door_decision.h"    // Task 8: the costed decision, the role, the cost estimator
#include "place_table.h"      // Task 8: the place table (the row is the belief)
#include "claim_memory.h"     // the cycle's claims, a pose that did not resolve held (owner 2026-12-14)
#include "door_mask_causes.h" // one-model: the four causes of a mask and their responsibilities
#include "../door_hypothesis_look.h" // one-model: the hypothesis look (spec §4): Alt, Member, Question
#include "../door_leaf_birth.h" // one-model: a side-on leaf points to an opening in its frame wall (spec §3.6)
#include "../door_config.h"   // rc::DoorConfig (plain struct)
#include "../door_model.h"    // rc::DoorState
#include "../door_belief.h"   // rc::DoorBelief (association_nll)
#include "../door_geometry.h" // rc::door::Aperture / LeafPose
#include "../../../common/instance_tracker/instance_tracker.h"   // rc::InstanceTracker (SHARED, Eigen-only)
#include "../../../common/exclusion/claims.h"                    // rc::exclusion::Claim (SHARED, pure)

namespace rc::door::core
{
/// etc/door_cost_events.csv (tools/door_costs_from_logs.py --events). kind: remove | rebirth (seconds since the removal of the place
/// it was seeded from, place = that removed row) | keep_episode (seconds) | crossed (the robot crossed this door). door = the LIVE door's
/// name; a C_delete sample is a rebirth whose door is later crossed (re-review N3 ruling: the crossing is the only in-data ground truth).
inline constexpr const char* kCostEventsHeader = "kind,t_wall_ms,room,place,x,y,seconds,door\n";


// ═══ THE WORLD THE TRACKER SLICE READS AND ACTS ON (state owned by slices not yet in the core) ════════════════════

/// One live door instance as the tracker sees it — exactly the fields run_instance_tracker read off rc::DoorInstance.
struct TrackedDoor
{
    std::uint64_t id = 0;
    std::string   name;
    rc::DoorState state{};                 // model.state(): leaf centre (cx,cy), aperture (ap_*), w, thickness
    rc::door::Aperture aperture{};
    rc::door::LeafPose leaf_pose{};
    float phi_est = 0.0f;
    bool  is_bearing_hypothesis = false;
    bool  ai2_initialized = false;
    const rc::DoorBelief* belief = nullptr;   // the AI2 belief when initialised; null ⇒ nothing to score association with
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
    bool  roi_valid = false;
    int   matched_frames = 0;
    int   assigned_mask_idx = -1;
};

/// A stored identity row (etc/door_identities.csv) matched by place in the current room.
struct IdentityMatch
{
    std::string name;
    Vec2f xy = Vec2f::Zero();
};

/// What the tracker asks the world to create (DoorSceneGraph::create_instance_from_detection's arguments).
struct BirthRequest
{
    Vec3f centroid = Vec3f::Zero();        // room frame
    std::uint64_t room_id = 0;
    std::string preferred_name;            // an identity's name; empty = a fresh counter name
    int slice = -1;
};

/// The per-cycle numbers the dashboard and the remembered-door look read (ev_g_, look_new_frame_, look_dets_xy_).
struct TrackerCycleInfo
{
    int  mask_frame_id = -1;
    int  total_slices = 0;
    int  class_dets = 0;                   // "door" detections offered to the tracker
    int  assigned = 0;                     // of them, assigned to a track by the InstanceTracker
    int  tracker_births = 0;               // InstanceTracker promotions (before the suppressions)
    int  tracker_deaths = 0;
    int  merges = 0;
    bool new_frame = false;                // a NEW mask frame arrived this cycle (birth evidence counts it once)
    std::vector<Vec2f> dets_xy;            // this frame's door detections (room frame)
};

class TrackerWorld
{
public:
    virtual ~TrackerWorld() = default;
    // ── read: room following (Task 6), the fit, identities (Tasks 5/6) ──
    [[nodiscard]] virtual std::uint64_t room_id() const = 0;
    /// The room-containment prior's polygon (empty = none loaded: no prior). The core hands it to its fit each cycle.
    [[nodiscard]] virtual std::vector<Vec2f> room_polygon() const = 0;
    /// The live instances' fit state, in the agent's own iteration order (DoorFitter::instances_, an unordered_map:
    /// association ties and the Phi rows follow it). Lent for the cycle; the world owns them.
    [[nodiscard]] virtual std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> fit_states() const { return {}; }
    /// The live instances as the tracker sees them — by default tracked_view() of fit_states(). (A tracker-only test
    /// world may override this instead and hold no fit state.)
    [[nodiscard]] virtual std::vector<TrackedDoor> doors() const;
    [[nodiscard]] virtual std::optional<IdentityMatch> match_identity(const Vec2f& xy) const = 0;
    // ── act ──
    virtual void retire(std::uint64_t id) = 0;                           // a merged duplicate: affordances + fit + node
    virtual void set_assigned_mask(std::uint64_t id, int slice) = 0;     // -1 = none this cycle
    /// One-model: how much of the assigned mask this door explains (ρ in [0,1]); weights the fit's support sample. 1 = the whole mask
    /// (flag off: always). A world that does not carry it ignores it and the fit takes every mask whole, as before.
    virtual void set_mask_responsibility(std::uint64_t /*id*/, float /*rho*/) {}
    /// The old code between association and births (live: semantic/RGB/depth pumps, actuation UI, detect probe). The
    /// cycle's tracker numbers are final at this point. The core's existence update (which may remove doors) follows it.
    virtual void after_association(const TrackerCycleInfo& info) = 0;
    /// Create the door node; 0 = the insert failed (nothing else happens for that birth). ★Live, the insert ALSO builds
    /// the instance (modify_node_slot runs synchronously inside it → ensure_instance, pre-belief box at (0, 0), no seed);
    /// a world that replays the agent must do the same (tools/door_replay.cpp).
    virtual std::uint64_t create_door(const BirthRequest& r) = 0;
    /// Materialise the newborn's instance NOW, hand it its birth slice, note its identity; its name, or nullopt if the
    /// node could not be read back (no instance this cycle). Live it runs DoorFitter::ensure_instance, which builds the
    /// fit state through DoorCore::fit().init_instance (the birth seed the core noted places it).
    virtual std::optional<std::string> adopt_birth(std::uint64_t id, int slice, const Vec3f& centroid) = 0;
    // ── the fit (Task 4b) — what compute()'s door loop did around process_door_node's fit ──
    /// The doors to fit this cycle, in the order to fit them (live: the graph's "door*" object nodes that are not a
    /// mirror, not the passage anchor, not held).
    virtual std::vector<std::uint64_t> fit_targets() { return {}; }
    /// Make sure the door has an instance (live: ensure_instance + the dashboard series and the canvas placement) and
    /// lend its fit state; nullptr = skip it this cycle.
    virtual rc::DoorFitState* begin_fit(std::uint64_t) { return nullptr; }
    /// A door the fit updated this cycle (live: publish_door_cycle — persist the belief, convergence, the epistemic step).
    virtual void after_fit(std::uint64_t, const DoorObservation&, float /*free_energy*/) {}
    // ── the existence slice (Task 5) ──
    /// Right after after_association (where the worker pumps its RGB / depth ingestors): hand the frames the existence
    /// checks score. Live: the ingestors' frames (ImageSource::stage_live). A replay stages nothing — the core already
    /// applied the tape's recorded patches (observe_media).
    virtual void stage_images(ImageSource&) {}
    /// An existence REMOVE is about to be decided for this door (its REMOVE decision follows this call): the world's
    /// half that ran BEFORE the old REMOVE row — live, the stored identity it forgets and the
    /// affordance-withdrawal decision rows.
    virtual void before_remove(std::uint64_t /*id*/) {}
    /// Remove the door (after its REMOVE decision; also for an id the core no longer holds): live, the phantom DEATH
    /// record, the affordance nodes, forget the fit state, delete the node. The world must stop lending its fit state.
    virtual void remove_door(std::uint64_t id, float logodds) = 0;
};

/// The tracker's view of one fit state (what CoreWorld::doors() built off rc::DoorInstance, field for field).
[[nodiscard]] TrackedDoor tracked_view(std::uint64_t id, const rc::DoorFitState& inst);

// ═══ THE CORE ════════════════════════════════════════════════════════════════════════════════════════════════════

struct DoorCoreConfig
{
    rc::DoorConfig door{};   // the agent's whole config (door_config_fields.h reads it; the replay rebuilds it)
};

/// Where decisions and diagnostic rows go AS THEY ARE MADE (live: the DDEC log + door_events.csv, stdout, the dets CSV).
struct DoorCoreSinks
{
    std::function<void(const rc::door::DoorDecision&)> decision;
    std::function<void(const DiagRow&)> diag;   // stream "stdout" (line ends in '\n') or a CSV file name
    /// The input recorder's image hooks (live: InputSnapshot::note_images / note_roi), called where the old existence
    /// update called them. Unset ⇒ nothing is noted.
    std::function<void(const ImageUseNote&)> image_use;
    std::function<void(const ImageRoiNote&)> image_roi;
};

/// Where the "door" slices of one source go on the way to a birth (cumulative; observation-only, changes nothing).
struct SourceCounters
{
    long slices = 0, door = 0, no_support = 0, bearing_only = 0, no_cam = 0, no_wall = 0, pushed = 0, pos_ev = 0;
    double w_wall = 0.0, w_pool = 0.0, ev = 0.0, ev_max = 0.0;
    double agree_shut = 0.0, agree_open = 0.0;   // sums of the ricoh slice's two range-likelihood terms (ricoh_range: wall agreement, open-leaf offset)   // sums of: wall/variance weight, pooled-view factor, birth evidence
};

/// PF3: where one step()'s wall time goes, summed over the cycles since the last reset. DIAGNOSTIC ONLY — the core reads
/// no clock for any decision (spec §3.3); these stamps feed a log line and nothing else. The World* stages are the
/// callbacks into the world (live: graph writes, dashboard, pumps), so a live cost line separates the core's own work
/// from the adapter's.
struct StepProfile
{
    enum Stage : int { Media, Setup, Merge, Associate, WorldAssoc, Existence, Births, Observe, Infer, WorldFit, Compete, kN };
    static constexpr std::array<const char*, kN> kNames{"media", "setup", "merge", "assoc", "w_assoc", "exist", "births",
                                                        "observe", "infer", "w_fit", "compete"};
    std::array<double, kN> ms{};
    long steps = 0;
    void add(Stage s, std::chrono::steady_clock::time_point t0)
    { ms[s] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
};

class DoorCore
{
public:
    [[nodiscard]] const StepProfile& profile() const { return prof_; }
    void reset_profile() { prof_ = {}; }
    explicit DoorCore(const DoorCoreConfig& cfg);
    DoorCore(const DoorCore&) = delete;              // the fit holds references into this object
    DoorCore& operator=(const DoorCore&) = delete;

    /// The fit's stdout lines and CSV rows go to sinks.diag too (streams "stdout", "ai2_log.csv", "ai2_log_phi.csv").
    void connect(TrackerWorld* world, DoorCoreSinks sinks = {});
    [[nodiscard]] const SourceCounters& counters(int source) const { return counters_[source != 0 ? 1 : 0]; }

    /// Take the cycle's media (mask packet, bpearl sweep) into the views. step() calls it; call it ALONE on a cycle
    /// whose decision step does not run (no room) — see sensing.h.
    void observe_media(const DoorCycleInput& in);

    /// One cycle of the slices the core owns: the tracker (Task 4), the existence update (Task 5, between the association
    /// and the births, where the old code ran it) and the fit (Task 4b). Requires connect().
    DoorCycleOutput step(const DoorCycleInput& in);

    /// The fit: its per-door functions are called by the world too (ensure_instance → init_instance),
    /// and the adapter's DoorFitter shares its room polygon.
    [[nodiscard]] DoorFit& fit() { return fit_; }
    /// The cycle's clock and camera, for fit calls the adapter makes OUTSIDE step() in the same cycle (a restore or a
    /// carry builds an instance before the step runs). step() and observe_media() set them too.
    void set_cycle_views(const DoorCycleInput& in);

    [[nodiscard]] const TrackerCycleInfo& tracker_info() const { return info_; }

    // ── Task 8: the existence model's tables. The detector rates are loaded at start and FIXED for the session (refit offline from the
    //    per-view logs); only the costs (C_keep / C_delete) are learned online and saved on a graceful shutdown; a replay
    //    keeps the compiled defaults) ──
    /// The per-camera detector model: door_detectors.csv's values, FIXED for the session (fix round 3, ruling).
    [[nodiscard]] const DetectorTable& detectors() const { return detectors_; }
    void set_detectors(const DetectorTable& t) { detectors_ = t; places_.set_geometry_mu1_sd(t.geometry.mu1_sd); }
    /// One-model: the per-wall Beta rates learned from the remembered rooms (door_memory_rooms.h); the seeds until then.
    void set_wall_rates(const WallRates& r) { rates_ = r; }
    /// C_keep / C_delete are FIXED within a session: set once from etc/door_costs.csv at start (written offline by tools/door_costs_from_logs.py).
    void set_costs(CostEstimator c) { costs_ = std::move(c); }
    [[nodiscard]] const CostEstimator& costs() const { return costs_; }
    [[nodiscard]] PlaceTable& places() { return places_; }
    /// A door restored from an ltsm note keeps its revisit history: the note's place row (visit, sighted_ms, L, place) is written
    /// into the table (one row per (room, name): the identity-only row of the same place is replaced, never duplicated), and the
    /// visit counter moves past the row's visit so its first re-detection IS a revisit (PlaceTable::sample_revisit wants row.visit < visit).
    /// No sample is taken here: the restore is not an observation of the place.
    void adopt_remembered_place(PlaceRow row) { visit_ = std::max(visit_, row.visit + 1); places_.upsert(std::move(row)); }
    /// A pending birth candidate (spec §3.1: the belief lives from the first candidate observation): its θ, belief and room.
    struct Candidate
    {
        std::uint64_t key = 0;
        std::string room;
        Vec2f xy = Vec2f::Zero();
        float var = 0.f;                         // its place variance (the detection's)
        rc::DoorFitState theta;
        PlaceBelief belief;
        std::optional<std::int64_t> seeded_from_removed_ms;   // the removed row it was seeded from (C_delete sample at birth)
        float width_meas = 0.f, width_sd = 0.f;   // the blob's measured width (m) and its sd (the detection noise, widened by truncation)
        bool  size_resolved = false;             // false: the support gave no extent - no size estimate, so the size term is 0
        float best_size = std::numeric_limits<float>::lowest();   // the best size term any frame gave: a clipped blob only understates the width (clean25)
        bool wall_seed = false;                  // seeded along a wall of a room with no known door (no detection needed; spec 2026-11-09)
        std::string seeded_name;                 // the place row it was seeded from (the revisit sample is taken at birth, per visit)
        bool leaf_born = false;                  // one-model: seeded from a side-on LEAF; theta.aperture is its frame-wall aperture and theta.leaf the leaf's pose (phi known)
        /// one-model: the base rate the REFUSAL is judged under: the live doors' charge only (wall_base_rate over the doors' p), not the wall's count
        /// posterior. A place is refused by its own evidence and by the doors that exist, never by the other undecided places that share the wall's
        /// probability with it (four evidence-free seeds on one wall each hold about a quarter of it: diluted, not refuted). NaN until assigned.
        float base_open = std::numeric_limits<float>::quiet_NaN();
    };
    [[nodiscard]] const std::vector<Candidate>& candidates() const { return candidates_; }
    /// The candidate key a door was born from (0: none): a question about the candidate carries on, under the same identity, as the question about the door.
    [[nodiscard]] std::uint64_t door_origin(std::uint64_t door_id) const { const auto it = door_origin_.find(door_id); return it != door_origin_.end() ? it->second : 0; }
    /// ONE-MODEL (S10, restore): does a LIVE door of the room the notes belong to already carry the responsibility for a remembered place at
    /// `xy` (position variance `var`)? The CALLER supplies the room's outline, band and proto flag and the ids of the doors living in it
    /// (a door being crossed into it included: descends from the room node): the core takes its own outline up only at its next step, so at
    /// restore time it may hold none or the room just left. The aperture takes the place's likelihood against "a new door at that place"
    /// (place_explained_by: the MAP comparison, the candidates' densities along the wall). A note so explained is adopted, not restored.
    [[nodiscard]] bool live_door_explains(const std::vector<Vec2f>& polygon, const rc::door::RoomBand& band, bool room_is_proto,
                                          std::span<const std::uint64_t> room_doors, const Vec2f& xy, float var) const;
    /// ONE-MODEL (spec §4): the OTHER frame-wall hypotheses of the leaf a leaf-born candidate stands for (apertures_from_leaf on the candidate's own
    /// leaf segment), each with its log weight RELATIVE to the candidate's own hypothesis (band + size + base rate + the sweep's opening reading, the
    /// terms the candidate was weighed with). Hypotheses at the candidate's own hole are left out; none for a candidate not born from a leaf.
    [[nodiscard]] std::vector<rc::door::hlook::Alt> leaf_alternatives(const Candidate& c) const;
    /// ONE-MODEL (spec §4 / §3.2): which entities compete for a mask. A pair is recorded whenever some mask put non-negligible responsibility (rho >= hlook::kWeightFloor, the floor the hypothesis weights use) on both (a door's
    /// Aperture + Leaf rho, or the new-door rho of the candidate the mask fed); they stay recorded (the graph of competition is what the clusters are made of, and the mask
    /// is gone once the robot looks away). Nodes: ('d', door id) or ('c', candidate key).
    using NodeRef = rc::door::hlook::Competition::NodeRef;
    /// The pairs live while both members are undecided (hlook::Competition): a verdict change, a removal or a birth drops the member's pairs.
    [[nodiscard]] const std::set<std::pair<NodeRef, NodeRef>>& competing() const { return competes_.pairs; }
    /// An undecided candidate is an open question while the costed decision has not refused it (spec 2026-11-09-undecided-candidate-look).
    [[nodiscard]] bool candidate_is_open(const Candidate& c) const;
    /// Would a frame from `standpoint` be a new view of the candidate, by the ledger's own absorption rule? (spread 0: the standpoint is a plan)
    [[nodiscard]] bool candidate_view_is_new(const Candidate& c, const Vec2f& standpoint) const;
    /// The same rule over the sites already tried: `tried` holds one view per site the controller finished or handed back.
    [[nodiscard]] bool candidate_site_untried(const Candidate& c, const ViewLedger& tried, const Vec2f& site) const;
    void mark_candidate_site_tried(const Candidate& c, ViewLedger& tried, const Vec2f& site) const;
    /// A door hypothesised at `xy` by the room's outline (room_concept, doorway_necks.h): a pending candidate with no detection yet, no size evidence.
    /// False while the core has not taken this room up yet (ask again). Not on the input tape: a replay does not see these.
    bool hypothesise_place(const std::string& room, const Vec2f& xy, bool wall_seed = false);
    /// A door is known in this room: the places seeded along its walls have no more to ask.
    void retire_wall_seeds(const std::string& room);
    /// P(a door) as the question is judged (the widest the blob ever looked): what a look at it is worth.
    [[nodiscard]] float candidate_question_p(const Candidate& c) const;
    [[nodiscard]] bool room_is_proto() const { return fit_.room_is_proto(); }
    [[nodiscard]] const std::string& room_name() const { return room_name_; }
    [[nodiscard]] const EgoMotion& ego() const { return ego_; }
    [[nodiscard]] const MaskSource& masks() const { return masks_; }
    [[nodiscard]] const std::vector<rc::exclusion::Claim>& claims() const { return claims_; }
    /// How many of this cycle's claims are remembered poses (ClaimMemory::held; door_existence_log.csv `n_claims_held`).
    [[nodiscard]] int claims_held() const { return claim_memory_.held(); }

    // ── pure rules shared with the adapter's DoorFitter (ONE implementation) ──
    /// May this frame move geometry — and therefore create it? (moved from DoorFitter::frame_admissible)
    [[nodiscard]] static bool frame_admissible(const MaskSlice& sl, const EgoMotion& ego, const rc::DoorConfig& cfg);

private:
    // (not "emit": Qt #defines it away in every TU that includes Qt before this header)
    void note_competition(std::vector<NodeRef> nodes);
    rc::door::hlook::Competition competes_;
    void refresh_competition();   // end of step: the members' verdicts, so decided members leave their clusters
    void record(rc::door::DoorDecisionKind k, std::uint64_t id, float x, float y, std::string note, std::string name,
              DoorCycleOutput& out);
    void diag(std::string stream, std::string line, DoorCycleOutput& out);
    void merge(DoorCycleOutput& out);
    void associate(const DoorCycleInput& in, DoorCycleOutput& out);
    void births(const DoorCycleInput& in, DoorCycleOutput& out);
    void fit_doors(DoorCycleOutput& out);
    /// ONE-MODEL (spec §3.2): the four causes of every detection this cycle -> mask_causes_ / mask_log_birth_ (door_mask_causes.h).
    void compute_mask_causes(const DoorCycleInput& in);
    /// ONE-MODEL: this cycle's detections as one PLACE sees them: each one's weight is its reliability times the responsibility the
    /// place's cause has for it (door id, or candidate index), so the existence update's association needs no gate of its own.
    [[nodiscard]] std::vector<FrameDetection> place_detections(std::uint64_t door, int candidate) const;
    /// ONE-MODEL: log b, the probability that a door is BORN at xy (the typical door's place prior; the live doors on its wall charge the base rate).
    [[nodiscard]] double log_birth(const Vec2f& xy, float sd) const;
    [[nodiscard]] const std::vector<int>& groups_cached() const;   // wall_groups of the current outline, rebuilt only when the outline or sigma changes
    [[nodiscard]] double wall_length_at(const Vec2f& xy) const;   // Λ, the wall's length under `xy` (5 m with no wall)
    /// ONE-MODEL: where a door born from detection `d` is placed: its winning leaf hypothesis' aperture centre (a side-on leaf), else the detection's xy.
    [[nodiscard]] Vec2f place_xy(std::size_t d) const
    { return d < mask_leaf_.size() and mask_leaf_[d].has_value() ? Vec2f(mask_leaf_[d]->aperture.centre_xy()) : dets_[d].xy; }
    /// ONE-MODEL: the LiDAR opening of a pending candidate's aperture (opening_view_llr on the newest sweep registered to it; nullopt without a sweep).
    [[nodiscard]] std::vector<rc::door::OpeningClaim> live_claims(const rc::door::Aperture& ap, const std::vector<int>& groups) const;
    [[nodiscard]] const rc::door::RegisteredSweep& registered(const rc::door::Aperture& ap) const;
    mutable std::deque<std::pair<rc::door::Aperture, rc::door::RegisteredSweep>> reg_cache_;   // per cycle; a deque, so a reference registered() returned stays valid when another aperture is added
    [[nodiscard]] double hole_free(const rc::door::Aperture& ap, const std::vector<int>& groups) const;
    [[nodiscard]] std::optional<LidarOpening> candidate_lidar(const rc::DoorFitState& theta, bool leaf_born, const std::vector<int>& groups) const;
    /// ONE-MODEL (final review 1): the per-wall base rate of every door and candidate of the room, from the wall's exact count posterior
    /// (wall_count_base_rates), jointly and in this cycle, from every member's evidence as it stands now.
    void assign_wall_counts();
    /// SpecificWorker::update_existence_beliefs, moved (door_existence.cpp). Runs once per NEW mask frame.
    void update_existence(const DoorCycleInput& in, DoorCycleOutput& out);

    DoorCoreConfig cfg_;
    TrackerWorld*  world_ = nullptr;
    DoorCoreSinks  sinks_;

    MaskSource masks_;
    LeafSweep  leaf_sweep_;
    EgoMotion  ego_;
    std::vector<rc::exclusion::Claim> claims_;
    ClaimMemory claim_memory_;   // claims_ is its output: a node whose pose did not resolve this cycle keeps its last claim
    SemanticField semantic_;   // the graded door posterior (the input's semantic plane after the worker's refresh)
    ImageSource   images_;     // the RGB / depth frames the existence checks score
    DoorFit fit_{cfg_.door};   // after cfg_ (it keeps a reference to it)

    rc::InstanceTracker tracker_;
    long last_birth_mask_frame_ = -1;
    std::optional<Vec2f> cam_xy_;      // the camera's room xy this cycle (the ricoh slices' ray origin)
    // ── Task 8: the existence model ──
    DetectorTable   detectors_ = default_detectors();   // fixed within a session (door_detectors.csv; refit offline)
    CostEstimator   costs_ = CostEstimator::logged_default();   // never equal costs (door_decision.h); replaced by set_costs() from the file
    // C_keep / C_delete, running medians (etc/door_costs.csv)
    PlaceTable      places_{false};    // one row per door place per room (reset in the ctor from the config)
    std::vector<Candidate> candidates_;
    StepProfile prof_;
    std::vector<float> det_w_;         // per dets_ index: its reliability (YOLO confidence x the ricoh's wall/variance weight x P(unclaimed by another concept))
    std::vector<std::array<float, 3>> det_rows_;   // per dets_ index: the ZED mask's image extent (top row, bottom row, mean column); NaN for a 360 slice
    std::vector<char> det_adm_;        // per dets_ index: frame_admissible (an inadmissible frame is no trial for its place)
    std::unordered_map<std::uint64_t, int> observed_frame_;   // door → the mask frame its belief already holds (a newborn's birth frame)
    std::vector<int> det_candidate_;   // per dets_ index: the candidate it fed this frame (-1 = none / a live door's)
    std::uint64_t next_candidate_key_ = 0;
    std::unordered_map<std::uint64_t, std::uint64_t> door_seq_;   // order in which doors entered (the per-wall base rate)
    std::uint64_t next_door_seq_ = 0;
    // ONE-MODEL per-wall rate (spec §3.4): the per-wall base rate reads the OTHER doors' and candidates' existence probabilities from the
    // PREVIOUS update_existence, so nothing depends on birth order. Rebuilt at the end of each update_existence (stale keys vanish).
    // Doors are keyed by door id; candidates by Candidate::key (the two key spaces never mix: two maps).
    std::unordered_map<std::uint64_t, float> last_p_door_, last_p_cand_;
    mutable int nonfinite_birth_ = 0;   // log_birth calls whose prior total was not finite (logged, not silent)
    std::unordered_map<std::uint64_t, std::uint64_t> door_origin_;   // door id -> the key of the candidate it was born from
    WallRates rates_{};   // seeds only; Task 4 sets them (set_wall_rates) from the remembered rooms
    /// The previous cycle's p of every other live door and candidate on `wall` (not `self_door` / `self_cand`), for wall_base_rate.
    [[nodiscard]] std::vector<float> other_p_on_wall(int wall, const std::vector<Vec2f>& polygon, const std::vector<int>& groups,
                                                     std::uint64_t self_door, std::uint64_t self_cand, const Vec2f& self_xy, float self_var, bool doors_only = false) const;
    std::uint64_t visit_room_ = 0;     // the room the current visit is in
    int visit_ = 0;                    // the ledger's visit counter: a new room entry is a new visit
    std::uint64_t last_rgb_gen_ = 0;   // the RGB generation the last existence update scored
    bool places_loaded_ = false;
    std::string room_name_;            // this cycle's room name (place rows are keyed by it)
    struct Episode { std::int64_t start_wall_ms = 0; bool crossed = false; std::uint64_t room = 0; std::string room_name;
                     float x = std::numeric_limits<float>::quiet_NaN(), y = std::numeric_limits<float>::quiet_NaN(); bool crossing = false; };
    std::unordered_map<std::string, Episode> episodes_;   // executing on a door's affordance → C_keep when it ends uncrossed
    void track_episodes(const DoorCycleInput& in, DoorCycleOutput& out);
    void prepare_candidates(const DoorCycleInput& in, const std::vector<rc::TrackView>& tracks, DoorCycleOutput& out);
    /// Build the existence frame of this cycle (camera specs, poses, the prepared RGB frame when `use_rgb`) and hand it to f.
    void with_frame(const DoorCycleInput& in, bool zed_ran, bool use_rgb, const std::function<void(const ExistenceFrame&)>& f);
    [[nodiscard]] std::vector<FrameDetection> frame_detections() const;
    void log_view_rows(const std::string& place, const std::vector<ViewRow>& rows, DoorCycleOutput& out);
    SourceCounters counters_[2];   // per source (0 ZED, 1 RICOH): where do door slices die on the way to a birth?
    int  dbg_cycles_ = 0;     // the "[tracker] instances=…" print throttle
    int  dets_csv_rows_ = 0;  // etc/door_dets_log.csv's cycle column (one per tracker call)
    std::uint64_t create_seq_ = 0;
    // the existence slice's own state (were exist_last_mask_frame_ and three function statics in SpecificWorker)
    int  exist_last_mask_frame_ = -1;   // integrate once per NEW mask frame
    int  ex_dbg_ = 0;                   // the readout's throttle counter (= the existence CSV's cycle column)

    // this cycle
    std::vector<rc::DetectionView> dets_;
    std::vector<MaskCauses> mask_causes_;     // per dets_ index (one-model; empty when the flag is off)
    mutable std::vector<Vec2f> groups_key_poly_;
    mutable float groups_key_sigma_ = -1.0f;
    mutable std::vector<int> groups_cache_;
    std::vector<double> mask_log_birth_;      // per dets_ index: log b of a door born at the detection's place (one-model)
    /// per dets_ index: the leaf-mode hypothesis that wins the new-door cause (the mask is a leaf seen side-on; the door is born at ITS
    /// aperture in the frame wall, not at the mask). nullopt = the aperture mode wins: the door is born at the mask (spec §3.6).
    std::vector<std::optional<rc::door::LeafApertureHyp>> mask_leaf_;
    rc::TrackerResult res_;
    TrackerCycleInfo info_;
};

// (The naming rule — opaque `door_<next++>` names from a persisted counter — is rc::door::allocate_door_name in
//  door_identity_table.h, shared by the agent's DoorSceneGraph and the replay.)

/// point_in_room's rule (DoorFitter delegates here): inside the polygon, or outside by no more than margin_m. No
/// polygon (< 3 vertices) ⇒ true — an unknown room imposes no prior.
[[nodiscard]] bool point_in_polygon(const std::vector<Vec2f>& poly, const Vec2f& q, float margin_m);

}  // namespace rc::door::core
