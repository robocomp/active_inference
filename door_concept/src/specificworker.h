/*
 *    Copyright (C) 2026 by RoboComp CORTEX Team
 *
 *    This file is part of RoboComp
 *
 *    RoboComp is free software: you can redistribute it and/or modify
 *    it under the terms of the GNU General Public License as published by
 *    the Free Software Foundation, either version 3 of the License, or
 *    (at your option) any later version.
 *
 *    RoboComp is distributed in the hope that it will be useful,
 *    but WITHOUT ANY WARRANTY; without even the implied warranty of
 *    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *    GNU General Public License for more details.
 *
 *    You should have received a copy of the GNU General Public License
 *    along with RoboComp.  If not, see <http://www.gnu.org/licenses/>.
 */

/**
 * door_concept — Active Inference agent for door instance detection and maintenance.
 *
 * Owns the generative model (7-param state + compound SDF) for every door
 * node in the DSR graph.  Runs a free-energy minimisation loop, maintains a
 * binned historical sample queue, and emits epistemic action proposals to
 * mission-controller when door surfaces remain under-observed.
 *
 * See ../CONCEPT_AGENT_RECIPE.md for the full design specification.
 */

#ifndef SPECIFICWORKER_H
#define SPECIFICWORKER_H

#include <atomic>
#include <fstream>
#include <string_view>
#include "claim_hold.h"
#include "door_report.h"   // the person's door reports folded into P(open)
#include <span>
#include "../../common/exclusion/exclusion.h"   // rc::exclusion::Claim (SHARED)
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <genericworker.h>
#include <fps/fps.h>
#include "cycle_cost.h"
#include <Eigen/Dense>
#include <unordered_set>

#include "door_config.h"      // rc::DoorConfig + load_door_config
#include "door_instance.h"    // rc::DoorInstance
#include "../../common/mask_ingestor/mask_ingestor.h"     // rc::MaskIngestor (perception)
#include "door_scene_graph.h" // rc::DoorSceneGraph (DSR node/RT I/O)
#include "door_fitter.h"
#include "core/door_core.h"   // rc::door::core::DoorCore — the DSR-free decision core (tracker slice)
#include "door_bearing_range.h"   // rc::door::ResidualField / range_along_bearing (bearing → range cascade)
#include "../../common/phantom_log/phantom_log.h"   // rc::history::PhantomLog (shadow-mode birth/death record)      // rc::DoorFitter (active-inference core)
#include "../../common/phantom_log/observer_pose.h"   // rc::history::note_observer (SHARED)
#include "../../common/agent_exit/terminal_exit.h"   // rc::agent::terminal_exit (SHARED)
#include "epistemic_planner.h"
#include "../../common/object_affordance/object_affordance.h"
#include "door_model.h"
#include "door_provider_faces.h"   // rc::door::ProviderFaces: one physical door, one leaf (warm34)
#include "door_identity_table.h"   // rc::door::IdentityRow + plan_restore (etc/door_identities.csv)
#include "door_passage_proof.h"    // DR1: rc::door::apply_passage_proofs
#include "door_face_names.h"       // DN1: the name a door face asks for (memory's name of it)
#include "door_restore_facts.h"   // DR3 F2: rc::door::live_door_facts
#include "door_memory_rooms.h"   // rc::door::memrooms — rates + door-count prior from LTSM remembered rooms (one-model)
#include "door_look.h"             // rc::door::look — the look-at-a-remembered-door affordance
#include "door_anchor_open.h"       // rc::door::AnchorLostMode (Task D-B: the passage anchor's per-cycle lost check)
#include "decision_log.h"          // rc::door::DoorDecisionLog (binary decision log, default off)
#include "input_snapshot.h"        // rc::door::InputSnapshot (DoorCycleInput recording, default off)
#include <map>
#include <chrono>
#include "../../common/ltsm_topology/door_memory.h"   // rc::doormem — names counter + change hazard kept by ltsm
#include "../../common/phantom_memory/phantom_memory.h"
#include "../../common/dashboard/belief_inspector.h"
#include "../../common/dashboard/belief_strip.h"
#include "../../common/dashboard/evidence_monitor.h"
#include "../../common/dashboard/custom_widget.h"
#include "../../common/dashboard/timeseries_plot.h"
#include "../../common/agent_presence_coordinator/agent_presence_coordinator.h"
#include "../../common/concept_presence/concept_presence.h"   // rc::presence::ConceptProtocol (SHARED)
#include "../../common/epistemic_step/epistemic_step.h"   // rc::epistemic::step (SHARED)
#include "../../common/graph_layout/graph_layout.h"   // rc::gui::trigger_layout_twopi (SHARED)
#include "../../common/instance_tracker/instance_tracker.h"   // rc::InstanceTracker (birth/associate/death)

// ─── SpecificWorker ──────────────────────────────────────────────────────────

#include "door_semantic_field.h"   // rc::SemanticProbField
#include "door_actuator.h"          // rc::DoorActuator (RoboCompDoorControl client)
#include "door_pragmatics.h"        // rc::door::InteractionState + the three contracts
#include "anchor_frame_record.h"    // rc::door::rec::Recorder + rc::door::CameraViewHold (Task 8: the anchor's frame record)
#include "../../common/lidar_ingestor/concept_lidar_ingestor.h"   // rc::ConceptLidarIngestor (SHARED)
#include "../../common/interaction_anchor/interaction_anchor.h"   // rc::interaction::Anchor (SHARED)
#include "door_world_registration.h" // rc::DoorWorldRegistration (room→world from named doors)
#include "../../common/rgb_ingestor/rgb_ingestor.h"
#include "../../common/rgb_ingestor/depth_ingestor.h"   // rc::RgbIngestor (SHARED media-plane RGB)

#include <QLabel>
#include <QComboBox>

#include <QPushButton>

class SpecificWorker : public GenericWorker
{
Q_OBJECT
public:

    // (Other concepts' standing claims on room space: the DoorCore computes them ONCE per cycle from the snapshot —
    //  DoorCore::claims() — and both its birth filter and its fit read that set. The worker's own graph walk is gone.)
    SpecificWorker(const ConfigLoader& configLoader, TuplePrx tprx, bool startup_check);
    ~SpecificWorker();
    bool is_shutting_down() const noexcept { return shutting_down_.load(); }

public slots:
    void initialize();
    void compute();
    // SHADOW-MODE birth/death recorder (CONCEPT_AGENT_LIFECYCLE.md §4.2). Records ONLY — it can never
    // alter a birth or a removal. Attribution fields captured at death separate a genuine classifier
    // phantom from one of our own removal defects.
    void log_phantom_event(std::string_view event, std::uint64_t id, std::string_view name,
                           float x, float y, const rc::DoorInstance* inst, std::string_view note);

    void emergency();
    void restore();
    int  startup_check();

    void modify_node_slot(std::uint64_t id, const std::string& type);
    // Replaces the update_node_attr_signal slot: the controller-owned protocol flags are POLLED once per
    // cycle instead of pushed per graph attribute write. See the connect block in initialize().
    void poll_affordance_protocol();
    void modify_edge_slot(std::uint64_t from, std::uint64_t to, const std::string& type){};
    void modify_edge_attrs_slot(std::uint64_t from, std::uint64_t to,
                                const std::string& type, const std::vector<std::string>& att_names){};
    void del_edge_slot(std::uint64_t from, std::uint64_t to, const std::string& edge_tag){};
    void del_node_slot(std::uint64_t from);

private:
    // The fit (observe/infer/belief/support-bank) lives in rc::DoorFitter; perception in
    // rc::MaskIngestor; DSR I/O in rc::DoorSceneGraph. The worker keeps orchestration + the
    // post-fit epistemic/affordance/Qt-diagnostics steps.
    using DoorObservation = rc::door::core::DoorObservation;

    // ── Orchestration + post-fit steps ────────────────────────────────────────
    void load_config(const ConfigLoader& cfg);
    // The tracker slice (birth / associate / merge, Task 4) AND the fit (observe / run_inference / phi, Task 4b) live in
    // the DSR-free DoorCore (src/core/door_core.h); this runs it on the cycle's input. process_door_node is gone: its
    // graph half is CoreWorld::begin_fit / after_fit.
    void run_tracker_slice();
    void retire_instance(std::uint64_t id);   // shared teardown: affordance + fitter forget + graph delete
    // ── A DOOR IS NOT DELETED UNDER A CLAIM (claim_hold.h; trace finding S1, TLA REAP_HOLD) ──
    [[nodiscard]] rc::door::ClaimNames claim_names() const;   ///< THE ONE CLAIM RULE (claim_hold.h): edge targets + edgeless claims
    [[nodiscard]] std::vector<std::string> executing_target_names() const;   ///< names of the nodes the graph's `executing` edges target
    [[nodiscard]] bool door_claimed(std::uint64_t door_id) const;            ///< a claim executes on one of this door's affordances
    /// If a claim executes on `id`: stop treating it as a door of ours (instance forgotten, every affordance but the claimed
    /// cross removed, HELD), keep the node and its cross affordance, and return true. Else false: the caller deletes as before.
    /// `delete_door`: delete the node too when the claim ends (a retire); false = only the kept affordance (a release).
    bool hold_for_claim(std::uint64_t id, bool delete_door, const char* why);
    void step_claim_holds();   ///< every cycle: the holds whose claim is gone are finished (the deferred deletion)
    rc::door::ClaimHolds claim_holds_;

    // The DoorCore's TrackerWorld over THIS worker's state: the instances (fitter), identities, the room, and
    // the graph writes a birth / merge makes. Nested so it reaches the private members it reads and acts on.
    class CoreWorld final : public rc::door::core::TrackerWorld
    {
    public:
        explicit CoreWorld(SpecificWorker& w) : w_(w) {}
        std::uint64_t room_id() const override;
        std::vector<Eigen::Vector2f> room_polygon() const override;
        std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> fit_states() const override;
        std::optional<rc::door::core::IdentityMatch> match_identity(const Eigen::Vector2f& xy) const override;
        void retire(std::uint64_t id) override;
        void set_assigned_mask(std::uint64_t id, int slice) override;
        void set_mask_responsibility(std::uint64_t id, float rho) override;
        void after_association(const rc::door::core::TrackerCycleInfo& info) override;
        std::uint64_t create_door(const rc::door::core::BirthRequest& r) override;
        std::optional<std::string> adopt_birth(std::uint64_t id, int slice, const Eigen::Vector3f& centroid) override;
        std::vector<std::uint64_t> fit_targets() override;
        rc::DoorFitState* begin_fit(std::uint64_t id) override;
        void after_fit(std::uint64_t id, const rc::door::core::DoorObservation& obs, float free_energy) override;
        // the existence slice (Task 5): the frames it scores, and the graph half of its removals
        void stage_images(rc::door::core::ImageSource& images) override;
        void before_remove(std::uint64_t id) override;
        void remove_door(std::uint64_t id, float logodds) override;
    private:
        SpecificWorker& w_;
        std::unordered_map<std::uint64_t, DSR::Node> fit_nodes_;   // this cycle's door nodes, by id (fit_targets)
    };
    CoreWorld core_world_{*this};
    std::unique_ptr<rc::door::core::DoorCore> core_;   // built in initialize(), once the config is loaded
    // NBV decision monitor → etc/door_nbv_log.csv (where the door is vs where we told the robot to stand).
    void log_nbv_decision(const rc::DoorInstance& inst, const rc::nbv::Plan& plan,
                          const rc::EpistemicProposal& prop);
    int  nbv_obstacle_count_ = 0;   // obstacles fed to the last plan (0 ⇒ the walls never reached it)
    // (update_existence_beliefs — continuous existence log-odds → evidence-based removal — moved into the DoorCore:
    //  src/core/door_existence.cpp; its graph half is CoreWorld::before_remove / remove_door.)

    // ── The three PRAGMATIC door affordances: approach / open / cross ─────────────────────────────
    // Siblings of the epistemic `aff_door_N` under the same door node, and a different KIND of offer:
    // that one asks for a LOOK that shrinks Σ, these ask the consumer to DO something to the door. Each
    // is offered only while this agent believes the action is possible — see door_pragmatics.h for the
    // three preconditions and why none of them is a threshold.
    //
    // ★RUN FOR EVERY LIVE INSTANCE, EVERY CYCLE, from compute() and NOT from process_door_node(). That
    // function bails early on a stale or young instance, and a cycle that cannot compute a precondition
    // must SAY so (rc::pragmatic::Offer::known == false) rather than be skipped: a skipped cycle neither
    // refreshes nor withdraws a standing offer, leaving the consumer ranking a frozen price.
    void step_pragmatic_affordances(rc::DoorInstance& inst);
    rc::door::InteractionState compute_interaction_state(const rc::DoorInstance& inst) const;

    // Assert / retract the `transitable` SELF-EDGE on a door's own node from the passability belief.
    // door --[transitable]--> door, present exactly while we believe this robot can get through it.
    // See DoorPragmaticCfg for why the edge is named after the robot fitting rather than the leaf moving.
    void step_transitable_edge(rc::DoorInstance& inst, const rc::door::InteractionState& st);

    // ★THE ONE REQUEST PATH. The strip buttons and the `open` affordance both come through here, so the
    // frame handling, the registration donation and the phi anticipation exist once. Returns false with
    // `why` filled when the request is refused LOCALLY — no provider, or no transform to build a
    // by-place request from. Refusing locally is the safe failure: a request built on a missing
    // transform can only be rejected, or (far worse) match some OTHER door within 400 mm and open it.
    bool request_door_actuation(rc::DoorInstance& inst, bool open, const std::string& provider_id,
                                const std::string& purpose, std::string& why);
    // ── Identity ACROSS RUNS (etc/door_identities.csv) ────────────────────────────────────────────
    // Every owned door node is deleted on shutdown, so at the next launch the
    // numbering restarted from birth ORDER — i.e. from whichever door the robot happened to see first.
    // Live 2026-08-09: door_1/door_2 traded physical doors across a restart, which is exactly what
    // "the affordances are switched" looks like from outside. A door is a hole in a wall and outlives
    // the process, so its name must too: this table maps NAME ↔ APERTURE PLACE and is written to disk.
    // Identity only — no belief. A door coming back re-earns its geometry; it does not re-earn its name.
    // ★KEYED BY ROOM (2026-10-13). xy is in THAT room's frame; rows from different rooms are different faces of
    //   (possibly) the same doorway and must never be compared by place. The un-keyed table mixed room_1 and room_2
    //   coordinates, grew to 14 rows for 3 doors and carried a 3.7e13 m row from a transform read mid-birth.
    // ★AND, SINCE 2026-10-20, THE POSE TO RESTORE IT (door_identity_table.h): yaw/size, the existence belief and the leaf
    //   memory. SINCE 2026-11-14 THE FILE CARRIES IDENTITY ONLY (room, name, place): a room re-entered FROM MEMORY gets its
    //   doors back from the remembered_door notes ltsm posts (step_restore_from_notes), never from this table.
    // ★SINCE 2026-11-15 THE TABLE IS NOT WRITTEN TO DISK AT ALL: it lives for the run (crossings, actuation of the other face, the
    //   looks). A door's name across runs comes back with its note; the name counter and the change hazard go to ltsm through this
    //   agent's node (door_next_index / door_change_hazard) and come back in ltsm_topology's door_memory (step_door_memory).
    using DoorIdentity = rc::door::IdentityRow;
    std::string current_room_name() const;
    mutable std::pair<std::uint64_t, std::string> room_name_cache_{0, {}};   // the left room may already be deleted
    std::vector<DoorIdentity> identities_;
    rc::door::ProviderFaces provider_faces_;   // provider door id -> the faces actuated through it (in-memory; not persisted)
    // The door-name counter (2026-10-29): every fresh name is `door_<next_door_index_++>`, persisted with the table
    // (`#next_door,N`) so a name is never handed out twice, across runs too. Names are OPAQUE (door_identity_table.h).
    std::uint64_t next_door_index_ = 1;
    void persist_door_counter(std::uint64_t before) { if (next_door_index_ != before) save_identities(); }
    void save_identities();                                            // the counter + change hazard to ltsm (publish_door_memory); the table stays in memory
    // ── Door memory through ltsm (common/ltsm_topology/door_memory.h) ──
    bool door_memory_adopted_ = false;                                 // ltsm's counter + hazard taken (or Identity.NamesFromLtsm = false)
    std::string door_memory_wait_reason_;                              // the last logged reason ltsm's door memory is not adopted yet
    std::chrono::steady_clock::time_point door_memory_wait_logged_at_{};
    std::optional<rc::doormem::DoorMemory> door_memory_published_;     // what this agent's node carries now
    std::chrono::steady_clock::time_point door_memory_checked_{};      // last check that the agent node still carries it
    // No door is named before ltsm's counter is in, nor in a RECALLED room before its notes are read: a door born in that window
    // takes a remembered door's hole under a fresh name and the note is then refused (names_ltsm1: door_22 born on door_1's hole
    // between the start-up recall and its notes). The old private file covered that window by matching the room's name.
    [[nodiscard]] bool door_names_ready() const { return door_memory_adopted_ and not awaiting_room_notes(); }
    [[nodiscard]] bool awaiting_room_notes() const
    { return recalled_room_id_ != 0 and recalled_room_id_ == room_node_id_ and notes_read_room_ != room_node_id_; }
    std::uint64_t notes_read_room_ = 0;   ///< the recalled room whose notes a restore pass has read (or that has none coming)
    std::uint64_t notes_topo_wait_room_ = 0;   ///< DR1: the room whose notes wait for ltsm_topology (logged once)
    std::unordered_set<std::string> restore_unmatched_logged_;   ///< DR1: "room/face" of a crossed passage no note matched (logged once)
    void step_door_memory();                                           // adopt once, then publish on change
    void note_identity(const std::string& name, const Eigen::Vector2f& ap, float width_m = 0.0f);   // upsert by PLACE, then save
    // note_identity with the full row (pose, existence, leaf); `weight` = P(the writer is this hole's door), its P(exists)
    void upsert_identity(DoorIdentity row, float width_m, float weight);
    float identity_weight(const rc::DoorInstance& inst) const;
    DoorIdentity identity_of(const rc::DoorInstance& inst, bool with_ledger = true) const;      // a FITTED door's restorable row (current room)
    /// A door removed for absence stays in the table as a REMOVED row (spec §3.7: rows are never forgotten; "no door here" is the
    /// prior of any candidate at that place). It is not restored and not looked at.
    void mark_identity_removed(const rc::DoorInstance& inst, std::int64_t now_wall_ms);
    /// The radius within which two apertures are the same HOLE: the tracker's own association gate, in metres. A candidate and a
    /// remembered place are the same place when their squared Mahalanobis distance under the SUM of their covariances (each
    /// Tracker.DetectionNoiseM^2 I) is within Tracker.GateMahalanobis — PlaceTable::match's rule, as a radius.
    [[nodiscard]] float identity_radius_m() const
    { return cfg_.tracker_detection_noise_m * std::sqrt(2.0f * cfg_.tracker_gate_mahalanobis); }
    const DoorIdentity* match_identity(const Eigen::Vector2f& xy) const;
    void remember_live_identities();                                   // shutdown: persist the doors still alive
    // Place the door on the 2-D graph canvas beside its ACTUAL RT parent (a wall_* once resolved, the
    // room before that), and follow the parent when it changes. See the definition for the misleading
    // picture this closes.
    void place_door_on_canvas(const DSR::Node& node, rc::DoorInstance& inst);

    void refresh_room_geometry();         // load the room delimiting polygon into the fitter (containment pose prior)

    // ── WHICH ROOM ARE WE IN? (the `current` edge, owned by ltsm_agent) ───────────────────────────
    // ★THE ROOM MUST BE FOLLOWED, NOT LATCHED. This agent used to take `get_nodes_by_type("room").front()`
    // once and keep it for ever, re-resolving only if that node was DELETED. During a room handover BOTH
    // rooms exist at the same time — that overlap is deliberate, it is the only window in which the seam
    // between the two frames is measurable — so `front()` is arbitrary and the latch never let go. The
    // agent then stayed anchored to the OLD room, which is not a cosmetic error:
    //   · a door detected in the new room is created as a child of the old one and its RT edge is
    //     published in the old room's frame, i.e. wrong by the whole inter-room seam (metres);
    //   · the room-containment prior then loads the OLD polygon, finds every new-room door outside it,
    //     and removes it — a path that bypassed the sensor channel entirely (the old per-frame out-of-room gain),
    //     so nothing can rescue it. The visible symptom is doors flickering in and out in the new room,
    //     which looks nothing like a room-tracking bug.
    // (This is the write-once room memo the fleet audit lists as still open in nine agents; this is one.)
    //
    // Returns the room the `current` edge points at, or nullopt when NO such edge exists anywhere.
    // ★nullopt is NOT "no room" and must never be treated as a release — see step_room_following.
    std::optional<std::uint64_t> resolve_current_room() const;

    // Follow `current`, and LET GO of the room we leave. Called once per cycle before anything reads
    // room_node_id_.
    void step_room_following();
    void reap_archived_rooms();   ///< link 5: delete our doors under a room ltsm archived (exit_fact.h)

    // ★THE LET-GO RULE (agreed with ltsm_agent 2026-09-12; belongs in CONCEPT_AGENT_LIFECYCLE.md beside
    // REMOVE). An agent anchored to a room that is no longer the current one lets that room go: it stops
    // fitting and removes ITS OWN nodes through its own cleanup path. Nobody deletes anybody else's
    // nodes — a stranger deleting an affordance mid-execution is the stranded-Completed-for-ever defect
    // the fleet already paid for once, and only the owner knows the protocol state.
    void release_room(std::uint64_t old_room, std::uint64_t new_room);

    // ── RESTORE ON RE-ENTRY (2026-10-20, tourP2) ───────────────────────────────────────────────────────────────────
    // A room re-entered FROM MEMORY gets its remembered doors back — not only the one just crossed (that keeps its carry
    // path). Each is recreated under the room at its remembered room-frame pose, with its size, leaf memory and its
    // remembered existence belief as a PRIOR; the existence channel then confirms or removes it like any door.
    // ★THE RECALL SIGNAL: ltsm_agent posts `recall_<room>` (metaconcept, object_subtype "room_recall") under each live
    //   door whose other side it remembers, and room_concept re-creates THAT room under that name when the robot
    //   crosses. ltsm retires the recall as soon as the room is live again — possibly before `current` reaches us — so
    //   the names are LATCHED every cycle and the latch is cleared at each switch. A room is a recall iff its name was
    //   announced by a recall since the previous switch. A fresh room never qualifies, whatever its name.
    // A FRESH room (not a recall, incl. the first room resolved) restores nothing: its doors are earned from evidence.
    //   A recalled room's restore is DEFERRED until its
    //   polygon is loaded (has_room_polygon), so the belief init associates the door with a wall, not the identity frame.
    std::unordered_set<std::string> recall_names_seen_;
    [[nodiscard]] bool recall_node_live(const std::string& room_name) const;
    std::unordered_set<std::string> recall_late_names_;   // the subset announced with recall_late (recognition swap)
    std::unordered_set<std::string> recall_startup_names_;   // the subset announced by a START-UP recall (warm start)

    // ── LOOK AT A REMEMBERED DOOR (2026-10-21, tourP5; door_look.h) ─────────────────────────────────────────────
    // Each identity row of the CURRENT room whose door is not instantiated gets an epistemic "look here" affordance
    // (`aff_door_look_<name>`, has_intention from the room; owned under the aff_door prefix), placed by the shared NBV
    // model at a standpoint that sees the remembered aperture and valued by the expected information gain about the
    // door's existence. Withdrawn when the door is re-born (name or hole), or when absence evidence from the views the
    // robot actually had rules it out — then not offered again this visit. All of it is dropped on a room switch.
    struct LookEntry
    {
        rc::door::look::Evidence ev;
        rc::ObjectAffordance     aff;
        bool                     ruled_out = false;
    };
    std::map<std::string, LookEntry> looks_;
    std::uint64_t looks_room_ = 0;
    std::vector<Eigen::Vector2f> look_dets_xy_;   ///< this mask frame's door detections (room frame), for "seen there"
    bool look_new_frame_ = false;                 ///< a NEW mask frame arrived this cycle (evidence per observation)
    void step_remembered_looks();
    // ── AN UNDECIDED CANDIDATE IS UNFINISHED BUSINESS (spec 2026-11-09-undecided-candidate-look) ──────────────────
    // Each open candidate of a promoted room gets a look (`aff_door_look_place_<key>`) at a standpoint that adds a view; the node
    // `door_questions` states whether the current room still has an open question (the exploration drive holds Return and Done on it).
    struct CandidateLook
    {
        rc::ObjectAffordance             aff;
        rc::door::core::ViewLedger       tried;              // one view per site finished or handed back
        std::optional<rc::AffordanceTarget> site;            // the standing offer; re-planned only when it no longer adds a view
        float                            p_detect = 0.f;     // the site's envelope × visibility (look::plan), for the look's price
        bool                             exhausted = false;  // no standpoint adds a view (logged once)
    };
    // THE ROOM'S DOOR BELIEF (room-door-belief spec Part A, core/room_door_count.h): logged when it changes
    double        room_p_more_logged_ = -1.0;
    bool          room_open_logged_ = false;
    std::map<std::uint64_t, CandidateLook> candidate_looks_;   // by Candidate::key
    std::uint64_t candidate_looks_room_ = 0;
    std::uint64_t door_questions_room_ = 0;
    std::string   door_questions_state_;
    void step_candidate_looks();
    // ── THE HYPOTHESIS LOOK (one-model, spec §4; door_hypothesis_look.h) ─────────────────────────────────────────────
    // Under Existence.OneModel the remembered-door look (2) and the candidate look (3) are not created: every open question (an undecided
    // candidate, a restored-but-unconfirmed door, a leaf's competing frame-wall hypotheses) is a rc::door::hlook::Question and ONE producer
    // offers the pose that most reduces its uncertainty (`aff_door_look_q_<key>`, gain = the EIG in nats). Producer (1), the live door's
    // D-optimal place look (epistemic_planner), stays: it refines the place of a door that is already born, a question the hypothesis set
    // does not hold (which of several doors exist), and its gain is on the same nats scale.
    struct HypLook
    {
        rc::ObjectAffordance             aff;
        rc::door::core::ViewLedger       tried;                   // one view per site finished or handed back
        std::optional<rc::AffordanceTarget> site;                 // the pose last offered
        rc::door::Aperture               ref;                     // the aperture the tried ledger measures its views against
        rc::door::hlook::LookCache       cache;                   // the question's outcome tables, reused while its geometry is unchanged
    };
    std::map<std::string, HypLook> hyp_looks_;                    // by Question::key
    std::uint64_t hyp_looks_room_ = 0;
    double hyp_look_ms_sum_ = 0.0, hyp_look_ms_max_ = 0.0; long hyp_look_n_ = 0, hyp_look_hits_ = 0;   // best_look timing, logged every 100 evaluations
    /// Offer the best look of each open question; withdraw the settled ones. True while some question stands.
    bool step_hypothesis_looks(std::span<const rc::door::hlook::Member> members, std::span<const std::pair<std::string, std::string>> competing,
                               const std::function<bool(const rc::door::hlook::Member&)>& undecided,
                               const rc::nbv::Sensor& sensor, std::span<const rc::nbv::Obstacle> furniture, bool can_plan);
    void refresh_remembered_rooms();   // one-model: rates + door-count prior from LTSM's remembered rooms (on room entry only)
    void step_wall_hypotheses();                            // a promoted room's walls are its door slots (room-door-belief spec §3.3)
    std::uint64_t wall_seeded_room_ = 0;
    std::uint64_t wall_look_key_ = 0;                       // the one wall place being looked at (one node at a time: rates)
    void step_doorway_hypotheses();                         // room_concept's `room_doorways` become pending candidates
    std::set<std::pair<int, int>> doorway_seeded_;          // the openings already taken up in this room (10 cm grid)
    std::uint64_t doorway_seeded_room_ = 0;
    void publish_door_questions(bool open);
    void drop_looks(const char* why);
    std::uint64_t recalled_room_id_ = 0;   ///< the room entered by an ltsm recall / accepted proposal (remembered looks only there)
    void latch_recall_names();
    void reseat_doors_after_adoption(std::uint64_t room_id, const rc::door::Rigid2& K_from_P);
    std::optional<rc::door::Rigid2> proposal_P_from_K(std::uint64_t room_id, const std::vector<rc::door::ProposalView>& props) const;
    std::optional<rc::door::RobotFix> robot_fix_in_room(std::uint64_t room_id) const;   // newest robot block in the room's frame
    void step_adoption();   // C2.8: an ACCEPTED ltsm proposal for the current room = a recalled entry under its new name
    rc::door::AdoptionFramePairing adoption_pairing_;   // T(K<-P) from the robot across the frame switch: cross-check only (Task 20)
    // Task 20: the robot-paired T(K<-P) is a logged cross-check of the accepted one, taken at K's first robot block.
    struct AdoptionCrossCheck { std::uint64_t room = 0; std::string name; rc::door::Rigid2 accepted; };
    std::optional<AdoptionCrossCheck> adoption_crosscheck_;
    void step_adoption_crosscheck(const std::string& name, const std::optional<rc::door::RobotFix>& fix);
    std::pair<std::uint64_t, std::string> followed_name_{0, {}};   // the followed room's id and the name it wore last cycle
    std::set<std::pair<std::uint64_t, std::string>> adoption_handled_;
    rc::door::RoomNameHistory room_names_;
    void enter_room_memory(std::uint64_t room_id, bool first_resolution, const std::string& left_room = {});   // decide recall/fresh; strip or arm the restore
    // private phantom memory (see specificworker.cpp "private phantom memory")
    rc::phantom::Memory phantom_file_;
    std::map<std::string, std::uint64_t> phantom_rooms_;          // rooms entered this run: live name -> LTSM room_id
    std::optional<std::vector<std::uint64_t>> ltsm_room_ids_;     // LTSM's room list, once a topology was received
    std::string phantom_topology_json_;                           // the last ltsm_topology string parsed
    std::optional<std::size_t> phantom_table_sig_;
    void load_phantoms();
    void enter_phantom_room(std::uint64_t room_node, const std::string& room_name);
    void drop_phantom_room(const std::string& room_name);
    void step_phantom_save();
    void step_pending_restore();
    [[nodiscard]] bool room_has_remembered_passage(const std::string& room) const;   // ltsm_topology lists a passage of it
    void step_restore_from_notes();
    std::unordered_set<std::string> restore_failed_logged_;   ///< rows whose recreation failed (logged once, retried every cycle)
    std::vector<std::string> restore_rows(std::uint64_t new_room, std::span<const rc::door::IdentityRow> rows,
                                          const rc::topo::Topology* topo);

    // ── ENTRY MIRRORS: the door a PROTO-ROOM was entered through ───────────────────────────────────
    // room_concept births a proto-room (a `room` with a `proto` self-edge) when the robot crosses a door into
    // space the current room does not explain; its frame is that door's aperture. This step hangs a mirror
    // `door_N` from it (DoorSceneGraph::create_entry_mirror) — see there for why it is a mirror and not a
    // second instance. ★`current` stays on the old room while the room is proto, so the SOURCE instance stays
    // alive and remains the one belief about the physical door; the mirror only copies its interaction channel.
    // Which door: by PLACE — the proto-room's origin lies on the crossed aperture by construction, so the source
    // is the instance whose aperture contains that origin. No attribute names it, so none can go stale.
    // A mirror dies with its proto-room or its source; a mirror deleted by anybody else is re-born next cycle.
    struct EntryMirror
    {
        std::uint64_t node_id   = 0;
        std::uint64_t source_id = 0;
        // The source's leaf, taken while the source is alive (ltsm deletes it with its room BEFORE we adopt the
        // mirror). Hinge point + opening direction in the DOOR NODE's own frame, which source and mirror share.
        bool            has_leaf = false;
        Eigen::Vector2f hinge_local{0.f, 0.f};
        Eigen::Vector2f open_local{0.f, 0.f};
        // ★ THE SWING, FRAME-FREE (2026-11-01, warm11: user "the leaf is in the other room, it should know that"). The two
        //   faces' node frames are NOT shared (the entry mirror is rotated ~pi): mapping open_local through them reversed the
        //   side — DOOR_2's leaf, opening into R3, was inherited by room_2's face as "opens INTO this room" at swing log-odds
        //   +37. Each face's across_u points into its OWN room, so a leaf that opens into the room left opens OUT of the room
        //   entered: +1 = the source's leaf opens into the SOURCE room, -1 = out of it.
        float           swing_into_source = 0.f;
        float           phi_est = 0.f, phi_sigma = 0.f;
        float           hinge_llr = 0.f;   // Task 11: the source's confidence in the hinge it hands over (≥ 0)
        float           swing_llr = 0.f;   // Task 13: …and in the swing side (≥ 0), carried the same way
        std::vector<std::pair<float, float>> phi_curve;
        int             matched_frames = 0;
        // ★Task D2: the source instance's existence log-odds, so the door re-made on the far side of the crossing keeps what we
        // believed about it (a fresh instance was seeded with no memory and the old L and the crossing were discarded).
        std::optional<float> existence_L;
        float existence_physical = 0.f;   // the physical part of existence_L (PlaceBelief::Sp): stays outside vision's saturation
        // For a door recreated in a room entered through it (remember_door / release_room): its pose under root
        // (live rooms all hang from root, so root is the one frame two rooms share) and its attributes.
        Eigen::Affine3d T_root_door = Eigen::Affine3d::Identity();
        // The door's pose in every OTHER live room, refreshed while the door lives (room <- door, through the rooms'
        // own chain). `root` moves with the robot, so T_root_door goes stale as the robot keeps driving between the
        // crossing and ltsm's eviction (try41: recreated 0.43 m inside room_2, then removed by its own absence).
        std::unordered_map<std::uint64_t, Eigen::Affine3d> T_in_room;
        float width = 0.f, depth = 0.f, height = 0.f;
        std::optional<float> open_prob, phi_rad;
        std::string name;
        std::string room;   // DN1: the room this face belongs to (door_memo_ only), with `name` the key of memory's passage
    };
    // Every fitted door's memo, refreshed each cycle; a door deleted with its room moves to lost_doors_ until the
    // next room switch, which recreates the one the robot just went through when nothing else carried it across.
    std::unordered_map<std::uint64_t, EntryMirror> door_memo_;
    /// What each door node's memory attributes last held (door node id -> fields + the ledger signature they were serialised at):
    /// the per-cycle publish writes only what changed, and serialises the ledger only when its version moved.
    struct MemoryPublished { rc::door::memnote::NoteAttrs last; std::uint64_t ledger_version = 0; std::size_t ledger_views = 0; bool has_ledger_sig = false; };
    // Reported evidence: the person's door reports (ltom_report_* nodes, polled on the main thread, no DSR signal), by door name.
    std::unordered_map<std::string, std::vector<rc::door::DoorReport>> door_reports_;
    std::uint64_t door_reports_polled_ms_ = 0;
    std::unordered_map<std::string, rc::door::ScoreSlot> report_slots_;   // per door: the one stamp/outcome slot's handshake
    void poll_door_reports();
    std::span<const rc::door::DoorReport> reports_about(const std::string& door_name) const;
    std::unordered_map<std::uint64_t, MemoryPublished> memory_published_;
    std::vector<EntryMirror> lost_doors_;
    void remember_door(const rc::DoorInstance& inst);
    std::optional<std::pair<std::uint64_t, EntryMirror>> recreate_lost_door(std::uint64_t new_room);
    std::unordered_map<std::uint64_t /*proto room id*/, EntryMirror> entry_mirrors_;
    std::unordered_set<std::uint64_t> held_doors_;   ///< door nodes of a room left behind that is still live (release_room)
    std::uint64_t carry_pending_room_ = 0;   ///< room entered while the crossed door was still HELD: carry it when it is lost
    /// THE LAST CROSSING WHOSE PROOF IS OPEN (clean16): the carried door, the room it hangs in, and the door/room it was carried from. Closed by a confirmation
    /// (the entered room stood) or by a withdrawal (that room was adopted as the one left).
    struct CarriedCrossing { std::uint64_t door_id = 0, room_id = 0; std::string source_name, source_room; };
    std::optional<CarriedCrossing> carried_crossing_;
    std::string entered_from_name_;          ///< the room left at the last room switch (release_room), named while it still can be
    void step_crossing_proof();              ///< each cycle in the followed room: a crossing stands once the room is established
    void confirm_carried_crossing();         ///< the proof is final: the carried door and the source row of the room left
    void withdraw_carried_crossing();        ///< the crossing did not happen: the door goes, the source place is refuted
    void install_carried_door(std::uint64_t new_room, std::uint64_t adopt_mirror, const std::optional<EntryMirror>& adopted_from);
    void step_entry_mirrors();
    // ── DN1: a door face keeps the name memory holds for it (door_face_names.h) ──
    struct PendingFaceName { std::string name, room; };
    std::unordered_map<std::uint64_t /*door node*/, PendingFaceName> pending_face_names_;   ///< faces waiting for a remembered name a live node wears
    [[nodiscard]] std::optional<rc::topo::Topology> read_topology() const;                 ///< ltsm_topology decoded; nullopt if absent/malformed
    [[nodiscard]] std::vector<std::string> live_door_names() const;                        ///< every live door_* node name
    void note_face_name(std::uint64_t id, const rc::door::facename::NamePlan& plan, const std::string& room);
    void step_face_names();                                                                ///< rename a waiting face once its name is free
    bool rename_door(std::uint64_t id, const std::string& name);                           ///< rename in place (id kept) + what we key by name

    // ── THE INTERACTION ANCHOR: the passage door hung from the robot (specificworker_anchor.cpp) ──────────
    // While the controller executes this door's `approach` or `cross` (its `executing` edge, read through
    // PragmaticAffordance::claimed()/claim() = AffordanceManager::read_executing), a shallow copy
    // `door_N@robot` hangs from the robot node (common/interaction_anchor). Its robot-relative pose is
    // initialised ONCE from the room frames, then predicted by odometry and corrected by the bpearl rays and
    // the door mask in the ROBOT frame (door_anchor_update.h), so a room-frame jump cannot move the target.
    // ONE anchor per passage: it survives approach → open → cross, the gaps between claims and the RETRIES of a claim
    // that ended unsatisfied (Task 9), and goes when the cross succeeds (a room switch during the cross IS that), the
    // consumer turns to something else (another object, or close), or the agent exits. A room switch during
    // approach/open relinks it. See step_passage_anchor() for the state machine.
    struct PassageAnchor
    {
        std::optional<rc::interaction::Anchor> anchor;    // engaged while the node exists
        std::uint64_t door_id = 0;                        // the original door (follows relink)
        std::string   door_name;                          // its door's name at creation (never recycled)
        std::uint64_t linked_aff = 0;                     // the affordance that names the anchor now
        int           linked_epoch = -1;                  // the executing epoch seen on it; -1 = unknown
        rc::interaction::RelPose pose;                    // the belief, robot frame (P = the published covariance)
        rc::door::AnchorBias bias;                        // Task 10: its persistent-bias factor (P − L Lᵀ = the data-space part)
        float width = 0.9f, thickness = 0.05f, height = 2.0f;   // read from the door with the pose (Task 9: not per cycle)
        bool  cross_was_claimed = false;   // Task 19: the cross is the only claim an anchor serves
        std::uint64_t consumer_id = 0;                    // the agent node whose `executing` edge we serve (0 = legacy)
        bool  reinit_on_next_claim = false;               // relinked by a room switch: the next claim re-inits from the room
        std::uint32_t seq = 0;                            // record v6: bumped on create / every re-init / retry fusion
        float wall_yaw_prior = std::numeric_limits<float>::quiet_NaN();        // record v6: the wall direction prior handed
        float wall_yaw_prior_sigma = std::numeric_limits<float>::quiet_NaN();  //   to wall-then-hole this cycle (robot frame)
        int   last_mask_frame = -1;                       // each mask frame is evidence ONCE
        std::int64_t last_lidar_stamp = 0;                // each bpearl capture is evidence ONCE
        // Task 7. The anchor's x-axis relative to the door's wall_u: +1 same, −1 flipped (anchor_from_room puts the
        // robot on −y). Needed to carry the wall RUN [0, wall_len] from the wall frame into anchor coordinates.
        float axis_sign = 1.f;
        float wall_u_min = 0.f, wall_u_max = 0.f;         // the door's wall run, anchor coordinates (read with the pose)
        bool  run_known = false;                          // the run came from an associated wall (else the flagged default)
        bool  retry = false;                              // Task 9: a claim of this passage ended unsatisfied — the next is a retry
        float clear_width = 0.9f;                         // fix round 1: the passage between the casings (leaf + servo)
        // fix round 1, the softer rule near the door (kAnchorPredictMs): the last SEEN posterior, carried by odometry.
        bool  seen_once = false;
        std::int64_t last_seen_ms = 0;
        rc::interaction::RelPose seen_pose;
        // Task 11 fix 4: the pose this passage was initialised with FROM THE ROOM (creation, re-init, retry), carried by
        // the same odometry: the not-seen wait pose before anything is seen (rc::door::wait_pose). Never the posterior.
        rc::interaction::RelPose init_pose;
        rc::door::AnchorPublish mode = rc::door::AnchorPublish::None;
        bool  frames_checked_rays = false, frames_checked_mask = false;   // Step 0: one-shot frame diagnostics
        float p_open_belief = 0.5f;                       // fix round 2: the door's P(open), for the visibility check
        bool  publishing = false;                         // fix 3: last cycle wrote the RT edge (logs the transitions)
        std::int64_t unseen_charge_ms = 0, charge_stamp_ms = 0;   // Task 12 fix B: the charged unseen time (anchor_unseen_charge)
        bool  leaf_published = false;
        // The leaf as the anchor update's own rays see it (spec 2026-10-31 anchor-leaf-from-robot-frame): the last
        // measured posterior (AnchorEvidence::leaf_*), published on the anchor and carried as the next frame's phi.
        // Empty until the first measured frame of this anchor; the room-frame belief seeds only that first frame.
        rc::door::LeafRunning leaf_run;   // the frames' leaf posteriors over this passage (door_anchor_update.h)
        bool  crossing_through = false;
        double view_lost_llr = 0.0;                       // Task 17 add-on: the belief's own visibility evidence (view_lost_llr_step)
        rc::door::AnchorLostMode lost;                    // Task D-B: P(the beams track an alias): filtered at updates, published while the cross is claimed
        int lost_logged_decile = -1;                      // ...logged per tenth (a log quantisation, not a decision)
        std::int64_t view_llr_stamp_ms = 0;                   // Task 12 Fix E: a room switch came during the cross — still crossing                     // Task 12 fix A: the anchor carries the leaf (logs the transitions)
        rc::door::CameraViewHold cam_hold;                // Task 8 fix 1: the last mask frame, held kAnchorStaleMs (odometry-carried)
        bool  az_logged = false;                          // the bpearl's measured azimuth step logged once per anchor
    };
    std::optional<PassageAnchor> passage_anchor_;
    std::uint32_t anchor_seq_ = 0;   // record v6: PassageAnchor::seq's source
    std::ofstream anchor_log_;
    // Decision log (decision_log.h). dec_cycle_ counts compute() cycles that got past the graph guard.
    rc::door::DoorDecisionLog decision_log_;
    std::uint64_t dec_cycle_ = 0;
    // Input recording (input_snapshot.h, DoorConcept.RecordInputs, default off): one DoorCycleInput per compute()
    // cycle, written AFTER the cycle so the actuator transcript is complete. The old logic still reads the graph.
    rc::door::InputSnapshot input_snapshot_;
    void open_input_recording();
    std::vector<std::uint64_t> own_node_ids() const;   // our object/affordance node ids (sweep diffs; recording only)
    // The ActuatorPort: every DoorActuator call goes through these, so each call + reply lands in the transcript.
    const rc::DoorActuator::Caps& actuator_refresh_caps();
    std::optional<rc::DoorActuator::Pending> actuator_request(const std::string& door_name, const Eigen::Vector2f& xy_m,
        float yaw, float width_m, bool open, const Eigen::Matrix4d& world_T_room, const std::string& purpose,
        const std::string& provider_id);
    void actuator_poll(rc::DoorActuator::Pending& p);
    // Affordance state seen last cycle per (door id, kind), so a TRANSITION is logged exactly once.
    struct AffSeen { bool offered = false, claimed = false; };
    std::map<std::pair<std::uint64_t, std::string>, AffSeen> aff_seen_;
    bool consume_completion_logged(const rc::DoorInstance& inst, const char* kind, rc::pragmatic::PragmaticAffordance& aff);
    void log_instance_teardown(const rc::DoorInstance& inst, const char* why);
    void log_epistemic_transition(const rc::DoorInstance& inst);
    void record_anchor_state(const PassageAnchor& pa, std::string note);
    bool request_door_actuation_impl(rc::DoorInstance& inst, bool open, const std::string& provider_id,
                                     const std::string& purpose, std::string& why);
    void log_affordance_transitions(const rc::DoorInstance& inst, const char* kind, const rc::pragmatic::PragmaticAffordance& aff);
    std::uint64_t anchor_log_rows_ = 0;   // final review I-4: flush every kAnchorRecordFlushEvery rows
    rc::door::rec::Recorder anchor_frames_;   // Task 8 fix 3: etc/anchor_frames.bin, every measured anchor cycle (replay_anchor_frames)
    void step_passage_anchor();
    bool create_passage_anchor(rc::DoorInstance& inst, const rc::pragmatic::PragmaticAffordance& aff);
    // The robot's (x, y, yaw) pose covariance in the CURRENT ROOM frame, from the localiser's covariance on the room↔robot RT
    // edge (either direction). nullopt ⇒ no edge or no covariance on it. Used by the approach's arrival σ (D-A fix round 2).
    std::optional<Eigen::Matrix3f> robot_pose_cov_in_room() const;
    std::optional<rc::interaction::RelPose> anchor_from_room(const rc::DoorInstance& inst,
                                                             float* axis_sign_out = nullptr, bool log_p0 = true) const;
    // The direction (room-frame yaw, mod pi) of the WALL NODE this door hangs from — room_concept's wall, re-estimated with the
    // room — when that wall belongs to the current room frame. nullopt: no wall parent, or it is another room's.
    std::optional<float> door_wall_node_yaw(const rc::DoorInstance& inst) const;
    void remove_passage_anchor(std::string_view why);
    void anchor_geometry_from_door(const rc::DoorInstance& inst, PassageAnchor& pa) const;   // width, thickness, height, run
    void refresh_anchor_geometry(const rc::DoorInstance& inst, PassageAnchor& pa);            // ...and the published clear width
    void retry_broad_prior(const rc::DoorInstance& inst, PassageAnchor& pa, std::string_view kind);
    rc::rt::SimClockRate sim_clock_;   // Task 9: the twist's sim/wall rate (common/rt_twist), kept across anchors
    void relink_passage_anchor(std::uint64_t new_door_id, std::string_view why);
    // Task 7 Step 0: one-shot frame diagnostics of the anchor's measurements (specificworker_anchor.cpp).
    bool check_anchor_ray_frames(const std::string& robot_name, float age_s, const rc::rt::Twist& tw);
    bool check_anchor_mask_frames(const std::string& robot_name, const Eigen::Matrix4d& robot_T_zed);
    std::string robot_node_name() const;
    // Residual field (residual_concept's `residual` node): P(occupied ∧ ¬explained) per cell. Read at the
    // birth path only, and used ONLY to give a peripheral bearing a range — see door_bearing_range.h. The
    // same attribute trio table/cabinet/refrigerator already consume, so this is one more reader, not a
    // new dependency. Empty ⇒ the cascade falls through to the nominal range and the hypothesis stays a glance.
    bool read_residual_field();
    rc::door::ResidualField residual_field_;
    void publish_door_cycle(rc::DoorInstance& inst,
                             const DSR::Node& node,
                             const DoorObservation& observation,
                             float free_energy);
    bool assess_door_state(rc::DoorInstance& inst, uint64_t node_id, float free_energy);
    void publish_door_diagnostics(const rc::DoorInstance& inst,
                                   const DoorObservation& observation,
                                   float free_energy);
    void publish_door_intentions(rc::DoorInstance& inst,
                                  uint64_t node_id,
                                  const DoorObservation& observation,
                                  float free_energy);
    void step_convergence(rc::DoorInstance& inst, DSR::Node& node, float free_energy);
    void step_epistemic(rc::DoorInstance& inst, DSR::Node& node);
    void trigger_graph_layout_twopi();   // injected into DoorSceneGraph as the relayout callback

    // ── Presence protocol ────────────────────────────────────────────────────
    void waiting_enter();
    void waiting_loop();
    void operating_enter();
    void operating_loop();
    void degraded_enter();
    void degraded_loop();
    void cleanup_owned_nodes();
    void remove_stale_affordance_nodes();   // sweep affordances parented to a door (start + exit)
    void remove_owned_door_nodes();        // startup stale-sweep of "door*" nodes (mirrors bottle)
    void request_shutdown();
    // Crash-free exit (request_shutdown + DDS reset + _Exit), bypassing the Ice/static teardown abort.
    void terminal_shutdown();
    // Grace before a required-peer loss is treated as terminal (debounce transient presence flaps).
    void on_optional_peer_lost(const std::string &name, std::uint32_t id);
    void on_optional_peer_ready(const std::string &name, std::uint32_t id);

    // ── Primary-input (masks) stream gate — mirrors table_concept (see CLAUDE.md primary-input gate) ──
    // Admission probe (Waiting→Operating gate): the `masks` node is present and advertising a frame id.
    bool masks_stream_ready(std::string *detail = nullptr) const;
    // Operating stall predicate: no NEW masks frame for cfg_.masks_stall_timeout_ms, with a cold-start grace
    // measured from presence_protocol_.operating_since_ms() before the first frame arrives.
    // false when the gate is disabled.
    bool masks_stream_stalled(std::int64_t *age_ms_out = nullptr) const;
    // Admission predicate: the producer is CURRENTLY publishing fresh frames (a frame within the timeout
    // window). Distinct from masks_stream_ready() (node-exists, which persists after the producer dies) —
    // admitting on node-exists causes an instant re-stall flap. Requires refresh() to be pumped while Waiting.
    bool masks_stream_live() const;

    // ── Members ──────────────────────────────────────────────────────────────
    bool startup_check_flag = false;
    bool owned_nodes_cleaned_ = false;
    std::atomic<bool> shutting_down_{false};
    // The presence protocol AND the gate state it owns (operating_since_ms / stall_reported /
    // degraded_from_input / first_operating_done) — SHARED, common/concept_presence. The transitions set
    // those, so they belong with the transitions; masks_stream_stalled() reads the baseline back.
    rc::presence::ConceptProtocol presence_protocol_;
    AgentPresenceCoordinator presence_coordinator_;

    // Primary-input stream-gate bookkeeping (mirrors table_concept). All main-thread (FSM hooks).

    rc::DoorConfig                                         cfg_;
    // The low bpearl dome, via the SHARED media-plane ingestor five other concept agents already use.
    // It is the only source in this agent that can see a leaf the segmenter has stopped labelling.
    std::unique_ptr<rc::ConceptLidarIngestor>               lidar_ingestor_;
    rc::EpistemicPlanner                                    epistemic_planner_;
    std::unique_ptr<rc::DoorFitter>                    fitter_;   // active-inference fit core (owns instances)
    rc::history::PhantomLog                             phantom_log_;   // shadow-mode birth/death record

    // Live belief dashboard — its OWN top-level window (extracted from the DSR graph dock so it shows
    // independently of Agent.graph; mirrors room_concept/kinova_controller). Geometry persisted via QSettings.
    Custom_widget*       custom_widget_ = nullptr;
    rc::TimeSeriesPlot*  ts_plot_       = nullptr;   // FE (+ baseline)
    rc::TimeSeriesPlot*  ts_surprise_plot_ = nullptr;   // FE surprise (attention signal), own panel/scale
    rc::TimeSeriesPlot*  ts_cov_plot_   = nullptr;   // belief uncertainty U(Σ) = Σ pos+size posterior std (m)
    rc::TimeSeriesPlot*  ts_res_plot_   = nullptr;   // residual point count
    // Bottom panel (replaces the old pose-σ time-series): the WHOLE belief — every state DOF with its
    // posterior σ, Σ as a correlation heatmap, and the 4-mode yaw posterior. The door publishes no σ*,
    // so the inspector drops the σ*/adequacy columns rather than show invented targets.
    rc::BeliefInspector* belief_inspector_ = nullptr;
    void refresh_belief_inspector();
    // Section 1: the evidence-pipeline counter strip (same struct + widget as every other concept agent).
    QWidget*             dashboard_window_ = nullptr;   // combined window: counters over plots + inspector
    rc::EvidenceMonitor* evidence_monitor_ = nullptr;
    rc::EvidenceGlobals  ev_g_{};                       // per-cycle fields reset at the head of compute()
    void refresh_evidence_monitor();                    // throttled push of BOTH dashboard sections
    std::vector<rc::door::memrooms::RememberedRoom> remembered_rooms_;   // one-model: LTSM's rooms but the current one
    std::uint64_t remembered_for_room_ = 0;
    std::chrono::steady_clock::time_point remembered_tp_{};
    std::chrono::steady_clock::time_point last_monitor_tp_{};   // ~5 Hz dashboard tick
    std::chrono::steady_clock::time_point last_compute_tp_{};   // compute-rate estimate for the strip
    void restore_dashboard_geometry();
    void save_dashboard_geometry() const;

    // ── Compact belief strip — its OWN SMALL top-level window ─────────────────────────────────────────
    // One row per instance, and the row is a 60 s time series of the certainty channel + p(existence).
    // This is the window meant to stay open; the big dashboard is the drill-down its "details ▸" opens.
    QWidget*         strip_window_ = nullptr;
    rc::BeliefStrip* belief_strip_ = nullptr;
    void refresh_belief_strip();
    void restore_strip_geometry();
    void save_strip_geometry() const;


    std::unique_ptr<DSR::RT_API>                        rt_api_;
    std::unique_ptr<DSR::InnerEigenAPI>                inner_eigen_;     // for room↔body↔zed extrinsic (silhouette)
    // (gaussian_api_ gone: the chain covariance is the DoorCore fit's, over the recorded RT chain — door_fit.h)
    std::unique_ptr<rc::MaskIngestor>                   mask_ingestor_;   // perception (masks-only)

    // rc::probe row per live door: viewpoint + framing + detector outcome. See the definition for why
    // the ROBOT POSE is the point — absence is integrated as if each frame were an independent trial,
    // and a parked robot manufactures ~100 refutations of one look. Measured in retina on 2026-09-08:
    // while the robot is stopped only 5.1% of frames carry a NEW image (99.6% while moving), so the
    // duplicates are not merely correlated, they are the same pixels. Any fit over these rows must
    // de-duplicate by viewpoint or it will repeat the August failure of a confident fit on copies.
    // retina's graded class posterior, refreshed once per cycle and sampled under each door's own
    // projected contour. Invalid (and inert) whenever retina publishes no posterior.
    rc::SemanticProbField semantic_field_;

    // ── Door actuation (RoboCompDoorControl client) ────────────────────────────────────────────────
    // Ask a provider — Webots supervisor, home automation, or a person over TTS — to move a door. The
    // robot never learns from the reply that the door IS open: `Delivered` says the provider acted, and
    // whether the world changed stays a perceptual question. A protocol event is not evidence.
    rc::DoorActuator                    door_actuator_;
    // room→world learned from doors the OPERATOR has identified by name. Place-matching needs the two
    // frames registered and they are not (measured: 6.45 m apart, ~90.3° rotated), so every successful
    // by-name request donates a labelled correspondence and the transform falls out of ordinary use.
    rc::DoorWorldRegistration           door_registration_;
    std::optional<rc::DoorActuator::Pending> door_pending_;
    QPushButton* door_act_open_btn_  = nullptr;
    QPushButton* door_act_close_btn_ = nullptr;
    QLabel*      door_act_state_     = nullptr;
    QComboBox*   door_actuation_pick_ = nullptr;   // which PROVIDER door id to quote; index 0 = by place
    QLabel*      door_phi_label_      = nullptr;   // the target door's LEAF ANGLE, and whether it is fitted
    // The door a button press would act on: nearest believed instance to the robot, named in the UI so
    // a wrong pick is visible BEFORE the request goes out.
    struct ActuationTarget { std::string name; Eigen::Vector2f xy; float yaw; float width_m; float range_m;
                             float phi; bool phi_fitted; };
    [[nodiscard]] std::optional<ActuationTarget> nearest_door_for_actuation() const;
    void refresh_door_actuation_ui();

    // ZED RGB off the media plane, so this agent can check its OWN projected contour against the image.
    // ★It must be computed HERE and not in retina: retina draws a similar rectangle from the DSR node's
    // oriented box with a transform pinned to a different stamp, and a defence measured on a not-quite-
    // right contour is not a defence. The belief predicts the shape, so the belief tests for it.
    std::unique_ptr<rc::RgbIngestor> rgb_ingestor_;
    // The DEPTH plane's metric half of the same channel: "is there a surface at the distance I predict,
    // with space behind its edge?" — the question that separates a door from a photograph of one, which
    // no amount of RGB gradient can answer.
    std::unique_ptr<rc::DepthIngestor> depth_ingestor_;

    void log_detect_probe();
    std::ofstream detect_probe_csv_;
    std::unique_ptr<rc::DoorSceneGraph>               scene_graph_;     // DSR node/RT I/O
    // (the InstanceTracker and the last-birth-mask-frame counter moved into the DoorCore — core/door_core.h)
    // (exist_last_mask_frame_ is the DoorCore's now — the existence slice integrates once per new mask frame there.)
    // (rc::BearingHypothesisStager removed with bearing-birth — see common/peripheral_channel)
    uint64_t                                            room_node_id_ = 0;
    FPSCounter                                          fps_counter_;     // overall compute()-cycle rate
    rc::door::CycleCost                                 cost_;            // where the cycle goes (printed on the FPS line)

    // ★THE SCENE, READ ONCE PER CYCLE (PF2). The other objects' footprints and the camera model are properties of the
    // graph at this cycle, not of the door asking: every door's epistemic hook and both look steps used to re-walk the
    // graph for them (get_nodes_by_type copies + one RT walk per node, per door, per cycle). Lazily filled on first use,
    // dropped at the top of compute() and again once the tracker slice has run (births and fits move the door nodes,
    // which are themselves `object` nodes and so obstacles to the looks below).
    struct CycleScene
    {
        bool obstacles_valid = false, sensor_valid = false;
        std::vector<rc::nbv::IdentifiedObstacle> obstacles;   // self_id = 0: everything; per-door sets via obstacles_excluding()
        rc::nbv::Sensor sensor;
    } scene_;
    const std::vector<rc::nbv::IdentifiedObstacle>& scene_obstacles();
    const rc::nbv::Sensor& scene_sensor();
    void invalidate_scene() { scene_.obstacles_valid = scene_.sensor_valid = false; }

signals:
    void presenceReady();
    void presenceLost();
};

#endif // SPECIFICWORKER_H
