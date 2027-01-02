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
#include "door_provider_faces.h"   // rc::door::ProviderFaces: one physical door, one leaf
#include "door_identity_table.h"   // rc::door::IdentityRow + plan_restore
#include "door_passage_proof.h"    // rc::door::apply_passage_proofs
#include "door_face_names.h"       // memory's name for a door face
#include "door_restore_facts.h"    // rc::door::live_door_facts
#include "door_memory_rooms.h"   // rc::door::memrooms — rates + door-count prior from LTSM remembered rooms (one-model)
#include "door_look.h"             // rc::door::look — the look-at-a-remembered-door affordance
#include "door_anchor_open.h"       // rc::door::AnchorLostMode — passage anchor's per-cycle lost check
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
#include "anchor_frame_record.h"    // rc::door::rec::Recorder + rc::door::CameraViewHold (anchor frame record)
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

    // Other concepts' standing claims on room space are computed once per cycle in DoorCore::claims().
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
    // Runs the DSR-free DoorCore tracker (birth / associate / merge) and fit (observe / infer / phi)
    // on the cycle's input; graph hooks live in CoreWorld::begin_fit / after_fit.
    void run_tracker_slice();
    void retire_instance(std::uint64_t id);   // shared teardown: affordance + fitter forget + graph delete
    // ── Claim-hold invariant: never delete a door while an executing claim holds it (claim_hold.h) ──
    [[nodiscard]] rc::door::ClaimNames claim_names() const;   ///< executing edge targets + edgeless claims
    [[nodiscard]] std::vector<std::string> executing_target_names() const;   ///< names of the nodes the graph's `executing` edges target
    [[nodiscard]] bool door_claimed(std::uint64_t door_id) const;            ///< a claim executes on one of this door's affordances
    /// If a claim executes on `id`: forget the instance, remove every affordance except the claimed
    /// cross, hold the node until the claim ends, and return true (else false for immediate delete).
    /// `delete_door`: delete the node too when the claim ends (retire); false = only the kept affordance (release).
    bool hold_for_claim(std::uint64_t id, bool delete_door, const char* why);
    void step_claim_holds();   ///< finish deferred deletions once their executing claims end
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
        // Existence slice: stage camera frames and execute graph-side removals.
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

    // ── The three PRAGMATIC door affordances: approach / open / cross ─────────────────────────────
    // Siblings of epistemic `aff_door_N` under the same door node.
    // ⚠ Must run for EVERY live instance every cycle from compute(): skipping a cycle leaves a
    // standing offer frozen; uncomputable preconditions must report Offer::known == false instead.
    void step_pragmatic_affordances(rc::DoorInstance& inst);
    rc::door::InteractionState compute_interaction_state(const rc::DoorInstance& inst) const;

    // Assert / retract the `transitable` self-edge (door --[transitable]--> door) from P(passable).
    void step_transitable_edge(rc::DoorInstance& inst, const rc::door::InteractionState& st);

    // Single actuation request path shared by strip UI buttons and the `open` affordance (handles
    // frames, registration donation, and phi anticipation). Returns false with `why` when refused locally.
    bool request_door_actuation(rc::DoorInstance& inst, bool open, const std::string& provider_id,
                                const std::string& purpose, std::string& why);
    // ── Door identity table (in-memory per run, keyed by room; name counter & hazard via ltsm) ───
    // Maps opaque door names to room-frame aperture places (etc/door_identities.csv is not written
    // to disk; remembered doors across runs come from ltsm notes, and next_door_index_ + change
    // hazard sync via ltsm_topology's door_memory).
    // ⚠ Keyed by room: xy is in that room's frame and rows from different rooms must never be compared by place.
    using DoorIdentity = rc::door::IdentityRow;
    std::string current_room_name() const;
    mutable std::pair<std::uint64_t, std::string> room_name_cache_{0, {}};   // the left room may already be deleted
    std::vector<DoorIdentity> identities_;
    rc::door::ProviderFaces provider_faces_;   // provider door id -> the faces actuated through it (in-memory; not persisted)
    // Opaque door-name counter: every fresh name is `door_<next_door_index_++>`, synced via ltsm so names never repeat.
    std::uint64_t next_door_index_ = 1;
    void persist_door_counter(std::uint64_t before) { if (next_door_index_ != before) save_identities(); }
    void save_identities();                                            // publish counter + change hazard to ltsm; table stays in memory
    // ── Door memory through ltsm (common/ltsm_topology/door_memory.h) ──
    bool door_memory_adopted_ = false;                                 // ltsm's counter + hazard taken (or Identity.NamesFromLtsm = false)
    std::string door_memory_wait_reason_;                              // the last logged reason ltsm's door memory is not adopted yet
    std::chrono::steady_clock::time_point door_memory_wait_logged_at_{};
    std::optional<rc::doormem::DoorMemory> door_memory_published_;     // what this agent's node carries now
    std::chrono::steady_clock::time_point door_memory_checked_{};      // last check that the agent node still carries it
    // ⚠ No door may be named before ltsm's counter is adopted or while a recalled room still awaits
    // its remembered_door notes (otherwise a new birth steals a remembered hole under a fresh name).
    [[nodiscard]] bool door_names_ready() const { return door_memory_adopted_ and not awaiting_room_notes(); }
    [[nodiscard]] bool awaiting_room_notes() const
    { return recalled_room_id_ != 0 and recalled_room_id_ == room_node_id_ and notes_read_room_ != room_node_id_; }
    std::uint64_t notes_read_room_ = 0;   ///< the recalled room whose notes a restore pass has read (or that has none coming)
    std::uint64_t notes_topo_wait_room_ = 0;   ///< room whose notes wait for ltsm_topology (logged once)
    std::unordered_set<std::string> restore_unmatched_logged_;   ///< "room/face" of crossed passage no note matched (logged once)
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

    // ── Current room tracking (`current` edge owned by ltsm_agent) ────────────────────────────────
    // ⚠ Follow `current` every cycle rather than latching the first room node: during room handover
    // both rooms exist simultaneously, and anchoring to the old room puts new doors in the wrong
    // frame and causes containment prior removals.
    // Returns the room targeted by `current`, or nullopt if absent (⚠ never treat nullopt as release).
    std::optional<std::uint64_t> resolve_current_room() const;

    // Follow `current` and release the previous room; called once per cycle before reading room_node_id_.
    void step_room_following();
    void reap_archived_rooms();   ///< delete our doors under a room ltsm archived (exit_fact.h)

    // Release a room we left: stop fitting and remove only our own nodes through our cleanup path
    // (never delete another agent's nodes).
    void release_room(std::uint64_t old_room, std::uint64_t new_room);

    // ── Restore on re-entry (recalled rooms only) ────────────────────────────────────────────────
    // A room re-entered from memory (announced by a `recall_<room>` node since the previous switch)
    // restores its remembered doors once its polygon is loaded; fresh rooms restore nothing.
    // Recall names are latched every cycle and cleared on each switch because ltsm may retire the
    // recall node before `current` switches.
    std::unordered_set<std::string> recall_names_seen_;
    [[nodiscard]] bool recall_node_live(const std::string& room_name) const;
    std::unordered_set<std::string> recall_late_names_;   // the subset announced with recall_late (recognition swap)
    std::unordered_set<std::string> recall_startup_names_;   // the subset announced by a START-UP recall (warm start)

    // ── Look at a remembered door (door_look.h) ──────────────────────────────────────────────────
    // Offers `aff_door_look_<name>` for uninstantiated identity rows of the current room until
    // reborn or ruled out by absence; dropped on room switch.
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
    // ── Candidate looks (`aff_door_look_place_<key>`) and `door_questions` node ──────────────────
    // Each open candidate of a promoted room gets a look at a standpoint that adds a view;
    // `door_questions` reports whether the current room still has an open question.
    struct CandidateLook
    {
        rc::ObjectAffordance             aff;
        rc::door::core::ViewLedger       tried;              // one view per site finished or handed back
        std::optional<rc::AffordanceTarget> site;            // the standing offer; re-planned only when it no longer adds a view
        float                            p_detect = 0.f;     // the site's envelope × visibility (look::plan), for the look's price
        bool                             exhausted = false;  // no standpoint adds a view (logged once)
    };
    double        room_p_more_logged_ = -1.0;
    bool          room_open_logged_ = false;
    std::map<std::uint64_t, CandidateLook> candidate_looks_;   // by Candidate::key
    std::uint64_t candidate_looks_room_ = 0;
    std::uint64_t door_questions_room_ = 0;
    std::string   door_questions_state_;
    void step_candidate_looks();
    // ── Hypothesis look (Existence.OneModel, door_hypothesis_look.h) ─────────────────────────────
    // Replaces remembered-door and candidate looks under OneModel: offers `aff_door_look_q_<key>`
    // maximizing EIG (nats) over open questions; live doors' D-optimal epistemic_planner stays active.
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
    void step_adoption();   // handle an accepted ltsm proposal for the current room (recalled entry under new name)
    rc::door::AdoptionFramePairing adoption_pairing_;   // robot-paired T(K<-P) cross-check only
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
        // Frame-free swing sign: +1 = leaf opens into the source room (out of entered room), -1 = out of source room.
        // ⚠ Never map open_local between face frames (entry mirror is rotated ~pi, which reverses the sign).
        float           swing_into_source = 0.f;
        float           phi_est = 0.f, phi_sigma = 0.f;
        float           hinge_llr = 0.f;   // source confidence in hinge side (>= 0)
        float           swing_llr = 0.f;   // source confidence in swing side (>= 0)
        std::vector<std::pair<float, float>> phi_curve;
        int             matched_frames = 0;
        // Source existence log-odds carried across the crossing so the far-side door keeps its prior.
        std::optional<float> existence_L;
        float existence_physical = 0.f;   // physical part of existence_L (PlaceBelief::Sp), outside vision saturation
        // Pose under root (shared frame across live rooms) and refreshed poses in every other live room
        // (room <- door; avoids stale T_root_door as root moves with the robot).
        Eigen::Affine3d T_root_door = Eigen::Affine3d::Identity();
        std::unordered_map<std::uint64_t, Eigen::Affine3d> T_in_room;
        float width = 0.f, depth = 0.f, height = 0.f;
        std::optional<float> open_prob, phi_rad;
        std::string name;
        std::string room;   // room this face belongs to (door_memo_ only); (room, name) keys memory's passage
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
    /// Last crossing whose proof is open: closed when the entered room stands (confirm) or is adopted as the room left (withdraw).
    struct CarriedCrossing { std::uint64_t door_id = 0, room_id = 0; std::string source_name, source_room; };
    std::optional<CarriedCrossing> carried_crossing_;
    std::string entered_from_name_;          ///< the room left at the last room switch (release_room), named while it still can be
    void step_crossing_proof();              ///< each cycle in the followed room: a crossing stands once the room is established
    void confirm_carried_crossing();         ///< the proof is final: the carried door and the source row of the room left
    void withdraw_carried_crossing();        ///< the crossing did not happen: the door goes, the source place is refuted
    void install_carried_door(std::uint64_t new_room, std::uint64_t adopt_mirror, const std::optional<EntryMirror>& adopted_from);
    void step_entry_mirrors();
    // ── Face naming: keep the name memory holds for a door face (door_face_names.h) ──
    struct PendingFaceName { std::string name, room; };
    std::unordered_map<std::uint64_t /*door node*/, PendingFaceName> pending_face_names_;   ///< faces waiting for a remembered name a live node wears
    [[nodiscard]] std::optional<rc::topo::Topology> read_topology() const;                 ///< ltsm_topology decoded; nullopt if absent/malformed
    [[nodiscard]] std::vector<std::string> live_door_names() const;                        ///< every live door_* node name
    void note_face_name(std::uint64_t id, const rc::door::facename::NamePlan& plan, const std::string& room);
    void step_face_names();                                                                ///< rename a waiting face once its name is free
    bool rename_door(std::uint64_t id, const std::string& name);                           ///< rename in place (id kept) + what we key by name

    // ── Interaction anchor: passage door hung from the robot (specificworker_anchor.cpp) ─────────
    // While executing `approach` or `cross`, shallow copy `door_N@robot` hangs from the robot node,
    // initialised once from room frames then tracked in robot frame by odometry, bpearl rays, and
    // door masks (immune to room-frame jumps). Survives approach -> open -> cross and claim retries;
    // removed on cross completion, consumer switch, or exit.
    struct PassageAnchor
    {
        std::optional<rc::interaction::Anchor> anchor;    // engaged while the node exists
        std::uint64_t door_id = 0;                        // the original door (follows relink)
        std::string   door_name;                          // its door's name at creation (never recycled)
        std::uint64_t linked_aff = 0;                     // the affordance that names the anchor now
        int           linked_epoch = -1;                  // the executing epoch seen on it; -1 = unknown
        rc::interaction::RelPose pose;                    // the belief, robot frame (P = the published covariance)
        rc::door::AnchorBias bias;                        // persistent-bias factor (P - L*L^T = data-space part)
        float width = 0.9f, thickness = 0.05f, height = 2.0f;   // read from the door with the pose (not per cycle)
        bool  cross_was_claimed = false;                  // cross is the only claim an anchor serves
        std::uint64_t consumer_id = 0;                    // agent node whose `executing` edge we serve (0 = none)
        bool  reinit_on_next_claim = false;               // relinked by a room switch: next claim re-inits from room
        std::uint32_t seq = 0;                            // bumped on create / re-init / retry fusion
        float wall_yaw_prior = std::numeric_limits<float>::quiet_NaN();        // wall direction prior handed to
        float wall_yaw_prior_sigma = std::numeric_limits<float>::quiet_NaN();  // wall-then-hole this cycle (robot frame)
        int   last_mask_frame = -1;                       // each mask frame is evidence ONCE
        std::int64_t last_lidar_stamp = 0;                // each bpearl capture is evidence ONCE
        // Anchor x-axis relative to door wall_u (+1 same, -1 flipped; anchor_from_room puts robot on -y).
        float axis_sign = 1.f;
        float wall_u_min = 0.f, wall_u_max = 0.f;         // door's wall run, anchor coordinates (read with pose)
        bool  run_known = false;                          // run came from an associated wall (else flagged default)
        bool  retry = false;                              // previous claim of this passage ended unsatisfied
        float clear_width = 0.9f;                         // passage between casings (leaf + servo)
        // Last seen posterior, carried by odometry (kAnchorPredictMs).
        bool  seen_once = false;
        std::int64_t last_seen_ms = 0;
        rc::interaction::RelPose seen_pose;
        // Room-initialised pose carried by odometry (not-seen wait pose before first observation; never posterior).
        rc::interaction::RelPose init_pose;
        rc::door::AnchorPublish mode = rc::door::AnchorPublish::None;
        bool  frames_checked_rays = false, frames_checked_mask = false;   // one-shot frame diagnostics
        float p_open_belief = 0.5f;                       // door's P(open), for visibility check
        bool  publishing = false;                         // last cycle wrote the RT edge (logs transitions)
        std::int64_t unseen_charge_ms = 0, charge_stamp_ms = 0;   // charged unseen time (anchor_unseen_charge)
        bool  leaf_published = false;
        // Leaf posterior from anchor rays (empty until first measured frame; room belief seeds frame 1 only).
        rc::door::LeafRunning leaf_run;
        bool  crossing_through = false;
        double view_lost_llr = 0.0;                       // visibility evidence (view_lost_llr_step)
        rc::door::AnchorLostMode lost;                    // P(beams track an alias), published while cross claimed
        int lost_logged_decile = -1;                      // logged per tenth (log quantisation, not a decision)
        std::int64_t view_llr_stamp_ms = 0;                   // Task 12 Fix E: a room switch came during the cross — still crossing                     // Task 12 fix A: the anchor carries the leaf (logs the transitions)
        rc::door::CameraViewHold cam_hold;                // last mask frame, held kAnchorStaleMs (odometry-carried)
        bool  az_logged = false;                          // bpearl measured azimuth step logged once per anchor
    };
    std::optional<PassageAnchor> passage_anchor_;
    std::uint32_t anchor_seq_ = 0;   // PassageAnchor::seq source
    std::ofstream anchor_log_;
    // Decision log (decision_log.h). dec_cycle_ counts compute() cycles that got past the graph guard.
    rc::door::DoorDecisionLog decision_log_;
    std::uint64_t dec_cycle_ = 0;
    // Input recording (input_snapshot.h, DoorConcept.RecordInputs, default off): one DoorCycleInput per
    // compute() cycle, written after the cycle so the actuator transcript is complete.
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
    std::uint64_t anchor_log_rows_ = 0;   // flush every kAnchorRecordFlushEvery rows
    rc::door::rec::Recorder anchor_frames_;   // etc/anchor_frames.bin, every measured anchor cycle
    void step_passage_anchor();
    bool create_passage_anchor(rc::DoorInstance& inst, const rc::pragmatic::PragmaticAffordance& aff);
    // Robot (x, y, yaw) pose covariance in current room frame from room<->robot RT edge (either direction).
    std::optional<Eigen::Matrix3f> robot_pose_cov_in_room() const;
    std::optional<rc::interaction::RelPose> anchor_from_room(const rc::DoorInstance& inst,
                                                             float* axis_sign_out = nullptr, bool log_p0 = true) const;
    // Room-frame yaw (mod pi) of this door's parent wall node when it belongs to the current room.
    std::optional<float> door_wall_node_yaw(const rc::DoorInstance& inst) const;
    void remove_passage_anchor(std::string_view why);
    void anchor_geometry_from_door(const rc::DoorInstance& inst, PassageAnchor& pa) const;   // width, thickness, height, run
    void refresh_anchor_geometry(const rc::DoorInstance& inst, PassageAnchor& pa);            // ...and the published clear width
    void retry_broad_prior(const rc::DoorInstance& inst, PassageAnchor& pa, std::string_view kind);
    rc::rt::SimClockRate sim_clock_;   // twist sim/wall rate (common/rt_twist), kept across anchors
    void relink_passage_anchor(std::uint64_t new_door_id, std::string_view why);
    // One-shot frame diagnostics of anchor measurements (specificworker_anchor.cpp).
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

    // Retina's graded class posterior, refreshed once per cycle and sampled under each door's
    // projected contour (invalid/inert when retina publishes no posterior).
    // ⚠ Any offline fit over detect_probe_csv_ rows must de-duplicate by viewpoint (a parked robot
    // repeats the same image frames).
    rc::SemanticProbField semantic_field_;

    // ── Door actuation (RoboCompDoorControl client) ────────────────────────────────────────────────
    // Ask a provider to move a door; `Delivered` means the provider acted, not that the door opened
    // (state change remains perceptual).
    rc::DoorActuator                    door_actuator_;
    // room->world transform learned from operator-named actuation correspondences for place matching.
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
    uint64_t                                            room_node_id_ = 0;
    FPSCounter                                          fps_counter_;     // overall compute()-cycle rate
    rc::door::CycleCost                                 cost_;            // where the cycle goes (printed on the FPS line)

    // Per-cycle scene cache (lazily populated on first use, invalidated at top of compute() and
    // after the tracker slice because births/fits move door object nodes).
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
