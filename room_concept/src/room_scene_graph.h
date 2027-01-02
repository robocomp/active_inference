/*
 *    Copyright (C) 2026 by RoboLab at the University of Extremadura
 *    This file is part of RoboComp
 *
 *    RoboComp is free software: you can redistribute it and/or modify it under
 *    the terms of the GNU General Public License as published by the Free
 *    Software Foundation, either version 3 of the License, or (at your option)
 *    any later version. See <http://www.gnu.org/licenses/>.
 */

#pragma once
#include "room_frame_pose.h"
#include "stability_belief.h"

// RoomSceneGraph — DSR scene-graph writer for room_concept.
//
// Owns everything that turns a RoomConcept::UpdateResult into graph mutations:
// the robot-pose RT edge (world→robot before the room is stable, robot→room
// after), stabilization gating + room/wall/floor node creation, the epistemic
// affordance target, obstacle-footprint feedback to the planner, and the robot
// body-dimension read-back. It is a pure consumer of UpdateResult and holds no
// threading state; SpecificWorker calls update() on fresh localization frames.

#include <chrono>
#include "../../common/status_stream/status_sink.h"   // rc::status::print/println/cprintf (routed)
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <limits>
#include <mutex>
#include <optional>
#include <array>
#include <print>
#include <memory>
#include <unordered_set>
#include <vector>

#include <string>
#include <Eigen/Dense>

#include <genericworker.h>                 // DSR API + generated node/attr type tags

#include <atomic>
#include "room_concept.h"                  // rc::RoomConcept (+ UpdateResult)
#include "door_crossing.h"                  // rc::crossing::Crossing (the last hand-over's crossing)
#include "epistemic_controller.h"
#include "room_config.h"             // rc::RoomConfig (shared config)
#include "object_anchor_source.h"    // rc::ObjectAnchorSource (validated objects → SE(2) landmarks)
#include "../../common/affordance_manager/affordance_manager.h"
#include "calib_channel.h"           // rc::calib::CalibChannel (the afford_calib producer)
#include "free_space_polygon.h"      // rc::freespace (the start-up proto-room's extent)
#include "layout_refiner.h"
#include "doorway_necks.h"          // rc::refine (the given room refined on the shadow SLAM's evidence)
#include "learnt_layout.h"           // rc::learnt (the accepted room kept as a dated SVG, MapMode = "last")
#include "layout_explorer.h"         // rc::layout (the live layout explorer → afford_room while proto)
#include "room_explored.h"           // rc::explored — P(room explored), room_explored_p
#include "camera_coverage.h"         // rc::camcov — the boundary as the CAMERAS have seen it (Task 12)
#include "proposal_adoption.h"         // rc::proposal — ltsm's recognition proposal: admit, adopt in place, answer
#include "entry_reloc.h"   // rc::entry::PoseReference (entry relocalisation value)

namespace rc
{

class RoomSceneGraph
{
public:
    // Constructor injection: graph + the worker-owned rt_api + shared params + the
    // localizer/planner + the graph-layout trigger. Fully constructed == ready.
    RoomSceneGraph(std::shared_ptr<DSR::DSRGraph> graph,
                       DSR::RT_API*             rt_api,
                       rc::RoomConfig&     params,
                       rc::RoomConcept&         room_concept,
                       rc::EpistemicController& epistemic,
                       std::function<void()>    trigger_layout)
        : G_(std::move(graph)), rt_api_(rt_api), params_(&params),
          room_concept_(&room_concept), epistemic_(&epistemic),
          trigger_layout_(trigger_layout ? std::move(trigger_layout) : [] {})
    {
        // ★TWO SWITCHES GUARDED THIS FEATURE AND ONLY ONE WAS WIRED. RoomConcept.CalibPivotEnabled
        // gates the active half here, but CalibChannel has its OWN `enabled` -- deliberately, as a
        // second safety catch on something that had never driven a robot -- and nothing ever set it
        // from the config. So flipping the TOML flag produced no offer, no afford_calib node, and no
        // error: calib_.offer() simply returned nullopt for ever, which is indistinguishable from
        // "the robot is well calibrated and the pivot lost every contest". Observed 2026-08-23: only
        // afford_room in the graph with the flag on.
        rc::calib::CalibChannelParams cp;
        cp.enabled = params.CALIB_PIVOT_ENABLED;
        cp.forced_gain_nats = params.CALIB_FORCED_GAIN_NATS;
        calib_ = rc::calib::CalibChannel(cp);
        // Say it once, loudly, at construction. A forced price is invisible from every other vantage
        // point -- the offer looks like any other offer -- and the one thing that must not happen is
        // a run being graded on it weeks later because nobody remembered the flag was on.
        if (cp.forced_gain_nats > 0.0)
            rc::status::print("[calib] ★TESTING: the advertised gain is FORCED to {:.3f} nats. afford_calib "
                       "will win contests it has not earned; the true valuation is logged beside it "
                       "and is the only one that means anything.\n", cp.forced_gain_nats);
    }

    // Resolve root/robot ids and read body dimensions (updates the planner footprint).
    void check_init_graph_is_valid();
    /// Apply the [Platform.*] and [Scenario.*] overlays once the graph can name the robot and
    /// the place. Idempotent. MUST run before the layout SVG is read — the scenario overlay is
    /// what chooses that file.
    void resolve_overlays_from_graph();
    /// Did the overlays actually apply? "Not applied" and "applied and changed nothing"
    /// look identical in the values afterwards, so the caller has to be able to ask.
    [[nodiscard]] bool overlays_resolved() const noexcept { return overlays_resolved_; }
    /// The names the overlays matched on, for the half of the overlay that this class cannot
    /// apply itself (the localiser's and the planner's own params live in their objects).
    [[nodiscard]] const std::string& overlay_robot_name()    const noexcept { return overlay_robot_name_; }
    [[nodiscard]] const std::string& overlay_scenario_name() const noexcept { return overlay_scenario_name_; }

    // Stabilize → create room / reparent, then publish pose + affordance each frame.
    // adv/side/rot are the latest robot-frame velocities for the RT velocity attrs.
    // write_rt=false ⇒ do room creation/affordance but DON'T write the robot↔room RT edge (the
    // odometry-driven complementary-filter publisher owns it; avoids past-stamped block interleaving).
    // How many pivot blocks have already been handed to the batch estimator, so a closure is offered
    // exactly once. closures() only grows within a pivot and is cleared on restart, which this
    // counter follows via reset in restart_after_closure's path.
    std::size_t closures_seen_ = 0;

    /// One block a correction writes besides itself (pose_propagator.h plan_correction): room<-robot in the estimator's
    /// INTERNAL frame (the frame of res.robot_pose), its covariance there, and the body twist at that instant.
    struct RtTail
    {
        Eigen::Affine2f pose;
        Eigen::Matrix3f covariance;
        std::uint64_t   timestamp_ms;
        float           adv, side, rot;
    };
    /// `tail` non-null ⇒ the NEWEST correction rewrites the ring from its earliest block (RT_API::rewrite_edge_RT_since):
    /// the correction and every `tail` block (spread ones before t_c, re-integrated ones after), in ONE publish.
    void update(const rc::RoomConcept::UpdateResult& res, float adv, float side, float rot,
                bool write_rt = true, const std::vector<RtTail>* tail = nullptr);
    /// What the last update() did to the robot RT edge: written at all, and written as a rewrite with the tail (then
    /// the ring from the earliest tail/correction stamp on holds exactly those blocks). Localiser thread.
    struct PoseWrite { bool written = false; bool rewrote = false; };
    [[nodiscard]] PoseWrite last_pose_write() const noexcept { return last_pose_write_; }
    /// The pose the last update() WROTE, in the frame of the room it was written under (name "" = nothing written).
    /// The edge in the graph runs robot -> room, so a reader looking for room -> robot never finds it; this is the
    /// direct statement of what this agent just published. Localiser thread.
    [[nodiscard]] const RoomFramePose& last_room_pose() const noexcept { return last_room_pose_; }

    // Tick the affordance manager (execution monitoring); call periodically.
    void monitor_affordance();

    // Delete room/wall/floor/affordance nodes owned by this agent (start + shutdown).
    void cleanup_room_graph_nodes();

    // RULE 1 (room-transition protocol): the walls follow the published polygon IN PLACE. Each existing wall is
    // assigned to an edge (rc::walls::plan_wall_sync) and gets that edge's RT — same node, so a door hanging from it
    // moves with it. A wall carrying another agent's node is never deleted; a childless wall with no edge is; an edge
    // with no wall gets a new one. `poly` is in the room's PUBLISHED frame. No-op until the room's floor exists
    // (dsr_create_wall_nodes owns the first build). Call whenever the published polygon changes, and on adoption.
    void sync_walls_to_polygon(const std::vector<Eigen::Vector2f>& poly);

    // Controller peer lost: drop a stale execution claim so the room stays selectable.
    void on_controller_lost();

    // High-rate predicted pose between lidar corrections (dead-reckoned room←robot estimate + grown
    // cov + forward validity stamp). Writes ONLY the robot↔room RT edge — no room creation/affordance.
    /// adv/side/rot = the body twist AT that instant, stored in the block's twist slots. True = written.
    bool dsr_publish_predicted_pose(const Eigen::Affine2f& robot_pose,
                                    const Eigen::Matrix3f& covariance,
                                    std::uint64_t timestamp_ms, float adv, float side, float rot);

    [[nodiscard]] bool  room_node_created() const noexcept { return room_node_created_; }
    /// The room is still the start-up PROTO-room (born, not yet promoted) — the UI says ESTIMATING. Read from
    /// the main thread; the two flags are written on the localiser thread (a stale read only delays the label).
    [[nodiscard]] bool room_is_startup_proto() const { return startup_proto_ and not startup_promoted_; }
    /// What promotion waits for, for the confidence panel (GUI thread reads, localiser writes):
    ///   first  = layout stability: IoU of the published outline now vs ~10 s ago (1 = no longer changing);
    ///   second = exploration done: 1 once the explorer has nothing reachable left (after a visit), else 0.
    /// Both read 1 once the room is promoted.
    [[nodiscard]] std::pair<float, float> room_readiness() const
    { return {readiness_stable_.load(std::memory_order_relaxed), readiness_explore_.load(std::memory_order_relaxed)}; }

    /// ── THE PUBLISHED ROOM FRAME vs THE ESTIMATOR'S INTERNAL FRAME ────────────────────────────────────
    /// Identity in every mode except one: a START-UP PROTO-ROOM (StartupProto.Enabled, Estimate mode) is
    /// published in the robot's initial pose, frozen for ever, while the estimator re-anchors its internal
    /// frame once when the layout closes. From then on every room-frame quantity that crosses the graph
    /// boundary — the RT, the polygon, walls, afford_room/afford_calib targets, obstacle footprints, object
    /// anchors, door apertures — is mapped through this transform. Thread-safe snapshot (the main thread
    /// maps the door apertures with it); the writer is the localiser thread.
    [[nodiscard]] Eigen::Affine2f internal_from_published() const
    { std::scoped_lock lk(gauge_mutex_); return T_pub_int_.inverse(); }
    // Consecutive "stable" localization frames accumulated so far (resets to 0 on any unstable frame,
    // on relocalization and on room deletion). Drives the UI stabilization readout; meaningless once
    // room_node_created() is true, since the counter stops being advanced then.
    [[nodiscard]] int   stable_frames() const noexcept { return stable_frames_; }
    [[nodiscard]] std::uint64_t robot_id() const noexcept { return dsr_robot_id_; }

    // World-frame (room) positions of the pinned-object landmarks + a parallel (1:1) "currently being
    // measured" flag (the producer is detecting it this frame, e.g. table_detection_alive), refreshed
    // each frame by refresh_object_anchors() on the LOCALISER thread and drawn by the GUI thread as
    // robot→landmark sight lines. Returned BY VALUE under a lock: a const& into vectors the other thread
    // clears and refills is a use-after-free, and the two vectors must come from the same frame.
    struct PinnedLandmarks
    {
        std::vector<Eigen::Vector2f> positions;
        std::vector<char>            measured;
    };
    [[nodiscard]] PinnedLandmarks pinned_landmarks() const
    { std::scoped_lock lk(pinned_mutex_); return latest_pinned_; }

    /// WARM START (MapMode = ltsm): the room the robot STARTS in is adopted from ltsm's start-up recall by SpecificWorker,
    /// not through a re-entry, so nothing gave it its remembered per-edge information. Stage it here (memory's ring +
    /// its delimiting_polygon_info); it becomes the outline prior on the first refine period that has a published ring,
    /// whichever path created the room node. Same thread as the refiner (compute). Empty info = memory stored none.
    void stage_outline_prior(std::vector<Eigen::Vector2f> ring_mem, std::vector<float> packed_info)
    { staged_outline_prior_.emplace(std::move(ring_mem), std::move(packed_info)); }

private:
    std::optional<std::pair<std::vector<Eigen::Vector2f>, std::vector<float>>> staged_outline_prior_;
    void dsr_update_pose(const rc::RoomConcept::UpdateResult& res, const std::vector<RtTail>* tail = nullptr);
    // `child_override` = 0 writes robot→(this agent's room). Non-zero writes robot→that node instead, with
    // `robot_pose`/`covariance` already expressed in ITS frame — used for the proto-room, whose frame is a
    // fixed transform of the room's, so the same inversion / Jacobian / twist-adjoint code applies unchanged.
    // `tail` non-null = this is the NEWEST CORRECTION: written through RT_API::rewrite_edge_RT_since together with every
    // `tail` block (same frame as `robot_pose`), which drops every ring block stamped >= the earliest of them. All go
    // through the same frame maps, inversion, covariance Jacobian and twist adjoint, in ONE publish. Null = plain insert.
    // Returns true when the edge was written.
    bool write_robot_room_rt(const Eigen::Affine2f& robot_pose,
                             const Eigen::Matrix3f& covariance,
                             std::uint64_t timestamp_ms,
                             std::uint64_t child_override = 0,
                             const std::vector<RtTail>* tail = nullptr,
                             RoomFramePose* written_pose = nullptr);

    // ── PROTO-ROOM: space the room does not explain, entered through one of its open doors ───────────
    // Born once, on the controller's crossing fact (exit_fact.h link 1) naming one of this room's doors. A `room` node `room_<k>` with a
    // `proto` SELF-edge — room IDENTITY is unresolved (ltsm_agent's call); this agent owns its GEOMETRY.
    // ★ITS FRAME IS THE CROSSED APERTURE, FROZEN AT BIRTH: origin at the aperture centre, x along a→b, +y away
    //   from this room's interior. It never moves, so a consumer holding it is never teleported, and the
    //   seam to this room is exact by construction (T_room_proto_ is a constant). Its RT edge from the robot
    //   is this room's pose composed with that constant, written on every pose write.
    // Not removed while this agent runs (first test: topology only); owned cleanup reaps it with the room.
    void step_proto_room(const rc::RoomConcept::UpdateResult& res);
    void reap_archived_rooms();   ///< link 5: delete our room/floor/walls once ltsm archived it and no foreign node remains
    bool cross_executing() const;   ///< a cross of one of this room's doors is executing (controller's `executing` edge)
    std::uint64_t room_of_node(std::uint64_t id) const;   ///< the room a node's RT chain hangs from; 0 = none
    /// Consume the estimator's one-shot re-anchor (take_pending_reanchor) into EVERY frame published as a
    /// fixed transform of the internal one: the start-up proto's T_pub_int_ and the crossing proto's
    /// T_room_proto_. One consumer, at the top of update(), so neither can miss it.
    void absorb_reanchor(const Eigen::Affine2f& int_now);
    Eigen::Affine2f last_int_pose_ = Eigen::Affine2f::Identity();   ///< internal robot pose at the previous update
    Eigen::Matrix3f last_int_cov_ = Eigen::Matrix3f::Identity();   ///< its covariance (x, y, theta)
    bool have_last_int_pose_ = false;
    bool reanchor_this_update_ = false;   ///< for the proto CSV's `event` column
    std::string startup_event_;           ///< "startup_born" / "promoted" — one-shot, for the same column

    // ── START-UP PROTO-ROOM (StartupProto.*) ──────────────────────────────────────────────────────────
    // Estimate mode only. `room_1` + `proto` self-edge born on the first update when no room exists; its
    // frame is the internal frame at birth = the robot's INITIAL pose (estimate mode starts the pose at the
    // origin), frozen: T_pub_int_ absorbs the estimator's re-anchor. Its polygon is CONFIRMED FREE SPACE
    // (free_space_polygon.h), republished at most every PublishPeriodMs while it grows. afford_room is
    // driven by the live layout explorer while it is proto. PROMOTED IN PLACE when map_ready: the learnt
    // polygon (in the frozen frame) replaces the free-space one, the `proto` edge is deleted, same id.
    bool birth_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& why);
    /// The start-up survey's state for a room just born with no polygon, published frame = T_pub_int · internal.
    void arm_startup_proto(std::uint64_t room_id, const Eigen::Affine2f& T_pub_int);
    /// Fresh free-space accumulator (+ left-room exclusion, published-frame caches) for the published frame T_pub_int.
    void reset_free_space(const Eigen::Affine2f& T_pub_int);
    /// Out of a promoted room through a door: the new room becomes this agent's room, estimated by the start-up survey.
    /// A room REMEMBERED behind a door (ltsm_agent's `recall_<room>` metaconcept, RT child of the door node): its name,
    /// its outline in its own frame, and that frame in this agent's INTERNAL frame (through the crossed aperture).
    struct Recall
    {
        std::string name;                          ///< the remembered room's live name, e.g. "room_1"
        std::uint64_t room_index = 0;              ///< its room_id
        std::vector<Eigen::Vector2f> poly_pub;     ///< outline in the remembered room's own (published) frame
        Eigen::Affine2f T_int_recall = Eigen::Affine2f::Identity();
        std::optional<float> explored_p;           ///< room_explored_p, if memory carried it onto the recall (room_explored.h)
        std::vector<float> info;                   ///< delimiting_polygon_info, if memory carried it (outline_information.h)
    };
    /// ln P(K)/P(new) on ltsm's `recognition` node (recog_room_ids / recog_posterior, P(new) last) for room_id K; 0 when the
    /// node, the entry or the attributes are absent (no recognition evidence = an even prior for the adoption test).
    [[nodiscard]] double recognition_log_odds(std::uint64_t room_id) const;
    // ── RECOGNITION PROPOSALS (room-transition protocol C2.7; room_scene_graph_late_recall.cpp, proposal_adoption.h) ──
    /// One cycle: answer standing proposals (refuse what cannot be judged), run the fit of the one under judgement and
    /// relay its verdict. True = P was adopted as K THIS call (the rest of update() is skipped, as a birth is).
    bool step_proposal(const rc::RoomConcept::UpdateResult& res);
    /// Start the fit: K's outline becomes the GIVEN layout (placed in the internal frame through T(P←K)), the robot-in-K
    /// modes the relocaliser's prior. Nothing is written to the graph while it runs; P's survey is suspended.
    bool begin_proposal_fit(const rc::proposal::Proposal& p);   ///< false = the fit cannot run (plain SLAM not driving)
    /// Back to P's survey after a rejected / withdrawn proposal, restored from RoomConcept's snapshot.
    void end_proposal_fit(const char* why);
    /// The room is left / forgotten under a running fit: restore the survey, write nothing (the caller proceeds).
    void abandon_proposal_fit(const char* why);
    /// Accepted: P becomes K in place (rename, outline, own children by T(K←P), published frame = K's), then promoted.
    bool accept_proposal(const rc::RoomConcept::UpdateResult& res);
    [[nodiscard]] std::uint64_t provisional_room() const;   ///< this agent's provisional room (0 = none)
    std::optional<rc::proposal::Proposal> prop_judged_;     ///< the proposal under judgement (none = no fit running)
    Eigen::Affine2f prop_T_int_K_ = Eigen::Affine2f::Identity();   ///< K's frame in the internal one, for that fit
    std::int64_t  prop_last_poll_ms_ = 0;
    /// The recall hung from the crossed door `ap`, if ltsm posted one. Reads node/edge attributes only (thread-safe).
    [[nodiscard]] std::optional<Recall> find_recall(const rc::DoorAperture& ap) const;
    // Room names are never reused: one past every room_<k> ever issued, not only those live (see the proto birth).
    static constexpr const char* kRoomNameHwmFile = "etc/room_name_hwm.txt";
    std::uint64_t room_name_hwm_ = 0;
    bool room_name_hwm_loaded_ = false;
    std::uint64_t room_name_hwm();
    void note_room_name_issued(std::uint64_t k);
    void rearm_after_crossing(std::uint64_t new_room_id, const std::string& new_name, const std::string& door,
                              const std::optional<Recall>& recall = std::nullopt);
    [[nodiscard]] float startup_erode_m() const;
    void step_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& reason);
    void adopt_most_probable_layout();
    /// `recalled`: the outline is a remembered one, already saved when the room was learnt — no new learnt file.
    void promote_startup_proto(std::string& reason, bool recalled = false);
    void forget_room(const char* why);    ///< the room node vanished: reset EVERY piece of room state together
    bool sweep_foreign_rooms();           ///< leftover room nodes while the start-up proto is the room
    void resolve_lidar_origin();          ///< helios position in the robot frame (the beams' origin)
    std::vector<Eigen::Vector2f> published_polygon() const;   ///< nominal polygon mapped to the published frame
    /// delimiting_polygon_cov for a polygon about to be written: 3 floats per EDGE i (vertex i → i+1), the covariance
    /// of the edge's (offset along the inward normal, CCW angle) about its midpoint: (σ_off², σ_off·φ, σ_φ²) in m², m·rad,
    /// rad². `written` = the vertices as written; `T` = internal → their frame. When they ARE room_concept's nominal
    /// polygon, each edge carries its wall's estimate (RoomConcept::nominal_room_polygon_with_cov); any other outline
    /// (a raster ring, a refined or recalled layout) carries the model term alone.
    std::vector<float> polygon_cov_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const;
    // ── THE OUTLINE'S OWN POSTERIOR AFTER ADOPTION (2026-12-05, outline_information.h) ──────────────────────────────
    // Raw per-edge information of (offset, angle) about the midpoints, in the PUBLISHED frame, for the ring
    // outline_info_ring_: what memory restored (prior; zero on a room surveyed from scratch) plus what this visit's
    // shadow-SLAM evidence says (live, recomputed every refine period). Empty ring = not adopted: the wall-map path.
    std::vector<Eigen::Vector2f>  outline_info_ring_;
    std::vector<Eigen::Matrix2f>  outline_info_prior_, outline_info_live_;
    /// prior + live, when `written` is outline_info_ring_ placed by T relative to T_pub_int_ (1 mm); nullopt otherwise.
    [[nodiscard]] std::optional<std::vector<Eigen::Matrix2f>> outline_information(const std::vector<Eigen::Vector2f>& written,
                                                                                  const Eigen::Affine2f& T) const;
    /// The room has just adopted the remembered outline `ring_mem` (memory's frame): its stored information becomes the
    /// prior on the PUBLISHED ring, when that is the same ring edge for edge (else none, with a warning).
    void set_outline_prior(const std::vector<Eigen::Vector2f>& ring_mem, const std::vector<float>& packed_info);
    /// delimiting_polygon_info for `written` (packed prior + live), or empty when the information path does not apply.
    /// Follow `ring_pub` (carry the prior through an edit), recompute the live information from this evidence, and
    /// when `publish`, write delimiting_polygon_cov + delimiting_polygon_info on the room node (one update_node).
    void update_outline_information(const std::vector<Eigen::Vector2f>& ring_pub, const std::vector<Eigen::Vector2f>& surf,
                                    const std::vector<float>& cs, bool publish);
    [[nodiscard]] std::vector<float> polygon_info_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const;
    bool          startup_proto_    = false;   ///< dsr_room_id_ IS the start-up proto (promoted or not)
    bool          startup_promoted_ = false;
    Eigen::Affine2f T_pub_int_ = Eigen::Affine2f::Identity();   ///< internal → published (see accessor)
    bool          pub_gauge_frozen_ = false;   ///< T_pub_int_ absorbs re-anchors (set at start-up proto birth)
    mutable std::mutex gauge_mutex_;
    std::optional<rc::freespace::FreeSpacePolygon> free_space_;
    std::vector<Eigen::Vector2f> fs_published_;   ///< last ring written to the proto (published frame)
    std::vector<Eigen::Vector2f> fs_free_ring_;   ///< confirmed-free raster ring (published frame) — explorer feasibility
    std::deque<std::pair<std::int64_t, Eigen::Affine2f>> pose_hist_;   ///< (stamp, robot pose in published frame), ~10 s
    std::deque<RoomConcept::LowObstacles> low_obs_pending_;
    int layout_visits_ = 0;
    std::atomic<float> readiness_stable_{0.f}, readiness_explore_{0.f};
    std::deque<std::pair<std::int64_t, std::vector<Eigen::Vector2f>>> ring_hist_;   // (stamp, published outline)
    std::deque<std::vector<Eigen::Vector2f>> layout_pool_;   ///< distinct map layouts (published frame) promotion chooses among
    /// ★ ONE EVIDENCE CLOCK FOR THE EXPLORER AND THE OUTLINE (2026-11-12, clean52): scans added to free_space_ so far,
    /// that count when the newest pool outline was drawn, and that count when the explorer latched `finished`. Promotion
    /// waits until the pool holds an outline drawn from a raster at least as new as the one that said "finished".
    std::uint64_t fs_scans_ = 0, fs_outline_scans_ = 0, layout_finished_scans_ = 0;
    /// Promotion's near-miss pool regions (LayoutRefiner::adopt_from_pool), published frame: re-judged by every later
    /// refinement as the evidence grows.
    std::vector<rc::refine::Region> pool_regions_;
    long low_batches_stamped_ = 0, low_batches_too_old_ = 0;   // diagnostics: furniture layer intake
    int  rej_ring_ = 0, rej_furniture_ = 0, rej_refused_ = 0;  // diagnostics: explorer rejections, per plan   ///< explorer standpoints COMPLETED in this proto (promotion precondition)             ///< batches newer than the last pose
    void stamp_low_obstacles();
    std::int64_t  fs_last_ms_ = 0;
    // ── LAYOUT REFINEMENT AFTER PROMOTION (2026-10-10, layout_refiner.h) ──────────────────────────────────
    // free_space_ is KEPT past promotion and fed at the shadow SLAM pose; every kRefinePeriodMs the refiner scores
    // edits of the given room against its evidence cells and uploads the ones that pay (refine_given_layout).
    void step_layout_refiner(const rc::RoomConcept::UpdateResult& res);
    rc::refine::LayoutRefiner refiner_;
    std::string learnt_layout_path_;   // this run's learnt-layout file (learnt_layout.h); empty until the first save
    void save_learnt_layout(const std::vector<Eigen::Vector2f>& poly, const char* what);
    std::int64_t  refine_last_ms_ = 0;
    bool          recalled_visit_ = false;   ///< RE-ENTERED from memory: the outline is not re-refined on this visit
    // ── P(room explored) (room_explored.h, room_scene_graph_explored.cpp) — `room_explored_p` on the room node ──
    rc::explored::Tracker explored_;                ///< memory by room name + this room's p_mem (the tested glue)
    float         explored_p_ = -1.f;               ///< last value written (-1 = none yet on explored_room_id_)
    std::uint64_t explored_room_id_ = 0;            ///< the node explored_p_ was written on
    /// Write the belief on the room node (nullopt = not assessed: nothing is written). Deduplicated on the value.
    void publish_explored(std::optional<float> p);
    /// Push the room node's name to RoomConcept (the scan tape's label); call after every dsr_room_id_ change.
    void publish_room_name() { if (room_concept_ != nullptr) room_concept_->set_room_name(room_node_name()); }
    [[nodiscard]] std::string room_node_name() const;   ///< dsr_room_id_'s name ("" = none)
    /// A re-entry: restore p_mem from the recall (or this agent's record) and give the explorer the remembered outline.
    void note_recall_memory(const Recall& recall);
    /// A recalled room memory does not hold completely: the explorer looks for what memory may lack.
    [[nodiscard]] bool recalled_partial() const { return recalled_visit_ and explored_.recalled_partial(); }
    /// Who drives afford_room: the layout explorer (proto survey, contested refiner cells, a partly remembered room,
    /// and a promoted fresh room until its boundary has been put before the cameras — camera_coverage.h, Task 12)
    bool dsr_update_entry_relocalisation(const rc::RoomConcept::UpdateResult& res);
    [[nodiscard]] bool layout_explorer_owns_room() const
    {
        return rc::camcov::explorer_owns_room({.proto = startup_proto_, .promoted = startup_promoted_,
                                               .contested = not refine_contested_.empty(),
                                               .recalled_partial = recalled_partial(),
                                               .layout_finished = layout_finished_,
                                               .camera_open = camera_cover_open()});
    }
    /// P(explored) from the explorer's last plan (its own price; the wall-map EIG plan has none ⇒ not assessed).
    void publish_plan_explored()
    {
        using rc::explored::Phase;
        const Phase ph = recalled_partial() ? Phase::RecalledRest : layout_plan_camera_ ? Phase::Cameras
                       : startup_promoted_ ? Phase::Contested : Phase::Survey;
        const auto& P = layout_last_plan_;
        publish_explored(explored_.plan(room_node_name(), ph, P.evaluated, P.best_gain, P.price,
                                        layout_plan_camera_ ? camera_finished_ : layout_finished_));
    }
    // ── CAMERA COVERAGE OF THE BOUNDARY (camera_coverage.h, room_scene_graph_explored.cpp; Task 12, 2026-10-29) ──
    rc::camcov::Coverage cam_cover_;
    rc::nbv::Sensor      cam_sensor_;            ///< the ZED as the detector sees it: intrinsics (graph) + mount height
    Eigen::Vector2f      zed_xy_{0.f, 0.f};      ///< zed position, robot frame
    Eigen::Vector2f      zed_fwd_{0.f, 1.f};     ///< zed optical axis (its frame's +y = depth), robot frame
    bool                 zed_mount_resolved_ = false;
    int                  zed_mount_tries_ = 0;
    bool                 camera_finished_ = false;     ///< the camera phase's latched `finished` (cf. layout_finished_)
    bool                 layout_plan_camera_ = false;  ///< layout_last_plan_ is the camera-coverage plan
    int                  camera_visits0_ = -1;         ///< layout_visits_ when the camera phase began (-1 = not yet)
    bool                 camera_narrow_warned_ = false;
    struct CameraMemo { rc::camcov::Coverage cover; bool finished = false; };
    std::map<std::string, CameraMemo> camera_memory_;  ///< by room name, in that room's published frame
    void remember_camera_cover();                       ///< the room being left (dsr_room_id_), before the re-arm
    void resume_camera_cover(const std::string& room);  ///< a re-entry: reopen what its cameras had not finished
    void latch_camera_phase();                          ///< the camera plan's own `finished` (+ the narrow-room warning)
    bool                 camera_model_warned_ = false;
    /// The camera phase can still run here: promoted, a complete camera model, not finished (a recall resumes it).
    [[nodiscard]] bool camera_cover_open() const
    { return startup_promoted_ and cam_sensor_.complete() and not camera_finished_; }
    /// The camera phase plans now: promoted, nothing contested, the camera question open (Task 12).
    [[nodiscard]] bool camera_phase_now() const
    { return startup_promoted_ and refine_contested_.empty() and camera_cover_open(); }
    void resolve_zed_mount();                                        ///< zed → robot through the RT tree, once
    void observe_camera_cover(const rc::RoomConcept::UpdateResult& res);   ///< every frame: what the ZED is offered
    /// The camera phase's plan: gain = boundary metres a look would newly put before the detector, price = a door width.
    rc::layout::Plan plan_camera_cover(const rc::layout::FeasibleGrid& grid, const Eigen::Vector2f& robot,
                                       const rc::layout::ExplorerParams& ep, const rc::layout::Admissible& standable,
                                       const rc::layout::Admissible& deferred);
    /// The robot's footprint area, m² — the coverage explorer's price of a trip (plan_coverage's min_gain).
    [[nodiscard]] float footprint_area() const;
    /// The coverage plan of a partly remembered room: unseen space in the remembered outline, worth (1 − p_mem) of it.
    rc::layout::Plan plan_recalled_rest(const rc::layout::FeasibleGrid& grid, const Eigen::Vector2f& robot,
                                        const rc::layout::ExplorerParams& ep, const rc::layout::Admissible& standable,
                                        const rc::layout::Admissible& deferred);
    std::vector<Eigen::Vector2f> refine_contested_;   ///< published frame: cells a look would decide (explorer gain)
    /// Openings an outline was cut at (published frame): door hypotheses, published on `room_doorways`; the refiner may not grow through them.
    std::vector<rc::refine::Doorway> unfound_openings_;
    void cut_unfound_doorways(std::vector<Eigen::Vector2f>& polygon_pub);   ///< doorway_necks.h, on this room's evidence
    void publish_doorway_hypotheses();
    /// obj_exist_prob on each of this room's walls = P(this wall was seen): the mean, along the wall at the raster's cell,
    /// of the best occupied-cell evidence at that point (occupancy posterior x N(across; 0, sigma_fit)). ltsm reads it
    /// to tell a wall the LiDAR returned from an edge the outline merely closed (2026-11-12, D2).
    void publish_wall_seen_prob();
    std::ofstream refine_csv_;                        ///< tmp/layout_refine.csv — one row per evaluation
    std::ofstream refine_origin_bin_;                 ///< tmp/refine_free_origin.bin — per refine frame, the free cells' mean beam origins
    std::ofstream refine_in_bin_;                     ///< tmp/refine_input.bin — the refiner's exact inputs, one frame per evaluation (offline replay)
    std::int64_t  sweep_last_ms_ = 0;
    Eigen::Vector2f lidar_origin_{0.f, 0.f};   ///< robot frame
    bool          lidar_origin_resolved_ = false;
    int           lidar_origin_tries_ = 0;
    std::string   startup_reason_;             ///< last reason, for the CSV row
    // ── the live layout explorer's affordance state (afford_room while the start-up proto is proto) ──
    void dsr_update_layout_affordance(const rc::RoomConcept::UpdateResult& res);
    void layout_publish_armed();          ///< (re)publish the held target through affordance_manager_
    std::optional<Eigen::Vector2f> layout_target_;   ///< internal frame
    /// ENTRY RELOCALISATION (user 2026-11-01): set by rearm_after_crossing. Right after a crossing the robot stands at the
    /// doorway, close to walls, where the localiser is weakest; afford_room is the free standpoint nearest the room's
    /// CENTROID until the robot reaches it, then the planners resume (dsr_update_entry_relocalisation).
    bool entry_reloc_ = false;
    std::optional<Eigen::Vector2f> entry_reloc_target_pub_;
    rc::entry::PoseReference entry_pose_ref_;   ///< what the localiser typically attains in a room (entry_reloc.h)
    float         layout_yaw_  = 0.f;               ///< internal frame
    float         layout_gain_ = 0.f;
    std::int64_t  layout_plan_ms_ = 0;
    rc::layout::Plan layout_last_plan_;
    bool layout_finished_ = false;
    std::int64_t layout_stall_ms_ = 0;                                     ///< no-progress watchdog clock (explorer)
    float        layout_best_d_   = std::numeric_limits<float>::infinity();   // (unused since 10-09: motion-based watchdog)
    Eigen::Vector2f layout_stall_anchor_ = Eigen::Vector2f::Zero();          ///< where the robot was when the clock started   ///< the explorer reported `finished` (closed + nothing left to learn); gates promotion
    std::vector<std::pair<Eigen::Vector2f, std::int64_t>> layout_refused_;   ///< (cell, until_ms), internal frame
    std::size_t   proto_polygon_verts_ = 0;   ///< crossing proto: vertex count last written to it
    std::uint64_t   proto_room_id_ = 0;
    std::vector<std::uint64_t> left_rooms_;
    std::vector<std::vector<Eigen::Vector2f>> left_polys_int_;   ///< their outlines, INTERNAL frame: the new room's free space excludes them   ///< rooms this agent surveyed and then left through a door: kept, never swept
    Eigen::Affine2f T_room_proto_  = Eigen::Affine2f::Identity();   ///< proto frame in the room frame
    Eigen::Vector2f proto_centre_{0.f, 0.f};                        ///< crossed aperture, room frame
    Eigen::Vector2f proto_n_out_{0.f, 1.f};                         ///< its outward normal, room frame

    // ── THE ROLES INVERT AT THE CROSSING ────────────────────────────────────────────────────────────
    // Before: this agent's room is the published child and the proto-room rides along as a constant
    // offset. After: the robot is somewhere this room does not explain and the pose being solved is a
    // pose in the NEW space, so writing it into robot→room would publish a number that means nothing.
    // The proto-room becomes the primary child and the room's RT edge is RETIRED — stamped `valid=false`
    // once and never written again.
    // ★ RETIRED, NOT DELETED. The room node, its doors and ltsm's `current` edge all stay: identity is
    //   ltsm_agent's call, and deleting the room here would take door_concept's doors with it.
    // ★ WHY AN EXPLICIT MARK. A producer that simply stops writing is indistinguishable from one that
    //   died, and the freshness-as-precision readers would just watch it age. `valid=false` says the
    //   producer is alive and has deliberately stopped — a different fact, and the one a consumer needs.
    //   ABSENT still means valid: every other RT edge in the fleet carries no such attribute, so readers
    //   must use value_or(true) and only ever see `false` because someone wrote it on purpose.
    bool room_rt_retired_ = false;
    void mark_room_rt_not_current();
    std::string     proto_door_;                                    ///< the aperture it was born through
    rc::crossing::Crossing last_crossing_;                          ///< the crossing that triggered the last birth (R1b)
    float           last_crossing_p_open_ = -1.f;                   ///< its door's p_open
    std::uint64_t   last_crossing_door_id_ = 0;                     ///< its door node
    float           last_crossing_heading_ = 0.f, last_crossing_sig_heading_ = 0.f;   ///< the estimate's yaw then
    std::optional<bool> published_is_lost_;                         ///< last `is_lost` written on the room node

    // ── THE EXPERIMENT'S OWN RECORD: tmp/proto_room.csv, ONE ROW PER POSE UPDATE ────────────────────
    // The run is driven by hand on a joystick, so nothing that only reaches the terminal is observed.
    // Everything needed to say what happened — and, when nothing happens, WHICH term held it back —
    // goes here instead.
    // ★ ONE WRITER (the localiser thread) and one row per update, whatever path was taken: the row is
    //   written by step_proto_room's single exit, so an early return is a row with a reason, never a
    //   missing row. A gap in ts_ms therefore means the AGENT stopped, not that the code took a branch
    //   that forgot to log — the two are indistinguishable in a file only written on the happy path.
    // ★ ABSENCE IS NaN, NEVER 0 OR -1. Every aperture column is a probability, a distance or a sigma,
    //   and 0 is a legal reading of all three: `p_open=0` is "door_concept says shut", which is DATA.
    //   No aperture offered this frame writes NaN across them, with n_apert saying why. Read it with
    //   value-or-NaN semantics and assert through the parse.
    // ★ ts_ms is the POSE timestamp, so this joins to pose_trace and the localiser log. wall_ms joins
    //   to tmp/crossing.csv (per-APERTURE detail), which stamps wall clock.
    struct ProtoRow
    {
        static constexpr float NA = std::numeric_limits<float>::quiet_NaN();
        std::string event;          ///< "", "born", "reanchor", "startup_born", "promoted" — one-shot transitions ('+'-joined)
        int         n_apert = 0;    ///< apertures offered this frame; 0 = door_concept published none
        std::string door;           ///< the selected one (post-birth: the one crossed)
        float p_open = NA, p_past = NA, p_span = NA, p_geom = NA, p_cross = NA;
        float s = NA, u = NA, sig_s = NA, sig_t = NA, span_w = NA;
        std::string reason;         ///< start-up proto: why this update did what it did (never empty there)
    };
    void step_proto_room_impl(const rc::RoomConcept::UpdateResult& res, ProtoRow& row);
    void write_proto_row(const rc::RoomConcept::UpdateResult& res, const ProtoRow& row);
    std::ofstream proto_csv_;
    void dsr_create_room_and_reparent(const rc::RoomConcept::UpdateResult& res);
    float published_room_height_ = 0.f;   // what the room node currently says the ceiling is
    int   ceiling_disagree_frames_ = 0;   // hysteresis before rewriting a shared attribute
    void dsr_update_affordance(const rc::RoomConcept::UpdateResult& res);
    // ── THE SECOND AFFORDANCE THIS AGENT PUBLISHES ──────────────────────────────────────────────
    // afford_calib: an Orient contract asking the robot to turn 120 degrees on the spot, offered
    // twelve times, which is four complete turns back to the heading it started from. That closure is
    // the measurement — the robot turned exactly 8*pi radians, as a fact about turning, so comparing
    // the odometry's own accumulation against it needs no map, no survey and no localiser.
    // ★It never drives. The offer goes out at wherever the robot happens to be, and if the consumer
    // says the body cannot sweep its diagonal there it is believed and the offer stops until ordinary
    // work has carried the robot somewhere with room. That is the whole design: the calibration is a
    // passenger on the day's driving, not a trip of its own.
    void dsr_update_calibration(const rc::RoomConcept::UpdateResult& res);
    /// THE LEARNT BODY onto the robot node (body_calib_* attributes): the motion calibrator's values,
    /// sigmas, and which parameters are measured / acting. Corrections RELATIVE to the nominal body
    /// robot_concept publishes, never replacements for it. Written only when the estimator re-solves.
    void dsr_publish_body_calibration(const rc::RoomConcept::UpdateResult& res);
    /// Create afford_calib with its contract already on it and NOT on offer. See the definition: the
    /// consumer latches a contract once per node id, and this node is reused for every step.
    bool ensure_calib_node();
    /// Liveness watchdog for a claimed-but-unreachable afford_room target. While the controller
    /// holds the execution claim the planner is deliberately idle, so if the controller can never
    /// get there (boxed in by an obstacle it cannot clear) NOTHING re-offers and the robot works
    /// its stuck-recovery forever — the run just stops making progress. This tracks the closest
    /// approach to the claimed target and, if it stops improving for long enough, releases the
    /// claim and stamps the target as visited so a different one is picked.
    ///
    /// NOTE (CLAUDE.md "no thresholds"): the no-progress window IS a threshold, deliberately. It
    /// guards LIVENESS of the offer/claim/complete handshake, not a modelling decision — there is
    /// no generative quantity here to make it fall out of, because the room agent cannot observe
    /// why the controller is not moving. Kept out of the belief entirely: the only thing it feeds
    /// back into the model is `mark_target_finished`, i.e. ordinary IoR evidence.
    /// Returns true if the claim was broken this cycle.
    bool break_execution_stall(const Eigen::Vector2f& robot_pos);
    void update_planner_obstacle_footprints();
    // Gather validated modelled objects from the graph (MAIN thread) and hand them to the
    // localizer as SE(2) pose landmarks.  No-op unless params_->ObjectAnchorEnable.
    void refresh_object_anchors();
    // Observe-only: log each detected table's ROOM-frame pose + ROBOT-frame observation + the robot pose
    // to stdout (throttled) and a CSV. Pure graph reads (no pin/anchor side effects); runs regardless of
    // the anchor factor being enabled, so the table-landmark behaviour can be studied as the robot moves.
    void log_table_landmarks();
    void load_robot_body_dimensions_from_graph();
    void dsr_create_wall_nodes();
    // Naming: room_1 keeps the historical names (floor, wall_<k>); any other room prefixes its own name.
    struct WallNaming { bool first_room; std::string prefix; std::string floor_name; };
    static WallNaming wall_naming(const std::string& room_name);
    // This room's wall nodes: named with its prefix, or hanging from the room / its floor.
    std::vector<DSR::Node> own_wall_nodes(const WallNaming& nm) const;
    // Insert one wall node `name` under `parent` with the pose of a polygon edge. Returns its id.
    // Next free wall index per room prefix; only grows (wall names are identities — ltsm compares them by name).
    std::map<std::string, int> next_wall_index_;
    void note_wall_index(const std::string& prefix, const std::string& name);
    std::optional<std::uint64_t> insert_wall_node(DSR::Node& parent, const std::string& name,
                                                  const Eigen::Vector2f& mid, float yaw, float length, int level);

    std::shared_ptr<DSR::DSRGraph> G_;
    DSR::RT_API*                   rt_api_       = nullptr;   // worker-owned, injected
    rc::RoomConfig*           params_       = nullptr;   // shared config (read + body-dim write-back)
    rc::RoomConcept*               room_concept_ = nullptr;
    // Graph-signal entry point: an attribute changed on our affordance node. Runs on the MAIN thread
    // (the connection is Queued — never DirectConnection, see CLAUDE.md) and only latches; the
    // compute loop still consumes the event, so ordering is unchanged.
public:
    void on_affordance_attr_changed(std::uint64_t node_id);
private:
    rc::EpistemicController*       epistemic_    = nullptr;

    // Affordance-outcome instrumentation (mirrored into the localiser CSV each cycle).
    // ★ The COUNTER, not the code, is what locates an event: the code is a LEVEL that persists for
    // thousands of rows after its one completion, so segmenting on the code measures dwell time
    // rather than events. Segment on aff_completions changing.
    // ★ THE PUBLISHED target, not the planner's internal one. They are NOT the same and the
    // difference is the whole bug: publish_target silently DECLINES when the node is Completed and
    // the proposal is unchanged, so the planner can be selecting a new cell every cycle while the
    // node still carries the one the robot is already standing on. Logging current_target() showed
    // the planner busy and healthy and told us nothing about what the controller was handed.
    float pub_tx_ = std::numeric_limits<float>::quiet_NaN();
    float pub_ty_ = std::numeric_limits<float>::quiet_NaN();
    bool  pub_ok_ = false;   // did the last publish_target actually re-arm the node?
    // ★THE TARGET ACTUALLY ON THE NODE, as distinct from the last one PROPOSED: pub_tx_/pub_ty_ are
    // written on every publish ATTEMPT, declined ones included, so they track what the planner wanted
    // rather than what any consumer was offered. A completion is evidence about the ARMED cell only.
    float armed_tx_ = std::numeric_limits<float>::quiet_NaN();
    float armed_ty_ = std::numeric_limits<float>::quiet_NaN();
    // ★ONE RETIREMENT PER ARMING. The level-triggered check reads a LEVEL ("not pending"), which stays
    // true until something re-arms, so without this it fires every cycle at ~20 Hz. Cleared on arming.
    bool  armed_retired_ = false;
    // ★★★HAVE WE ACTUALLY SEEN THIS ARMING GO LIVE? The level-triggered check below reads a LEVEL
    // ("not active and not pending" = Completed), and immediately after publish_target arms the node
    // that read can still return the PRE-ARM value — which is indistinguishable from a completion.
    // Live 2026-08-19: room armed the node to Offered and retired its own fresh offer on the next
    // cycle, over and over, so the consumer never saw anything but JustCompleted and froze with
    // cmd_adv = cmd_rot = 0.000 while valid cells sat on the wire.
    // ★So require the node to have been OBSERVED live (Offered or Executing) since it was armed before
    // a Completed reading may be believed. That turns a level into a genuine edge and costs nothing:
    // a real completion is always preceded by the node having been live.
    bool  armed_seen_live_ = false;
    // ★★★AN OFFER NEEDS A CLOCK. Room had two ways to move on from a target: the consumer completes it,
    // or break_execution_stall fires — and the latter only runs while the node is EXECUTING. So an offer
    // the consumer never CLAIMS left room with no path to re-select at all, and it held one cell while
    // the robot stood still. Measured 2026-08-19 over 44.6 min: interval between new targets p50 3.1 s,
    // p90 22.3 s, MAX 100.6 s — and every gap over 30 s had outcome=Refused with the robot moving less
    // than a metre. (Gaps with real travel, 7.6 m / 6.7 m, are a long drive and are fine.)
    // ★This is the same defect as everything else today: a wait with no temporal term. An offer the
    // consumer has not taken within a few seconds is one it is declining — it runs at 20 Hz, so seconds
    // are hundreds of chances — and the right response is to offer somewhere else, not to wait.
    std::uint64_t armed_at_ms_ = 0;
    long aff_completions_   = 0;   // completed affordances this run
    int  last_outcome_code_ = 0;   // 0 none · 1 satisfied · 2 timeout · 3 refused · 4 abandoned
    std::function<void()>          trigger_layout_;

    rc::AffordanceManager affordance_manager_{"afford_room"};
    // ── afford_calib: same protocol, second register, its own state ─────────────────────────────
    // ★A SEPARATE NODE, NOT A SECOND USE OF afford_room. Every standpoint this agent has ever offered
    // rides one node, and the ABA hazard that comes with reusing a register is exactly what the epoch
    // model exists to bound — putting a manoeuvre with completely different semantics on the same
    // register would make "did the consumer answer THIS offer" undecidable from the wire.
    rc::AffordanceManager calib_manager_{"afford_calib"};
    rc::calib::CalibChannel calib_;
    bool          calib_contract_written_ = false;
    std::uint64_t calib_armed_at_ms_      = 0;
    float         calib_bearing_rad_      = 0.f;
    double        calib_last_t_s_         = 0.0;
    int           calib_dbg_              = 0;
    std::ofstream calib_log_;
    bool          calib_log_open_ = false;
    // The closure MEASUREMENTS, appended across runs — the product of the manoeuvre, which existed
    // only as a terminal print until 2026-08-24. Appended, not truncated: comparing a robot's scale
    // over weeks is the entire point of calibrating it opportunistically.
    std::ofstream calib_csv_;
    bool          calib_csv_open_ = false;
    // Last logged KEY per trace channel ("state", "offer"). One key each: two alternating lines
    // sharing a single last-line string defeat the dedup entirely and print every cycle.
    std::map<std::string, std::string> calib_last_reason_;
    rc::ObjectAnchorSource object_anchor_source_;
    // Chain-propagated pose+covariance reader for object anchors. Created lazily on the MAIN
    // thread (owns an RT_API whose ts==0 path uses the InnerEigen cache — see CLAUDE.md).
    std::unique_ptr<DSR::InnerGaussianAPI> inner_gaussian_;

    // ---- Execution-stall watchdog state (see break_execution_stall) ----
    // Closest the robot has come to the currently-claimed target, and when that best was last
    // improved. Reset whenever no claim is held or the claimed target moves.
    float                                 stall_best_dist_    = std::numeric_limits<float>::infinity();
    Eigen::Vector2f                       stall_target_{0.f, 0.f};
    bool                                  stall_tracking_     = false;
    // Throttle for the epoch-disagreement report. Counts cycles, and says so — the last counter on
    // this pair conflated a duration with a count and read as 2407 separate events.
    int exec_stale_epoch_reports_ = 0;
    std::chrono::steady_clock::time_point stall_last_progress_{};
    int                                   exec_hold_cycles_   = 0;   // THIS episode only
    int                                   publish_dbg_        = 0;   // throttle for the publish trace
    int                                   no_target_dbg_      = 0;   // throttle for the no-target trace

    std::uint64_t dsr_robot_id_ = 0;
    int  published_calib_episodes_ = -1;   // episode count at the last body_calib_* write (-1 = never)
    std::uint64_t dsr_body_id_  = 0;
    std::uint64_t dsr_world_id_ = 0;
    bool overlays_resolved_ = false;
    std::string overlay_robot_name_, overlay_scenario_name_;   ///< resolve_overlays_from_graph() runs once, from whichever site reaches it first
    std::uint64_t dsr_room_id_  = 0;
    bool          room_node_created_ = false;
    int           stable_frames_     = 0;   // consecutive stable frames: DISPLAY only
    rc::StabilityBelief stability_;           // the birth decision (stability_belief.h)
    bool          stability_configured_ = false;
    std::size_t published_polygon_verts_ = 0;   // Estimate mode: vertex count last written to the room node
    // Sustained-stability counter for the object-anchor PIN guard. Distinct from stable_frames_, which
    // only runs BEFORE the room node exists (bootstrap) and is reset by every re-anchor: pinning happens
    // in the steady state, long after that counter has stopped being maintained.
    int           anchor_stable_frames_ = 0;

    // Pinned-object landmarks for the viewer (written by the localiser thread, read by the GUI thread).
    PinnedLandmarks    latest_pinned_;
    mutable std::mutex pinned_mutex_;

    // Latest robot-frame velocities, refreshed per update() for the RT velocity attrs.
    float last_adv_  = 0.f;
    float last_side_ = 0.f;
    float last_rot_  = 0.f;
    // Stamp of the last CORRECTION written to the robot RT. A correction older than it must not rewrite the tail: what
    // follows it in the ring is then a newer correction, not a prediction (dsr_update_pose).
    std::uint64_t last_correction_ts_ = 0;
    PoseWrite     last_pose_write_;   ///< see last_pose_write()
    RoomFramePose last_room_pose_;    ///< see last_room_pose()
    // Child node ids whose timed RT writes are currently being dropped as TooOld (cortex feat/rt-write-result):
    // tracked per child_id so primary room and crossing proto-room cannot oscillate warnings every cycle.
    // Reported on the change of state, not per cycle (write_robot_room_rt). Both pose writers hold PosePublisher::publish_mutex_.
    std::unordered_set<std::uint64_t> rt_write_too_old_children_;

    // Table-landmark tracking CSV (tmp/sdf_localizer/table_landmark_<ts>.csv): one row per detected table
    // per refresh, logging its ROOM-frame coord (stable if localization is consistent) + ROBOT-frame
    // observation + the robot pose, so the evolution of the detected table coords vs robot motion is
    // analysable offline.
    std::ofstream table_landmark_csv_;
    bool          table_landmark_csv_open_attempted_ = false;
    std::uint64_t table_landmark_log_k_ = 0;   // throttles the stdout line (CSV gets every frame)
};

}  // namespace rc
