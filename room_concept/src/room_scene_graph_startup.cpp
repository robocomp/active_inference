// RoomSceneGraph startup proto-room: birth, free-space raster, outline information/gauge, and room reset.
#include "room_scene_graph.h"
#include "room_scene_graph_internal.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <locale>
#include <numeric>
#include <ranges>
#include <string>
#include <vector>
#include <QString>
#include <QtCore/qdebug.h>

namespace rc
{
using namespace room_sg_detail;

void RoomSceneGraph::absorb_reanchor(const Eigen::Affine2f& int_now)
{
    // Nothing is published in a frame derived from the internal one: leave the hand-over pending (it is
    // a composition, so whoever needs it later still gets the whole move).
    if (not pub_gauge_frozen_ and proto_room_id_ == 0)
        return;
    Eigen::Affine2f T_new_old;
    if (not room_concept_->take_pending_reanchor(T_new_old))
        return;
    // Only absorb T_new_old when the robot's internal pose actually moved with the re-anchor; check
    // continuity against T_new_old * last_int_pose_ vs last_int_pose_ so a map-only re-anchor is not absorbed.
    if (have_last_int_pose_)
    {
        const auto mismatch = [](const Eigen::Affine2f& a, const Eigen::Affine2f& b)
        {
            const Eigen::Affine2f d = a.inverse() * b;
            return d.translation().norm() + 1.0f * std::abs(std::atan2(d.linear()(1, 0), d.linear()(0, 0)));   // m + 1 m/rad
        };
        const float e_moved = mismatch(int_now, T_new_old * last_int_pose_);
        const float e_kept  = mismatch(int_now, last_int_pose_);
        if (e_kept < e_moved)
        {
            qWarning().noquote() << QString("[room][gauge] estimator re-anchor NOT absorbed: the internal robot pose did "
                                            "not move with it (kept %1 vs moved %2); published frame unchanged.")
                                        .arg(e_kept, 0, 'f', 3).arg(e_moved, 0, 'f', 3);
            reanchor_this_update_ = true;
            return;
        }
    }
    // p_new = T_new_old · p_old. A frame published as T_pub_int (internal → published) must keep mapping
    // the SAME physical point to the same published coordinates: T_pub_int' = T_pub_int · T_new_old⁻¹.
    if (pub_gauge_frozen_)
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = T_pub_int_ * T_new_old.inverse();
    }
    if (proto_room_id_ != 0)
    {
        T_room_proto_ = T_new_old * T_room_proto_;
        proto_centre_ = T_new_old * proto_centre_;
        proto_n_out_  = (T_new_old.linear() * proto_n_out_).normalized();
    }
    // Everything this class holds in the internal frame moves with it.
    if (layout_target_.has_value())
    {
        *layout_target_ = T_new_old * *layout_target_;
        layout_yaw_ = wrap_pi(layout_yaw_ + angle_of(T_new_old));
    }
    for (auto& [c, until] : layout_refused_)
        c = T_new_old * c;
    if (not std::isnan(armed_tx_))
    {
        const Eigen::Vector2f a = T_new_old * Eigen::Vector2f(armed_tx_, armed_ty_);
        armed_tx_ = a.x(); armed_ty_ = a.y();
    }
    reanchor_this_update_ = true;
    qInfo().noquote() << QString("[room][gauge] estimator re-anchor ABSORBED: internal frame moved by (%1, %2) m, %3 deg; "
                                 "the published room frame did not move (gauge_* columns in tmp/proto_room.csv).")
                             .arg(T_new_old.translation().x(), 0, 'f', 3).arg(T_new_old.translation().y(), 0, 'f', 3)
                             .arg(angle_of(T_new_old) * 180.f / static_cast<float>(M_PI), 0, 'f', 2);
}

std::vector<float> RoomSceneGraph::polygon_cov_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const
{
    const auto pc = room_concept_->nominal_room_polygon_with_cov();
    // Is `written` that polygon? Same vertex count, and each vertex where T puts it (1 mm: float round-off only).
    bool same = pc.verts.size() == written.size();
    for (std::size_t i = 0; same and i < written.size(); ++i)
        same = ((T * pc.verts[i]) - written[i]).norm() < 1e-3f;
    // (offset, angle) about the midpoint is invariant under the rigid T: no rotation to apply.
    auto C = same ? pc.edge_cov : rc::RoomConcept::edge_covariances(written, {}, pc.model_sigma);
    // After adoption the outline's statistical part is the refiner's per-edge information (prior from memory + this
    // visit's evidence), whole-room rotation projected out; the model term stays (outline_information.h).
    if (const auto I = outline_information(written, T); I.has_value())
    {
        C = rc::RoomConcept::edge_covariances(written, {}, pc.model_sigma);
        const auto S = rc::outline::covariance_without_rotation(written, *I);
        for (std::size_t i = 0; i < C.size() and i < S.size(); ++i)
            if (S[i].allFinite()) C[i] += S[i];
    }
    std::vector<float> out; out.reserve(3 * C.size());
    for (const auto& c : C) { out.push_back(c(0, 0)); out.push_back(0.5f * (c(0, 1) + c(1, 0))); out.push_back(c(1, 1)); }
    return out;
}

std::optional<std::vector<Eigen::Matrix2f>> RoomSceneGraph::outline_information(const std::vector<Eigen::Vector2f>& written,
                                                                                const Eigen::Affine2f& T) const
{
    const std::size_t n = outline_info_ring_.size();
    if (n < 3 or written.size() != n or outline_info_prior_.size() != n or outline_info_live_.size() != n) return std::nullopt;
    const Eigen::Affine2f T_w_pub = T * T_pub_int_.inverse();   // published → the written polygon's frame
    for (std::size_t i = 0; i < n; ++i)
        if (((T_w_pub * outline_info_ring_[i]) - written[i]).norm() >= 1e-3f) return std::nullopt;
    std::vector<Eigen::Matrix2f> I(n);
    for (std::size_t i = 0; i < n; ++i) I[i] = outline_info_prior_[i] + outline_info_live_[i];
    return I;
}

std::vector<float> RoomSceneGraph::polygon_info_attr(const std::vector<Eigen::Vector2f>& written, const Eigen::Affine2f& T) const
{
    const auto I = outline_information(written, T);
    return I.has_value() ? rc::outline::pack(*I) : std::vector<float>{};
}

void RoomSceneGraph::set_outline_prior(const std::vector<Eigen::Vector2f>& ring_mem, const std::vector<float>& packed_info)
{
    // The information is per edge and frame-invariant (offset, angle about the midpoint), so it attaches to the ring as
    // PUBLISHED (the frame may be the crossed aperture's, not memory's) — provided it is the same ring, edge for edge.
    const auto ring_pub = published_polygon();
    bool same = ring_pub.size() == ring_mem.size() and packed_info.size() == 3 * ring_mem.size();
    for (std::size_t i = 0; same and i < ring_mem.size(); ++i)
    {
        const std::size_t j = (i + 1) % ring_mem.size();
        same = std::abs((ring_pub[j] - ring_pub[i]).norm() - (ring_mem[j] - ring_mem[i]).norm()) < 1e-2f;
    }
    if (not same and not packed_info.empty())
        qWarning().noquote() << QString("[room][outline-info] the remembered information does not match the adopted ring "
                                        "(%1 vs %2 vertices, or edge lengths differ): dropped, model term until this visit's evidence")
                                    .arg(ring_mem.size()).arg(ring_pub.size());
    outline_info_ring_ = ring_pub;
    outline_info_prior_ = same ? rc::outline::unpack(packed_info)
                               : std::vector<Eigen::Matrix2f>(ring_pub.size(), Eigen::Matrix2f::Zero());
    outline_info_live_.assign(ring_pub.size(), Eigen::Matrix2f::Zero());
    std::size_t seen = 0;
    for (const auto& m : outline_info_prior_) seen += m(0, 0) > 0.f ? 1 : 0;
    qWarning().noquote() << QString("[room][outline-info] prior from memory: %1 of %2 edges carry information%3")   // visible: qInfo is suppressed
                             .arg(seen).arg(ring_pub.size())
                             .arg(packed_info.empty() ? " (memory stored none: model term until this visit's evidence)" : "");
}

std::vector<Eigen::Vector2f> RoomSceneGraph::published_polygon() const
{
    auto poly = room_concept_->nominal_room_polygon();
    for (auto& v : poly)
        v = T_pub_int_ * v;
    return poly;
}

void RoomSceneGraph::forget_room(const char* why)
{
    abandon_proposal_fit("the room node vanished");
    if (startup_proto_)
        qWarning() << "[room][startup-proto] room state reset (" << why << ") while"
                   << (startup_promoted_ ? "the promoted start-up room" : "the start-up proto-room")
                   << "was this agent's room; its frozen frame is released.";
    room_node_created_ = false;
    dsr_room_id_ = 0;
    publish_room_name();
    affordance_manager_.reset();
    stable_frames_ = 0; stability_.reset();
    published_polygon_verts_ = 0;
    startup_proto_ = startup_promoted_ = false;
    layout_pool_.clear();
    pool_regions_.clear();
    fs_scans_ = fs_outline_scans_ = layout_finished_scans_ = 0;
    unfound_openings_.clear();   // the hypotheses belong to the room they were cut in
    left_rooms_.clear();
    left_polys_int_.clear();
    layout_finished_ = false;
    cam_cover_.reset();
    camera_finished_ = layout_plan_camera_ = false;
    camera_visits0_ = -1;
    pub_gauge_frozen_ = false;
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = Eigen::Affine2f::Identity();
    }
    free_space_.reset();
    fs_published_.clear();
    fs_free_ring_.clear();
    layout_visits_ = 0;
    layout_target_.reset();
    layout_refused_.clear();
}

bool RoomSceneGraph::sweep_foreign_rooms()
{
    if (params_->PRESERVE_BOOTSTRAP_ROOM or not G_)
        return false;
    bool any = false;
    for (const auto& r : G_->get_nodes_by_type("room"))
    {
        if (r.id() == dsr_room_id_ or r.id() == proto_room_id_ or std::ranges::contains(left_rooms_, r.id()))
            continue;
        // A room this agent did not make while its start-up proto is the room: a leftover of a crashed or
        // SIGKILLed run that synced in after the start-up sweep (CLAUDE.md "Stopping an agent"). Left in
        // place it would WIN rc::room::current_room (rule 2 beats rule 3) and every consumer would anchor
        // to a dead room. room_concept owns the room_* subtree, so reaping it is this agent's job.
        // Delete only this agent's intentions (by name); another agent's under a leftover room belongs to its owner.
        for (const auto& e : G_->get_node_edges_by_type(r, "has_intention"))
            if (const auto c = G_->get_node_info(e.to()); c.has_value() and std::ranges::contains(kOwnIntentions, c->name()))
                G_->delete_node(e.to());
        qWarning() << "[room][startup-proto] deleting LEFTOVER room node" << QString::fromStdString(r.name())
                   << r.id() << "— it synced in after the start-up sweep and would out-rank the start-up proto";
        G_->delete_node(r);
        any = true;
    }
    return any;
}

void RoomSceneGraph::resolve_lidar_origin()
{
    if (lidar_origin_resolved_ or not G_ or not rt_api_ or dsr_robot_id_ == 0)
        return;
    // The beams start at the helios, not at the robot origin (ROBOT_GEOMETRY.md: 15.5 cm behind it). Walk
    // the RT chain helios → … → robot node and keep the translation. Read once; the mount does not move.
    auto node = G_->get_node(params_->LIDAR_HELIOS_NAME);
    Eigen::Affine3d T = Eigen::Affine3d::Identity();
    bool ok = node.has_value();
    for (int depth = 0; ok and depth < 8 and node->id() != dsr_robot_id_; ++depth)
    {
        const auto rt = rt_api_->get_RT_pose_from_parent(node.value());
        const auto parent = G_->get_attrib_by_name<parent_att>(node.value());
        if (not rt.has_value() or not parent.has_value()) { ok = false; break; }
        T = Eigen::Affine3d(rt->matrix()) * T;
        node = G_->get_node(parent.value());
        ok = node.has_value();
    }
    ok = ok and node->id() == dsr_robot_id_;
    if (ok)
    {
        lidar_origin_ = T.translation().head<2>().cast<float>();
        lidar_origin_resolved_ = true;
        qInfo() << "[room][startup-proto] free-space beams start at the helios: (" << lidar_origin_.x() << ","
                << lidar_origin_.y() << ") m in the robot frame";
    }
    else if (++lidar_origin_tries_ == 20)
    {
        lidar_origin_resolved_ = true;   // stop asking; the erosion margin absorbs the offset
        qWarning() << "[room][startup-proto] could not walk" << QString::fromStdString(params_->LIDAR_HELIOS_NAME)
                   << "-> robot in the RT tree; free-space beams start at the robot origin (the erosion"
                   << "margin absorbs a mount offset of a few cm)";
    }
}

bool RoomSceneGraph::birth_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& why)
{
    (void) res;
    if (not G_ or not rt_api_) { why = "no_graph"; return false; }
    if (dsr_robot_id_ == 0 or not G_->has_node(dsr_robot_id_))
        check_init_graph_is_valid();
    if (dsr_robot_id_ == 0) { why = "no_robot_node"; return false; }

    // ★THE START-UP SWEEP MUST PRECEDE THE BIRTH. A leftover room would out-rank the proto in
    // rc::room::current_room (rule 2 beats rule 3), so two rooms would be resolved at once — consumers on
    // the dead one, this agent on the proto. specificworker_startup already swept once; a leftover that
    // synced in later is swept here and the birth waits for the next update.
    if (const auto rooms = G_->get_nodes_by_type("room"); not rooms.empty())
    {
        if (params_->PRESERVE_BOOTSTRAP_ROOM)
        {
            why = "bootstrap_room_preserved";
            return false;
        }
        qWarning() << "[room][startup-proto]" << static_cast<int>(rooms.size())
                   << "room node(s) already in the graph at start-up — sweeping them before the proto is born";
        cleanup_room_graph_nodes();
        why = "swept_leftover_rooms";
        return false;
    }

    DSR::Node node = DSR::Node::create<room_node_type>("room_1");
    G_->add_or_modify_attrib_local<room_id_att>(node, static_cast<std::uint64_t>(1));
    const bool measured = room_concept_->measured_ceiling() > 1.5f;
    const float ceiling = measured ? room_concept_->measured_ceiling() : params_->room_height;
    G_->add_or_modify_attrib_local<room_height_att>(node, ceiling);
    G_->add_or_modify_attrib_local<room_height_sigma_att>(node, measured ? room_concept_->measured_ceiling_sigma() : 0.f);
    published_room_height_ = ceiling;
    // No delimiting polygon yet: an absent attribute says "nothing confirmed", and the controller waits
    // for it. The first ring of confirmed free space is written within PublishPeriodMs.
    rc::provenance::stamp_creation(*G_, node);
    const auto id = G_->insert_node(node);
    if (not id.has_value()) { why = "insert_failed"; return false; }
    if (not G_->insert_or_assign_edge(DSR::Edge::create<proto_edge_type>(id.value(), id.value())))
    {
        // Without the edge it would read as a SURVEYED room with no polygon — refuse rather than lie.
        G_->delete_node(id.value());
        why = "proto_edge_failed";
        return false;
    }
    arm_startup_proto(id.value(), Eigen::Affine2f::Identity());   // the frame = the internal frame NOW = the initial pose
    startup_event_  = "startup_born";
    trigger_layout_();
    qInfo().noquote() << QString("[room][startup-proto] room_1 BORN as a PROTO-ROOM (id %1): frame = the robot's "
                                 "initial pose, frozen; polygon = confirmed free space eroded by %2 m; afford_room "
                                 "driven by the layout explorer until the layout is publishable. See tmp/proto_room.csv.")
                             .arg(id.value()).arg(startup_erode_m(), 0, 'f', 2);
    return true;
}

float RoomSceneGraph::startup_erode_m() const
{
    return params_->STARTUP_PROTO_ERODE_M >= 0.f ? params_->STARTUP_PROTO_ERODE_M
                                                 : 0.5f * std::max(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
}

void RoomSceneGraph::reset_free_space(const Eigen::Affine2f& T_pub_int)
{
    // The free-space accumulator and everything read from it are in the PUBLISHED frame: a new published frame (a room
    // born, or a provisional room adopted as a remembered one) starts them again.
    rc::freespace::Params fp;
    fp.cell      = params_->STARTUP_PROTO_CELL;
    fp.half_span = params_->STARTUP_PROTO_HALF_SPAN;
    fp.erode_m   = startup_erode_m();
    fp.max_verts = params_->STARTUP_PROTO_MAX_VERTS;
    free_space_.emplace(fp);
    if (not left_polys_int_.empty())   // the rooms this agent has left, in this room's published frame
    {
        std::vector<std::vector<Eigen::Vector2f>> excl;
        for (const auto& poly : left_polys_int_)
        {
            auto& e = excl.emplace_back();
            for (const auto& v : poly) e.push_back(T_pub_int * v);
        }
        free_space_->set_exclusion(std::move(excl));
    }
    fs_published_.clear();
    fs_free_ring_.clear();
    pose_hist_.clear();
}

void RoomSceneGraph::arm_startup_proto(std::uint64_t room_id, const Eigen::Affine2f& T_pub_int)
{
    // Everything the start-up survey owns, set for a room that has just been born with no polygon: the agent's
    // room, the frozen published frame, a fresh free-space accumulator and an explorer with no history. Shared by
    // the first room (birth_startup_proto) and every room entered through a door after it (rearm_after_crossing).
    dsr_room_id_       = room_id;
    publish_room_name();
    published_is_lost_.reset();   // a new room node: `is_lost` is written on it afresh
    room_node_created_ = true;
    stable_frames_     = 0; stability_.reset();
    published_polygon_verts_ = 0;
    startup_proto_     = true;
    startup_promoted_  = false;
    recalled_visit_    = false;
    outline_info_ring_.clear(); outline_info_prior_.clear(); outline_info_live_.clear();
    explored_.reset();          // a re-entry restores its memory (note_recall_memory) after this
    layout_pool_.clear();
    pool_regions_.clear();
    fs_scans_ = fs_outline_scans_ = layout_finished_scans_ = 0;
    unfound_openings_.clear();   // the hypotheses belong to the room they were cut in
    layout_finished_   = false;
    cam_cover_.reset();          // a new room: its boundary has been shown to no camera yet (camera_coverage.h)
    camera_finished_    = false;
    camera_visits0_     = -1;
    camera_narrow_warned_ = false;
    layout_plan_camera_ = false;
    pub_gauge_frozen_  = true;
    {
        std::scoped_lock lk(gauge_mutex_);
        T_pub_int_ = T_pub_int;
    }
    {   // [dbg-newroom] the new published frame
        const auto& L = T_pub_int.linear();
        qWarning().noquote() << QString("[dbg-newroom] proto birth: T_pub_int t (%1,%2) yaw %3")
            .arg(T_pub_int.translation().x(), 0, 'f', 3).arg(T_pub_int.translation().y(), 0, 'f', 3)
            .arg(std::atan2(L(1, 0), L(0, 0)), 0, 'f', 3);
    }
    if (Eigen::Affine2f stale; room_concept_->take_pending_reanchor(stale))
        qWarning() << "[room][startup-proto] discarded a re-anchor pending from before the birth (it moved a"
                   << "frame nobody had published)";
    reset_free_space(T_pub_int);
    layout_visits_ = 0;
    fs_last_ms_ = 0;
    layout_target_.reset();
    layout_refused_.clear();
    layout_plan_ms_ = 0;
    layout_last_plan_ = {};
    refiner_ = rc::refine::LayoutRefiner{refiner_.params()};   // no edits carried over from another room
    refine_contested_.clear();
    refine_last_ms_ = 0;
    learnt_layout_path_.clear();                                // one learnt-layout file per room
    startup_reason_ = "born";
    room_concept_->set_freeze_internal_frame(true);   // no internal re-anchor while the proto owns the frame
}

void RoomSceneGraph::step_startup_proto(const rc::RoomConcept::UpdateResult& res, std::string& reason)
{
    // Freeze the left room while one of its doors is being crossed (crossing() == link 0 up) so doorway
    // views looking into the next room cannot modify the scan map, layout, or promotion state.
    if (room_concept_->crossing()) { reason = "frozen_crossing"; return; }
    // Promote only when the layout is ready AND the explorer reports `finished` (nothing left to learn).
    // With plain SLAM driving, readiness comes from has_map_layout() rather than the wall map's map_ready().
    const bool layout_ready = room_concept_->plain_slam_driving() ? room_concept_->has_map_layout()
                                                                   : room_concept_->map_ready();
    // Ensure the candidate pool includes an outline drawn at or after the scan where `layout_finished_`
    // became true, so promotion cannot pick exclusively from outlines predating the deciding scan.
    const bool outline_current = not room_concept_->plain_slam_driving() or fs_outline_scans_ >= layout_finished_scans_;
    if (layout_ready and layout_finished_ and outline_current)
    {
        promote_startup_proto(reason);
        return;
    }
    if (not free_space_.has_value()) { reason = "no_accumulator"; return; }
    resolve_lidar_origin();

    // ── accumulate, every update: the beams of this scan, in the PUBLISHED (frozen) frame ────────────
    // Through the door-aperture filter first: a return seen through an open doorway is the NEXT room, and
    // one open door would otherwise pour the free region through it.
    const auto pts = room_concept_->filter_through_door(res.lidar_scan);
    const Eigen::Affine2f pose_pub = T_pub_int_ * res.robot_pose;
    std::vector<Eigen::Vector2f> ends;
    ends.reserve(pts.size());
    for (const auto& p : pts)
        if (p.allFinite())
            ends.push_back(pose_pub * p.head<2>());
    free_space_->add_scan(pose_pub * lidar_origin_, ends);
    ++fs_scans_;
    // Stamp the robot's footprint as confirmed free with radius = circumscribed body radius + erosion margin
    // so the robot stays inside the eroded ring (the controller's LiDAR obstacle layer still guards the band).
    pose_hist_.emplace_back(res.timestamp_ms, pose_pub);
    while (pose_hist_.size() > 2 and pose_hist_.back().first - pose_hist_.front().first > 10000) pose_hist_.pop_front();
    stamp_low_obstacles();
    free_space_->add_footprint(pose_pub.translation(),
                               0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH)
                               + free_space_->params().erode_m);
    reason = "accumulating";

    // ── publish, throttled ──────────────────────────────────────────────────────────────────────────
    const std::int64_t now = steady_ms();
    if (now - fs_last_ms_ < params_->STARTUP_PROTO_PUBLISH_MS)
        return;
    fs_last_ms_ = now;
    const bool swept = sweep_foreign_rooms();
    // Publish the confirmed-free boundary (or the Manhattan layout snapped to measured walls when plain
    // SLAM drives; fall back to the raw free ring). The learnt wall-map layout is not published before promotion.
    if (auto fr = free_space_->polygon(pose_pub.translation()); not fr.empty())
        fs_free_ring_ = std::move(fr);
    std::vector<Eigen::Vector2f> ring;
    if (room_concept_->plain_slam_driving())
        fs_outline_scans_ = fs_scans_;   // the outline below is drawn from the raster as of this scan (drawn or not)
    if (room_concept_->plain_slam_driving())
        if (auto lay = free_space_->manhattan_layout(pose_pub.translation(), 0.18f);   // 18 cm step simplification
            lay.size() >= 4 and rc::freespace::point_in_polygon(pose_pub.translation(), lay))
        {
            // hand it to room_concept too (INTERNAL frame): viewer, published polygon, promotion, wall nodes
            const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
            std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(lay.size());
            for (const auto& v : lay) lay_int.push_back(T_int_pub * v);
            room_concept_->set_map_layout(std::move(lay_int));
            // Keep up to kLayoutPoolSize distinct recent outlines for MDL selection at promotion;
            // kLayoutPoolSize bounds memory/CPU (~1 min at 1 Hz), not a decision threshold.
            constexpr std::size_t kLayoutPoolSize = 60;
            std::erase(layout_pool_, lay);   // a repeat moves to the back: back() is always the latest outline
            layout_pool_.push_back(lay);
            if (layout_pool_.size() > kLayoutPoolSize) layout_pool_.pop_front();
            ring = std::move(lay);
        }
    if (ring.empty())
        ring = fs_free_ring_;
    if (ring.empty()) { reason = swept ? "swept_foreign_room+no_ring" : "no_ring"; return; }
    if (ring == fs_published_) { reason = swept ? "swept_foreign_room+ring_unchanged" : "ring_unchanged"; return; }
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) { reason = "room_missing"; return; }
    std::vector<float> px, py;
    for (const auto& v : ring) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(ring, T_pub_int_));
    if (not G_->update_node(rn.value())) { reason = "update_node_failed"; return; }
    const bool first = fs_published_.empty();
    fs_published_ = std::move(ring);
    {   // ── READINESS: layout stability = IoU(outline now, outline ~10 s ago), sampled on a 10 cm lattice ──
        ring_hist_.emplace_back(res.timestamp_ms, fs_published_);
        while (ring_hist_.size() > 2 and res.timestamp_ms - ring_hist_[1].first >= 10000) ring_hist_.pop_front();
        const auto& old = ring_hist_.front().second;
        if (res.timestamp_ms - ring_hist_.front().first >= 5000 and old.size() >= 3)
        {
            Eigen::Vector2f lo = fs_published_.front(), hi = lo;
            for (const auto* P : std::array<const std::vector<Eigen::Vector2f>*, 2>{&fs_published_, &old}) for (const auto& v : *P) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
            long inter = 0, uni = 0;
            for (float x = lo.x(); x <= hi.x(); x += 0.1f)
                for (float y = lo.y(); y <= hi.y(); y += 0.1f)
                {
                    const Eigen::Vector2f q(x, y);
                    const bool a = rc::freespace::point_in_polygon(q, fs_published_), b = rc::freespace::point_in_polygon(q, old);
                    inter += (a and b); uni += (a or b);
                }
            readiness_stable_.store(uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.f,
                                    std::memory_order_relaxed);
        }
    }
    {   // every published outline, for grading against ground truth (published frame; ';' rows, "x,y" pairs)
        static std::ofstream lay_csv;
        if (not lay_csv.is_open())
        {
            lay_csv.open("tmp/map_layout.csv", std::ios::out | std::ios::trunc);
            lay_csv.imbue(std::locale::classic());
            lay_csv << "# ts_ms;plain_slam;verts\n";
        }
        if (lay_csv.is_open())
        {
            lay_csv << res.timestamp_ms << ';' << (room_concept_->plain_slam_driving() ? 1 : 0) << ';';
            for (const auto& v : fs_published_) lay_csv << v.x() << ',' << v.y() << ' ';
            lay_csv << '\n';
            lay_csv.flush();
        }
    }
    reason = swept ? "swept_foreign_room+ring_published" : "ring_published";
    if (first)
        qInfo() << "[room][startup-proto] first confirmed-free-space polygon published:"
                << static_cast<int>(fs_published_.size()) << "vertices," << rc::freespace::signed_area(fs_published_)
                << "m2 — the controller can plan from here";
    // Drop any held explorer target that falls outside the new ring before the controller answers OutsideRoom.
    if (layout_target_.has_value()
        and not rc::freespace::point_in_polygon(T_pub_int_ * *layout_target_, fs_published_))
    {
        rc::status::print("[layout] held target ({:.2f},{:.2f}) is no longer inside the confirmed-free polygon — "
                          "dropped, re-planning\n", layout_target_->x(), layout_target_->y());
        layout_target_.reset();
    }
}

// Low obstacles (counters, tables, chairs — below helios's scan plane) become MATTER in the free-space raster, each
// batch placed with the pose INTERPOLATED to its own capture stamp (the sweeps and the localiser are not simultaneous).
// A batch newer than the last pose waits for the next update; one older than the history is dropped.
void RoomSceneGraph::stamp_low_obstacles()
{
    if (not free_space_) return;
    for (auto& b : room_concept_->take_low_obstacles()) low_obs_pending_.push_back(std::move(b));
    std::deque<RoomConcept::LowObstacles> keep;
    for (auto& b : low_obs_pending_)
    {
        if (pose_hist_.size() < 2 or b.stamp_ms > pose_hist_.back().first) { keep.push_back(std::move(b)); continue; }
        if (b.stamp_ms < pose_hist_.front().first) { ++low_batches_too_old_; continue; }
        ++low_batches_stamped_;
        const auto hi = std::ranges::lower_bound(pose_hist_, b.stamp_ms, {}, &std::pair<std::int64_t, Eigen::Affine2f>::first);
        const auto lo = hi == pose_hist_.begin() ? hi : std::prev(hi);
        const float span = static_cast<float>(hi->first - lo->first);
        const float a = span > 0.f ? static_cast<float>(b.stamp_ms - lo->first) / span : 0.f;
        const Eigen::Vector2f t = (1.f - a) * lo->second.translation() + a * hi->second.translation();
        const float th0 = angle_of(lo->second), th = th0 + a * wrap_pi(angle_of(hi->second) - th0);
        Eigen::Affine2f T = Eigen::Affine2f::Identity();
        T.translate(t).rotate(th);
        for (auto& p : b.xy) p = T * p;
        free_space_->add_matter(b.xy);
    }
    low_obs_pending_ = std::move(keep);
    while (low_obs_pending_.size() > 16) low_obs_pending_.pop_front();
}

// Layout refinement after promotion (layout_refiner.h).
void RoomSceneGraph::update_outline_information(const std::vector<Eigen::Vector2f>& ring_pub, const std::vector<Eigen::Vector2f>& surf,
                                                const std::vector<float>& cs, bool publish)
{
    if (ring_pub.size() < 4) return;
    if (staged_outline_prior_.has_value() and outline_info_ring_.empty())   // the warm start's room: see stage_outline_prior
    {
        const auto staged = std::exchange(staged_outline_prior_, std::nullopt);
        set_outline_prior(staged->first, staged->second);
    }
    bool same = ring_pub.size() == outline_info_ring_.size();
    for (std::size_t i = 0; same and i < ring_pub.size(); ++i) same = (ring_pub[i] - outline_info_ring_[i]).norm() < 1e-3f;
    if (not same)   // a surveyed room's first period (no prior), or an edit: unmoved edges keep their prior
    {
        outline_info_prior_ = rc::outline::carry_through_edit(outline_info_ring_, outline_info_prior_, ring_pub);
        outline_info_ring_ = ring_pub;
    }
    outline_info_live_ = refiner_.edge_information(ring_pub, surf, cs);
    if (not publish) return;
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) return;
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(ring_pub, T_pub_int_));
    if (const auto info = polygon_info_attr(ring_pub, T_pub_int_); not info.empty())
        G_->add_or_modify_attrib_local<delimiting_polygon_info_att>(rn.value(), info);
    G_->update_node(rn.value());
}
}  // namespace rc
