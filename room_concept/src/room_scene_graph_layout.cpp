// RoomSceneGraph layout: adoption, doorway hypothesis publishing, promotion, layout affordance, and refiner.
#include "room_scene_graph.h"
#include "room_scene_graph_internal.h"
#include "../../common/affordance_protocol/affordance_protocol.h"
#include "../../common/status_stream/status_sink.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <locale>
#include <numeric>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>
#include <QString>
#include <QtCore/qdebug.h>

namespace rc
{
using namespace room_sg_detail;

// At promotion, score every distinct outline in layout_pool_ on accumulated surface/free evidence by
// description length, then judge per-region differences individually (layout_refiner.h adopt_from_pool).
void RoomSceneGraph::adopt_most_probable_layout()
{
    if (not free_space_.has_value() or layout_pool_.empty()) return;
    const auto latest = published_polygon();
    if (latest.size() < 4) return;
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    const std::vector<std::vector<Eigen::Vector2f>> cands(layout_pool_.begin(), layout_pool_.end());
    // the room's doorways (published frame): an adopted region never grows through one, as in the refiner
    std::vector<rc::refine::Doorway> doorways;
    for (const auto& d : room_concept_->door_apertures())
        doorways.push_back({.a = T_pub_int_ * d.a, .b = T_pub_int_ * d.b, .depth = d.half_depth});
    // Judge whole-outline winner first, then each region another outline drew differently by description length.
    const auto dl = refiner_.description_lengths(cands, latest, surf, fr, cs, cf, fo);
    const auto R = refiner_.adopt_from_pool(cands, latest, surf, fr, cs, cf, fo, doorways);
    pool_regions_ = R.regions;
    const auto best = static_cast<std::size_t>(std::ranges::distance(dl.begin(), std::ranges::min_element(dl)));
    {
        std::ofstream f("tmp/promotion_select.csv", std::ios::out | std::ios::trunc);
        f.imbue(std::locale::classic());
        f << "# idx;description_length_nats;chosen;verts\n";
        for (std::size_t i = 0; i < cands.size(); ++i)
        {
            f << i << ';' << dl[i] << ';' << (i == best ? 1 : 0) << ';';
            for (const auto& v : cands[i]) f << v.x() << ',' << v.y() << ' ';
            f << '\n';
        }
        for (const auto& e : R.edits) f << "# edit;" << e.kind << ";area_m2=" << e.value << ";gain=" << e.gain << '\n';
        f << "# adopted;";
        for (const auto& v : R.polygon) f << v.x() << ',' << v.y() << ' ';
        f << '\n';
    }
    qInfo().noquote() << QString("[room][startup-proto] promotion: whole-outline winner %1 of %2 (%3 nats, %4 verts), then "
                                 "%5 pool region edit(s) -> %6 verts, %7 m2; %8 near-miss region(s) kept for the refiner")
                         .arg(best).arg(cands.size()).arg(dl[best], 0, 'f', 1).arg(cands[best].size()).arg(R.edits.size())
                         .arg(R.polygon.size()).arg(std::abs(rc::freespace::signed_area(R.polygon)), 0, 'f', 2).arg(R.regions.size());
    if (R.polygon.size() < 4 or R.polygon == latest) return;
    const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
    std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(R.polygon.size());
    for (const auto& v : R.polygon) lay_int.push_back(T_int_pub * v);
    room_concept_->set_map_layout(std::move(lay_int));
}

void RoomSceneGraph::cut_unfound_doorways(std::vector<Eigen::Vector2f>& polygon_pub)
{
    if (not free_space_.has_value()) return;
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    auto R = rc::refine::explain_openings(refiner_, polygon_pub, surf, fr, cs, cf, {}, fo);
    if (R.openings.empty()) return;
    for (const auto& o : R.openings)
    {
        qInfo().noquote() << QString::fromStdString(std::format("[room][doorway] {:.1f} m2 beyond the neck ({:.2f},{:.2f})-({:.2f},{:.2f}), {:.2f} m wide, "
                                                                "is explained by a door ({:+.1f} nats): the outline is cut there and the door hypothesised",
                                                                o.cut_area, o.a.x(), o.a.y(), o.b.x(), o.b.y(), (o.a - o.b).norm(), o.score));
        unfound_openings_.push_back({.a = o.a, .b = o.b, .depth = 3.f * refiner_.params().cell});
    }
    polygon_pub = std::move(R.polygon);
    publish_doorway_hypotheses();
}

// One node, `room_doorways` (metaconcept, subtype doorway_hypotheses): parent = the room, delimiting_polygon_x/y = the openings' end points
// a0 b0 a1 b1 ... in the room frame. door_concept owns whatever door is born from one.
void RoomSceneGraph::publish_doorway_hypotheses()
{
    if (dsr_room_id_ == 0) return;
    std::vector<float> xs, ys;
    for (const auto& o : unfound_openings_) { xs.push_back(o.a.x()); ys.push_back(o.a.y()); xs.push_back(o.b.x()); ys.push_back(o.b.y()); }
    auto node = G_->get_node("room_doorways");
    if (node.has_value())
    {
        G_->add_or_modify_attrib_local<parent_att>(node.value(), dsr_room_id_);
        G_->add_or_modify_attrib_local<delimiting_polygon_x_att>(node.value(), std::move(xs));
        G_->add_or_modify_attrib_local<delimiting_polygon_y_att>(node.value(), std::move(ys));
        G_->update_node(node.value());
        return;
    }
    DSR::Node n;
    n.type("metaconcept");
    n.name("room_doorways");
    G_->add_or_modify_attrib_local<object_subtype_att>(n, std::string("doorway_hypotheses"));
    G_->add_or_modify_attrib_local<parent_att>(n, dsr_room_id_);
    G_->add_or_modify_attrib_local<level_att>(n, 4);
    G_->add_or_modify_attrib_local<pos_x_att>(n, 420.f);
    G_->add_or_modify_attrib_local<pos_y_att>(n, 240.f);
    G_->add_or_modify_attrib_local<delimiting_polygon_x_att>(n, std::move(xs));
    G_->add_or_modify_attrib_local<delimiting_polygon_y_att>(n, std::move(ys));
    G_->insert_node(n);
}

void RoomSceneGraph::promote_startup_proto(std::string& reason, bool recalled)
{
    // The re-anchor that came with map_ready was absorbed at the top of this update, so the learnt polygon
    // maps into the frozen frame here without a jump.
    if (room_concept_->plain_slam_driving())
        adopt_most_probable_layout();
    if (room_concept_->plain_slam_driving() and not recalled)
    {   // An unfound doorway is a hypothesis, not an extension of the room (doorway_necks.h).
        auto cut = published_polygon();
        const auto before = cut.size();
        cut_unfound_doorways(cut);
        if (cut.size() != before)
        {
            const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
            std::vector<Eigen::Vector2f> lay_int; lay_int.reserve(cut.size());
            for (const auto& v : cut) lay_int.push_back(T_int_pub * v);
            room_concept_->set_map_layout(std::move(lay_int));
        }
    }
    const auto poly_pub = published_polygon();
    if (poly_pub.size() < 3) { reason = "map_ready_but_no_polygon"; return; }
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) { reason = "room_missing"; return; }
    std::vector<float> px, py;
    for (const auto& v : poly_pub) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(poly_pub, T_pub_int_));
    if (not G_->update_node(rn.value())) { reason = "promote_update_failed"; return; }
    // PROMOTION IN PLACE: same node id, same frame, the `proto` self-edge removed. No identity question at
    // start-up (it is the robot's first room); ltsm_agent's identity authority concerns crossings.
    if (G_->get_edge(dsr_room_id_, dsr_room_id_, "proto").has_value() and not G_->delete_edge(dsr_room_id_, dsr_room_id_, "proto"))
        qWarning() << "[room][startup-proto] could not delete the proto self-edge on room" << dsr_room_id_
                   << "— consumers will keep reading it as a proto";
    startup_promoted_ = true;
    // ESTIMATING → LOCALIZING: the promoted map layout becomes room_concept's GIVEN room (its pre-existing
    // localisation branch takes the pose from here; plain SLAM stops).
    if (room_concept_->plain_slam_driving())
        room_concept_->adopt_map_layout_as_given();
    readiness_stable_.store(1.f, std::memory_order_relaxed);
    readiness_explore_.store(1.f, std::memory_order_relaxed);
    published_polygon_verts_ = poly_pub.size();
    if (not recalled) save_learnt_layout(poly_pub, "promoted");   // a recalled outline is already on disk
    // Do not reset free_space_: it continues as the refiner's evidence accumulator, fed at the shadow SLAM pose.
    refine_last_ms_ = steady_ms();
    dsr_create_wall_nodes();   // in the PUBLISHED frame (published_polygon)
    publish_wall_seen_prob();
    // Hand back to the pose-information planner, seeded with the promoted polygon in its internal frame.
    if (epistemic_ != nullptr)
    {
        const auto poly_int = room_concept_->nominal_room_polygon();
        Eigen::Vector2f pmin = poly_int.front(), pmax = poly_int.front();
        for (const auto& v : poly_int) { pmin = pmin.cwiseMin(v); pmax = pmax.cwiseMax(v); }
        epistemic_->set_room_bounds(pmin, pmax);
        epistemic_->set_room_polygon(poly_int);
        epistemic_->epistemic_planner().clear_target();
    }
    layout_target_.reset();
    layout_refused_.clear();
    armed_tx_ = armed_ty_ = std::numeric_limits<float>::quiet_NaN();
    armed_retired_ = false;
    armed_seen_live_ = false;
    armed_at_ms_ = 0;
    startup_event_ = "promoted";
    reason = "promoted";
    trigger_layout_();
    if (recalled) return;   // the caller logs the re-entry; a recall is not a promotion of a surveyed layout
    const Eigen::Vector2f g = T_pub_int_.translation();
    qInfo().noquote() << QString("[room][startup-proto] %6 PROMOTED IN PLACE (id %1): learnt layout of %2 vertices "
                                 "published in the frozen start-up frame (gauge %3, %4 m, %5 deg); proto edge removed; "
                                 "afford_room handed to the epistemic planner.")
                             .arg(dsr_room_id_).arg(poly_pub.size()).arg(g.x(), 0, 'f', 3).arg(g.y(), 0, 'f', 3)
                             .arg(angle_of(T_pub_int_) * 180.f / static_cast<float>(M_PI), 0, 'f', 2)
                             .arg(QString::fromStdString(rn->name()));
}

void RoomSceneGraph::save_learnt_layout(const std::vector<Eigen::Vector2f>& poly, const char* what)
{
    // The accepted room, kept for RoomShape.MapMode = "last" (learnt_layout.h). One dated file per run, rewritten
    // on every accepted refinement so the newest file always holds this run's final layout.
    if (learnt_layout_path_.empty())
    {
        // A room entered through a door is saved under its own name in front ("room_2-<stem>_<date>.svg"): the
        // scenario's layout — what MapMode "last" reloads (rc::learnt::newest, files starting "<stem>_") — is the
        // start room's. Rooms beyond a door are kept, not reloaded, until rooms are identified (ltsm_agent).
        std::string stem = rc::learnt::scenario_stem(params_->ROOM_LAYOUT_SVG);
        if (const auto rn = G_ ? G_->get_node(dsr_room_id_) : std::nullopt;
            rn.has_value() and rn->name() != "room_1" and rn->name() != "room")
            stem = rn->name() + "-" + stem;
        learnt_layout_path_ = rc::learnt::new_path(params_->LAYOUT_DIR, stem);
    }
    const auto note = std::format("{} layout, {} vertices", what, poly.size());
    if (rc::learnt::save(learnt_layout_path_, poly, note))
        qInfo().noquote() << QString("[room][learnt] %1 layout saved (%2 vertices) -> %3")
                                 .arg(what).arg(poly.size()).arg(QString::fromStdString(learnt_layout_path_));
    else
        qWarning().noquote() << "[room][learnt] could not write" << QString::fromStdString(learnt_layout_path_);
}

void RoomSceneGraph::dsr_update_layout_affordance(const rc::RoomConcept::UpdateResult& res)
{
    // ★LIVENESS CONSTANTS, flagged per CLAUDE.md. Like kOfferUnclaimedMs / kExecutionLeaseMs in the planner
    // path they guard the offer/claim/complete HANDSHAKE, not a belief; nothing in the model says how long a
    // consumer that declined a standpoint should be spared it. kRefusedMs only removes a refused cell from the
    // candidate set for a while (the bench has no consumer that can refuse, so the port has no such memory).
    constexpr std::int64_t kOfferUnclaimedMs  = 5000;
    constexpr std::int64_t kExecutionLeaseMs  = 45000;
    constexpr std::int64_t kRefusedMs         = 30000;
    if (fs_published_.size() < 3)
    {
        layout_last_plan_ = {};
        layout_last_plan_.why = "no_polygon_yet";   // nothing the controller could plan in
        return;
    }
    const std::int64_t now = steady_ms();
    const Eigen::Vector2f robot = res.robot_pose.translation();   // internal frame
    std::erase_if(layout_refused_, [now](const auto& r) { return r.second <= now; });
    bool replan = not layout_target_.has_value();
    const auto refuse_held = [&](std::string_view what)
    {
        // Release the execution claim before replanning so the controller does not keep holding an unreachable epoch.
        affordance_manager_.release_execution_claim(G_);
        if (layout_target_.has_value())
        {
            layout_refused_.emplace_back(*layout_target_, now + kRefusedMs);
            rc::status::print("[layout] {} at ({:.2f},{:.2f}) — standpoint set aside for {:.0f} s, re-planning\n",
                              what, layout_target_->x(), layout_target_->y(), kRefusedMs / 1000.0);
        }
        layout_target_.reset();
        layout_stall_ms_ = 0;   // a fresh window for whatever is claimed next
        replan = true;
    };

    // 1. EDGE: a completion the manager latched (same protocol as the planner path).
    if (affordance_manager_.consume_completion_event())
    {
        using rc::affordance::Outcome;
        const auto outcome = affordance_manager_.last_outcome();
        last_outcome_code_ = outcome == Outcome::Satisfied   ? 1
                           : outcome == Outcome::Timeout     ? 2
                           : outcome == Outcome::Refused     ? 3
                           : outcome == Outcome::Abandoned   ? 4
                           : outcome == Outcome::Infeasible  ? 5
                           : outcome == Outcome::Unreachable ? 6
                           : outcome == Outcome::OutsideRoom ? 7 : 0;
        ++aff_completions_;
        const bool approach_failed = outcome == Outcome::Refused or outcome == Outcome::Infeasible
                                  or outcome == Outcome::Unreachable or outcome == Outcome::OutsideRoom;
        if (approach_failed)
            refuse_held(rc::affordance::to_string(outcome));
        else
        {
            rc::status::print("[layout] completion consumed (outcome={}) — re-planning\n",
                              rc::affordance::to_string(outcome));
            layout_target_.reset();
            replan = true;
        }
    }
    // 2. LEVEL: the node's protocol state (a missed edge must not wedge the explorer).
    if (const auto n = G_->get_node("afford_room"); n.has_value() and layout_target_.has_value() and armed_at_ms_ != 0)
    {
        const bool a = G_->get_attrib_by_name<active_att>(n.value()).value_or(false);
        const bool p = G_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(true);
        if (a or p) armed_seen_live_ = true;
        // No-progress watchdog: if the controller claims a standpoint it cannot plan to without refusing it,
        // set the target aside when the robot fails to move by EXEC_STALL_PROGRESS_M within EXEC_STALL_TIMEOUT_S.
        bool stalled = false;
        if (not (a and p)) layout_stall_ms_ = 0;   // nothing claimed: no clock to carry into the next claim
        if (a and p and params_->EXEC_STALL_TIMEOUT_S > 0.f)
        {
            // Track robot motion rather than distance-to-target so periodic replans do not reset the stall clock.
            if (layout_stall_ms_ == 0 or (robot - layout_stall_anchor_).norm() > params_->EXEC_STALL_PROGRESS_M)
            { layout_stall_anchor_ = robot; layout_stall_ms_ = now; }
            else if (now - layout_stall_ms_ > static_cast<std::int64_t>(1000.f * params_->EXEC_STALL_TIMEOUT_S))
                stalled = true;
        }
        if (stalled)
            refuse_held("no approach progress (controller cannot reach it)");
        else if (a and p and now - static_cast<std::int64_t>(armed_at_ms_) > kExecutionLeaseMs)
            refuse_held("claim held too long (lease expired)");
        else if (p and not a and now - static_cast<std::int64_t>(armed_at_ms_) > kOfferUnclaimedMs)
            refuse_held("offer never claimed");
        else if (not a and not p and armed_seen_live_)
        {
            rc::status::print("[layout] afford_room COMPLETED (level) at ({:.2f},{:.2f}) — re-planning\n",
                              layout_target_->x(), layout_target_->y());
            ++layout_visits_;
            // Set a visited standpoint aside for kRefusedMs so the wall-map gain scorer does not immediately
            // re-offer the robot's current spot.
            layout_refused_.emplace_back(*layout_target_, now + kRefusedMs);
            layout_target_.reset();
            replan = true;
        }
    }
    // 3. RE-EVALUATE periodically while not executing (the bench replans every 15 frames).
    const bool executing = affordance_manager_.is_executing(G_);
    if (not executing and now - layout_plan_ms_ > static_cast<std::int64_t>(1000.f * params_->STARTUP_PROTO_REPLAN_S))
        replan = true;
    if (executing and not replan)
        return;   // the controller owns the claim; the goal is not moved under it

    // After promotion, skip building the clearance grid unless there are contested refiner cells,
    // a partially remembered room, or open camera coverage (camera_coverage.h).
    if (replan and startup_promoted_ and refine_contested_.empty() and not recalled_partial() and not camera_cover_open())
    {
        layout_plan_ms_ = now;
        layout_last_plan_ = {};
        layout_last_plan_.finished = true;
        layout_last_plan_.why = "nothing_contested";
        layout_plan_camera_ = false;
        readiness_explore_.store(1.f, std::memory_order_relaxed);
        return;
    }
    if (replan)
    {
        rc::layout::ExplorerParams ep;
        ep.clearance = params_->STARTUP_PROTO_EXPLORER_CLEARANCE >= 0.f
                     ? params_->STARTUP_PROTO_EXPLORER_CLEARANCE
                     : 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH);
        const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
        // Build the feasible grid from confirmed-free space (the raster knows furniture; the layout does not).
        // Candidates are also checked against fs_published_ in `standable` below.
        const auto& feas_src = fs_free_ring_.size() >= 3 ? fs_free_ring_ : fs_published_;
        std::vector<Eigen::Vector2f> feasible;
        feasible.reserve(feas_src.size());
        for (const auto& v : feas_src) feasible.push_back(T_int_pub * v);
        // Routes need only body clearance (circumscribed radius + 0.05 m footprint margin + half a 5 cm cell);
        // stopping standpoints require the full ExplorerClearance checked in `standable` below.
        const float path_clear = 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH) + 0.05f + 0.025f;
        rc::layout::FeasibleGrid grid(feasible, ep.cell, std::min(path_clear, ep.clearance));
        // Block route cells within path_clear of low-obstacle matter (the ring fills interior holes),
        // exempting the robot's own disc so the robot is never trapped where it stands.
        if (free_space_)
            grid.block_if([&](const Eigen::Vector2f& c)
            {
                const Eigen::Vector2f cp = T_pub_int_ * c;
                return (c - robot).norm() > path_clear and free_space_->matter_within(cp, path_clear);
            });
        // Keep the robot's own disc feasible regardless of outline clearance so a tight start cannot isolate it.
        grid.free_if([&](const Eigen::Vector2f& c) { return (c - robot).norm() <= path_clear; });
        // Exclude a radius around refused standpoints so nearby unreachable cells are not immediately re-offered.
        // FLAGGED: kRefusedRadiusM is a liveness constant (~ controller clearance scale).
        constexpr float kRefusedRadiusM = 0.75f;
        const auto refused_now = [this](const Eigen::Vector2f& v)
        { return std::ranges::any_of(layout_refused_, [&](const auto& r) { return (r.first - v).norm() < kRefusedRadiusM; }); };
        // where the robot may STAND (permanent rules) — a recent refusal is a separate, temporary question
        const auto standable = [this, &ep, &robot](const Eigen::Vector2f& v)
        {
            // Reject standpoints inside the controller's arrival band (0.25 m goal threshold + body radius)
            // so the consumer does not complete immediately without moving.
            if ((v - robot).norm() < 0.25f + 0.5f * std::hypot(params_->ROBOT_WIDTH, params_->ROBOT_LENGTH))
            { ++rej_refused_; return false; }
            if (not rc::freespace::point_in_polygon(T_pub_int_ * v, fs_published_)) { ++rej_ring_; return false; }
            {   // a STANDPOINT keeps the full standpoint clearance from the outline (routes only need path_clear)
                const Eigen::Vector2f q = T_pub_int_ * v;
                float dmin = std::numeric_limits<float>::infinity();
                for (std::size_t i = 0; i < fs_published_.size(); ++i)
                {
                    const Eigen::Vector2f a = fs_published_[i], b = fs_published_[(i + 1) % fs_published_.size()];
                    const Eigen::Vector2f ab = b - a;
                    const float t = std::clamp((q - a).dot(ab) / std::max(ab.squaredNorm(), 1e-9f), 0.f, 1.f);
                    dmin = std::min(dmin, (q - (a + t * ab)).norm());
                }
                if (dmin < ep.clearance) { ++rej_ring_; return false; }
            }
            // Reject standpoints within ep.clearance of low-obstacle matter (the ring fills interior holes).
            if (free_space_ and free_space_->matter_within(T_pub_int_ * v, ep.clearance)) { ++rej_furniture_; return false; }
            return true;
        };
        const auto deferred = [this, &refused_now](const Eigen::Vector2f& v)
        { if (refused_now(v)) { ++rej_refused_; return true; } return false; };
        const auto admissible = [&standable, &deferred](const Eigen::Vector2f& v) { return standable(v) and not deferred(v); };
        const auto& map = room_concept_->wall_map_localiser_only();
        const auto poly = room_concept_->explorer_polygon_localiser_only();
        rej_ring_ = rej_furniture_ = rej_refused_ = 0;
        layout_plan_camera_ = camera_phase_now() and not recalled_partial();   // promoted, uncontested, cameras owed
        if (recalled_partial() and free_space_) layout_last_plan_ = plan_recalled_rest(grid, robot, ep, standable, deferred);
        else if (layout_plan_camera_) layout_last_plan_ = plan_camera_cover(grid, robot, ep, standable, deferred);
        else if (room_concept_->plain_slam_driving() and free_space_)
        {
            const float footprint = footprint_area();
            auto countable = free_space_->countable_mask(fs_published_, 0.40f);   // the outline snap's reach
            // Also count unknown space bordering the confirmed-free ring so hidden arms dropped by an
            // early Manhattan outline still yield positive exploration gain.
            if (fs_free_ring_.size() >= 3)
            {
                // Beyond frontier edges of the free ring, count unknown space out to the 8 m visibility range;
                // wall edges still count nothing beyond.
                const auto ring_mask = free_space_->countable_mask(fs_free_ring_, 0.40f, 8.f);
                for (std::size_t k = 0; k < countable.size() and k < ring_mask.size(); ++k)
                    countable[k] = countable[k] or ring_mask[k];
            }
            layout_last_plan_ = rc::layout::plan_coverage(grid, robot, ep, standable,
                [this, &countable](const Eigen::Vector2f& v)
                { return free_space_->visible_unknown_area(T_pub_int_ * v, 8.f, 180, &countable); },
                footprint, deferred);
        }
        else if (startup_promoted_ and free_space_ and not refine_contested_.empty())
        {
            // gain = contested area a scan from the standpoint would see; a standpoint must see at least the cells
            // whose terms can decide one edit: (kappa + ln n) nats at w nats per cell -> (kappa + ln n) / w cells.
            const auto mask = free_space_->cells_mask(refine_contested_);
            const auto& R = refiner_.last();
            const float cell2 = free_space_->params().cell * free_space_->params().cell;
            const float min_gain = (R.kappa + std::log(float(std::max<std::size_t>(4, fs_published_.size())))) / std::max(R.w, 1e-3f) * cell2;
            layout_last_plan_ = rc::layout::plan_coverage(grid, robot, ep, standable,
                [this, &mask](const Eigen::Vector2f& v) { return free_space_->visible_area(T_pub_int_ * v, 8.f, 180, mask); },
                min_gain, deferred);
        }
        else
            layout_last_plan_ = rc::layout::plan(map, poly, grid, robot, ep, admissible);
        // Before the first visit, boxed_in_handoff passes the best candidate to the controller even on
        // grid "unreachable" so the controller checks reachability with the real body. After at least one
        // visit, "no_gain" or "unreachable" with a ready layout latches layout_finished_ (recording fs_scans_).
        rc::layout::boxed_in_handoff(layout_last_plan_, layout_visits_);
        readiness_explore_.store(layout_finished_ ? 1.f : 0.f, std::memory_order_relaxed);
        if (layout_plan_camera_) latch_camera_phase();   // its OWN verdict (room_scene_graph_explored.cpp)
        else if (layout_last_plan_.finished
            or (layout_visits_ > 0
                and (room_concept_->plain_slam_driving() ? room_concept_->has_map_layout() : room_concept_->map_ready())
                and (layout_last_plan_.why == "no_gain" or layout_last_plan_.why == "unreachable")))
        {
            if (not layout_finished_) layout_finished_scans_ = fs_scans_;   // the raster this verdict was judged on
            layout_finished_ = true;
        }
        layout_plan_ms_ = now;
        const auto prev = layout_target_;
        if (layout_last_plan_.ok)
        {
            const Eigen::Vector2f tgt = layout_last_plan_.target;
            // FACE WHAT IS LEAST KNOWN: the worst corner above the publish bar; else the frontier nearest the
            // standpoint; else the direction of travel. (The LiDAR is 360°; the cameras are not.)
            std::optional<Eigen::Vector2f> look;
            float worst = map.params.publish_corner_sigma;
            for (const auto& c : poly.corners)
                if (std::isfinite(c.sigma) and c.sigma > worst and (c.p - tgt).norm() > 1e-3f) { worst = c.sigma; look = c.p; }
            if (not look.has_value())
            {
                float best = std::numeric_limits<float>::infinity();
                for (const auto& f : map.frontiers())
                    if (const float d = (f - tgt).norm(); d > 0.3f and d < best) { best = d; look = f; }
            }
            const Eigen::Vector2f dir = look.has_value() ? Eigen::Vector2f(*look - tgt) : Eigen::Vector2f(tgt - robot);
            layout_target_ = tgt;
            layout_best_d_ = std::numeric_limits<float>::infinity();   // the motion clock is NOT reset by a replan
            layout_yaw_    = dir.squaredNorm() > 1e-9f ? std::atan2(dir.y(), dir.x()) : 0.f;
            // Camera phase: use the best-look heading from this standpoint (published frame -> internal).
            if (layout_plan_camera_)
                layout_yaw_ = wrap_pi(cam_cover_.best_look(T_pub_int_ * tgt, cam_sensor_).second - angle_of(T_pub_int_));
            layout_gain_   = layout_last_plan_.gain;
        }
        else
            layout_target_.reset();
        if (not prev.has_value() or not layout_target_.has_value() or (*prev - *layout_target_).norm() > 1e-3f)
            rc::status::print("[layout] furniture layer: {} cells, {} batches stamped, {} too old | rejected this plan: "
                              "outside ring {}, near furniture {}, refused area {}\n",
                              free_space_ ? free_space_->low_cells() : -1L, low_batches_stamped_, low_batches_too_old_,
                              rej_ring_, rej_furniture_, rej_refused_);
            rc::status::print("[layout] plan: {} target={} gain={:.2f} nats ({:.3f}/m) candidates={} with_gain={} "
                              "unknowns={} refused_held={}\n",
                              layout_last_plan_.why,
                              layout_target_ ? std::format("({:.2f},{:.2f})", layout_target_->x(), layout_target_->y())
                                             : std::string("none"),
                              layout_last_plan_.gain, layout_last_plan_.score, layout_last_plan_.candidates,
                              layout_last_plan_.with_gain, layout_last_plan_.unknowns, layout_refused_.size());
            if (layout_last_plan_.reach_cells >= 0)   // set on "unreachable" only; kept through the boxed-in handoff, which rewrites `why`
                rc::status::print("[layout] unreachable: robot ({:.2f},{:.2f}) walks from ({:.2f},{:.2f}), its component "
                                  "holds {} of {} free grid cells\n",
                                  robot.x(), robot.y(), layout_last_plan_.start.x(), layout_last_plan_.start.y(),
                                  layout_last_plan_.reach_cells, layout_last_plan_.free_cells);
    }
    if (not layout_target_.has_value())
        return;

    // 4. Publish in the published frame. Never offer a standpoint outside fs_published_ (would return OutsideRoom).
    const Eigen::Vector2f t_pub = T_pub_int_ * *layout_target_;
    if (not rc::freespace::point_in_polygon(t_pub, fs_published_))
    {
        refuse_held("planned standpoint outside the published ring");
        return;
    }
    const float yaw_pub = wrap_pi(layout_yaw_ + angle_of(T_pub_int_));
    const bool published = affordance_manager_.publish_target(
        G_, dsr_room_id_, t_pub.x(), t_pub.y(), yaw_pub, layout_gain_,
        [this]() { trigger_layout_(); },
        [this]() { trigger_layout_(); });
    pub_tx_ = layout_target_->x(); pub_ty_ = layout_target_->y(); pub_ok_ = published;
    if (published)
    {
        armed_tx_ = layout_target_->x(); armed_ty_ = layout_target_->y();
        armed_retired_ = false; armed_seen_live_ = false;
        armed_at_ms_ = static_cast<std::uint64_t>(now);
        rc::status::print("[layout] afford_room OFFERED ({:.2f},{:.2f}) yaw={:.2f} gain={:.2f} nats (published frame)\n",
                          t_pub.x(), t_pub.y(), yaw_pub, layout_gain_);
    }
}

void RoomSceneGraph::step_layout_refiner(const rc::RoomConcept::UpdateResult& res)
{
    if (room_concept_->crossing()) return;   // freeze the left room while one of its doors is crossed
    if (not free_space_.has_value() or not res.slam_pose_valid) return;
    resolve_lidar_origin();
    // ── accumulate at the SHADOW SLAM pose, never the SDF pose: the evidence must not depend on the model it judges ──
    Eigen::Affine2f slam = Eigen::Affine2f::Identity();
    slam.translation() = res.slam_pose.head<2>();
    slam.linear() = Eigen::Rotation2Df(res.slam_pose.z()).toRotationMatrix();
    const Eigen::Affine2f pose_pub = T_pub_int_ * slam;
    const auto pts = room_concept_->filter_through_door(res.lidar_scan);
    std::vector<Eigen::Vector2f> ends; ends.reserve(pts.size());
    for (const auto& p : pts) if (p.allFinite()) ends.push_back(pose_pub * p.head<2>());
    free_space_->add_scan(pose_pub * lidar_origin_, ends);

    // ── evaluate, throttled ─────────────────────────────────────────────────────────────────────────────────
    // ★kRefinePeriodMs is a CPU budget (one proposal ~ tens of ms on a 5 cm raster), not a model constant: the
    // criterion is the same at any period; only how soon an edit that pays is noticed changes.
    constexpr std::int64_t kRefinePeriodMs = 5000;
    const std::int64_t now = steady_ms();
    if (now - refine_last_ms_ < kRefinePeriodMs) return;
    refine_last_ms_ = now;
    // Update per-edge outline information on every visit (adding this visit's evidence to memory's prior),
    // but withhold outline edits on a recalled visit because the free-space raster restarts empty at the doorway.
    std::vector<Eigen::Vector2f> surf, fr, fo; std::vector<float> cs, cf;
    free_space_->evidence_cells(surf, fr, &cs, &cf, &fo);
    const auto poly_pub = published_polygon();
    if (poly_pub.size() < 4) return;
    update_outline_information(poly_pub, surf, cs, true);
    if (recalled_visit_) return;
    {   // Record the refiner's exact inputs so a refinement can be replayed offline without re-deriving evidence.
        if (not refine_in_bin_.is_open()) refine_in_bin_.open("tmp/refine_input.bin", std::ios::binary | std::ios::trunc);
        const auto put = [&](const auto& v) { refine_in_bin_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        const auto put_pts = [&](const std::vector<Eigen::Vector2f>& P, const std::vector<float>* c)
        {
            put(static_cast<std::uint32_t>(P.size()));
            for (std::size_t i = 0; i < P.size(); ++i)
            { put(P[i].x()); put(P[i].y()); if (c) put(i < c->size() ? (*c)[i] : 1.f); }
        };
        put(static_cast<std::int64_t>(res.timestamp_ms));
        put_pts(poly_pub, nullptr); put_pts(surf, &cs); put_pts(fr, &cf);
        refine_in_bin_.flush();
        // the free cells' mean beam origins, aligned with `fr`, in a SIDE tape (the main tape's readers stay valid)
        if (not refine_origin_bin_.is_open()) refine_origin_bin_.open("tmp/refine_free_origin.bin", std::ios::binary | std::ios::trunc);
        const auto put_o = [&](const auto& v) { refine_origin_bin_.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        put_o(static_cast<std::int64_t>(res.timestamp_ms)); put_o(static_cast<std::uint32_t>(fo.size()));
        for (const auto& o : fo) { put_o(o.x()); put_o(o.y()); }
        refine_origin_bin_.flush();
    }
    // the room's doorways (published frame): an outline never grows through one (layout_refiner.h, grows_through_doorway)
    std::vector<rc::refine::Doorway> doorways;
    for (const auto& d : room_concept_->door_apertures())
        doorways.push_back({.a = T_pub_int_ * d.a, .b = T_pub_int_ * d.b, .depth = d.half_depth});
    doorways.insert(doorways.end(), unfound_openings_.begin(), unfound_openings_.end());   // a hypothesised doorway is where the room ends too
    auto R = refiner_.propose(poly_pub, surf, fr, cs, cf, doorways, fo, pool_regions_);
    refine_contested_ = R.contested;
    if (not refine_csv_.is_open())
    {
        refine_csv_.open("tmp/layout_refine.csv", std::ios::out | std::ios::trunc);
        refine_csv_.imbue(std::locale::classic());
        refine_csv_ << "ts_ms,surface_cells,free_cells,sigma_m,eps,ell_m,kappa,nll_before,nll_after,edits,verts,contested_cells,slam_vs_sdf_m\n";
    }
    refine_csv_ << res.timestamp_ms << ',' << surf.size() << ',' << fr.size() << ',' << R.sigma << ',' << R.eps << ',' << R.ell
                << ',' << R.kappa << ',' << R.nll_before << ',' << R.nll_after << ',' << R.edits.size() << ',' << R.polygon.size()
                << ',' << R.contested.size() << ',' << room_concept_->slam_disagreement() << '\n';
    refine_csv_.flush();   // one row per evaluation (every few seconds): flush so the file is readable live
    if (R.edits.empty()) { publish_wall_seen_prob(); return; }   // the evidence grew: P(seen) of the walls with it
    for (const auto& e : R.edits)
    {   // extend/notch carry a CELL COUNT (a rectangle, no edge); the others an offset in metres along edge `e.edge`
        const bool area = (e.kind == "extend" or e.kind == "notch");
        const float cell = refiner_.params().cell;   // the refiner's evidence raster
        if (area)
            qInfo().noquote() << QString("[room][refine] %1 rectangle %2 m2: gain %3 nats").arg(QString::fromStdString(e.kind)).arg(e.value * cell * cell, 0, 'f', 3).arg(e.gain, 0, 'f', 1);
        else
            qInfo().noquote() << QString("[room][refine] %1 edge %2 by %3 m: gain %4 nats").arg(QString::fromStdString(e.kind)).arg(e.edge).arg(e.value, 0, 'f', 3).arg(e.gain, 0, 'f', 1);
    }
    // ── upload: the given room (internal frame) and the published polygon, same frame, no re-anchor ─────────
    const Eigen::Affine2f T_int_pub = T_pub_int_.inverse();
    std::vector<Eigen::Vector2f> L; L.reserve(R.polygon.size());
    for (const auto& v : R.polygon) L.push_back(T_int_pub * v);
    room_concept_->refine_given_layout(L);
    auto rn = G_->get_node(dsr_room_id_);
    if (not rn.has_value()) return;
    std::vector<float> px, py;
    for (const auto& v : R.polygon) { px.push_back(v.x()); py.push_back(v.y()); }
    rn->attrs()[delimiting_polygon_x_str.data()] = DSR::Attribute{px, 0, 0};
    rn->attrs()[delimiting_polygon_y_str.data()] = DSR::Attribute{py, 0, 0};
    update_outline_information(R.polygon, surf, cs, false);   // edited edges lose their prior (outline_information.h)
    G_->add_or_modify_attrib_local<delimiting_polygon_cov_att>(rn.value(), polygon_cov_attr(R.polygon, T_pub_int_));
    if (const auto info = polygon_info_attr(R.polygon, T_pub_int_); not info.empty())
        G_->add_or_modify_attrib_local<delimiting_polygon_info_att>(rn.value(), info);
    if (G_->update_node(rn.value()))
    {
        fs_published_ = R.polygon; published_polygon_verts_ = R.polygon.size();
        save_learnt_layout(R.polygon, "refined");
        sync_walls_to_polygon(R.polygon);   // rule 1: the walls (and the doors on them) follow the refined outline
        publish_wall_seen_prob();
    }
}
}  // namespace rc
