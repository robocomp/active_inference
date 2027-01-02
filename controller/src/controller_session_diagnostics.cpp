// controller diagnostics: view updates, protocol/why/selection logging, and focus/wall-fit/approach/overlay CSVs.
#include "controller_session.h"
#include "controller_session_internal.h"
#include "focus_log.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include "controller_stage_timer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <print>

using namespace rc::session_detail;

// Standpoint audit (standpoint_audit.jsonl): written unconditionally (unlike deduped console logs)
// with wire, repaired, and robot poses side by side. Locale-pinned to classic for tool parsing.
namespace rc::session_detail
{
void audit_standpoint(std::string_view event, std::uint64_t t_ms,
                      const Eigen::Vector2f &wire, const Eigen::Vector2f &tgt,
                      const Eigen::Vector2f &rob, std::string_view branch, std::string_view detail,
                      int target_new, int goal_reached, int arrival_real)
{
    static std::ofstream f;
    static bool ok = false;
    if (not ok)
    {
        f.open("standpoint_audit.jsonl", std::ios::out | std::ios::trunc);
        f.imbue(std::locale::classic());
        ok = f.is_open();
    }
    if (not ok) return;
    f << std::format(R"({{"t_ms":{},"event":"{}","wire_x":{:.3f},"wire_y":{:.3f},)"
                     R"("tgt_x":{:.3f},"tgt_y":{:.3f},"rob_x":{:.3f},"rob_y":{:.3f},)"
                     R"("d_wire":{:.3f},"d_tgt":{:.3f},"repair_m":{:.3f},)"
                     R"("branch":"{}","detail":"{}","target_new":{},"goal_reached":{},"arrival_real":{}}})" "\n",
                     t_ms, event, wire.x(), wire.y(), tgt.x(), tgt.y(), rob.x(), rob.y(),
                     (wire - rob).norm(), (tgt - rob).norm(), (tgt - wire).norm(),
                     branch, detail, target_new, goal_reached, arrival_real);
    f.flush();
}
}   // namespace rc::session_detail
// Records at 5 Hz which branch ended a cycle without sending a base speed command.
void ControllerSession::note_no_command(std::source_location loc)
{
    why_.note_zero_site(rc::why::site_of(loc));   // every call, before the audit's throttle (motion_verdict.h)
    static std::uint64_t last_ms = 0;
    const auto now = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    if (now - last_ms < 200) return;
    last_ms = now;
    const Eigen::Vector2f here = current_target_room_.value_or(Eigen::Vector2f::Zero());
    audit_standpoint("no-command", now, here, here, here, "stopped",
                     std::format("line {}", loc.line()), -1, -1, -1);
}
// Observability only (motion_verdict.h): tracks each door-passage affordance across deletions so a
// withdrawn affordance still shows its last seen state and door-node metrics.
void ControllerSession::observe_door_passage_why(std::uint64_t now_ms)
{
    const auto v = door_passage_.view();
    if (v.door.empty() or not graph_) return;
    std::string door_now;
    if (const auto dn = graph_->get_node(v.door); dn.has_value())
    {
        std::vector<std::string> parts;
        const auto p_pass  = graph_->get_attrib_by_name<door_open_prob_att>(dn.value());
        const auto p_reach = graph_->get_attrib_by_name<door_reach_prob_att>(dn.value());
        const auto phi     = graph_->get_attrib_by_name<door_phi_rad_att>(dn.value());
        const auto w       = graph_->get_attrib_by_name<width_m_att>(dn.value());
        if (p_pass.has_value()) parts.push_back(std::format("P(passable)={:.2f}", p_pass.value()));
        if (phi.has_value() and phi.value() >= 0.f and w.has_value())
        {
            // The along-wall clear span door_concept rates passability on — rc::door::clear_width
            // (door_concept/src/door_passability.h): w·(1 − max(0, cos φ)). Display only.
            const float span = std::max(0.f, w.value() * (1.f - std::max(0.f, std::cos(phi.value()))));
            parts.push_back(std::format("clear span {:.2f} m at phi={:.2f} rad (aperture {:.2f} m)", span, phi.value(), w.value()));
        }
        else if (w.has_value())
            parts.push_back(std::format("aperture {:.2f} m, leaf angle not measured", w.value()));
        if (p_reach.has_value()) parts.push_back(std::format("P(reach)={:.2f}", p_reach.value()));
        for (const auto &p : parts) door_now += (door_now.empty() ? "" : ", ") + p;
    }
    else
        door_now = std::format("door node '{}' is not in the graph", v.door);
    for (const char *kind : {"approach", "open", "cross", "close"})
    {
        const std::string name = "aff_" + v.door + "_" + kind;
        const auto n = graph_->get_node(name);
        if (not n.has_value()) { why_aff_memory_.absent(name, now_ms); continue; }
        // The protocol's two flags (affordance_manager.h decode_protocol_state), as DoorPassage::state_of reads them.
        const bool a = graph_->get_attrib_by_name<active_att>(n.value()).value_or(false);
        const bool p = graph_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(false);
        const char *st = p and not a ? "offered" : p and a ? "executing" : not p and not a ? "completed" : "active-not-pending";
        why_aff_memory_.seen(name, {.state = st,
                                    .outcome = graph_->get_attrib_by_name<aff_outcome_att>(n.value()).value_or(std::string{}),
                                    .precondition = door_now, .t_ms = now_ms});
    }
    if (not door_passage_.active()) return;
    const rc::why::PassageFacts f{.door = v.door, .step = rc::DoorPassage::step_name(v.step), .required = v.required,
                                  .state = v.step_state, .reached_door = v.reached_door, .opened = v.opened,
                                  .clearing = v.clearing, .attempts = v.attempts, .last_outcome = v.last_outcome,
                                  .door_now = door_now, .waiting_on = cross_status_, .offer_bound = v.offer_bound};
    if (auto note = rc::why::passage_note(f, why_aff_memory_, now_ms); note.has_value())
        why_.add(std::move(*note));
}
std::string ControllerSession::why_target_name() const
{
    if (last_target_info_.has_value() and not last_target_info_->node_name.empty()) return last_target_info_->node_name;
    if (manual_target_room_.has_value())
        return std::format("clicked point ({:.2f},{:.2f})", manual_target_room_->x(), manual_target_room_->y());
    return "—";
}
// Records protocol transitions (offers and selector choices) unthrottled, deduplicated per candidate,
// so single-cycle offers are not dropped by log_selection_json's 200 ms rate limit.
void ControllerSession::note_selection_protocol(std::uint64_t t_ms,
                                                const rc::AffordanceManager &affordance_manager)
{
    // ── THE SAME CANDIDATES, AS CONVERSATION ──────────────────────────────────────────────────────
    // A producer speaks by putting a node on offer; that is the only voice it has here. So an offer
    // appearing IS the producer's line, and the selector's choice among the offers is its own.
    // ★THE LINE WORTH HAVING IS THE ONE WHERE THE HIGHEST-SCORING CANDIDATE IS NOT TAKEN. That is
    // never wrong on its own -- JustCompleted is deliberately unclaimable -- but it is invisible in a
    // status readout, and it is what cost an entire competing traversal per pivot step.
    for (const auto &c : affordance_manager.last_candidates())
    {
        auto &last = affordance_last_state_[c.node_name];
        if (c.state == last) continue;                 // this candidate has not moved
        last = c.state;
        if (c.state == "Offered")
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Producer, t_ms,
                          std::format("'{}' on offer, {:.3f} nats", c.node_name, c.gain));
    }
    if (not affordance_manager.last_candidates().empty())
    {
        const auto &cs = affordance_manager.last_candidates();
        const std::string chosen = last_target_info_.has_value() ? last_target_info_->node_name
                                                                 : std::string{};
        if (not chosen.empty() and chosen != affordance_last_target_)
        {
            affordance_last_target_ = chosen;
            // Was anything scored higher and passed over? Say so, and say why.
            const auto *best = &cs.front();
            for (const auto &c : cs) if (c.gain > best->gain) best = &c;
            if (best->node_name != chosen and not best->eligible)
                note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Selector, t_ms,
                    std::format("chose '{}' -- '{}' scored higher ({:.3f}) but is {} and cannot be claimed",
                                chosen, best->node_name, best->gain, best->state));
            else
                note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Selector, t_ms, std::format("chose '{}'", chosen));
        }
    }
}
void ControllerSession::log_selection_json(std::uint64_t t_ms,
                                           const rc::AffordanceManager &affordance_manager,
                                           const std::optional<Eigen::Vector2f> &robot_xy,
                                           const char *stage)
{
    if (not select_json_open_)
    {
        select_json_.open("affordance_select.jsonl", std::ios::out | std::ios::trunc);
        select_json_open_ = select_json_.is_open();
    }
    if (not select_json_open_ or (t_ms - last_select_json_ms_) < 200) return;
    last_select_json_ms_ = t_ms;
    std::string cands;
    for (const auto &c : affordance_manager.last_candidates())
        cands += std::format(R"({}{{"name":"{}","state":"{}","eligible":{},"gain":{:.4f}}})",
                             cands.empty() ? "" : ",", c.node_name, c.state, c.eligible ? 1 : 0, c.gain);

    select_json_ << std::format(
        R"({{"t_ms":{},"stage":"{}","rob_x":{:.3f},"rob_y":{:.3f},"has_target":{},"target":"{}",)"
        R"("tgt_x":{:.3f},"tgt_y":{:.3f},"d_target":{:.3f},"raw_x":{:.3f},"raw_y":{:.3f},)"
        R"("repair_m":{:.3f},"has_plan":{},"reject":"{}","suppressed":"{}","candidates":[{}]}})" "\n",
        t_ms, stage,
        robot_xy ? robot_xy->x() : 0.f, robot_xy ? robot_xy->y() : 0.f,
        last_target_info_.has_value() ? 1 : 0,
        last_target_info_.has_value() ? last_target_info_->node_name : std::string{},
        // ★THE THREE POSES THAT MATTER, TOGETHER. `tgt` is what the controller is driving to, `raw` is
        // what the PRODUCER published, and `repair_m` is how far our own standpoint repair moved it.
        // Without these the log cannot answer "is the refusal about the producer's cell or ours?", which
        // is exactly the question a refusal reading "already at this standpoint" raises when the
        // published cell is 1.55 m away.
        last_target_info_.has_value() ? last_target_info_->room_pos.x() : 0.f,
        last_target_info_.has_value() ? last_target_info_->room_pos.y() : 0.f,
        (last_target_info_.has_value() and robot_xy)
            ? (last_target_info_->room_pos - *robot_xy).norm() : -1.f,
        last_raw_target_pos_ ? last_raw_target_pos_->x() : 0.f,
        last_raw_target_pos_ ? last_raw_target_pos_->y() : 0.f,
        (last_target_info_.has_value() and last_raw_target_pos_)
            ? (last_target_info_->room_pos - *last_raw_target_pos_).norm() : -1.f,
        current_plan_.has_value() ? 1 : 0,
        affordance_manager.last_reject_reason(), suppressed_affordance_, cands);
    select_json_.flush();
}
// See the call site. One row per cycle at 5 Hz: what residual published, and how far the nearest cell of
// it is from the robot — so "the boxes were in the world, and then they were not" becomes readable
// rather than something inferred after a collision.
// See the call site. Fits a single yaw about the robot that best lays the drawn cloud on the room
// polygon, and records it against omega. No ground truth, no second agent, no assumption about which
// stage is late — just the picture, measured.
void ControllerSession::log_cloud_wall_fit(std::uint64_t t_ms,
                                           ControllerObstacleTracker &obstacle_tracker,
                                           const ControllerRobotPose &robot_pose)
{
    if (t_ms < cloud_fit_last_ms_ + 200) return;         // 5 Hz; this searches, so it is not free
    cloud_fit_last_ms_ = t_ms;
    if (room_polygon_.size() < 3) return;
    // Shared room LiDAR buffer (used by overlay, ESDF, obstacles, and blockage detection).
    auto *buf = obstacle_tracker.lidar_buffer();
    if (buf == nullptr) return;
    const auto [cloud] = buf->read_last();
    if (not cloud.has_value()) return;
    const auto &[xs, ys, zs] = cloud.value();
    const std::size_t count = std::min({xs.size(), ys.size(), zs.size()});
    if (count < 50) return;

    // Distance from a point to the room polygon's boundary (nearest edge segment).
    const auto dist_to_wall = [this](const Eigen::Vector2f &p)
    {
        float best = std::numeric_limits<float>::max();
        for (std::size_t i = 0, n = room_polygon_.size(); i < n; ++i)
        {
            const Eigen::Vector2f a = room_polygon_[i], b = room_polygon_[(i + 1) % n];
            const Eigen::Vector2f ab = b - a;
            const float len2 = ab.squaredNorm();
            const float u = len2 > 1e-9f ? std::clamp((p - a).dot(ab) / len2, 0.f, 1.f) : 0.f;
            best = std::min(best, (p - (a + u * ab)).norm());
        }
        return best;
    };

    // Subsample, and keep only returns plausibly ON a wall: a point 2 m from every wall is furniture
    // or a person and would drag the fit toward nothing in particular.
    const Eigen::Vector2f robot = robot_pose.pos.head<2>().cast<float>();
    std::vector<Eigen::Vector2f> pts;
    pts.reserve(400);
    const std::size_t stride = std::max<std::size_t>(1, count / 400);
    for (std::size_t i = 0; i < count; i += stride)
    {
        const Eigen::Vector2f p(xs[i], ys[i]);
        if (dist_to_wall(p) < 0.50f) pts.push_back(p);
    }
    if (not cloud_fit_csv_open_)
    {
        cloud_fit_csv_.open("cloud_wall_fit.csv", std::ios::out | std::ios::trunc);
        cloud_fit_csv_.imbue(std::locale::classic());     // decimal POINT (CLAUDE.md)
        cloud_fit_csv_open_ = true;
        if (cloud_fit_csv_.is_open())
            cloud_fit_csv_
                << "# How far the DRAWN cloud is rotated off the walls, measured directly.\n"
                   "# dtheta_deg = the yaw about the robot that best lays the cloud on the room polygon.\n"
                   "# resid_before/after = mean point-to-wall distance (m) at 0 and at dtheta.\n"
                   "# ★IF resid_after IS NOT MUCH BELOW resid_before, THE FIT MEANS NOTHING and the\n"
                   "#   error is not a rigid rotation — do not read dtheta as an angle in that case.\n"
                   "# n_pts = wall-ish returns used (within 0.5 m of the polygon before rotating).\n"
                   "# dx,dy = the TRANSLATION the fit needed as well, measured at the robot (m).\n"
                   "#   A pure rotation lag would need none. If dx,dy are large the cloud is displaced,\n"
                   "#   not merely turned; if resid_after stays high even so, it is DEFORMED and no\n"
                   "#   rigid transform — hence no single late stage — can be the explanation.\n"
                   "# near_frac = fraction of SAMPLED returns lying within 0.5 m of a wall.\n"
                   "#   ~1 when the cloud is registered; COLLAPSING is the large-excursion signal, and\n"
                   "#   a row with empty fit columns means too few wall points to fit at all — which is\n"
                   "#   itself the measurement, not a gap in it.\n"
                   "# ★ctrl_near WAS HERE and is gone (2026-09-09). It repeated the near-wall fraction\n"
                   "#   for the CONTROL buffer, to answer 'is this only a drawing problem or does the\n"
                   "#   robot\'s own world model swing too'. The display buffer has been removed: both\n"
                   "#   consumers now read ONE buffer, so that column could only echo near_frac by\n"
                   "#   construction. A column that cannot disagree is not evidence — near_frac now\n"
                   "#   answers for the control cloud as well, because it IS the control cloud.\n"
                   "t_ms,omega,dtheta_deg,dx,dy,resid_before,resid_after,n_pts,near_frac\n";
    }

    // Always write the row even when fewer than 30 returns lie near a wall: collapsing near_frac signals a large excursion.
    const float near_frac = static_cast<float>(pts.size())
                          / static_cast<float>(std::max<std::size_t>(1, (count + stride - 1) / stride));
    if (pts.size() < 30)
    {
        if (cloud_fit_csv_open_ and cloud_fit_csv_.is_open())
            cloud_fit_csv_ << std::format("{},{:.4f},,,,{:.4f},,{},{:.3f}\n",
                                          t_ms, room_vel_.omega, -1.f, pts.size(), near_frac);
        return;
    }

    // Nearest point ON the polygon boundary, not just its distance — a rigid fit needs the
    // correspondence, not only the error.
    const auto closest_on_wall = [this](const Eigen::Vector2f &p)
    {
        Eigen::Vector2f best = room_polygon_.front();
        float best_d = std::numeric_limits<float>::max();
        for (std::size_t i = 0, n = room_polygon_.size(); i < n; ++i)
        {
            const Eigen::Vector2f a = room_polygon_[i], b = room_polygon_[(i + 1) % n];
            const Eigen::Vector2f ab = b - a;
            const float len2 = ab.squaredNorm();
            const float u = len2 > 1e-9f ? std::clamp((p - a).dot(ab) / len2, 0.f, 1.f) : 0.f;
            const Eigen::Vector2f q = a + u * ab;
            if (const float d = (p - q).norm(); d < best_d) { best_d = d; best = q; }
        }
        return best;
    };
    const auto residual_of = [&](const std::vector<Eigen::Vector2f> &v)
    {
        double acc = 0.0;
        for (const auto &p : v) acc += dist_to_wall(p);
        return static_cast<float>(acc / static_cast<double>(v.size()));
    };

    // Fit 2D rigid transform (Umeyama ICP against the room polygon) seeded by a full-circle 2-deg coarse scan
    // so rectangular-room local minima ~90 deg apart do not trap refinement.
    float R_tot_seed = 0.f;
    const float before = residual_of(pts);
    std::vector<Eigen::Vector2f> cur = pts;
    {
        float coarse_best = before, coarse_th = 0.f;
        for (int k = -90; k < 90; ++k)                     // +-180 deg at 2 deg
        {
            const float th = static_cast<float>(k) * 2.f * static_cast<float>(M_PI) / 180.f;
            const Eigen::Rotation2Df R(th);
            double acc = 0.0;
            for (const auto &p : pts) acc += dist_to_wall(robot + R * (p - robot));
            if (const float r = static_cast<float>(acc / pts.size()); r < coarse_best)
            { coarse_best = r; coarse_th = th; }
        }
        if (coarse_th != 0.f)
        {
            const Eigen::Rotation2Df R(coarse_th);
            for (auto &p : cur) p = robot + R * (p - robot);
            R_tot_seed = coarse_th;
        }
    }
    Eigen::Rotation2Df R_tot(R_tot_seed);
    Eigen::Vector2f t_tot = robot - Eigen::Rotation2Df(R_tot_seed) * robot;
    for (int iter = 0; iter < 6; ++iter)
    {
        Eigen::Vector2f mu_p = Eigen::Vector2f::Zero(), mu_q = Eigen::Vector2f::Zero();
        std::vector<Eigen::Vector2f> qs;
        qs.reserve(cur.size());
        for (const auto &p : cur) { const auto q = closest_on_wall(p); qs.push_back(q); mu_p += p; mu_q += q; }
        mu_p /= static_cast<float>(cur.size());
        mu_q /= static_cast<float>(cur.size());
        double sxy = 0.0, sxx = 0.0;
        for (std::size_t i = 0; i < cur.size(); ++i)
        {
            const Eigen::Vector2f a = cur[i] - mu_p, b = qs[i] - mu_q;
            sxx += a.x() * b.x() + a.y() * b.y();
            sxy += a.x() * b.y() - a.y() * b.x();
        }
        const float dth = static_cast<float>(std::atan2(sxy, sxx));
        const Eigen::Rotation2Df R(dth);
        const Eigen::Vector2f t = mu_q - R * mu_p;
        for (auto &p : cur) p = R * p + t;
        R_tot = Eigen::Rotation2Df(R_tot.angle() + dth);
        t_tot = R * t_tot + t;
        if (std::abs(dth) < 1e-5f and t.norm() < 1e-4f) break;
    }
    const float best_res = residual_of(cur);
    const float best_dth = R_tot.angle();
    // The translation the fit needed, measured AT THE ROBOT: how far the cloud had to slide, over and
    // above turning, to land on the walls.
    const Eigen::Vector2f slide = (R_tot * robot + t_tot) - robot;

    if (cloud_fit_csv_.is_open())
    {
        cloud_fit_csv_ << std::format("{},{:.4f},{:.3f},{:.4f},{:.4f},{:.4f},{:.4f},{},{:.3f}\n",
                                      t_ms, room_vel_.omega,
                                      best_dth * 180.f / static_cast<float>(M_PI),
                                      slide.x(), slide.y(), before, best_res, pts.size(), near_frac);
        cloud_fit_csv_.flush();
    }
}
void ControllerSession::log_residual_world(std::uint64_t t_ms,
                                           const ControllerObstacleTracker &obstacle_tracker,
                                           const ControllerRobotPose &robot_pose)
{
    if (t_ms < residual_world_last_ms_ + 200) return;   // 5 Hz; the grid updates far slower than we run
    residual_world_last_ms_ = t_ms;

    if (not residual_world_csv_open_)
    {
        residual_world_csv_.open("residual_world.csv", std::ios::out | std::ios::trunc);
        residual_world_csv_.imbue(std::locale::classic());   // decimal POINT regardless of LANG (CLAUDE.md)
        residual_world_csv_open_ = true;
        if (residual_world_csv_.is_open())
            residual_world_csv_
                << "# WHAT THE PLANNER'S WORLD ACTUALLY CONTAINS, 5 Hz. With retina down, residual's\n"
                   "# occupancy grid is the ONLY channel that can put a real obstacle in front of A*.\n"
                   "# n_cells    = cells residual published this cycle (0 = the planner sees empty floor)\n"
                   "# d_near_m   = distance from the ROBOT to the nearest of them (-1 = none at all)\n"
                   "# near_bearing_deg = where it is, in the ROBOT frame (0 = straight ahead)\n"
                   "# n_within_2m = how many sit inside 2 m. A picket fence and a wall differ HERE, not\n"
                   "#   in the total: 65 cells all smaller than the footprint is not an obstacle set.\n"
                   "# n_obst     = the OTHER obstacle channel, for contrast; expect 0 with retina down.\n"
                   "# occ_cells  = cells the grid planner actually rasterised, room mask included, so a\n"
                   "#   residual grid that never reaches the planner shows up as n_cells>0 with occ flat.\n"
                   "t_ms,n_cells,cell_size_m,d_near_m,near_bearing_deg,n_within_2m,n_obst,occ_cells,rx,ry,rtheta\n";
    }
    if (not residual_world_csv_.is_open()) return;

    const Eigen::Vector2f robot = robot_pose.pos.head<2>().cast<float>();
    const auto &cells = obstacle_tracker.residual_cells();
    float d_near = -1.f, bearing = 0.f;
    int within_2m = 0;
    for (const auto &c : cells)
    {
        const float d = (c - robot).norm();
        if (d < 2.f) ++within_2m;
        if (d_near < 0.f or d < d_near)
        {
            d_near = d;
            const Eigen::Vector2f v = c - robot;
            const float b = std::atan2(v.y(), v.x()) - static_cast<float>(robot_pose.theta);
            bearing = std::atan2(std::sin(b), std::cos(b)) * 180.f / static_cast<float>(M_PI);
        }
    }

    residual_world_csv_ << std::format("{},{},{:.3f},{:.3f},{:.1f},{},{},{},{:.3f},{:.3f},{:.3f}\n",
                                       t_ms, cells.size(), obstacle_tracker.residual_cell_size_m(),
                                       d_near, bearing, within_2m,
                                       obstacle_tracker.obstacle_polygons().size(),
                                       grid_planner_.has_world() ? grid_planner_.occupied_cells() : 0L,
                                       robot.x(), robot.y(), static_cast<float>(robot_pose.theta));
    residual_world_csv_.flush();
}
void ControllerSession::log_tracker_diagnostics(std::uint64_t t_ms,
                                             const rc::TrajectoryController::ControlOutput &o,
                                             float commanded_adv, float measured_speed,
                                             float path_kappa, float track_s, float measured_rot,
                                             float pose_xy_std, float pose_theta_std,
                                             const ControllerRobotPose &robot_pose,
                                             const ControllerMotionCommander::OutputRateStats &ors,
                                             float pose_stamp_age)
{
    if (!tracker_csv_open_)
    {
        tracker_csv_.open("tracker_diag.csv", std::ios::out | std::ios::trunc);
        tracker_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
        if (tracker_csv_.is_open())
            tracker_csv_ << "# per-cycle control record.\n"
                         "# ★17 COLUMNS WERE DROPPED 2026-09-09 (ess, ess_K, ess_ratio, lambda_used,\n"
                         "#   lambda_adaptive, cost_range, cost_best, g_goal, g_obs, g_vel, g_smooth, g_lat,\n"
                         "#   g_cbf, n_collisions, explore, p_free, steer_conc, side_asym). They described the\n"
                         "#   MPPI sampler's rollout set; the sampler is gone, and they had been constants\n"
                         "#   since ControlMode became plain on 2026-08-05. A parser that indexes by POSITION\n"
                         "#   will misread every older file against this one — read by column NAME.\n"
                         "# The gate_* columns are the SAFETY GATE, which runs in pd mode only (PLAIN has no\n"
                         "# gate at all: safety is the planner footprint predicate, the band, and\n"
                         "# blockage->replan). In PLAIN they hold their defaults every cycle, and sg_trig is\n"
                         "# structurally 0 — do NOT read a zero here as \"nothing came close\".\n"
                         "#   gate_scale   = fraction of commanded adv it let through (1 = untouched, pd only)\n"
                         "#   gate_horizon = its lookahead this cycle (speed-dependent: v/a_decel + 0.15)\n"
                         "#   gate_min_esdf= worst clearance along the PREDICTED arc; -1 = gate did not run\n"
                         "#   gate_hard_stop = even adv=0 was unsafe, so it rotated away instead (pd only)\n"
                         "# track_s = the TRACKER's OWN arc length (m), route_length - dist_to_goal.\n"
                         "#   DISTINCT from profile.csv's route_s_m, which is RouteFollower::progress() —\n"
                         "#   a different projection with a different search window. They can disagree, and\n"
                         "#   only THIS one drives the control law. -1 = no continuous route.\n"
                         "# path_kappa = SIGNED route curvature at the robot's projection (1/m). Sentinel\n"
                         "#   -999 = no continuous route, which is NOT the same as a straight (kappa=0).\n"
                         "# pd_cross_err_m = the cross-track error THE PD LAW SAW: signed lateral offset of the\n"
                         "#   path in the ROBOT frame (+ = path to the right), from the polyline projection.\n"
                         "#   ★NOT the run JSON's cross_track_rms_m, which the session computes against the\n"
                         "#   SPLINE with the OPPOSITE sign and for both modes. Two different estimators; do\n"
                         "#   not mix them.\n"
                         "#   With path_kappa this is the pair a gain self-tuner needs: under-gain shows\n"
                         "#   as e correlated with kappa, over-gain as e oscillating about zero.\n"
                         "# pose_stamp_age = END-TO-END perception latency in ms: wall clock now minus the\n"
                         "#   VALIDITY STAMP on the room<-robot RT edge, which room_concept sets from the\n"
                         "#   lidar scan that produced the pose. So it spans lidar capture -> room_concept\n"
                         "#   -> DSR -> this read. -1 = the edge carries no stamp history, which is not\n"
                         "#   the same as zero latency. This replaces a residual with a measurement.\n"
                         "# out_* / ice_* = the ACTUATION path, per control cycle (the same numbers the\n"
                         "#   5 s [vel-out] line prints — it is per-cycle, not per-5s, because the stats\n"
                         "#   reset on read and only the PRINT is throttled). ice_ms is the synchronous\n"
                         "#   setSpeedBase RPC to the bridge, a HARD FLOOR on the output period: measured\n"
                         "#   0.2-41.3 ms, so the delivery delay swings ~40 ms cycle to cycle. Variable\n"
                         "#   actuation delay costs more phase margin than fixed delay of the same size.\n"
                         "#   Lagged one control cycle (cached, so reading it cannot steal the window).\n"
                         "# model_dropped = room-frame MODEL points (furniture, room polygon) the ESDF\n"
                         "#   dropped because the lidar already reported an obstacle there. STEADY means\n"
                         "#   model and measurement agree — the normal case, NOT a fault. A sharp CHANGE\n"
                         "#   means they disagree, i.e. the pose moved under the model, so this is a\n"
                         "#   pose-jump detector that does not depend on the (blind) reported sigma.\n"
                         "# pose_x/pose_y/pose_th = the RAW room-frame pose this cycle was computed from,\n"
                         "#   logged so a localisation JUMP can be seen directly rather than inferred from\n"
                         "#   its consequences. A jump is |d(pose)| far larger than the commanded speed can\n"
                         "#   account for over the elapsed time. NOTE the covariance channel cannot show\n"
                         "#   this: a localiser that snaps to a scan match is CONFIDENT about the new pose,\n"
                         "#   so pose_xy_std stays small while the estimate teleports.\n"
                         "# carrot_bear/carrot_dist = the STEERING TARGET both modes chase, AFTER\n"
                         "#   clip_carrot_to_reachable. If this oscillates while cross-track is smooth, the\n"
                         "#   target is moving and neither control law is at fault.\n"
                         "# pose_xy_std / pose_theta_std = the localiser's own covariance, i.e. HOW NOISY\n"
                         "#   THE POSE IS. -1 = the RT edge carried no covariance, so the value is absent,\n"
                         "#   not zero. Lagged by one cycle (~100 ms) against a ~5 Hz localiser.\n"
                         "# bump_push = PD lateral bumper, signed, in [-1,1]: + = pushed RIGHT because\n"
                         "#   something is close on the LEFT. 0 = both sides clear (the term is one-sided,\n"
                         "#   so 0 means no deficit, NOT that the bumper is disabled). gap_l/gap_r are the\n"
                         "#   body-to-obstacle gaps it read; -1 = the bumper did not run.\n"
                         "# meas_rot = SIGNED measured angular rate (rad/s), EMA-smoothed and differenced\n"
                         "#   from the localiser pose (~5 Hz) — so it LAGS. Adequate to identify a plant lag\n"
                         "#   of order 0.2-0.5 s; do not read faster dynamics out of it.\n"
                         "t_ms,cmd_adv,cmd_rot,meas_speed,min_esdf,"
                         "sg_trig,gate_scale,gate_horizon,gate_min_esdf,gate_hard_stop,gate_hard_coll,"
                         "pd_cross_err_m,path_kappa,track_s,meas_rot,bump_push,gap_l,gap_r,pose_xy_std,"
                         "pose_theta_std,carrot_bear,carrot_dist,pose_x,pose_y,pose_th,model_dropped,"
                         "out_ticks,out_period_ms,out_period_max,ice_ms,ice_max,cmd_age_max,fresh_min,"
                         "pose_stamp_age,path_gen\n";
        tracker_csv_open_ = true;
    }
    if (!tracker_csv_.is_open()) return;
    tracker_csv_ << t_ms << ','
              << commanded_adv << ',' << o.rot << ',' << measured_speed << ',' << o.min_esdf << ','
              << (o.safety_guard_triggered ? 1 : 0) << ',' << o.gate_speed_scale << ','
              << o.gate_horizon_s << ',' << o.gate_min_esdf << ','
              << (o.gate_hard_stop ? 1 : 0) << ',' << (o.gate_hard_collision ? 1 : 0) << ','
              << o.cross_track_m << ',' << path_kappa << ',' << track_s << ',' << measured_rot << ','
              << o.pd_bumper_push << ',' << o.pd_gap_left_m << ',' << o.pd_gap_right_m << ','
              << pose_xy_std << ',' << pose_theta_std << ','
              << o.carrot_bearing_rad << ',' << o.carrot_dist_m << ','
              << robot_pose.pos.x() << ',' << robot_pose.pos.y() << ',' << robot_pose.theta << ','
              << o.esdf_model_dropped << ','
              << ors.ticks << ',' << ors.period_mean_ms << ',' << ors.period_max_ms << ','
              << ors.ice_mean_ms << ',' << ors.ice_max_ms << ','
              << ors.cmd_age_max_ms << ',' << ors.scale_min << ','
              << pose_stamp_age << ',' << path_generation_ << '\n';
}
// ── Final-approach black box ─────────────────────────────────────────────────────────────────────
// Records the last metre into an affordance standpoint and the entire terminal rotation (which runs
// ahead of ESDF/footprint safety checks) across target pose, actual stop pose, and swept headings.
void ControllerSession::log_approach_diagnostics(std::uint64_t t_ms,
                                                 const rc::TrajectoryController::ControlOutput &o,
                                                 const ControllerRobotPose &robot_pose,
                                                 const rc::TrajectoryController &path_controller)
{
    if (not last_target_info_.has_value() or not last_target_info_->from_affordance) { approach_active_ = false; return; }
    const auto &tgt = *last_target_info_;

    // The zone: the last metre in, plus the whole rotation regardless of distance. One metre is the
    // reporting window, not a control decision — nothing branches on it.
    const float d_target = (robot_pose.pos - tgt.room_pos).norm();
    const bool in_zone = o.aligning or d_target < 1.0f;
    if (not in_zone)
    {
        if (approach_active_) approach_active_ = false;
        return;
    }

    // Body theta -> the FORWARD heading the planner and the footprint both speak (+X right, +Y forward).
    const float facing_now = std::remainder(robot_pose.theta + static_cast<float>(M_PI_2), 2.f * static_cast<float>(M_PI));
    const float facing_des = tgt.yaw_rad;

    const float clear_now  = grid_planner_.pose_clearance(robot_pose.pos, facing_now);
    const float clear_des  = grid_planner_.pose_clearance(robot_pose.pos, facing_des);
    const bool  free_now   = grid_planner_.pose_free(robot_pose.pos, facing_now);
    const bool  free_des   = grid_planner_.pose_free(robot_pose.pos, facing_des);
    // ★The measurement that did not exist: can it turn where it ACTUALLY IS, not where it was aimed.
    const auto sweep       = grid_planner_.rotation_sweep(robot_pose.pos, facing_now, facing_des);
    // ... and the same question asked at the standpoint itself, which is what the repair should have
    // checked. Comparing the two separates "bad standpoint" from "stopped in a bad place".
    const auto sweep_tgt   = grid_planner_.rotation_sweep(tgt.room_pos, facing_now, facing_des);

    if (not approach_active_)
    {
        approach_active_ = true;
        approach_target_ = tgt.node_name;
        approach_start_ms_ = t_ms;
        approach_min_clear_ = std::numeric_limits<float>::max();
        approach_min_clear_align_ = std::numeric_limits<float>::max();
        // Say it BEFORE the robot commits, once per standpoint. This is the line that predicts the
        // collision instead of describing it: the sweep is evaluated at the standpoint, so it is known
        // as soon as the approach starts, a metre out, while there is still room to do something.
        if (approach_warned_ != tgt.node_name and not sweep_tgt.feasible)
            std::println("[approach] ⚠ '{}' — the standpoint ({:.2f},{:.2f}) is NOT rotatable: turning to "
                         "face {:.0f}° passes through {:.0f}° where the footprint does NOT fit "
                         "(tightest body clearance {:.3f} m). The terminal rotation runs with NO obstacle "
                         "check, so this is where a wall gets hit.",
                         tgt.node_name, tgt.room_pos.x(), tgt.room_pos.y(),
                         facing_des * 180.f / static_cast<float>(M_PI),
                         sweep_tgt.worst_heading_rad * 180.f / static_cast<float>(M_PI),
                         sweep_tgt.min_clearance_m);
        approach_warned_ = tgt.node_name;
    }
    approach_min_clear_ = std::min(approach_min_clear_, clear_now);
    if (o.aligning) approach_min_clear_align_ = std::min(approach_min_clear_align_, clear_now);

    if (not approach_csv_open_)
    {
        approach_csv_.open("approach_diag.csv", std::ios::out | std::ios::trunc);
        approach_csv_.imbue(std::locale::classic());   // decimal POINT regardless of LANG (see CLAUDE.md)
        approach_csv_open_ = approach_csv_.is_open();
        // Register for archiving only on open so runs that never write approach_diag.csv do not archive a prior run's file.
        if (approach_csv_open_) mission_.archive_on_stop("approach_diag.csv");
        if (approach_csv_open_)
            approach_csv_
                << "# FINAL APPROACH to an affordance standpoint. One row per cycle inside 1 m, plus every\n"
                   "# cycle of the terminal rotation (which has NO obstacle check of its own).\n"
                   "# phase        = approach | ALIGN (rotating in place) | reached\n"
                   "# d_target_m   = robot to the STANDPOINT.  d_arrival_m = the EUCLIDEAN distance to the\n"
                   "#                arrival point that the arrival test COMPARED against goal_thr, captured at\n"
                   "#                the test itself. It used to be read back out of dist_to_goal, which the PLAIN\n"
                   "#                tracker overwrites with REMAINING ARC LENGTH on every not-arrived cycle — so\n"
                   "#                the column silently changed meaning between approach and reached rows, and a\n"
                   "#                whole day of reading it against goal_thr compared two different quantities.\n"
                   "# arr_ran      = the goal check was REACHED this cycle (0 = compute() early-returned before it,\n"
                   "#                so end_arr/goal_thr describe a test that never ran). arr_end_on = endpoint_arrival_\n"
                   "#                AS SEEN BY THE TEST; if it disagrees with end_arr (polled after compute) the\n"
                   "#                flag moved during the cycle. arr_passed/arr_recede = the two non-proximity\n"
                   "#                arrival routes. d_arrival_m < goal_thr with arr_ran=1 and goal_reached=0 is a\n"
                   "#                CONTRADICTION — that is the thing to chase.\n"
                   "# clear_now/des_m = footprint slack at the CURRENT / DESIRED heading, at the robot's\n"
                   "#                actual pose. free_now/des = the same as the planner's yes/no predicate.\n"
                   "# sweep_min_m / sweep_ok = tightest slack over the headings the rotation passes through,\n"
                   "#                at the robot's ACTUAL pose. sweep_ok=0 means it cannot turn here.\n"
                   "# tgt_sweep_min_m / tgt_sweep_ok = the same asked at the STANDPOINT. tgt_sweep_ok=0 and\n"
                   "#                sweep_ok=0 => bad standpoint; tgt_sweep_ok=1 and sweep_ok=0 => it\n"
                   "#                stopped somewhere worse than where it was sent.\n"
                   "# min_esdf_m   = the LIVE field (residual + dynamic obstacles), which the model layers\n"
                   "#                above do not include. A gap between it and clear_now is a moving thing.\n"
                   "#                ★nan DURING ALIGN, AND THAT IS THE POINT: the align branch returns\n"
                   "#                before out.min_esdf is ever assigned, so the controller does not even\n"
                   "#                SAMPLE the field while turning. A 0 here would read as 'no clearance';\n"
                   "#                nan says 'not measured'. clear_now_m is the model-side answer instead.\n"
                   "# raw_tgt_x/y  = the standpoint AS PUBLISHED by the producer; tgt_x/y is what the\n"
                   "#                controller is actually driving to, and fix_held = 1 when a standpoint\n"
                   "#                repair is in force — so the two differ BY OUR DOING.\n"
                   "#                ★'Who moved the target' used to require aligning this file against\n"
                   "#                room_concept's log on one wall clock, and the answer changed the whole\n"
                   "#                diagnosis. It is a local question now: raw moving = producer, tgt\n"
                   "#                moving while raw stands still = us.\n"
                   "#                ⚠These three lines were first written INTO the column row itself,\n"
                   "# end_arr/goal_thr = whether the follower's ARRIVAL TEST IS RUNNING AT ALL, and the\n"
                   "#                radius it uses. end_arr=0 ⇒ every arrival is skipped: the robot\n"
                   "#                drives past its goal and keeps going, which from outside looks like\n"
                   "#                a tracking or planning fault and is neither.\n"
                   "#                ⚠⚠AND I SPLIT THE HEADER A SECOND TIME ADDING THESE, in the very\n"
                   "#                commit whose message said every legend line belongs above the column\n"
                   "#                row. The column row is ONE logical line assembled from adjacent\n"
                   "#                string literals; inserting a literal between them splices text into\n"
                   "#                the middle of it. Append legend lines HERE, never below.\n"
                   "#                which split the header across two lines and made the file unreadable\n"
                   "#                by its own header. Every legend line belongs above the column row.\n"
                   "t_ms,target,phase,tgt_x,tgt_y,tgt_facing_deg,rob_x,rob_y,rob_facing_deg,"
                   "d_target_m,d_arrival_m,yaw_err_deg,cmd_adv,cmd_rot,"
                   "clear_now_m,clear_des_m,free_now,free_des,sweep_min_m,sweep_ok,sweep_worst_deg,"
                   "tgt_sweep_min_m,tgt_sweep_ok,min_esdf_m,goal_reached,raw_tgt_x,raw_tgt_y,fix_held,"
                   "end_arr,goal_thr,arr_ran,arr_end_on,arr_passed,arr_recede\n";
    }
    if (not approach_csv_open_) return;

    constexpr float kDeg = 180.f / static_cast<float>(M_PI);
    approach_csv_ << t_ms << ',' << tgt.node_name << ','
                  << (o.goal_reached ? "reached" : (o.aligning ? "ALIGN" : "approach")) << ','
                  << tgt.room_pos.x() << ',' << tgt.room_pos.y() << ',' << facing_des * kDeg << ','
                  << robot_pose.pos.x() << ',' << robot_pose.pos.y() << ',' << facing_now * kDeg << ','
                  << d_target << ',' << o.dist_to_arrival_pt << ','
                  << (o.goal_yaw_err_rad.has_value() ? *o.goal_yaw_err_rad * kDeg : 0.f) << ','
                  << o.adv << ',' << o.rot << ','
                  << clear_now << ',' << clear_des << ',' << (free_now ? 1 : 0) << ',' << (free_des ? 1 : 0) << ','
                  << sweep.min_clearance_m << ',' << (sweep.feasible ? 1 : 0) << ','
                  << sweep.worst_heading_rad * kDeg << ','
                  << sweep_tgt.min_clearance_m << ',' << (sweep_tgt.feasible ? 1 : 0) << ','
                  << (o.aligning ? std::numeric_limits<float>::quiet_NaN() : o.min_esdf) << ','
                  << (o.goal_reached ? 1 : 0) << ','
                  // The producer's own standpoint, before any repair of ours, and whether a repair is
                  // in force. Attribution of every target move, without a second agent's clock.
                  << (last_raw_target_pos_ ? last_raw_target_pos_->x()
                                           : std::numeric_limits<float>::quiet_NaN()) << ','
                  << (last_raw_target_pos_ ? last_raw_target_pos_->y()
                                           : std::numeric_limits<float>::quiet_NaN()) << ','
                  << 0 << ','
                  << (path_controller.endpoint_arrival() ? 1 : 0) << ','
                  << path_controller.goal_threshold() << ','
                  << (o.arrival_test_ran ? 1 : 0) << ',' << (o.arrival_endpoint_on ? 1 : 0) << ','
                  << (o.arrival_passed_pt ? 1 : 0) << ',' << (o.arrival_by_recession ? 1 : 0) << '\n';

    // On arrival, one console line that says how it actually went — the three quantities you would
    // otherwise reconstruct from the CSV by hand every time.
    if (o.goal_reached)
    {
        std::println("[approach] '{}' reached in {:.1f} s — stopped {:.3f} m from the standpoint, "
                     "yaw err {:.1f}°, tightest body clearance {:.3f} m (during rotation {:.3f} m), "
                     "live min_esdf {}{}",
                     tgt.node_name, static_cast<float>(t_ms - approach_start_ms_) * 1e-3f,
                     d_target, o.goal_yaw_err_rad.has_value() ? *o.goal_yaw_err_rad * kDeg : 0.f,
                     approach_min_clear_ == std::numeric_limits<float>::max() ? 0.f : approach_min_clear_,
                     approach_min_clear_align_ == std::numeric_limits<float>::max()
                         ? 0.f : approach_min_clear_align_,
                     o.aligning ? std::string("not sampled while aligning")
                                : std::format("{:.3f} m", o.min_esdf),
                     sweep.feasible ? "" : "  ⚠ROTATED THROUGH AN INFEASIBLE HEADING");
        approach_csv_.flush();
        approach_active_ = false;
    }
}
// Temporary monitor comparing corrected vs legacy footprint orientation (whole-map census once, then
// per-cycle disagreements at robot and target poses). Delete with GridPlanner::pose_free_legacy.
void ControllerSession::monitor_footprint_orientation(const ControllerPlanningStep &step,
                                                      std::uint64_t timestamp_ms)
{
    if (not census_logged_ and grid_planner_.width() > 0 and grid_planner_.occupied_cells() > 0)
    {
        census_logged_ = true;
        const auto c = grid_planner_.orientation_census();
        std::println("[footprint] YAW CORRECTION census over the live map: {} (cell,heading) states, "
                     "{} free — unchanged in TOTAL, as it must be (a quarter turn is 2 of 8 buckets, so "
                     "the two rasterisations cover the same placements). {} of them ({:.1f}% of the free "
                     "C-space) CHANGED HANDS: that many headings the body may no longer hold where it "
                     "stands, and as many it now may. Expect corridors that close and standpoints that "
                     "stop reporting BOXED IN — not less room overall.{}",
                     c.states, c.free_now, c.lost,
                     c.free_legacy > 0 ? 100.0 * c.lost / c.free_legacy : 0.0,
                     c.lost == 0 ? "   ⚠ZERO — the correction did not land." : "");
    }

    // The robot's own pose, at the heading it is actually holding (body theta -> yaw).
    const float robot_yaw = step.robot_pose.theta + static_cast<float>(M_PI_2);
    ++yawfix_cycles_;
    const bool r_now = grid_planner_.pose_free(step.robot_pose.pos, robot_yaw);
    const bool r_was = grid_planner_.pose_free_legacy(step.robot_pose.pos, robot_yaw);
    yawfix_robot_now_blocked_ += (r_was and not r_now);
    yawfix_robot_now_free_ += (r_now and not r_was);
    const bool t_now = grid_planner_.pose_free(step.target.room_pos, step.target.yaw_rad);
    const bool t_was = grid_planner_.pose_free_legacy(step.target.room_pos, step.target.yaw_rad);
    yawfix_target_now_blocked_ += (t_was and not t_now);
    yawfix_target_now_free_ += (t_now and not t_was);

    // Report only when the two rasterisations DISAGREED about something the robot cared about. Steady
    // state should look steady: on an open floor they agree every cycle and this stays silent.
    const long disagreements = yawfix_robot_now_blocked_ + yawfix_robot_now_free_
                             + yawfix_target_now_blocked_ + yawfix_target_now_free_;
    if (disagreements > 0 and timestamp_ms - yawfix_log_ms_ >= 10000)
    {
        yawfix_log_ms_ = timestamp_ms;
        std::println("[footprint] yaw-correction monitor, {} cycles: at the ROBOT's own pose the "
                     "corrected body was refused {}x where the old one passed (and freed {}x); at the "
                     "TARGET, refused {}x / freed {}x. A 'refused at the robot' is the interesting one — "
                     "it means the body was already somewhere the old rasterisation thought was fine.",
                     yawfix_cycles_, yawfix_robot_now_blocked_, yawfix_robot_now_free_,
                     yawfix_target_now_blocked_, yawfix_target_now_free_);
    }
}
// See the header. One get_node plus three attribute reads per cycle, all mutex-guarded; the display
// decides whether the values are actually drawn, because only it knows whether our own higher-rate feed
// has spoken since the last cycle.
void ControllerSession::feed_external_velocity_trace(const ControllerWorldModel &world_model,
                                                    ControllerDisplay &display,
                                                    std::uint64_t timestamp_ms)
{
    float ref_adv = 0.f, ref_rot = 0.f, meas_adv = 0.f, meas_rot = 0.f;
    bool fresh = false;
    if (graph_)
        if (const auto rid = world_model.graph_state().robot_id; rid != 0)
            if (const auto robot_node = graph_->get_node(rid); robot_node.has_value())
            {
                ref_adv = graph_->get_attrib_by_name<robot_ref_adv_speed_att>(*robot_node).value_or(0.f);
                ref_rot = graph_->get_attrib_by_name<robot_ref_rot_speed_att>(*robot_node).value_or(0.f);
                // Read measured base speed (robot_current_*) as well, since robot_ref_* is only written by this agent.
                meas_adv = graph_->get_attrib_by_name<robot_current_advance_speed_att>(*robot_node).value_or(0.f);
                meas_rot = graph_->get_attrib_by_name<robot_current_angular_speed_att>(*robot_node).value_or(0.f);
                // Staleness against WHEN THE REFERENCE WAS WRITTEN, not against whether it is non-zero:
                // a commander holding still writes a legitimate 0, and that must not read as nobody driving.
                if (const auto ts = graph_->get_attrib_by_name<robot_ref_speed_timestamp_att>(*robot_node);
                    ts.has_value() and timestamp_ms >= *ts)
                    fresh = timestamp_ms - *ts <= kRefSpeedStaleMs;
            }
    display.update_velocity_trace_external(ref_adv, ref_rot, fresh, meas_adv, meas_rot);
}
namespace
{
const char *compare_symbol(rc::affordance::CompareOp op)
{
    using CO = rc::affordance::CompareOp;
    switch (op) { case CO::LE: return "<="; case CO::EQ: return "=="; case CO::NE: return "!="; default: return ">="; }
}
}   // namespace
// ── THE AFFORDANCE PROGRAM, AS DATA ──────────────────────────────────────────────────────────────
// Built fresh each cycle from state that already exists — nothing here drives anything, and nothing
// here is allowed to. In particular the contract is read into a DISPLAY-ONLY copy: active_contract_ is
// still resolved exactly where it always was (on arrival, in execute_plan), because moving that would
// change when a policy takes effect. The panel just wants to show the program BEFORE it starts, so it
// reads the same node itself.
// Append one protocol line, bounded. Deduplicated on the text itself: the caller runs every cycle
// and most cycles say nothing new, so a transcript that recorded them all would bury the transitions
// it exists to show.
void ControllerSession::note_protocol(rc::AffordanceExecution::ProtocolLine::Side side,
                                      std::uint64_t t_ms, std::string text)
{
    if (text.empty()) return;
    // Deduplicate per speaker side so alternating speakers still deduplicate.
    auto &last_for_side = protocol_last_by_side_[static_cast<int>(side)];
    if (last_for_side == text) return;
    last_for_side = text;
    // ★ALSO TO DISK. A transcript that exists only behind a window dies with the window, and these
    // exchanges are seconds long -- by the time anyone opens the panel the interesting part is over.
    // It is also the only way to read the conversation when the panel says nothing, which is exactly
    // the case that needs explaining.
    if (not protocol_log_open_)
    {
        protocol_log_.open("affordance_protocol.log", std::ios::out | std::ios::trunc);
        protocol_log_open_ = protocol_log_.is_open();
    }
    if (protocol_log_open_)
    {
        using Side = rc::AffordanceExecution::ProtocolLine::Side;
        protocol_log_ << std::format("{} {:<9} {}\n", t_ms,
            side == Side::Producer ? "producer" : side == Side::Consumer ? "consumer" : "selector",
            text);
        protocol_log_.flush();
    }
    affordance_transcript_.push_back({t_ms, side, std::move(text)});
    // ★BOUNDED. This lives for the life of the agent; an unbounded vector behind a GUI is a leak that
    // only shows after an hour of driving. 200 lines is several minutes of a busy exchange.
    if (affordance_transcript_.size() > 200)
        affordance_transcript_.erase(affordance_transcript_.begin(),
                                     affordance_transcript_.begin() + 100);
}
void ControllerSession::update_affordance_view(const ControllerRobotPose &robot_pose,
                                               const rc::TrajectoryController::ControlOutput &o,
                                               bool output_enabled, float align_tol_rad,
                                               std::uint64_t now_ms)
{
    using Step = rc::AffordanceStepView;
    using S = rc::AffordanceStepView::State;
    rc::AffordanceExecution v;
    v.recent = affordance_recent_;
    v.transcript = affordance_transcript_;

    const bool on_affordance = last_target_info_.has_value() and last_target_info_->from_affordance;
    if (not on_affordance)
    {
        // Retire the live run into `recent` once, then keep showing the last steps: a window opened
        // after the fact must still say what happened.
        if (affordance_view_.active and not affordance_view_.affordance.empty())
        {
            affordance_recent_.insert(affordance_recent_.begin(),
                std::format("{} {:.1f}s {}", affordance_view_.affordance, affordance_view_.elapsed_s,
                            lockon_.locked() ? "locked" : lockon_.phase() == rc::LockOn::Phase::GiveUp
                                                            ? "gave up" : "reached"));
            if (affordance_recent_.size() > 4) affordance_recent_.resize(4);
        }
        affordance_view_.active = false;
        orient_overlay_visible_ = false;   // nothing is turning; do not leave a bearing on the map
        affordance_view_.recent = affordance_recent_;
        affordance_view_.transcript = affordance_transcript_;
        return;
    }

    // Key on (node_name, epoch) so a re-offered claim on the same node resets the timer and logs a fresh claim.
    if (affordance_view_.affordance != last_target_info_->node_name
        or affordance_epoch_ != last_target_info_->epoch)
    {
        affordance_epoch_ = last_target_info_->epoch;
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, now_ms,
                      std::format("claimed '{}' (proposal {})", last_target_info_->node_name,
                                  last_target_info_->epoch));
        affordance_started_ms_ = now_ms;
        affordance_step_since_ms_ = now_ms;
        affordance_prev_step_.clear();
        affordance_nav_total_m_ = std::max(0.05f, o.dist_to_goal);   // the distance this run began with
        // The contract is already resolved — build_planning_step does it when the target is selected,
        // because the policy decides real behaviour now and not just what this window draws.
    }

    orient_overlay_visible_ = false;   // re-armed below only while an Orient is the running policy
    v.active = true;
    v.affordance = last_target_info_->node_name;
    v.contract_known = target_contract_known_;
    v.policy = std::string(rc::affordance::to_string(target_contract_.policy));
    v.elapsed_s = static_cast<float>(now_ms - affordance_started_ms_) * 1e-3f;
    if (graph_ and last_target_info_->parent_node_id != 0)
        if (const auto pn = graph_->get_node_info(last_target_info_->parent_node_id); pn.has_value())
            v.object = pn->name();

    // ★THE FEEDBACK NODE, RESOLVED THE WAY THE CONTRACT SAYS — not taken from feedback_node_id_.
    // That member is only set at ARRIVAL (execute_plan), so gating the clause rows on it meant they
    // could not populate during the approach at all, and worse: it is not cleared between affordances,
    // so a leftover value would have shown this affordance's clauses evaluated against the PREVIOUS
    // object's node. read_contract already defaults feedback_node_id to the affordance's parent, which
    // is the same rule the executor applies — so applying it here needs no new convention.
    const std::uint64_t fb = target_contract_.feedback_node_id != 0 ? target_contract_.feedback_node_id
                                                                  : last_target_info_->parent_node_id;

    const bool servo = target_contract_.policy == rc::affordance::Policy::Servo;
    const bool orient = target_contract_.policy == rc::affordance::Policy::Orient;
    // The timeout clock only means anything once the servo loop owns it.
    if (servo and lockon_.active()) v.timeout_s = target_contract_.timeout_ms * 1e-3f;

    // The one reason that is worth saying on EVERY row it applies to: a command computed and discarded.
    // This is the failure that looks like every other failure from the outside.
    const bool cmd_nonzero = std::abs(o.adv) > 1e-3f or std::abs(o.rot) > 1e-3f;
    const std::string disarmed = (not output_enabled and cmd_nonzero)
        ? std::format("BASE OUTPUT DISARMED — commanding {:.2f} m/s, {:.2f} rad/s, all discarded",
                      o.adv, -o.rot)
        : std::string{};

    const bool navigating = not o.aligning and not o.goal_reached and not lockon_.active();
    const bool aligning = o.aligning;

    // 1. CLAIM — by the time anything else runs, this is behind us.
    // The yaw is only worth showing when something ACTS on it. A Reach carries a yaw in the target
    // struct like every other target does, but nothing consumes it — printing "facing 156 deg" for a
    // room waypoint states a requirement that does not exist.
    // ── AN ORIENT IS A DIFFERENT PROGRAM, NOT A REACH WITH HOLES IN IT ────────────────────────────
    // The pipeline below is a Reach: claim, navigate, align, arrive. An Orient never navigates and has
    // no standpoint, so rendering it there produced a chart that was mostly Skipped boxes and said
    // almost nothing about what the affordance actually does. The steps a program shows should come
    // from the CONTRACT, since that is where the producer wrote down what it wants done.
    //
    // What an Orient actually is: turn to a bearing, at a rate the producer may have named, and hold
    // there long enough to count. The completion is the arrival at the bearing when there is no
    // predicate -- which is exactly the case the calibration pivot uses, and the case that once
    // completed on cycle one having turned nothing.
    if (orient)
    {
        // yaw_rad is the forward heading; convert to body angle theta = yaw - pi/2 (goal_adapter.h).
        const float target_yaw = rc::policy::facing_yaw_to_theta(last_target_info_->yaw_rad);
        const float yaw_err = std::atan2(std::sin(target_yaw - robot_pose.theta),
                                         std::cos(target_yaw - robot_pose.theta));
        constexpr float kAligned = 0.05f;                  // the executor's own band
        const bool aligned = std::abs(yaw_err) < kAligned;
        orient_overlay_yaw_ = target_yaw;
        orient_overlay_visible_ = true;

        v.steps.push_back({.label = "claim affordance", .kind = Step::Kind::Pipeline,
                           .state = S::Done, .progress = -1.f,
                           .detail = std::format("rotate in place to {:.0f} deg",
                                                 target_yaw * 180.f / static_cast<float>(M_PI))});

        {
            // The rate is the producer's if it named one, ours otherwise -- and which of those it is
            // matters, because a manoeuvre capped by a servo tuning it was never meant for is the
            // defect this field was added to fix.
            const float asked = target_contract_.max_yaw_rate;
            const float cap   = asked > 0.f ? asked
                                            : (params_ ? params_->lockon_max_yaw_rps : 0.12f);
            Step st{.label = "turn to bearing", .kind = Step::Kind::Pipeline};
            st.state = aligned ? S::Done : S::Active;
            // Fraction of the way there, from wherever the turn started.
            st.progress = orient_start_err_rad_ > 1e-3f
                        ? std::clamp(1.f - std::abs(yaw_err) / orient_start_err_rad_, 0.f, 1.f) : -1.f;
            st.detail = std::format("{:+.0f} deg to go, {:.2f} rad/s cap ({})",
                                    yaw_err * 180.f / static_cast<float>(M_PI), cap,
                                    asked > 0.f ? "producer's rate" : "our servo cap");
            v.steps.push_back(std::move(st));
        }

        {
            Step st{.label = "hold aligned", .kind = Step::Kind::Stable};
            const int need = std::max(1, target_contract_.stable_n);
            st.state = not aligned ? S::Pending
                     : orient_stable_ >= need ? S::Done : S::Active;
            st.progress = std::clamp(static_cast<float>(orient_stable_) / static_cast<float>(need),
                                     0.f, 1.f);
            st.detail = std::format("{}/{} cycles inside {:.0f} deg", orient_stable_, need,
                                    kAligned * 180.f / static_cast<float>(M_PI));
            v.steps.push_back(std::move(st));
        }

        {
            // ★NAMED, because an Orient with NO predicate is the case that silently completed on the
            // first cycle standing still. A chart that does not say which rule is deciding cannot show
            // the difference between "arrived" and "never had to".
            Step st{.label = target_contract_.goal.empty() ? "complete: the bearing IS the goal"
                                                           : "complete: predicate holds",
                    .kind = Step::Kind::Terminal};
            st.state = S::Pending;
            st.detail = target_contract_.goal.empty()
                      ? "no completion predicate — arriving at the bearing completes it"
                      : std::format("{} clause(s) on the feedback node", target_contract_.goal.size());
            v.steps.push_back(std::move(st));
        }

        v.transcript = affordance_transcript_;
        affordance_view_ = v;
        return;
    }

    v.steps.push_back({.label = "claim affordance", .state = S::Done, .progress = -1.f,
                       .detail = wants_final_facing(*last_target_info_)
                           ? std::format("({:.2f},{:.2f}) facing {:.0f} deg",
                                         last_target_info_->room_pos.x(), last_target_info_->room_pos.y(),
                                         last_target_info_->yaw_rad * 180.f / static_cast<float>(M_PI))
                           : std::format("({:.2f},{:.2f}) — orientation not used",
                                         last_target_info_->room_pos.x(), last_target_info_->room_pos.y())});

    // 2. NAVIGATE — skipped by Orient, which is a rotation in place and has no (x,y) target at all.
    {
        Step s{.label = "navigate to standpoint"};
        if (orient) { s.state = S::Skipped; s.detail = "orient policy — no standpoint"; }
        else
        {
            const float remaining = o.dist_to_goal;
            s.state = navigating ? S::Active : S::Done;
            s.progress = std::clamp(1.f - remaining / affordance_nav_total_m_, 0.f, 1.f);
            s.detail = std::format("{:.2f} m to go of {:.2f}", remaining, affordance_nav_total_m_);
            if (navigating and not disarmed.empty()) s.blocked_why = disarmed;
        }
        v.steps.push_back(std::move(s));
    }

    // 3. ALIGN — and this is where the rotation the controller performs WITHOUT ANY OBSTACLE CHECK
    // becomes visible. rotation_sweep asks the question the arrival path never asks: is there room to
    // turn HERE, at the pose the robot actually stopped in, through every heading on the way.
    {
        Step s{.label = "align to facing yaw"};
        const float tol = align_tol_rad;
        const float err = o.goal_yaw_err_rad.value_or(0.f);
        // ★SKIPPED, NOT PENDING, when the executor is configured never to run it. want_facing in
        // ensure_current_plan is `from_affordance and goal_facing_yaw_enabled`, so with
        // GoalFacingYawEnabled=false the controller is handed no facing yaw and NEVER aligns. Showing
        // that as a pending step reads as "stuck here", which is the opposite of the truth.
        // Same rule the executor uses — wants_final_facing() — not a third copy of it. The reason is
        // worth distinguishing: "this policy has no final orientation" is a property of the affordance,
        // while the kill switch being off is a property of the run.
        const bool facing_enabled = wants_final_facing(*last_target_info_);
        if (not facing_enabled)
        {
            s.state = S::Skipped;
            const bool killed = params_ != nullptr and not params_->goal_facing_yaw_enabled;
            s.detail = killed
                ? "GoalFacingYawEnabled=false — disabled for this run"
                : std::format("policy '{}' has no final orientation", v.policy);
            v.steps.push_back(std::move(s));
        }
        else
        {
            s.state = aligning ? S::Active : (o.goal_reached or lockon_.active()) ? S::Done : S::Pending;
            if (o.goal_yaw_err_rad.has_value())
            {
                s.progress = std::clamp(1.f - std::abs(err) / std::max(1e-3f, std::abs(err) + tol), 0.f, 1.f);
                s.detail = std::format("yaw err {:.1f} deg (tol {:.1f})",
                                       err * 180.f / static_cast<float>(M_PI),
                                       tol * 180.f / static_cast<float>(M_PI));
            }
            if (aligning)
            {
                if (not disarmed.empty()) s.blocked_why = disarmed;
                else
                {
                    const float facing_now = std::remainder(robot_pose.theta + static_cast<float>(M_PI_2),
                                                            2.f * static_cast<float>(M_PI));
                    const auto sweep = grid_planner_.rotation_sweep(robot_pose.pos, facing_now,
                                                                    last_target_info_->yaw_rad);
                    if (not sweep.feasible)
                        s.blocked_why = std::format("NO ROOM TO TURN HERE — footprint does not fit at "
                                                    "{:.0f} deg on the way (tightest {:.3f} m). The terminal "
                                                    "rotation runs with no obstacle check.",
                                                    sweep.worst_heading_rad * 180.f / static_cast<float>(M_PI),
                                                    sweep.min_clearance_m);
                }
            }
            v.steps.push_back(std::move(s));
        }
    }

    // 4. SERVO — the contract's micro-search, only under a Servo policy.
    if (servo)
    {
        Step s{.label = "servo lock-on", .kind = Step::Kind::ServoLoop};
        const auto ph = lockon_.phase();
        v.phase = ph == rc::LockOn::Phase::Settle ? "settle" : ph == rc::LockOn::Phase::Step ? "step"
                : ph == rc::LockOn::Phase::Locked ? "locked" : ph == rc::LockOn::Phase::GiveUp ? "gave up"
                                                             : "idle";
        s.state = lockon_.locked() ? S::Done
                : ph == rc::LockOn::Phase::GiveUp ? S::Failed
                : lockon_.active() ? S::Active : S::Pending;
        if (fb != 0 and lockon_.active())
        {
            const auto r = read_servo_reading(fb);
            s.detail = std::format("err_x {:+.3f}  scalar {:.3f} -> {:.3f}{}",
                                   r.err_x, r.scalar, target_contract_.scalar_target,
                                   r.valid ? "" : "   [feedback INVALID — dithering to reacquire]");
            if (not disarmed.empty()) s.blocked_why = disarmed;
        }
        else if (s.state == S::Pending)
            s.detail = "waiting for arrival";
        v.steps.push_back(std::move(s));
    }
    else
        v.phase = o.goal_reached ? "reached" : aligning ? "aligning" : "driving";

    // 5. THE COMPLETION CLAUSES — one row each, straight from the contract, because they are per
    // affordance and a hardcoded list would describe a different program.
    if (target_contract_known_ and fb != 0)
    {
        for (const auto &c : target_contract_.goal)
        {
            Step s{.label = std::format("{} {} {:.3f}", c.attr, compare_symbol(c.op), c.value),
                   .kind = Step::Kind::Clause};
            const auto now = feedback_scalar(fb, c.attr);
            if (now.has_value())
            {
                const bool holds = rc::affordance::clause_ok(*now, c.op, c.value);
                s.state = holds ? S::Done : S::Active;
                s.detail = std::format("now {:.3f}{}", *now, holds ? "  OK" : "");
            }
            else
            {
                s.state = S::Pending;
                s.blocked_why = std::format("'{}' is not published on the feedback node", c.attr);
            }
            v.steps.push_back(std::move(s));
        }
        // The stability requirement is a step of its own: a predicate that keeps flickering true is not
        // the same as one that HOLDS, and without this row the difference is invisible.
        if (not target_contract_.goal.empty())
        {
            Step s{.label = "hold stable", .kind = Step::Kind::Stable};
            s.state = lockon_.locked() ? S::Done : lockon_.active() ? S::Active : S::Pending;
            // ★THE REQUIREMENT COMES FROM THE LOOP ITSELF once it is running. Before arrival there is no
            // loop to ask, so the selection-time contract is the best available answer — but the moment
            // the servo begins, the only number that means anything is the one it is counting against.
            const int needed = lockon_.active() or lockon_.done() ? lockon_.stable_needed()
                                                                  : target_contract_.stable_n;
            s.progress = needed > 0 ? std::clamp(static_cast<float>(lockon_.stable()) /
                                                 static_cast<float>(needed), 0.f, 1.f) : -1.f;
            s.detail = std::format("{} of {} consecutive", lockon_.stable(), needed);
            v.steps.push_back(std::move(s));
        }
    }

    // Per-step elapsed: time since the ACTIVE row last changed, so a stall reads as a growing number on
    // the row that is stalling.
    std::string active_label;
    for (const auto &s : v.steps) if (s.state == S::Active) { active_label = s.label; break; }
    if (active_label != affordance_prev_step_) { affordance_prev_step_ = active_label; affordance_step_since_ms_ = now_ms; }
    const float in_step = static_cast<float>(now_ms - affordance_step_since_ms_) * 1e-3f;
    for (auto &s : v.steps)
        s.elapsed_s = s.state == S::Active ? in_step : (s.state == S::Done ? 0.f : 0.f);

    affordance_view_ = std::move(v);
}
void ControllerSession::update_display(const std::optional<ControllerRobotPose> &robot_pose,
                                       ControllerDisplay &display,
                                       const ControllerObstacleVisuals &obstacle_polys,
                                       const ControllerPolygons &obstacle_rfe_points,
                                       int max_lidar_draw_points) const
{
    RC_STAGE("session.update_display");
    // Draw cloud and icon at the scan's own pose (no display-side dead-reckoning).
    const auto &icon_pose = robot_pose;
    const std::optional<Eigen::Affine2f> lidar_correction;

    // Interaction anchor overlay: drawn only while engaged on a fresh reading.
    {
        std::optional<ControllerDisplay::AnchorView> av;
        if (anchor_drawn_.has_value()
            and static_cast<std::int64_t>(rc::provenance::now_ms()) - anchor_drawn_->pose.stamp_ms <= rc::interaction::kAnchorStaleMs)
            av = ControllerDisplay::AnchorView{.centre = anchor_drawn_->pose.x.head<2>(), .yaw = anchor_drawn_->pose.x.z(),
                                               .width = anchor_drawn_->width_m, .predicted = anchor_drawn_->unseen_ms > 0};
        if (av.has_value() and cross_viz_.stamp_ms > 0
            and static_cast<std::int64_t>(rc::provenance::now_ms()) - cross_viz_.stamp_ms <= kCrossVizFreshMs)
            av->servo = ControllerDisplay::ServoView{
                .aim = cross_viz_.has_aim ? std::optional<Eigen::Vector2f>(cross_viz_.aim) : std::nullopt,
                .own_adv = cross_viz_.own_adv, .own_rot = cross_viz_.own_rot,
                .out_adv = cross_viz_.out_adv, .out_rot = cross_viz_.out_rot,
                .blockers = cross_viz_.blockers, .jambs = cross_viz_.jambs, .why = cross_viz_.why};
        display.set_anchor_overlay(av);
    }
    display.update(icon_pose,
                   room_polygon_,
                   current_plan_,
                   obstacle_polys,
                   obstacle_rfe_points,
                   current_target_room_,
                   last_display_wp_index_,
                   max_lidar_draw_points,
                   lidar_correction);

}
// ── Focus shadow log (focus_log.h) ───────────────────────────────────────────────────────────────────────────
// Computes rc::focus::select over the route being driven and appends one row per object to controller_focus.csv. Nothing reads the result.
// The file lives in the cwd like the controller's other live diagnostics and is registered with mission_.archive_on_stop when it is
// opened (the approach_diag.csv pattern), so a mission's rows are copied into its run folder at stop and a restart cannot lose them.
//   route    = the point plan's curve (driven_curve), else the door route's; none => nothing swept (rows logged, progress and r NaN)
//   progress = the tracker's arc length on the plan's curve, ABSENT outside PLAIN mode: then nothing is swept (never s = 0);
//              RouteFollower::progress() on the door route
//   target   = the plan's target: the door being crossed, else the approach order's object, else ""
// The selector runs every kFocusEveryCycles-th cycle (decimation in TIME, never in space); every row carries its cycle number.
void ControllerSession::log_focus(const ControllerRobotPose &robot_pose, const ControllerObstacleTracker &obstacle_tracker,
                                  const rc::TrajectoryController &path_controller)
{
    if (params_ == nullptr or not params_->focus_log) return;
    const std::uint64_t cycle = focus_cycle_++;
    if (cycle % rc::focus::kFocusEveryCycles != 0) return;
    const auto &soft = obstacle_tracker.soft_objects();
    const auto &labels = obstacle_tracker.soft_object_labels();
    constexpr std::string_view kPrefix = "object:";
    std::vector<rc::focus::ObjectIn> objects;
    objects.reserve(soft.size());
    for (std::size_t i = 0; i < soft.size() and i < labels.size(); ++i)
    {
        if (not labels[i].starts_with(kPrefix)) continue;
        std::string name = labels[i].substr(kPrefix.size());
        // node ids are stable for a node's life: resolve once per name (get_node returns a full node copy), keep only hits
        auto it = focus_ids_.find(name);
        if (it == focus_ids_.end() and graph_ != nullptr)
            if (const auto node = graph_->get_node_info(name); node.has_value())
                it = focus_ids_.emplace(name, static_cast<std::int64_t>(node->id())).first;
        const std::int64_t id = it != focus_ids_.end() ? it->second : 0;
        objects.push_back({id, std::move(name), soft[i].polygon, soft[i].risk_nats, soft[i].pos_cov});
    }

    const std::vector<Eigen::Vector2f> *curve_samples = nullptr;
    std::optional<double> progress;
    if (const DrivenCurve curve = driven_curve(); curve.valid() and curve.samples != nullptr)
    {
        curve_samples = curve.samples;
        if (const auto s = path_controller.tracker_arc_length(); s.has_value()) progress = static_cast<double>(*s);
    }
    else if (door_route_active_ and door_route_.valid())
    {
        curve_samples = &door_route_.path();
        // door_route_.progress() never advances (RouteFollower::advance() is not called on door_route_); the tracker is installed on
        // door_route_.spline() and path() is that spline's samples, so its arc length is on the same curve. No value = no sweep.
        if (const auto s = path_controller.tracker_arc_length(); s.has_value()) progress = static_cast<double>(*s);
    }

    const auto &body = policy_body_.has_value() ? *policy_body_ : approach_body_;
    const auto place_body = [&body](const Eigen::Vector2f &pos, float yaw) { return body.at_pose_yaw(pos, yaw, /*with_margin=*/false); };
    const double lookahead = path_controller.params.blockage_lookahead_m;
    std::string plan_target;
    if (door_passage_.active()) plan_target = door_passage_.view().door;
    else if (const auto ao = approach_order_.view(); ao.active) plan_target = ao.object;
    std::int64_t plan_target_id = 0;
    if (not plan_target.empty())
    {
        auto it = focus_ids_.find(plan_target);
        if (it == focus_ids_.end() and graph_ != nullptr)
            if (const auto node = graph_->get_node_info(plan_target); node.has_value())
                it = focus_ids_.emplace(plan_target, static_cast<std::int64_t>(node->id())).first;
        if (it != focus_ids_.end()) plan_target_id = it->second;
    }
    const auto rows = rc::focus::focus_cycle(curve_samples, progress, lookahead, place_body, objects, plan_target,
                                             params_->planner_clearance_pref_m);

    if (not focus_csv_open_)
    {
        focus_csv_.open("controller_focus.csv", std::ios::out | std::ios::trunc);
        focus_csv_.imbue(std::locale::classic());
        focus_csv_open_ = true;   // one attempt: an unwritable directory must not retry every cycle
        if (focus_csv_.is_open())
        {
            rc::focus::write_header(focus_csv_);
            mission_.archive_on_stop("controller_focus.csv");   // registered at open: a run that never logs archives nothing stale
            std::error_code ec;
            std::println("[focus] shadow log -> {}", std::filesystem::absolute("controller_focus.csv", ec).string());
        }
        else
            qWarning() << "[focus] cannot open controller_focus.csv in the working directory: the shadow log is OFF";
    }
    if (not focus_csv_.is_open()) return;
    rc::focus::write_rows(focus_csv_, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()),
                          cycle, progress.value_or(std::numeric_limits<double>::quiet_NaN()), robot_pose.pos.x(), robot_pose.pos.y(), robot_pose.theta, rows,
                          focus_plan_step_, plan_target, plan_target_id);
    if (const auto now = std::chrono::steady_clock::now(); now - focus_flush_at_ >= std::chrono::seconds(1))
    {
        focus_csv_.flush();
        focus_flush_at_ = now;
    }
}
void ControllerSession::update_overlay_extrapolation(const ControllerWorldModel &world_model,
                                                     const ControllerRobotPose &robot_pose,
                                                     std::uint64_t timestamp_ms,
                                                     const std::optional<std::int64_t> &rt_block_lead_ms,
                                                     std::int64_t rt_twist_fix_dt_ms,
                                                     const ControllerObstacleTracker &obstacle_tracker)
{
    if (!params_)
        return;
    if (!overlay_lidar_ts_ms_.has_value() || timestamp_ms <= *overlay_lidar_ts_ms_)
        return;

    const std::uint64_t gap_ms = timestamp_ms - *overlay_lidar_ts_ms_;   // lidar staleness
    // Time since the pose value last moved by more than epsilon (large when stationary), NOT pose
    // latency. For scan staleness use gap_ms (t_ms - lidar_ts).
    const std::uint64_t pose_unchanged_ms = timestamp_ms >= last_pose_change_ms_ ? timestamp_ms - last_pose_change_ms_ : 0;

    // RT-staleness probe: the room←robot pose the tree returns at "now" vs at the lidar stamp. If
    // RTdelta≈0 while the robot moves, the upstream pose feed is stale/clamped — the real lag source.
    float rt_delta = -1.f;
    if (const auto pose_now_rt = world_model.read_robot_pose_in_room(timestamp_ms, std::nullopt);
        pose_now_rt.has_value())
        rt_delta = (pose_now_rt->pos - robot_pose.pos).norm();

    // Commanded (robot_ref_*) vs measured (robot_current_*) base velocity, read from the shared graph,
    // so the joystick/actuation sign can be checked against the robot's actual rotation. cmd_* is the
    // reference written by whoever commands (controller / joystick path); cur_* is the measured motion
    // (robot_concept writes it from the FullPose estimator). Same-sign rotation ⇒ consistent.
    float cmd_adv = 0.f, cmd_rot = 0.f, cur_adv = 0.f, cur_rot = 0.f;
    if (graph_)
    {
        if (const auto rid = world_model.graph_state().robot_id; rid != 0)
            if (auto robot_node = graph_->get_node(rid); robot_node.has_value())
            {
                cmd_adv = graph_->get_attrib_by_name<robot_ref_adv_speed_att>(*robot_node).value_or(0.f);
                cmd_rot = graph_->get_attrib_by_name<robot_ref_rot_speed_att>(*robot_node).value_or(0.f);
                cur_adv = graph_->get_attrib_by_name<robot_current_advance_speed_att>(*robot_node).value_or(0.f);
                cur_rot = graph_->get_attrib_by_name<robot_current_angular_speed_att>(*robot_node).value_or(0.f);
            }
    }

    // CSV (lazy-open + header, truncated each run), throttled to ~10 Hz.
    if (!params_->overlay_csv_path.empty() && timestamp_ms - overlay_csv_last_ms_ >= 100)
    {
        overlay_csv_last_ms_ = timestamp_ms;
        if (!overlay_csv_open_)
        {
            overlay_csv_.open(params_->overlay_csv_path, std::ios::out | std::ios::trunc);
            overlay_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
            if (overlay_csv_.is_open())
                overlay_csv_ << "t_ms,lidar_ts,gap_ms,pose_unchanged_ms,vx,vy,omega,RTdelta_m,"
                                "cmd_adv,cmd_rot,cur_adv,cur_rot,rt_lead_ms,rt_fix_dt_ms,"
                                "twist_pred_dt_ms,twist_pred_err_m,twist_pred_err_deg,"
                                // rt_outcome: 0 Exact, 1 Interpolated, 2 Extrapolated, 3 Clamped, 4 Stale
                                // (worst edge in the chain; 4 is expected because root->Shadow is written
                                // once at bootstrap; 3 means a live ring failed to bracket the query).
                                // rt_gap_ms: signed ms outside the ring (+ past newest block); non-zero
                                // with twist repair (rt_fix_dt_ms) is healthy.
                                "rt_outcome,rt_gap_ms,rt_stale_edges,"
                                // ★THE PER-CONSUMER POSE SPLIT, MEASURED. How far the FRESH pose given
                                // to the control law sits from the SCAN-ALIGNED one everything else
                                // uses — i.e. the correction the split actually applies, in metres.
                                // 0 means the tree had nothing fresher and the two are the same pose,
                                // which is also what this column reads when TrackerUsesLatestPose is
                                // false. Multiply by the (1/L^2)=2.78 rad/s per metre feedback gain to
                                // read it as the demand the loop is no longer making on stale evidence.
                                "tracker_pose_lead_m,"
                                // ★THE FORWARD GUESS, GRADED. Three cycles in four the pose used here
                                // was not measured at the scan instant — it was the last measured pose
                                // nudged along the robot's velocity. These columns are that nudge
                                // marked against the real pose for the SAME instant, once the ring
                                // caught up: err_m/err_deg are how far the guess was off, dt_ms is how
                                // far it had been nudged. Blank on cycles where nothing settled (no
                                // guess was outstanding, or the ring has not reached it yet) — blank
                                // means "not measured this cycle", NEVER zero, which would read as a
                                // perfect guess.
                                "extrap_check_dt_ms,extrap_check_err_m,extrap_check_err_deg\n";
            // Announce the resolved absolute path (it's a relative path → lands in the process CWD,
            // which is easy to miss), or the failure — so this is never silently a no-op again.
            std::error_code ec;
            const auto abs_path = std::filesystem::absolute(params_->overlay_csv_path, ec).string();
            std::cout << "[OverlayExtrap] CSV " << (overlay_csv_.is_open() ? "writing to " : "FAILED to open ")
                      << abs_path << std::endl;
            overlay_csv_open_ = true;
        }
        if (overlay_csv_.is_open())
        {
            overlay_csv_ << timestamp_ms << ',' << *overlay_lidar_ts_ms_ << ',' << gap_ms << ',' << pose_unchanged_ms << ','
                         << room_vel_.vx << ',' << room_vel_.vy << ',' << room_vel_.omega << ','
                         << rt_delta << ','
                         << cmd_adv << ',' << cmd_rot << ',' << cur_adv << ',' << cur_rot << ','
                         // empty (not 0) when the ring carries no timestamps at all — that is a
                         // different failure from "the feed is level with the scan".
                         << (rt_block_lead_ms.has_value() ? std::to_string(*rt_block_lead_ms) : std::string{}) << ','
                         // signed ms the twist walked the pose onto the scan (0 = query was inside
                         // the ring, nothing to repair). |rt_fix_dt_ms| * omega is the bulk cloud
                         // rotation this removed.
                         << rt_twist_fix_dt_ms << ','
                         // Twist-vs-RT residual over one lidar period: what dropping the one-frame
                         // buffer would cost in registration accuracy. Empty when the probe could
                         // not run (ring too short to hold both ends).
                         << obstacle_tracker.twist_pred_dt_ms() << ','
                         // Stream floats directly (never std::to_string, which uses the C locale and may emit decimal commas).
                         ;
            if (obstacle_tracker.twist_pred_err_m().has_value())
                overlay_csv_ << *obstacle_tracker.twist_pred_err_m();
            overlay_csv_ << ',';
            if (obstacle_tracker.twist_pred_err_deg().has_value())
                overlay_csv_ << *obstacle_tracker.twist_pred_err_deg();
            // Keep header and row column order identical.
            overlay_csv_ << ',' << obstacle_tracker.rt_query_outcome()
                         << ',' << obstacle_tracker.rt_query_gap_ms()
                         << ',' << obstacle_tracker.rt_query_stale_edges();
            overlay_csv_ << ',' << tracker_pose_lead_m_;

            // extrap_check_* appended at end of header and row; blank when nothing settled this cycle.
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_dt_ms().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_dt_ms();
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_err_m().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_err_m();
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_err_deg().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_err_deg();

            overlay_csv_ << '\n';
            overlay_csv_.flush();
        }
    }
}
