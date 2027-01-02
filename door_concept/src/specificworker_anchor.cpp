/*
 * specificworker_anchor.cpp — door_concept owns the interaction anchor during a door passage.
 *
 * While executing `cross`, shallow copy `door_N@robot` hangs from the robot node (common/interaction_anchor),
 * initialised once from room frames then predicted by body twist and updated in robot frame by bpearl/helios
 * rays and door masks (door_anchor_update.h, door_wall_gap.h).
 *
 * Trigger state machine (one anchor per passage; reads consumer-owned `executing` edge, never writes it):
 *   SIDE     from_room always places the robot on the anchor's near side (s < 0, +y through opening).
 *   CREATE   on a `cross` claim only (rc::door::anchor_creation_claim); approach/open run anchor-less.
 *   LINK     re-assert interaction_node_id every cycle (whole-node consumer updates can overwrite it).
 *   RE-INIT  from_room again only on a new executing epoch (not a retry) or first claim after relink;
 *            geometry (width, thickness, height, wall run) is read at the same moments only.
 *   PARK     if `cross` ends unsatisfied (or door merges), keep predicting/updating for retry.
 *   ROOM     switch during claimed `cross` keeps/relinks anchor (crossing_through) until re-claimed or
 *            predicted window expires; switch during parked retry relinks and marks reinit_on_next_claim.
 *   REMOVE   (a) `cross` ends Satisfied; (b) same consumer claims another affordance while passage idle;
 *            (c) agent exits or anchor node vanishes.
 *
 * Main-thread only (compute()); ts == 0 on main-thread inner_eigen_.
 */

#include "door_anchor_leaf_plane.h"
#include "specificworker.h"
#include "door_wall_gap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <locale>
#include <print>

#include "door_anchor_update.h"
#include "door_anchor_open.h"
#include "door_phi_posterior.h"   // rc::door::phi_grid
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/rt_twist/rt_twist.h"

namespace
{
// Bounded logit for probabilities near 0 or 1 (±log(1e4)).
float logit_clamped(float p)
{
    const float q = std::clamp(p, 1e-4f, 1.f - 1e-4f);
    return std::log(q / (1.f - q));
}
// Room-frame-vs-sensor model discrepancy added in anchor axes (lateral 0.30 m, depth 0.20 m, yaw 0.10 rad)
// alongside belief variance and projected localisation covariance (rc::door::anchor_prior_cov).
const Eigen::Vector3f kSigmaModel(0.30f, 0.20f, 0.10f);
// Ray preselection reach (m) around predicted opening centre (compute filter only).
constexpr float kRayReachM = 2.0f;
// Wall-band floor cutoff in robot frame (m; robot base is at floor level, ROBOT_GEOMETRY.md).
constexpr float kFloorBandM = 0.05f;
// ⚑ FLAGGED: publication level — rewrite robot→anchor RT edge only when P(door in view) >= this.
constexpr float kPublishViewLevel = 0.5f;
// ⚑ FLAGGED: ZED depth range (m) for camera visibility (camera node advertises FOV, not range).
constexpr float kZedMaxRangeM = 8.0f;

// Bring a robot-frame point captured `age_s` ago into the robot frame of NOW: the robot moved by the body twist
// over that interval (constant twist), so the point moves by its inverse — the same algebra as the anchor's own
// prediction (relative_pose.h move_mean). z is untouched.
Eigen::Vector3f to_now(const Eigen::Vector3f& p, const rc::rt::Twist& tw, float age_s)
{
    const Eigen::Vector3f q = rc::interaction::move_mean(Eigen::Vector3f(p.x(), p.y(), 0.f), tw.linear.x() * age_s,
                                                         tw.linear.y() * age_s, tw.angular.z() * age_s);
    return {q.x(), q.y(), p.z()};
}
}  // namespace

std::string SpecificWorker::robot_node_name() const
{
    if (not G) return {};
    const auto robots = G->get_nodes_by_type("robot");   // by TYPE, as rc::interaction / rc::rt do
    return robots.empty() ? std::string{} : robots.front().name();
}

// The robot's pose covariance in the room frame (D-A fix round 2: the approach's arrival σ). room → robot edge: its own
// (x, y, yaw) covariance, parent frame = the room. robot → room edge (this fleet's room_concept): the room's pose (t, θ) in
// the robot frame; the robot in the room is the inverse, t_r = −R(θ)ᵀ t, θ_r = −θ, so P = J C Jᵀ with
// ∂t_r/∂t = −R(θ)ᵀ, ∂t_r/∂θ = −(dR(θ)ᵀ/dθ) t, ∂θ_r/∂θ = −1.
std::optional<Eigen::Matrix3f> SpecificWorker::robot_pose_cov_in_room() const
{
    if (not G or not inner_eigen_ or not rt_api_) return std::nullopt;
    const std::string room = rc::room::current_room_frame(*G);
    const std::string robot = robot_node_name();
    if (room.empty() or robot.empty()) return std::nullopt;
    const auto room_n = G->get_node(room), robot_n = G->get_node(robot);
    if (not room_n.has_value() or not robot_n.has_value()) return std::nullopt;
    const auto se2 = [](const Eigen::Matrix<double, 6, 6>& C6)
    {
        constexpr int k[3] = {0, 1, 5};
        Eigen::Matrix3f C = Eigen::Matrix3f::Zero();
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) C(i, j) = float(C6(k[i], k[j]));
        return C;
    };
    if (const auto e = G->get_edge(room_n->id(), robot_n->id(), "RT"); e.has_value())
        if (const auto C6 = rt_api_->get_edge_RT_covariance(e.value()); C6.has_value() and C6->allFinite())
            return se2(C6.value());
    if (const auto e = G->get_edge(robot_n->id(), room_n->id(), "RT"); e.has_value())
        if (const auto C6 = rt_api_->get_edge_RT_covariance(e.value()); C6.has_value() and C6->allFinite())
        {
            const auto T_room_robot = inner_eigen_->get_transformation_matrix(room, robot, 0);
            if (not T_room_robot.has_value()) return std::nullopt;
            const Eigen::Matrix4d T_robot_room = T_room_robot.value().inverse().matrix();
            const float th = float(std::atan2(T_robot_room(1, 0), T_robot_room(0, 0)));
            const Eigen::Vector2f t(float(T_robot_room(0, 3)), float(T_robot_room(1, 3)));
            const float c = std::cos(th), s = std::sin(th);
            Eigen::Matrix3f J = Eigen::Matrix3f::Zero();
            J.topLeftCorner<2, 2>() << -c, -s, s, -c;                       // −R(θ)ᵀ
            const Eigen::Matrix2f dRt{{-s, c}, {-c, -s}};                     // d R(θ)ᵀ / dθ
            J.block<2, 1>(0, 2) = -(dRt * t);
            J(2, 2) = -1.0f;
            return Eigen::Matrix3f(J * se2(C6.value()) * J.transpose());
        }
    return std::nullopt;
}

// The OPENING's pose relative to the robot, from the room frames: robot←room ∘ room←opening. The opening frame:
// origin at the aperture centre on the wall line, x along the wall, y the wall normal pointing AWAY from the robot
// (the robot on −y, door_anchor_update.h). With `keep_side_of`, the axes are chosen to stay on the side the
// existing anchor already has (a re-init must not flip yaw by π under the consumer).
std::optional<rc::interaction::RelPose>
SpecificWorker::anchor_from_room(const rc::DoorInstance& inst,
                                 float* axis_sign_out, bool log_p0) const
{
    if (not G or not inner_eigen_) return std::nullopt;
    const std::string room = rc::room::current_room_frame(*G);
    const std::string robot = robot_node_name();
    if (room.empty() or robot.empty()) return std::nullopt;
    const auto T_room_robot = inner_eigen_->get_transformation_matrix(room, robot, 0);
    if (not T_room_robot.has_value()) return std::nullopt;

    const auto& ap = inst.aperture;
    const Eigen::Vector2f c = ap.centre_xy();
    const Eigen::Vector2f p_robot = T_room_robot->translation().head<2>().cast<float>();
    // Always place the robot on the anchor's near side (latched cross side, else current robot side).
    const auto axes = rc::door::anchor_opening_axes(
        ap.wall_u, ap.across_u(), rc::door::anchor_near_side(inst.cross_side_latched, ap.across_u().normalized().dot(p_robot - c)));
    const Eigen::Vector2f ux = axes.ux, uy = axes.uy;
    float sign = axes.sign;

    auto make = [&](const Eigen::Vector2f& ax, const Eigen::Vector2f& ay)
    {
        Eigen::Affine3d T = Eigen::Affine3d::Identity();
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        R.block<2, 1>(0, 0) = ax.cast<double>();
        R.block<2, 1>(0, 1) = ay.cast<double>();
        T.linear() = R;
        T.translation() = Eigen::Vector3d(c.x(), c.y(), 0.0);
        return T;
    };

    auto r = rc::interaction::from_room(T_room_robot.value(), make(ux, uy), Eigen::Matrix3f::Identity());
    if (axis_sign_out != nullptr) *axis_sign_out = sign;

    // ── P0 = door belief + localisation + σ_model, all in the ANCHOR's axes, then into RelPose coordinates ──────
    // (1) The door belief: variance of the opening's CENTRE along the wall, centre = O + (s + w/2)·u ⇒ J = [1, ½, 0]
    //     on [s, w, h]. The belief says nothing across the wall or about yaw (the wall is the room's). No belief ⇒ 0.
    Eigen::Matrix3f P_belief = Eigen::Matrix3f::Zero();
    if (inst.ai2_initialized)
    {
        const auto& S = inst.ai2_belief.covariance();
        if (const float v = S(0, 0) + 0.25f * S(1, 1) + S(0, 1); std::isfinite(v) and v > 0.0f)
            P_belief(0, 0) = v;
    }
    // (2) The localisation covariance room_concept writes on the robot↔room RT edge (pose covariance, PARENT frame),
    //     projected through the composition onto the anchor. This fleet anchors it robot → room; room → robot is
    //     handled too. No direct edge or no covariance on it ⇒ this term is 0 (stated, not invented).
    Eigen::Matrix3f P_robot = Eigen::Matrix3f::Zero();
    if (rt_api_)
        if (const auto room_n = G->get_node(room), robot_n = G->get_node(robot); room_n.has_value() and robot_n.has_value())
        {
            auto se2 = [](const Eigen::Matrix<double, 6, 6>& C6)
            {
                constexpr int k[3] = {0, 1, 5};
                Eigen::Matrix3f C = Eigen::Matrix3f::Zero();
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) C(i, j) = float(C6(k[i], k[j]));
                return C;
            };
            if (const auto e = G->get_edge(robot_n->id(), room_n->id(), "RT"); e.has_value())
            {
                if (const auto C6 = rt_api_->get_edge_RT_covariance(e.value()); C6.has_value() and C6->allFinite())
                {
                    const Eigen::Vector2f room_in_robot = T_room_robot->inverse().translation().head<2>().cast<float>();
                    P_robot = rc::door::robot_pose_cov_on_anchor_from_room_in_robot(se2(C6.value()), room_in_robot, r.x);
                }
            }
            else if (const auto e2 = G->get_edge(room_n->id(), robot_n->id(), "RT"); e2.has_value())
                if (const auto C6 = rt_api_->get_edge_RT_covariance(e2.value()); C6.has_value() and C6->allFinite())
                {
                    const auto& L = T_room_robot->linear();
                    P_robot = rc::door::robot_pose_cov_on_anchor_from_robot_in_room(
                        se2(C6.value()), float(std::atan2(L(1, 0), L(0, 0))), r.x);
                }
        }
    const Eigen::Matrix3f P_anchor = rc::door::anchor_prior_cov(P_belief, P_robot, kSigmaModel);
    r.P = rc::door::anchor_axes_to_robot(P_anchor, r.x.z());
    if (log_p0)   // Task D-B: the per-cycle lost check reads the room init every cycle — logged only when it initialises
    std::print("door_concept: [anchor] P0 for {} (anchor axes, σ): belief {:.3f} m · localisation ({:.3f}, {:.3f}) m "
               "{:.3f} rad · model ({:.2f}, {:.2f}) m {:.2f} rad ⇒ lateral {:.3f} m\n", inst.node_name,
               std::sqrt(P_belief(0, 0)), std::sqrt(std::max(0.f, P_robot(0, 0))), std::sqrt(std::max(0.f, P_robot(1, 1))),
               std::sqrt(std::max(0.f, P_robot(2, 2))), kSigmaModel.x(), kSigmaModel.y(), kSigmaModel.z(),
               std::sqrt(P_anchor(0, 0)));
    r.stamp_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
    return r;
}

// The door's parent WALL node's direction, room frame. The door model's wall_u is authored once, when its belief is
// created (door_fit associate_wall on the polygon of that moment), and moves afterwards only on a room adoption; room_concept
// keeps re-estimating the wall itself. The anchor's wall direction is the room's (the wall-then-hole design's step 1), so it
// is read from the wall node, every frame. The wall belongs to the current room when it hangs from it or from its floor.
std::optional<float> SpecificWorker::door_wall_node_yaw(const rc::DoorInstance& inst) const
{
    if (not G or inst.wall_node_id == 0) return std::nullopt;
    const std::string room = rc::room::current_room_frame(*G);
    const auto room_n = room.empty() ? std::nullopt : G->get_node_info(room);
    const auto wn = G->get_node(inst.wall_node_id);
    if (not room_n.has_value() or not wn.has_value() or wn->type() != "wall") return std::nullopt;
    const auto parent_id = G->get_attrib_by_name<parent_att>(wn.value());
    if (not parent_id.has_value()) return std::nullopt;
    if (parent_id.value() != room_n->id())
    {
        const auto pn = G->get_node(parent_id.value());
        if (not pn.has_value() or pn->type() != "floor"
            or G->get_attrib_by_name<parent_att>(pn.value()).value_or(0) != room_n->id())
            return std::nullopt;
    }
    const auto e = G->get_edge(parent_id.value(), wn->id(), "RT");
    if (not e.has_value()) return std::nullopt;
    const auto rot = G->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
    if (not rot.has_value() or rot->get().size() < 3 or not std::isfinite(rot->get()[2])) return std::nullopt;
    return rot->get()[2];
}

bool SpecificWorker::create_passage_anchor(rc::DoorInstance& inst, const rc::pragmatic::PragmaticAffordance& aff)
{
    float axis_sign = 1.f;
    const auto init = anchor_from_room(inst, &axis_sign);
    if (not init.has_value())
        return false;   // no room / robot transform this cycle: try again next cycle
    // ⚠ Born stale: stamp RT edge past kAnchorStaleMs so the controller refuses it until the first
    // update with P(door in view) >= kPublishViewLevel rewrites it; internal belief keeps stamp `now`.
    rc::interaction::RelPose born = init.value();
    born.stamp_ms = init->stamp_ms - rc::interaction::kAnchorStaleMs - 1;
    auto a = rc::interaction::Anchor::create(*G, inst.node_id, aff.node_id(), agent_id, born);
    if (not a.has_value())
    {
        std::print("door_concept: [anchor] could NOT hang {} from the robot for {} (create failed)\n",
                   inst.node_name, aff.kind());
        return false;
    }
    PassageAnchor pa;
    pa.anchor       = std::move(a);
    pa.door_id      = inst.node_id;
    pa.door_name    = inst.node_name;
    pa.linked_aff   = aff.node_id();
    pa.linked_epoch = aff.claim().has_value() ? aff.claim()->epoch : -1;
    pa.consumer_id  = aff.claim().has_value() ? aff.claim()->agent_node_id : 0;
    pa.pose         = init.value();
    pa.init_pose    = init.value();   // Task 11 fix 4
    pa.axis_sign    = axis_sign;
    pa.seq          = ++anchor_seq_;
    anchor_geometry_from_door(inst, pa);   // Task 9: the geometry is read with the pose, once (width_m set below)
    pa.cross_was_claimed = inst.aff_cross.claimed();
    pa.last_seen_ms = init->stamp_ms;   // never seen yet: unseen since creation (unseen_time)
    passage_anchor_ = std::move(pa);
    passage_anchor_->anchor->set_width(*G, passage_anchor_->clear_width);
    const auto& p = passage_anchor_->pose;
    std::print("door_concept: [anchor] {}@robot HUNG from the robot for {} (epoch {}): opening at ({:.2f},{:.2f}) "
               "yaw {:+.2f} in the robot frame, σ_lat {:.2f} m\n", inst.node_name, aff.kind(),
               passage_anchor_->linked_epoch, p.x.x(), p.x.y(), p.x.z(),
               std::sqrt(std::max(0.0f, p.P(0, 0) + p.P(1, 1))));

    decision_log_.record(rc::door::DoorDecisionKind::AnchorHung, inst.node_id, inst.node_name, p.x.x(), p.x.y(), p.x.z(),
                       passage_anchor_->linked_epoch, aff.kind());

    if (cfg_.anchor_log and not anchor_log_.is_open())   // final review I-4: DoorConcept.AnchorLog (default off)
    {
        anchor_log_.open("etc/anchor_log.csv", std::ios::out | std::ios::trunc);
        anchor_log_.imbue(std::locale::classic());   // a comma decimal separator can never reach the file
        if (anchor_log_.is_open())
            anchor_log_ << "t_ms,x,y,yaw,sx,sy,syaw,n_through,n_blocked,n_short,p_open,camera_nis,p_view,p_lost\n";
    }
    return true;
}

void SpecificWorker::record_anchor_state(const PassageAnchor& pa, std::string note)
{
    decision_log_.record(rc::door::DoorDecisionKind::AnchorState, pa.door_id, pa.door_name, pa.pose.x.x(), pa.pose.x.y(),
                         pa.pose.x.z(), pa.linked_epoch, std::move(note));
}

void SpecificWorker::remove_passage_anchor(std::string_view why)
{
    if (not passage_anchor_.has_value())
        return;
    if (passage_anchor_->anchor.has_value() and G)
        passage_anchor_->anchor->remove(*G);   // the affordance's link first, then the node (its RT edge goes with it)
    std::print("door_concept: [anchor] {}@robot REMOVED — {}\n", passage_anchor_->door_name, why);
    decision_log_.record(rc::door::DoorDecisionKind::AnchorRemoved, passage_anchor_->door_id, passage_anchor_->door_name,
                       0, 0, 0, passage_anchor_->linked_epoch, std::string(why));
    passage_anchor_.reset();
}

// Read door geometry (wall gap width, clear width, thickness, height, wall run in anchor coords).
// Called only on room-frame (re)init (plus once when an unknown run first resolves; unknown run
// defaults to ⚑ FLAGGED ±1.5*width) so room-frame belief jumps do not shift anchor geometry mid-passage.
void SpecificWorker::anchor_geometry_from_door(const rc::DoorInstance& inst, PassageAnchor& pa) const
{
    pa.width     = inst.aperture.w;   // the WALL GAP: the anchor update's thin-wall opening
    pa.clear_width = rc::door::anchor_clear_width(pa.width, cfg_.frame_casing_m);   // the passage: leaf + servo (fix round 1)
    pa.thickness = inst.aperture.thickness;
    pa.height    = inst.aperture.h;
    float lo = -1.5f * pa.width, hi = 1.5f * pa.width;
    pa.run_known = false;
    if (inst.ai2_initialized)
        if (const auto& bp = inst.ai2_belief.params(); bp.wall_len > 0.f)
        {
            const float sc = (inst.aperture.centre_xy() - bp.wall_O).dot(bp.wall_u.normalized());
            lo = -sc;
            hi = bp.wall_len - sc;
            pa.run_known = true;
        }
    if (pa.axis_sign < 0.f) { const float t = lo; lo = -hi; hi = -t; }
    pa.wall_u_min = lo;
    pa.wall_u_max = hi;
}

// Retry claim fusion: broaden the existing belief by σ_model in anchor axes and fuse with room init
// (or replace outright if the existing belief sits on the far side > pi/2 away).
void SpecificWorker::retry_broad_prior(const rc::DoorInstance& inst, PassageAnchor& pa, std::string_view kind)
{
    float near_sign = pa.axis_sign;
    const auto r = anchor_from_room(inst, &near_sign);   // robot's near side
    if (not r.has_value())
    {
        record_anchor_state(pa, "retry kept: no room transform");
        std::print("door_concept: [anchor] {}@robot re-claimed for {} — a retry; no room transform: belief kept\n", pa.door_name, kind);
        return;
    }
    // Replace outright if belief yaw is > pi/2 from near-side frame (cannot average opposite yaws).
    if (std::abs(rc::interaction::wrap_pi(r->x.z() - pa.pose.x.z())) > float(M_PI_2))
    {
        record_anchor_state(pa, "retry re-initialised: far side");
        std::print("door_concept: [anchor] {}@robot re-claimed for {} — the belief was on the far side: RE-INITIALISED on the "
                   "robot's near side\n", pa.door_name, kind);
        pa.pose = r.value();
        pa.init_pose = r.value();
        pa.axis_sign = near_sign;
        pa.bias = {};
        pa.leaf_run.reset(); pa.seq = ++anchor_seq_;
        pa.view_lost_llr = 0.0;
        pa.lost = {};
        refresh_anchor_geometry(inst, pa);
        pa.retry = false;
        return;
    }
    // Weight room-init fusion by P(out of doorway band by both belief and room) and blend by P(belief_lost).
    const float w_out = rc::door::retry_weight_out_of_band(pa.pose, r.value(), cfg_.pragmatic.cross_clearance_m);
    Eigen::Vector3f innov = r->x - pa.pose.x;
    innov.z() = rc::interaction::wrap_pi(innov.z());
    const auto lost = rc::door::belief_lost(pa.pose, r.value(), pa.clear_width, pa.view_lost_llr);
    const auto fused = rc::door::retry_reinit(pa.pose, r.value(),
                                              rc::door::anchor_axes_to_robot(Eigen::Matrix3f(kSigmaModel.cwiseProduct(kSigmaModel).asDiagonal()),
                                                                             pa.pose.x.z()),
                                              w_out, lost.p_lost);
    Eigen::Vector3f dx = fused.x - pa.pose.x;
    dx.z() = rc::interaction::wrap_pi(dx.z());
    pa.pose.x = fused.x;
    pa.pose.P = fused.P;
    pa.view_lost_llr = 0.0;
    pa.lost = {};
    pa.bias = {};
    pa.leaf_run.reset(); pa.seq = ++anchor_seq_;
    pa.retry = false;
    pa.seen_once = false;
    pa.init_pose = r.value();
    pa.init_pose.stamp_ms = pa.pose.stamp_ms;
    pa.mode = rc::door::AnchorPublish::None;
    record_anchor_state(pa, "retry fused");
    std::print("door_concept: [anchor] {}@robot re-claimed for {} — a retry: belief broadened by σ_model and fused with the room "
               "init (room − belief {:.2f} m / {:+.1f}°, weight P(out of the doorway band) {:.2f}, Mahalanobis² {:.1f}, view log-odds {:+.1f} ⇒ P(belief lost) {:.2f}): "
               "moved {:.3f} m / {:+.1f}°, σ_lat {:.3f} m\n",
               pa.door_name, kind, innov.head<2>().norm(), innov.z() * 57.2958f, w_out, lost.d2, lost.view_llr, lost.p_lost, dx.head<2>().norm(), dx.z() * 57.2958f,
               std::sqrt(std::max(0.f, pa.pose.P(0, 0) + pa.pose.P(1, 1))));
}

// The geometry read with the pose, and the anchor's published width_m set to the CLEAR width (fix round 1): the controller's
// servo sizes the jambs and P(body fits) from it, and DOOR_1's wall gap (1.06) put each jamb ~8 cm outside the real frame.
void SpecificWorker::refresh_anchor_geometry(const rc::DoorInstance& inst, PassageAnchor& pa)
{
    anchor_geometry_from_door(inst, pa);
    if (pa.anchor.has_value() and G) pa.anchor->set_width(*G, pa.clear_width);
}

// The passage door re-identified (room switch: the entry mirror / recreated door is the crossed one). The anchor is
// NOT touched otherwise — it hangs from the robot, so no room frame reaches it.
void SpecificWorker::relink_passage_anchor(std::uint64_t new_door_id, std::string_view why)
{
    if (not passage_anchor_.has_value() or not passage_anchor_->anchor.has_value() or not G)
        return;
    auto& pa = *passage_anchor_;
    if (new_door_id == 0 or new_door_id == pa.door_id)
        return;
    const bool relinked = pa.anchor->relink(*G, new_door_id);
    record_anchor_state(pa, std::format("relink to {} {}: {}", new_door_id, relinked ? "ok" : "FAILED", why));
    if (not relinked)
        std::print("door_concept: [anchor] relink of {}@robot to {} FAILED ({}) — keeping the old link\n",
                   pa.door_name, new_door_id, why);
    else
        std::print("door_concept: [anchor] {}@robot now names door {} ({})\n", pa.door_name, new_door_id, why);
    pa.door_id = new_door_id;
    // A different door instance: its affordances are new nodes. The old door's claims are not this one's history,
    // and the affordance linked so far went with the room left behind.
    pa.cross_was_claimed = false;
    pa.linked_aff   = 0;
    pa.linked_epoch = -1;
    pa.reinit_on_next_claim = true;   // a later claim on the new door is a new passage: re-init, never inherit
}

// ── STEP 0 (Task 7): are the anchor's measurements in the anchor's frame? One-shot, per anchor ────────────────────
// The anchor is the opening in the robot frame (Shadow: x right, y forward). The robot-frame bpearl sweep is the
// room-frame sweep's SAME capture restaged (LidarPlaneReader::restage), so room←robot at the capture stamp applied to
// it must reproduce the room-frame sweep point for point; and room←robot NOW differs from it by exactly the motion
// since the capture — the epoch gap the update closes with to_now. Returns false when this cycle cannot answer
// (no paired room sweep, no room, a transform missing): it is retried on the next capture.
bool SpecificWorker::check_anchor_ray_frames(const std::string& robot_name, float age_s, const rc::rt::Twist& tw)
{
    if (not lidar_ingestor_ or not inner_eigen_ or robot_name.empty()) return false;
    if (not lidar_ingestor_->bpearl_fresh() or not lidar_ingestor_->bpearl_robot_fresh()) return false;   // same pump = same capture
    const std::string room = rc::room::current_room_frame(*G);
    if (room.empty()) return false;
    const auto& pr = lidar_ingestor_->sweep_bpearl_robot();
    const auto& pw = lidar_ingestor_->sweep_bpearl_room();
    const auto ts = static_cast<std::uint64_t>(lidar_ingestor_->bpearl_robot_stamp_ms());
    const auto T_cap = inner_eigen_->get_transformation_matrix(room, robot_name, ts, "RT", DSR::RT_API::TimeQuery::Interpolated);
    const auto T_now = inner_eigen_->get_transformation_matrix(room, robot_name, 0);
    if (not T_cap.has_value() or not T_now.has_value() or pr.empty() or pr.size() != pw.size())
    {
        if (not pr.empty() and pr.size() != pw.size())
            std::print("door_concept: [anchor-frames] rays: robot sweep {} pts vs room sweep {} pts — not the same capture, retrying\n",
                       pr.size(), pw.size());
        return false;
    }
    const Eigen::Matrix4d Mc = T_cap->matrix(), Mn = T_now->matrix();
    std::vector<double> e_cap, e_now;
    e_cap.reserve(pr.size()); e_now.reserve(pr.size());
    for (std::size_t i = 0; i < pr.size(); ++i)
    {
        const Eigen::Vector4d q = Mc * Eigen::Vector4d(pr[i].x(), pr[i].y(), pr[i].z(), 1.0);
        e_cap.push_back((q.head<3>() - pw[i].cast<double>()).norm());
        const Eigen::Vector3f p_now = to_now(pr[i], tw, age_s);
        const Eigen::Vector4d qn = Mn * Eigen::Vector4d(p_now.x(), p_now.y(), p_now.z(), 1.0);
        e_now.push_back((qn.head<2>() - pw[i].head<2>().cast<double>()).norm());
    }
    auto stats = [](std::vector<double> v) { std::ranges::sort(v); return std::pair{v[v.size() / 2], v.back()}; };
    const auto [med_c, max_c] = stats(e_cap);
    const auto [med_n, max_n] = stats(e_now);
    const double yaw_gap = std::atan2(Mn(1, 0), Mn(0, 0)) - std::atan2(Mc(1, 0), Mc(0, 0));
    std::print("door_concept: [anchor-frames] rays ({} pts, room {}): room←robot@capture ∘ robot-frame sweep vs the room-frame "
               "sweep: median {:.4f} m, max {:.4f} m. Capture age {:.0f} ms; room←robot now vs @capture: yaw {:+.4f} rad, "
               "xy {:.3f} m (twist predicts yaw {:+.4f} rad). Brought to now by the twist, then room←robot now: median "
               "{:.4f} m, max {:.4f} m (2-D)\n",
               pr.size(), room, med_c, max_c, age_s * 1e3f, std::remainder(yaw_gap, 2.0 * M_PI),
               (Mn.block<2, 1>(0, 3) - Mc.block<2, 1>(0, 3)).norm(), tw.angular.z() * age_s, med_n, max_n);
    return true;
}

// The mask: support_points_cam (zed frame: x right, y DEPTH, z up — ROBOT_GEOMETRY.md) through robot←zed and then
// room←robot at the mask's capture stamp must reproduce MasksPacket::support_points (the ingestor's room frame).
bool SpecificWorker::check_anchor_mask_frames(const std::string& robot_name, const Eigen::Matrix4d& robot_T_zed)
{
    if (not mask_ingestor_ or not inner_eigen_ or robot_name.empty()) return false;
    const auto& pkt = mask_ingestor_->packet();
    if (not pkt.valid or pkt.support_points_cam.empty() or pkt.support_points_cam.size() != pkt.support_points.size())
        return false;
    const std::string room = rc::room::current_room_frame(*G);
    if (room.empty()) return false;
    const auto T_cap = pkt.timestamp_ms > 0
        ? inner_eigen_->get_transformation_matrix(room, robot_name, pkt.timestamp_ms, "RT", DSR::RT_API::TimeQuery::Interpolated)
        : inner_eigen_->get_transformation_matrix(room, robot_name, 0);
    if (not T_cap.has_value()) return false;
    const Eigen::Matrix4d M = T_cap->matrix() * robot_T_zed;
    std::vector<double> e;
    e.reserve(pkt.support_points.size());
    for (std::size_t i = 0; i < pkt.support_points.size(); ++i)
    {
        const auto& q = pkt.support_points_cam[i];
        const Eigen::Vector4d r = M * Eigen::Vector4d(q.x(), q.y(), q.z(), 1.0);
        e.push_back((r.head<3>() - pkt.support_points[i].cast<double>()).norm());
    }
    std::ranges::sort(e);
    std::print("door_concept: [anchor-frames] mask ({} pts, room {}, capture stamp {}): room←robot@capture ∘ robot←zed ∘ "
               "support_points_cam vs support_points: median {:.4f} m, max {:.4f} m\n",
               e.size(), room, pkt.timestamp_ms, e[e.size() / 2], e.back());
    return true;
}

void SpecificWorker::step_passage_anchor()
{
    if (not G or not fitter_ or not cfg_.pragmatic.enabled)
        return;
    auto& instances = fitter_->instances();
    // The twist's clock is observed FIRST, before any create / re-init (fix round 2): every interval below is mapped by the
    // current samples (rc::rt::SimClockRate::interval_s).
    if (const std::string rn = robot_node_name(); not rn.empty())
        if (const auto rnode = G->get_node(rn); rnode.has_value())
            if (const auto st = rc::rt::robot_twist_sim_stamps(*G, rnode.value()); st.has_value())
                sim_clock_.observe(st->first, st->second);

    // ── CREATE (on claimed `cross` only; approach/open run anchor-less) ────────────────────────────────────
    if (not passage_anchor_.has_value())
    {
        for (auto& [id, inst] : instances)
        {
            const rc::pragmatic::PragmaticAffordance* aff =
                rc::door::anchor_creation_claim(inst.aff_cross.claimed(), inst.aff_approach.claimed()) ? &inst.aff_cross : nullptr;
            if (aff != nullptr and aff->node_id() != 0)
            {
                create_passage_anchor(inst, *aff);
                break;   // one passage at a time
            }
        }
        if (not passage_anchor_.has_value())
            return;
    }
    auto& pa = *passage_anchor_;
    rc::DoorInstance* inst = nullptr;
    if (auto it = instances.find(pa.door_id); it != instances.end())
        inst = &it->second;

    const bool app = inst != nullptr and inst->aff_approach.claimed();
    const bool crs = inst != nullptr and inst->aff_cross.claimed();
    // Fix E: past a room switch during the cross the old door's cross is gone with its room, but the robot is still
    // crossing on this anchor (the controller servos it until `through`): for PUBLICATION the cross counts as claimed.
    const bool crs_pub = crs or pa.crossing_through;
    const bool opn = inst != nullptr and inst->aff_open.claimed();

    // ── REMOVE (a): remove if `cross` ended Satisfied; else park for retry ─────────────────────────────────
    if (inst != nullptr and pa.cross_was_claimed and not crs)
    {
        const auto& ended = inst->aff_cross;
        const auto outcome = ended.outcome();
        const std::string why = std::format("the {} claim ended ({}{}{})", ended.kind(),
                                            rc::pragmatic::PragmaticAffordance::state_name(ended.state()),
                                            outcome == rc::affordance::Outcome::None ? "" : ", ",
                                            rc::affordance::to_string(outcome));
        if (outcome == rc::affordance::Outcome::Satisfied)
        {
            remove_passage_anchor(why + ": the robot is through");
            return;
        }
        if (outcome != rc::affordance::Outcome::Satisfied)
        {
            pa.retry = true;
            record_anchor_state(pa, std::string("parked: ") + std::string(why));
            std::print("door_concept: [anchor] {}@robot PARKED — {}: kept, predicted and corrected for this door's next "
                       "cross claim (a retry: the belief is not re-initialised)\n", pa.door_name, why);
        }
    }
    // ── REMOVE (c'): Task 21 — after the room switch the passage is over once this door is asked anything again ─────────
    //    (rc::door::passage_over_after_through; the predicted-window half is tested where the window is charged, below).
    if (inst != nullptr
        and rc::door::passage_over_after_through(pa.crossing_through,
                                                  app or crs or opn or inst->aff_close.claimed(), false))
    {
        remove_passage_anchor("the passage is over (through the room switch): this door is claimed again — a new passage gets a "
                              "fresh anchor");
        return;
    }
    // ── REMOVE (b): nothing of this passage is claimed and the consumer is executing something else ──────────
    if (not (app or crs or opn))
    {
        const std::uint64_t mine[3] = {inst ? inst->aff_approach.node_id() : 0, inst ? inst->aff_open.node_id() : 0,
                                       inst ? inst->aff_cross.node_id() : 0};
        for (const auto& e : G->get_edges_by_type("executing"))
            if (pa.consumer_id != 0 and e.from() == pa.consumer_id
                and e.to() != mine[0] and e.to() != mine[1] and e.to() != mine[2]
                and not claim_holds_.holds_affordance(e.to()))   // the crossed door's kept cross (claim_hold.h): the same crossing
            {
                const auto n = G->get_node_info(e.to());
                remove_passage_anchor(std::format("the consumer now executes '{}'", n.has_value() ? n->name() : "?"));
                return;
            }
    }
    const bool claim_rose = crs and not pa.cross_was_claimed;   // Task 19: no approach→cross relink — the cross alone
    pa.cross_was_claimed    = crs;

    // ── LINK + RE-INIT ───────────────────────────────────────────────────────────────────────────────────────
    if (inst != nullptr)
    {
        if (not pa.run_known)   // the first KNOWN wall run is taken once (anchor_geometry_from_door)
            if (inst->ai2_initialized and inst->ai2_belief.params().wall_len > 0.f)
            {
                const float w = pa.width, cw = pa.clear_width, t = pa.thickness, h = pa.height;
                anchor_geometry_from_door(*inst, pa);
                pa.width = w; pa.clear_width = cw; pa.thickness = t; pa.height = h;   // the run only: the rest stays the initialisation's
            }
        if (const rc::pragmatic::PragmaticAffordance* aff = crs ? &inst->aff_cross : nullptr;
            aff != nullptr and aff->node_id() != 0)
        {
            const int epoch = aff->claim().has_value() ? aff->claim()->epoch : -1;
            if (aff->claim().has_value() and aff->claim()->agent_node_id != 0)
                pa.consumer_id = aff->claim()->agent_node_id;
            if (pa.reinit_on_next_claim)
            {
                // The first claim on the door re-identified after a room switch: a new passage's start.
                if (const auto r = anchor_from_room(*inst, &pa.axis_sign); r.has_value())
                {
                    record_anchor_state(pa, "re-initialised: first claim after relink");
                    std::print("door_concept: [anchor] {}@robot RE-INITIALISED from the room: first {} claim after "
                               "the room-switch relink\n", pa.door_name, aff->kind());
                    pa.pose = r.value();
                    pa.init_pose = r.value();   // Task 11 fix 4
                    pa.bias = {};
                    pa.leaf_run.reset(); pa.seq = ++anchor_seq_;   // a re-initialised belief: the leaf is seeded from the room frame again
                    pa.view_lost_llr = 0.0;   // Task 17 add-on: a re-initialised belief, a new visibility record
                    pa.lost = {};   // Task D-B: a re-initialised belief starts the lost mode at its prior
                    refresh_anchor_geometry(*inst, pa);
                    pa.reinit_on_next_claim = false;
                    pa.retry = false;
                }
            }
            else if (aff->node_id() == pa.linked_aff)
            {
                if (epoch >= 0 and pa.linked_epoch >= 0 and epoch != pa.linked_epoch)
                {
                    if (pa.retry)
                        retry_broad_prior(*inst, pa, aff->kind());
                    else if (const auto r = anchor_from_room(*inst, &pa.axis_sign); r.has_value())
                    {
                        record_anchor_state(pa, std::format("re-initialised: epoch {} -> {}", pa.linked_epoch, epoch));
                        std::print("door_concept: [anchor] {}@robot RE-INITIALISED from the room: {} epoch {} → {}\n",
                                   pa.door_name, aff->kind(), pa.linked_epoch, epoch);
                        pa.pose = r.value();
                        pa.init_pose = r.value();   // Task 11 fix 4
                        pa.bias = {};
                        pa.leaf_run.reset(); pa.seq = ++anchor_seq_;   // a re-initialised belief: the leaf is seeded from the room frame again
                        pa.view_lost_llr = 0.0;   // Task 17 add-on: a re-initialised belief, a new visibility record
                        pa.lost = {};   // Task D-B: a re-initialised belief starts the lost mode at its prior
                        refresh_anchor_geometry(*inst, pa);
                    }
                }
                else if (pa.retry and claim_rose)
                    retry_broad_prior(*inst, pa, aff->kind());
            }
            else
            {
                record_anchor_state(pa, std::format("serves {} epoch {}: belief kept", aff->kind(), epoch));
                std::print("door_concept: [anchor] {}@robot now serves {} (epoch {}) — same anchor, belief kept\n",
                           pa.door_name, aff->kind(), epoch);
            }
            pa.linked_aff   = aff->node_id();
            pa.linked_epoch = epoch;
        }
    }
    if (pa.linked_aff != 0)
        pa.anchor->link_affordance(*G, pa.linked_aff);   // re-asserted every cycle (ruling 2); no write when present

    // ── PREDICT: the body twist moves the opening in the robot frame ─────────────────────────────────────────
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());
    const std::string robot_name = robot_node_name();
    const auto robot = robot_name.empty() ? std::nullopt : G->get_node(robot_name);
    std::optional<rc::rt::Twist> twist;
    if (robot.has_value())
        twist = rc::rt::robot_body_twist(*G, robot.value());
    // ⚠ Integrate body twist over producer SIM time (rc::rt::SimClockRate::interval_s), not wall time,
    // so simulator clock-rate skew or pauses do not over-integrate prediction or capture ages.
    auto sim_age_s = [&](std::int64_t wall_then) { return float(sim_clock_.interval_s(wall_then, now)); };
    if (twist.has_value() and pa.pose.stamp_ms > 0 and now > pa.pose.stamp_ms)
    {
        Eigen::Vector3f var = Eigen::Vector3f::Zero();   // [var_adv, var_side, var_rot]; none stated ⇒ none added
        if (const auto v = G->get_attrib_by_name<robot_current_speed_variance_att>(robot.value());
            v.has_value() and v->get().size() >= 3)
            var = {v->get()[0], v->get()[1], v->get()[2]};
        const float dt = sim_age_s(pa.pose.stamp_ms);
        const Eigen::Vector3f x_before = pa.pose.x;
        pa.pose = rc::interaction::predict(pa.pose, twist.value(), var, dt);
        // Task 10: the persistent bias moves with the same step (its misfit part decorrelating as the view changes).
        rc::door::transport_bias(pa.bias, x_before, twist->linear.x() * dt, twist->linear.y() * dt, twist->angular.z() * dt, pa.width);
        // The last SEEN posterior is carried by the same odometry (fix round 1: published while predicted, kAnchorPredictMs).
        // Task 11 fix 4: the not-seen wait pose's carry, exclusive (rc::door::carry_wait_poses).
        rc::door::carry_wait_poses(pa.seen_once, pa.seen_pose, pa.init_pose, twist.value(), var, dt);
        // The held mask frame (fix 1) moves with the ROBOT (odometry), not with the anchor's posterior.
        rc::door::carry_held_mask(pa.cam_hold, twist->linear.x() * dt, twist->linear.y() * dt, twist->angular.z() * dt);
    }
    // ★ ONE CLOCK: the anchor is stamped with system-clock epoch ms (provenance::now_ms), the clock
    //   read_affordance_anchor's staleness check uses. predict() copies the TWIST's stamp; overwrite it.
    pa.pose.stamp_ms = now;

    // ── THIS DOOR'S WALL RUN in anchor coordinates (Task 7, fix 2) ───────────────────────────────────────────
    // The run is [0, wall_len] from the belief's wall origin along wall_u (door_fitter's associate_wall); the anchor's
    // origin is the opening's centre and its x-axis is ±wall_u (axis_sign). Unknown run (no wall associated, len 0)
    // ⇒ ⚑ the FLAGGED default: the aperture ± one width each side. Task 9: the run is read with the pose
    // (anchor_geometry_from_door), in ANCHOR coordinates, so it stays the same physical wall whatever instance the anchor
    // is linked to later; only the axis sign is re-derived here, for the leaf belief below.
    if (inst != nullptr)
    {
        // The anchor's x-axis vs THIS instance's wall_u, re-derived every cycle (fix round 1): a relink to a mirrored
        // door instance (the entry mirror in the next room) can carry the opposite wall_u, and a sign latched at
        // creation would then flip [u_min, u_max]. Only the SIGN is read from the room frame — the anchor's pose is
        // not. No room transform this cycle ⇒ the last sign stands.
        {
            const Eigen::Vector2f wu = (inst->ai2_initialized ? inst->ai2_belief.params().wall_u : inst->aperture.wall_u).normalized();
            if (const std::string room = rc::room::current_room_frame(*G); not room.empty() and not robot_name.empty() and inner_eigen_)
                if (const auto T = inner_eigen_->get_transformation_matrix(room, robot_name, 0); T.has_value())
                {
                    const Eigen::Vector2d ax(std::cos(pa.pose.x.z()), std::sin(pa.pose.x.z()));
                    const Eigen::Vector2f ax_room = (T->linear().topLeftCorner<2, 2>() * ax).cast<float>();
                    if (const float d = ax_room.dot(wu); d != 0.f) pa.axis_sign = d > 0.f ? 1.f : -1.f;
                }
        }
    }
    if (pa.wall_u_max <= pa.wall_u_min)
    {
        pa.wall_u_min = -1.5f * pa.width;
        pa.wall_u_max = 1.5f * pa.width;
    }

    // Two-mode lost filter (door_anchor_open.h AnchorLostMode): while cross is claimed (before room switch),
    // IMM-mix room init into prior before the update and combine published pose + p_view after the update.
    const bool lost_active = inst != nullptr and crs and not pa.crossing_through;
    std::optional<rc::interaction::RelPose> lost_room;
    if (lost_active)
    {
        float side_unused = pa.axis_sign;   // the room init's own near side (Task 21), not written back
        lost_room = anchor_from_room(*inst, &side_unused, false);
    }
    // A capture this cycle ⇒ an update: the mode's transition and the IMM mixing come first (the rays are then selected
    // around the mixed prior).
    float lost_w = 0.f;
    if ((lidar_ingestor_ and lidar_ingestor_->bpearl_robot_stamp_ms() > pa.last_lidar_stamp)
        or (mask_ingestor_ and mask_ingestor_->packet().valid and mask_ingestor_->packet().frame_id != pa.last_mask_frame))
        lost_w = rc::door::lost_mode_predict(pa.lost, pa.pose, &pa.bias, lost_room.has_value() ? &lost_room.value() : nullptr,
                                             pa.clear_width);

    // ── UPDATE: bpearl rays + the door mask, in the ROBOT frame OF NOW, each capture used once ──────────────
    // ★ STEP 0 (Task 7) — ONE EPOCH. The anchor is predicted to `now`; a sweep is restaged at its CAPTURE stamp and a
    //   mask at ITS capture stamp, i.e. in the robot frame of THEN. Both are brought forward to now with the same body
    //   twist the anchor is predicted by (to_now). A robot turning at 0.5 rad/s with a capture 100 ms old saw the
    //   wall 0.05 rad away from where the anchor (rightly) expects it.
    std::vector<Eigen::Vector3f> rays, mask_pts, helios_rays;   // helios_rays: the wall above the lintel (below)
    std::vector<Eigen::Vector3f> wall_pts;   // the frame's points (bpearl + helios above the lintel) for the wall-then-hole pose
    Eigen::Vector3f lidar_origin = Eigen::Vector3f::Zero(), helios_origin = Eigen::Vector3f::Zero();
    const Eigen::Vector2f c = pa.pose.x.head<2>();
    if (lidar_ingestor_ and lidar_ingestor_->bpearl_robot_stamp_ms() > pa.last_lidar_stamp)
    {
        pa.last_lidar_stamp = lidar_ingestor_->bpearl_robot_stamp_ms();
        const float age_s = sim_age_s(pa.last_lidar_stamp);
        const rc::rt::Twist tw = twist.value_or(rc::rt::Twist{});
        if (not pa.frames_checked_rays)
            pa.frames_checked_rays = check_anchor_ray_frames(robot_name, age_s, tw);
        lidar_origin = to_now(lidar_ingestor_->origin_bpearl_robot(), tw, age_s);
        // The wall band, plus the floor returns that went THROUGH the predicted opening (rc::door::keep_floor_return:
        // through the opening's span, inside the height band, landed beyond the far face by more than the prior's
        // depth σ — so a mis-predicted shut door cannot read open), within kRayReachM of the opening.
        std::vector<Eigen::Vector3f> sweep_now;
        sweep_now.reserve(lidar_ingestor_->sweep_bpearl_robot().size());
        for (const auto& p_then : lidar_ingestor_->sweep_bpearl_robot()) sweep_now.push_back(to_now(p_then, tw, age_s));
        rays = rc::door::select_anchor_rays(pa.pose, pa.width, pa.thickness, kFloorBandM, pa.height, lidar_origin,
                                            sweep_now, kRayReachM);
        wall_pts = sweep_now;
        // Helios returns above the lintel (moved to now, within kRayReachM) feed wall_pts for wall-then-hole.
        if (pa.height > 0.f and not lidar_ingestor_->sweep_helios_robot().empty())
        {
            const float age_h = sim_age_s(lidar_ingestor_->helios_robot_stamp_ms());
            helios_origin = to_now(lidar_ingestor_->origin_helios_robot(), tw, age_h);
            const Eigen::Vector2f c = pa.pose.x.head<2>();
            for (const auto& p_then : lidar_ingestor_->sweep_helios_robot())
                if (p_then.z() > pa.height)
                    if (const Eigen::Vector3f p = to_now(p_then, tw, age_h); (p.head<2>() - c).norm() <= kRayReachM)
                        helios_rays.push_back(p);
            wall_pts.insert(wall_pts.end(), helios_rays.begin(), helios_rays.end());
        }
    }
    // The zed: its pose in the robot frame (static mount) and its frustum, for the mask AND the camera visibility.
    rc::door::CameraFrustum cam;
    std::optional<Eigen::Matrix4d> robot_T_zed;
    if (not robot_name.empty() and inner_eigen_)
        if (const auto T = inner_eigen_->get_transformation_matrix(robot_name, "zed", 0); T.has_value())   // static: ts==0, main-thread instance
        {
            robot_T_zed = T->matrix();
            if (const auto zed = G->get_node("zed"); zed.has_value())
            {
                float half_fov = 0.f;
                const auto wpx = G->get_attrib_by_name<cam_rgb_width_att>(zed.value());
                const auto fx  = G->get_attrib_by_name<cam_rgb_focalx_att>(zed.value());
                if (wpx.has_value() and fx.has_value() and fx.value() > 0)
                    half_fov = std::atan(0.5f * float(wpx.value()) / float(fx.value()));
                else if (const auto fov = G->get_attrib_by_name<cam_fov_att>(zed.value()); fov.has_value())
                    half_fov = 0.5f * fov.value();
                if (half_fov > 0.f)
                {
                    cam.known     = true;
                    cam.origin    = robot_T_zed->block<2, 1>(0, 3).cast<float>();
                    cam.forward   = robot_T_zed->block<2, 1>(0, 1).cast<float>().normalized();   // zed y = DEPTH
                    cam.half_fov  = half_fov;
                    cam.max_range = kZedMaxRangeM;
                }
            }
        }
    bool new_mask_frame = false;          // Task 8 fix 1: a NEW mask frame was consumed this cycle (door slice or not)
    std::int64_t mask_stamp = now;        // ...captured at
    if (mask_ingestor_ and robot_T_zed.has_value())
        if (const auto& pkt = mask_ingestor_->packet(); pkt.valid and pkt.frame_id != pa.last_mask_frame)
        {
            pa.last_mask_frame = pkt.frame_id;
            new_mask_frame = true;
            if (pkt.timestamp_ms > 0) mask_stamp = std::int64_t(pkt.timestamp_ms);
            const float age_s = pkt.timestamp_ms > 0 ? sim_age_s(std::int64_t(pkt.timestamp_ms)) : 0.f;
            const rc::rt::Twist tw = twist.value_or(rc::rt::Twist{});
            if (not pa.frames_checked_mask)
                pa.frames_checked_mask = check_anchor_mask_frames(robot_name, *robot_T_zed);
            const Eigen::Matrix4d& M = *robot_T_zed;
            // The door slice nearest the PREDICTED opening (robot frame); a misplaced one loses its pull
            // through the Student-t tail inside update_door_anchor, not through a gate here.
            float best = std::numeric_limits<float>::infinity();
            for (const auto& sl : pkt.slices)
            {
                if (sl.label != "door" or not sl.may_fit_geometry() or sl.support_end <= sl.support_begin
                    or sl.support_end > pkt.support_points_cam.size())
                    continue;
                std::vector<Eigen::Vector3f> pts;
                pts.reserve(sl.support_end - sl.support_begin);
                Eigen::Vector2f mean = Eigen::Vector2f::Zero();
                for (std::size_t i = sl.support_begin; i < sl.support_end; ++i)
                {
                    const auto& q = pkt.support_points_cam[i];
                    const Eigen::Vector4d r = M * Eigen::Vector4d(q.x(), q.y(), q.z(), 1.0);
                    pts.push_back(to_now(Eigen::Vector3f(float(r.x()), float(r.y()), float(r.z())), tw, age_s));
                    mean += pts.back().head<2>();
                }
                mean /= float(pts.size());
                if (const float dist = (mean - c).norm(); dist < best) { best = dist; mask_pts = std::move(pts); }
            }
        }
    rc::door::AnchorEvidence ev;
    const bool measured = not rays.empty() or mask_pts.size() >= 2;
    const rc::interaction::RelPose prior_pose = pa.pose;   // for the frame record (fix 3)
    const rc::door::AnchorBias prior_bias = pa.bias;       // ...and the bias factor handed with it (record v4)
    rc::door::LeafPrior leaf;                              // the door's leaf belief (below), also recorded
    rc::door::AnchorStaging staging;                       // the update's two budgeted ray sets, for the frame record
    if (measured)
    {
        // The door's own P(open) (its leaf-angle posterior): what the visibility check predicts in the opening — a gap
        // or a leaf. Unknown this cycle ⇒ the last known value; never known ⇒ 0.5.
        // Right after an `open` command the leaf-angle posterior is withheld on purpose (phi_from_command: our own
        // request is not EVIDENCE that the door opened). For the visibility check — what the opening is EXPECTED to
        // look like — the commanded state is exactly the right prediction: π = passability under N(phi_est, σ_φ).
        const auto& pg = cfg_.pragmatic;
        // (Task 11 fix round 1: inst->interaction.p_open already carries this anchor's beams, through the φ posterior.)
        if (inst != nullptr and inst->interaction.p_open_known)
            pa.p_open_belief = std::clamp(inst->interaction.p_open, 0.f, 1.f);
        else if (inst != nullptr and inst->phi_from_command and pg.phi_sigma_rad > 0.f)
        {
            std::vector<std::pair<float, float>> curve;
            for (int i = -8; i <= 8; ++i)
            {
                const float z = 0.25f * float(i);
                curve.emplace_back(std::clamp(inst->phi_est + z * pg.phi_sigma_rad, 0.f, std::clamp(cfg_.phi_max_rad, 0.f, float(M_PI))),
                                   std::exp(-0.5f * z * z));
            }
            if (const auto p = rc::door::passable_prob(curve, inst->aperture.w, pg.robot_passage_width_m + pg.passage_margin_m);
                p.has_value())
                pa.p_open_belief = std::clamp(*p, 0.f, 1.f);
        }
        // The swung leaf, from the door's own belief (hinge, swing side, φ), in ANCHOR coordinates: the hinge jamb is
        // the near edge (−w/2 along wall_u) or the far one, and the anchor's axes are ±(wall_u, across_u) (axis_sign).
        // Fix round 4: a BELIEF, marginalised per frame by update_door_anchor — hinge × swing × φ over the door's whole
        // range, plus a "not as believed" branch (LeafPrior::p_not_as_believed). door_concept carries NO posterior over
        // hinge / swing (they are Openable config pins or a side inherited from the other room; the M2 hypotheses are
        // not built), so p_hinge = p_swing = 0.5 then (superseded: see the try103 note below). Without an AI2 belief φ is unknown too.
        // (Task 11: the hinge now HAS a posterior — DoorInstance::hinge_llr, and inst->leaf.hinge is its MAP jamb. It is
        //  deliberately not passed as p_hinge yet: the anchor update is Task 10's, and its uniform hinge already lets the
        //  beams decide per frame. σ(hinge_llr) is the value to pass when that is revisited.)
        if (inst != nullptr)
        {
            const float near = inst->leaf.hinge == rc::door::HingeSide::Near ? 1.f : -1.f;
            const float phi_max = std::clamp(cfg_.phi_max_rad, 0.f, float(M_PI));   // the door model's hinge travel
            leaf.known     = true;
            leaf.hinge_u   = pa.axis_sign * (near > 0.f ? -0.5f : 0.5f) * pa.clear_width;   // fix round 1: a casing's inner face
            leaf.len       = pa.clear_width;
            leaf.dir_u     = pa.axis_sign * near;
            leaf.swing_y   = pa.axis_sign * inst->leaf.swing;
            leaf.phi_max   = phi_max;
            leaf.phi_known = inst->ai2_initialized or pa.leaf_run.valid();
            // The leaf is carried RIGID in the anchor frame from frame to frame: its phi is this anchor's own last posterior
            // once there is one, the room-frame belief only before (spec 2026-10-31). The prior's WIDTH stays the config's
            // phi_sigma: the posterior's own sigma would count one view seen again as fresh evidence (it would collapse to
            // the grid while parked), and the "not as believed" branch still finds a leaf that moved.
            leaf.phi       = std::clamp(pa.leaf_run.valid() ? pa.leaf_run.phi() : inst->phi_est, 0.f, phi_max);
            leaf.phi_sigma = std::max(0.f, pg.phi_sigma_rad);
            // Door's own hinge/swing posteriors signed relative to leaf.hinge / leaf.swing.
            const auto sigm = [](float x) { return 1.f / (1.f + std::exp(-x)); };
            const bool hinge_same = not inst->hinge_llr_ref.has_value() or *inst->hinge_llr_ref == inst->leaf.hinge;
            const bool swing_same = not inst->swing_llr_ref.has_value() or (*inst->swing_llr_ref > 0.f) == (inst->leaf.swing > 0.f);
            leaf.p_hinge   = sigm(hinge_same ? inst->hinge_llr : -inst->hinge_llr);
            leaf.p_swing   = sigm(swing_same ? inst->swing_llr : -inst->swing_llr);
        }
        // update_door_anchor provides leaf posterior, P(door in view), and ray counts; pose is computed below via wallgap.
        auto [post, e] = rc::door::update_door_anchor(pa.pose, pa.width, pa.thickness, pa.wall_u_min, pa.wall_u_max,
                                                      lidar_origin, rays, mask_pts, cam, pa.p_open_belief, leaf, kFloorBandM,
                                                      &staging, &pa.bias);
        // Pose via wall-then-hole (door_wall_gap.h): wall direction from room/wall node (minus positional kSigmaModel.z),
        // wall offset from above-lintel/beside-opening points, then opening gap on the wall plane.
        {
            rc::door::wallgap::Params wp;
            wp.width = pa.width; wp.thickness = pa.thickness; wp.lintel = pa.height; wp.floor_z = kFloorBandM;
            rc::interaction::RelPose wg_prior = prior_pose;
            if (inst != nullptr)
                if (const auto rv = anchor_from_room(*inst, nullptr, false); rv.has_value() and std::isfinite(rv->x.z()))
                {
                    float yaw = rv->x.z();
                    // Align to the room's current wall node yaw (mod pi) rather than birth-time wall_u.
                    if (const auto wy = door_wall_node_yaw(*inst); wy.has_value())
                    {
                        float dw = rc::interaction::wrap_pi(wy.value() - inst->aperture.yaw());
                        if (std::abs(dw) > float(M_PI_2)) dw = rc::interaction::wrap_pi(dw + float(M_PI));
                        yaw = rc::interaction::wrap_pi(yaw + dw);
                    }
                    if (std::abs(rc::interaction::wrap_pi(yaw - prior_pose.x.z())) > float(M_PI_2)) yaw = rc::interaction::wrap_pi(yaw + float(M_PI));
                    wg_prior.x.z() = yaw;
                    // Subtract positional kSigmaModel.z^2 so yaw prior reflects localiser heading uncertainty.
                    if (std::isfinite(rv->P(2, 2)))
                        wg_prior.P(2, 2) = std::max(1e-6f, rv->P(2, 2) - kSigmaModel.z() * kSigmaModel.z());
                    pa.wall_yaw_prior = wg_prior.x.z();
                    pa.wall_yaw_prior_sigma = std::sqrt(wg_prior.P(2, 2));
                }
                else { pa.wall_yaw_prior = pa.wall_yaw_prior_sigma = std::numeric_limits<float>::quiet_NaN(); }
            const auto wm = rc::door::wallgap::measure(wg_prior, wall_pts, wp);
            post = rc::door::wallgap::fuse(wg_prior, wm, wp);
        }
        post.stamp_ms = now;
        pa.pose = post;
        ev = e;
        if (e.leaf_post)
        {
            // Seed running leaf angle from door_concept's belief; update only when leaf swings toward
            // the robot's side (⚑ modelling simplification: far-side leaf treated as unobserved).
            if (inst != nullptr and inst->ai2_initialized) pa.leaf_run.seed(inst->phi_est);
            // the robot's side of the plane: its origin along the anchor's normal n = (-sin yaw, cos yaw) (< 0: the near side)
            const float s_robot = std::sin(prior_pose.x.z()) * prior_pose.x.x() - std::cos(prior_pose.x.z()) * prior_pose.x.y();
            if (leaf.known and leaf.swing_y * s_robot > 0.f)
                pa.leaf_run.add(e.leaf_phi, e.leaf_p_hinge, e.leaf_p_swing, e.p_view);
        }
    }
    // ── Task 8 fix 1 (fix round 1): the last mask frame is HELD within the controller's staleness window ───────────
    //    A new frame replaces it (no door slice ⇒ no points: the camera looked and saw none). Its camera term is
    //    recomputed at the CURRENT posterior every measured cycle, so the published p_view stays the published pose's.
    if (new_mask_frame) rc::door::hold_mask_frame(pa.cam_hold, mask_pts, mask_stamp);
    if (measured)
    {
        ev.p_cam  = rc::door::held_camera_view(pa.cam_hold, now, rc::interaction::kAnchorStaleMs, cam, pa.width, pa.pose);
        ev.p_view = rc::door::combine_view(ev.p_lidar, ev.p_cam);
        // Task 17 add-on: a measured frame is a frame the belief predicted the doorway in — its p_view is evidence about it.
        if (pa.view_llr_stamp_ms > 0)
            pa.view_lost_llr += rc::door::view_lost_llr_step(ev.p_view, 1e-3 * double(now - pa.view_llr_stamp_ms),
                                                             1e-3 * double(rc::interaction::kAnchorPredictMs));
        // Feed anchor beams into door_concept's phi/hinge/swing likelihood only when p_view >= kPublishViewLevel
        // (prevents aliased poses from polluting accumulating hinge/swing log-odds).
        if (not rays.empty() and inst != nullptr and inst->ai2_initialized and leaf.known
            and rc::door::anchor_frame_is_leaf_evidence(ev.p_view, kPublishViewLevel))
        {
            const auto g = rc::door::phi_grid(cfg_.phi_max_rad, cfg_.phi_step_rad);
            auto ac = rc::door::anchor_phi_loglik(pa.pose, pa.width, pa.thickness, leaf, lidar_origin, rays, ev.p_view,
                                                  g.lo, g.hi, g.n);
            inst->anchor_phi_ll       = std::move(ac.ll_this);
            inst->anchor_phi_ll_other = std::move(ac.ll_other);
            inst->anchor_phi_hinge    = inst->leaf.hinge;   // the jamb `leaf` was built from
            inst->anchor_swing_llr    = float(ac.swing_llr); // Task 12 fix D: this frame's swing evidence…
            inst->anchor_phi_swing    = inst->leaf.swing;    // …relative to the swing `leaf` was built from
        }
        if (not pa.az_logged and ev.az_step > 0.f)
        {
            pa.az_logged = true;
            std::print("door_concept: [anchor] {}@robot: the bpearl's measured azimuth step is {:.3f} deg ({} rays this frame)\n",
                       pa.door_name, ev.az_step * 180.f / float(M_PI), rays.size());
        }
    }
    pa.view_llr_stamp_ms = now;   // every cycle: unmeasured time passes and carries no evidence (Task 17 add-on)
    // Task D-B, step 2: this update's view evidence on the lost mode (a NEW view counts), the room snapshot, and the pose to
    // PUBLISH — the two modes combined, with the combined P(door in view) (I4: a pose that is mostly the room's is not "seen"
    // because the TRACKER sees something).
    if (measured) rc::door::lost_mode_view(pa.lost, pa.pose, ev.p_view, pa.clear_width);
    rc::interaction::RelPose published = pa.pose;
    float p_view_pub = ev.p_view;
    if (lost_room.has_value())
    {
        const auto le = rc::door::lost_mode_posterior(pa.lost, pa.pose, lost_room.value(), pa.clear_width);
        published = rc::door::lost_mode_output(pa.pose, lost_room.value(), pa.lost.p);
        published.stamp_ms = now;
        if (measured)
        {
            const auto vr = rc::door::door_view(lost_room.value(), pa.width, pa.thickness, pa.wall_u_min, pa.wall_u_max, lidar_origin,
                                                rays, mask_pts, cam, pa.p_open_belief, leaf, kFloorBandM);
            const float pc_room = rc::door::held_camera_view(pa.cam_hold, now, rc::interaction::kAnchorStaleMs, cam, pa.width, lost_room.value());
            p_view_pub = rc::door::anchor_view_mixture(ev.p_view, rc::door::combine_view(vr.p_lidar, pc_room), pa.lost.p);
        }
        // Logged per tenth of P(lost) — a LOG quantisation, not a decision: the filter and the output are continuous.
        if (const int decile = int(std::floor(10.f * pa.lost.p)); decile != pa.lost_logged_decile)
        {
            pa.lost_logged_decile = decile;
            Eigen::Vector3f dv = published.x - pa.pose.x;
            dv.z() = rc::interaction::wrap_pi(dv.z());
            record_anchor_state(pa, std::format("lost P {:.2f} (d2 {:.1f}, room log-ratio {:+.1f}, mix {:.2f}): published ({:+.3f},{:+.3f},{:+.3f})",
                                                pa.lost.p, le.d2, le.room_llr, lost_w, published.x.x(), published.x.y(), published.x.z()));
            std::print("door_concept: [anchor] {}@robot P(lost) {:.2f} — Mahalanobis² {:.1f} to the room init (log-ratio {:+.1f}), "
                       "filtered mode log-odds {:+.2f}; tracker ({:+.2f},{:+.2f},{:+.2f}), published {:.2f} m / {:+.1f}° from it toward the room\n",
                       pa.door_name, pa.lost.p, le.d2, le.room_llr, pa.lost.q_logodds,
                       pa.pose.x.x(), pa.pose.x.y(), pa.pose.x.z(),
                       dv.head<2>().norm(), dv.z() * 57.2958f);
        }
    }
    // ── Task 8 fix 3: the frame record (etc/anchor_frames.bin) — every measured cycle, inputs and outputs ──────────
    //    Only when DoorConcept.AnchorFrameRecord opened it (final review I-4): building a Frame is not free either.
    if (measured and anchor_frames_.is_open())
    {
        rc::door::rec::Frame fr;
        fr.t_ms = now;
        fr.prior = prior_pose;
        fr.bias  = prior_bias;
        fr.width = pa.width; fr.thickness = pa.thickness; fr.wall_u_min = pa.wall_u_min; fr.wall_u_max = pa.wall_u_max;
        fr.floor_below = kFloorBandM;
        fr.lidar_origin = lidar_origin;
        fr.staging = std::move(staging);
        fr.mask = mask_pts;
        fr.cam = cam;
        fr.leaf = leaf;
        fr.pi_open = pa.p_open_belief;
        fr.post = pa.pose;
        fr.helios = helios_rays;          // v5: what door_wall_gap.h saw above the lintel
        fr.helios_origin = helios_origin;
        fr.anchor_seq = pa.seq;                                                       // v6
        fr.wall_yaw_prior = pa.wall_yaw_prior; fr.wall_yaw_prior_sigma = pa.wall_yaw_prior_sigma;
        fr.p_lidar = ev.p_lidar; fr.p_cam = ev.p_cam; fr.p_view = ev.p_view;
        fr.lidar_open = ev.lidar_open; fr.lidar_door = ev.lidar_door; fr.lidar_wall = ev.lidar_wall;
        const bool was_capped = anchor_frames_.capped();
        anchor_frames_.append(fr);
        if (anchor_frames_.capped() and not was_capped)
            std::print("door_concept: [anchor] etc/anchor_frames.bin reached its {} MB cap — frame recording stopped for this run\n",
                       rc::door::rec::kMaxBytes / (1024 * 1024));
    }

    // ── WRITE (Task 7, fix 3): only on a cycle whose update consumed evidence of a door IN VIEW ─────────────────
    // Between observations the belief is predicted (above) but not published; the edge then ages past
    // kAnchorStaleMs and the controller drops back to the room route. The anchor node itself stays.
    const bool publish = measured and p_view_pub >= kPublishViewLevel;   // Task D-B (I4): the PUBLISHED pose's view
    if (measured and publish != pa.publishing)   // a transition is judged on a MEASURED cycle only
    {
        pa.publishing = publish;
        std::print("door_concept: [anchor] {}@robot {} publishing — P(door in view) {:.2f} (p_lidar {:.2f} = opening {:.2f} · "
                   "P(door) {:.2f} · walls {:.2f}; p_cam {:.2f})\n",
                   pa.door_name, publish ? "RESUMED" : "PAUSED", p_view_pub, ev.p_lidar, ev.lidar_open, ev.lidar_door,
                   ev.lidar_wall, ev.p_cam);
    }
    // ── Fix round 1 (user-approved): the softer rule near the door — while the CROSS is claimed and the doorway has been
    //    seen in this passage, the last seen posterior, carried by odometry with its covariance grown by the motion, is
    //    published for up to kAnchorPredictMs after the last sighting (rc::door::anchor_publish_decision). The anchor
    //    node's unseen_time says how old that sighting is (0 = seen): the controller tells seen from predicted by it.
    //    An unmeasured cycle changes nothing about what was last seen: a Seen mode is not rewritten (as before), a
    //    Predicted one goes on until its window ends.
    // ★ Task 12 fix B: the predicted window bounds the CHARGED unseen time — wall time weighted by P(out of the doorway band)
    //   at the predicted pose (rc::door::anchor_doorway_band / anchor_unseen_charge): inside the band "not seen" is what
    //   the geometry predicts, and the carried pose's covariance grows with the motion, not with the wait.
    if (publish) { pa.seen_once = true; pa.last_seen_ms = now; pa.seen_pose = published; pa.unseen_charge_ms = 0; }
    else if (pa.charge_stamp_ms > 0)
    {
        pa.unseen_charge_ms = rc::door::anchor_unseen_charge(pa.unseen_charge_ms, now - pa.charge_stamp_ms,
                                                             rc::door::anchor_doorway_band(pa.seen_pose, cfg_.pragmatic.cross_clearance_m));
        // Fix round 1 (I-1): an unseen second re-tests nothing, inside the band too — the carried pose's covariance grows
        // toward the anchor's MEASURED under-coverage (rc::interaction::grow_unseen), so the servo slows on an old sighting.
        if (pa.seen_once)
            rc::interaction::grow_unseen(pa.seen_pose, 1e-3f * float(now - pa.charge_stamp_ms),
                                         1e-3f * float(rc::interaction::kAnchorPredictMs));
    }
    pa.charge_stamp_ms = now;
    const auto mode = (measured or pa.mode == rc::door::AnchorPublish::Predicted)
        ? rc::door::anchor_publish_decision(publish, crs_pub, pa.seen_once, pa.unseen_charge_ms, rc::interaction::kAnchorPredictMs)
        : pa.mode;
    if (mode != pa.mode)
    {
        record_anchor_state(pa, std::format("publish mode {} -> {}", static_cast<int>(pa.mode), static_cast<int>(mode)));
        if (mode == rc::door::AnchorPublish::Predicted)
            std::print("door_concept: [anchor] {}@robot PREDICTED — not seen now, the cross is claimed: publishing the last seen "
                       "pose carried by odometry (for ≤ {} ms of unseen time OUTSIDE the doorway band; P(in band) now {:.2f})\n",
                       pa.door_name, rc::interaction::kAnchorPredictMs,
                       rc::door::anchor_doorway_band(pa.seen_pose, cfg_.pragmatic.cross_clearance_m));
        else if (pa.mode == rc::door::AnchorPublish::Predicted)
            std::print("door_concept: [anchor] {}@robot predicted publication ended — {}\n", pa.door_name,
                       mode == rc::door::AnchorPublish::Seen ? "seen again" : "unseen beyond kAnchorPredictMs, or the cross ended");
        pa.mode = mode;
    }
    // Task 21: after the room switch, once the predicted window is spent the anchor is no longer driven on — the passage is
    // over (the same kAnchorPredictMs bound that ended its publication; rc::door::passage_over_after_through).
    if (rc::door::passage_over_after_through(pa.crossing_through, false,
                                             pa.seen_once and pa.unseen_charge_ms > rc::interaction::kAnchorPredictMs))
    {
        remove_passage_anchor("the passage is over (through the room switch): the predicted window is spent");
        return;
    }
    bool wrote = false;
    // Final review I-2: every block is stamped monotonically; "drive on it" / "only look at it" is the node's drivable mark
    // (Anchor::set_drivable — written AFTER a drivable block, BEFORE a wait pose; interaction_anchor.h says why).
    if (measured and mode == rc::door::AnchorPublish::Seen)
        wrote = pa.anchor->write(*G, published) and pa.anchor->set_unseen_ms(*G, 0) and pa.anchor->set_drivable(*G, true);
    else if (mode == rc::door::AnchorPublish::Predicted)
    {
        rc::interaction::RelPose out = pa.seen_pose;
        out.stamp_ms = now;   // fresh by the controller's staleness rule; unseen_time says it is a prediction
        wrote = pa.anchor->write(*G, out) and pa.anchor->set_unseen_ms(*G, int(now - pa.last_seen_ms))
            and pa.anchor->set_drivable(*G, true);
    }
    else if (mode == rc::door::AnchorPublish::None and pa.last_seen_ms < now - rc::interaction::kAnchorStaleMs)
    {
        // Write non-drivable wait pose (clear drivable FIRST, then write monotonically stamped pose)
        // using wait_pose(seen_pose or init_pose, NEVER unverified pa.pose).
        rc::interaction::RelPose out = rc::door::wait_pose(pa.seen_once, pa.seen_pose, pa.init_pose);
        out.stamp_ms = now;
        wrote = pa.anchor->set_drivable(*G, false) and pa.anchor->write(*G, out)
            and pa.anchor->set_unseen_ms(*G, int(std::min<std::int64_t>(now - pa.last_seen_ms, std::numeric_limits<int>::max())));
    }
    // ── Task 12 fix A: the SWUNG LEAF on the anchor, in anchor coordinates (interaction_anchor/anchor_leaf.h) — the door's
    //    own belief (MAP hinge, swing, φ and its posterior σ), as the anchor update's LeafPrior builds it, so the controller's
    //    guards know the obstacle the LiDAR self-filter hides and aim at the clear gap beside it. Not known (no leaf belief,
    //    φ not measured) ⇒ the attributes are REMOVED, never a sentinel.
    if (wrote)
    {
        // Fix round 1 (I-4): every hinge × swing hypothesis with its probability (σ of the door's hinge / swing log-odds),
        // so the guards weigh the minority leaf too and the cross line moves only as far as the MAP is believed.
        std::vector<rc::interaction::AnchorLeaf> al;
        if (inst != nullptr and ((inst->ai2_initialized and inst->interaction.phi_known) or pa.leaf_run.valid()))
        {
            const float near = inst->leaf.hinge == rc::door::HingeSide::Near ? 1.f : -1.f;
            const float phi_max = std::clamp(cfg_.phi_max_rad, 0.f, float(M_PI));
            const float sy = pa.axis_sign * inst->leaf.swing;
            al = rc::interaction::anchor_leaf_hypotheses(pa.axis_sign * (near > 0.f ? -0.5f : 0.5f) * pa.clear_width,
                                                         sy * 0.5f * pa.thickness, pa.axis_sign * near, sy, pa.clear_width,
                                                         std::clamp(pa.leaf_run.valid() ? pa.leaf_run.phi() : inst->phi_est, 0.f, phi_max),
                                                         pa.leaf_run.valid() ? pa.leaf_run.sigma(cfg_.pragmatic.phi_sigma_rad) : inst->phi_sigma,
                                                         // Hinge/swing from door_concept's belief (per-frame rays flip when viewed from far side).
                                                         inst->hinge_llr, inst->swing_llr);
            // Task 5b: onto the leaf plane door_concept believes in (DoorBeliefState::d, relative to the wall the anchor
            // registers) — the controller's known-obstacle leaf and this agent's model are one (door_anchor_leaf_plane.h).
            rc::door::place_leaves_on_plane(al, rc::door::anchor_leaf_plane_y(inst->ai2_belief.recess(), inst->wall_reg.depth,
                                                                              inst->wall_reg.ok, pa.axis_sign));
        }
        if (not al.empty() != pa.leaf_published)
        {
            pa.leaf_published = not al.empty();
            record_anchor_state(pa, al.empty() ? "leaf withdrawn" : "leaf carried");
            if (not al.empty())
                std::print("door_concept: [anchor] {}@robot carries its leaf: MAP hinge ({:+.2f},{:+.2f}) free edge ({:+.2f},{:+.2f}) "
                           "[anchor frame], phi {:.0f} deg σ {:.1f} deg, P(MAP) {:.2f} (hinge log-odds {:+.1f}, swing {:+.1f})\n",
                           pa.door_name, al[0].hinge.x(), al[0].hinge.y(), al[0].tip.x(), al[0].tip.y(), al[0].phi * 57.2958f,
                           al[0].sigma_phi * 57.2958f, al[0].p, inst->hinge_llr, inst->swing_llr);
            else
                std::print("door_concept: [anchor] {}@robot leaf withdrawn — no leaf angle measured\n", pa.door_name);
        }
        pa.anchor->set_leaves(*G, al);
    }
    // Task D-B: the lost belief on the anchor node, obj_exist_prob = 1 − P(lost) (Anchor::set_lost_prob; written on a change) —
    // ONLY while the check runs (I3), with the block it describes; otherwise the attribute is REMOVED at once — also on a cycle
    // that writes no edge (the claim just ended): "not stated", never a stale number (fix round 2).
    if (lost_room.has_value()) { if (wrote) pa.anchor->set_lost_prob(*G, pa.lost.p); }
    else pa.anchor->clear_lost_prob(*G);   // written only on a change
    const bool alive = wrote or G->has_node(pa.anchor->id());
    if (not alive)
    {
        std::print("door_concept: [anchor] {}@robot vanished from the graph — forgetting it\n", pa.door_name);
        decision_log_.record(rc::door::DoorDecisionKind::AnchorRemoved, passage_anchor_->door_id, passage_anchor_->door_name,
                           0, 0, 0, passage_anchor_->linked_epoch, "vanished from the graph");
        passage_anchor_.reset();   // nothing left to remove; a fresh claim re-creates it
        return;
    }

    // ── LOG: one row per cycle while the anchor exists. -1 in the evidence columns = nothing measured this cycle
    //    (a sentinel OUTSIDE every column's range: counts ≥ 0, p_open ∈ (0,1), camera_nis ≥ 0, p_view ∈ [0,1]).
    if (anchor_log_.is_open())
    {
        const auto& P = pa.pose.P;
        anchor_log_ << now << ',' << pa.pose.x.x() << ',' << pa.pose.x.y() << ',' << pa.pose.x.z() << ','
                    << std::sqrt(std::max(0.0f, P(0, 0))) << ',' << std::sqrt(std::max(0.0f, P(1, 1))) << ','
                    << std::sqrt(std::max(0.0f, P(2, 2))) << ','
                    << (measured ? ev.n_through : -1) << ',' << (measured ? ev.n_blocked : -1) << ','
                    << (measured ? ev.n_short : -1) << ',' << (measured ? ev.p_open : -1.0f) << ','
                    << (measured ? ev.camera_nis : -1.0f) << ',' << (measured ? ev.p_view : -1.0f) << ',' << pa.lost.p << '\n';
        // Final review I-4: batched, not per row (request_shutdown closes the stream, flushing the tail).
        if (++anchor_log_rows_ % rc::door::rec::kAnchorRecordFlushEvery == 0) anchor_log_.flush();
    }
}
