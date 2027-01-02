// door_fit.cpp — see door_fit.h.
#include "door_fit.h"
#include <tuple>
#include "door_core.h"                  // point_in_polygon — shared containment rule
#include "../door_slide_prior.h"         // leaf field's slide prior, var(s + b)
#include "../door_standpoint.h"
#include "../door_body_evidence.h"     // robot body in the aperture as evidence about the leaf
#include "../door_phi_posterior.h"      // pure phi channel functions
#include "../door_opening_edges.h"      // wall registration, opening through-span, registration offset
#include "../door_support_bank.h"       // rc::support_bank:: adapter (shared bank)
#include "../door_leaf_memory.h"       // leaf side as a remembered probability

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <locale>
#include <numeric>
#include <sstream>

namespace rc::door::core
{
namespace
{
// One view, one observation (door_view_pool.h similarity): credit a look from `cam` at the aperture by
// its novelty (1 - sim) relative to the last credited view (bearing in angular half-size units, range in
// half-diagonal units), minus credit already granted since that anchor. Moves the anchor once novelty ~ 1.
// Shared by the mask frame (bearing_view_*) and the low-LiDAR along-wall span (along_view_*).
float credit_view(std::optional<Eigen::Vector2f>& anchor, float& credited, const Eigen::Vector2f& cam, const rc::door::Aperture& ap)
{
    const Eigen::Vector2f dc = ap.centre_xy();
    const float Rd = std::max(1e-3f, 0.5f * std::hypot(ap.w, ap.h));
    float novelty = 1.0f;
    if (anchor.has_value())
    {
        const Eigen::Vector2f v0 = *anchor - dc, v1 = cam - dc;
        const float d1 = std::max(1e-3f, v1.norm());
        const float half = std::max(std::atan2(Rd, d1), 1e-3f);
        const float db = std::remainder(std::atan2(v1.y(), v1.x()) - std::atan2(v0.y(), v0.x()), 2.0f * std::numbers::pi_v<float>);
        const float dr = d1 - v0.norm();
        novelty = 1.0f - std::exp(-std::min((db / half) * (db / half) + (dr / Rd) * (dr / Rd), 60.0f));
    }
    const float credit = std::max(0.0f, novelty - credited);
    if (not anchor.has_value() or novelty >= 1.0f - 1e-3f)
    { anchor = cam; credited = 0.0f; }
    else
        credited = std::max(credited, novelty);
    return credit;
}

// Hinge and swing log-odds are signed relative to the belief's leaf; flip their signs if a recreated
// belief hangs the leaf on the opposite jamb or swing side.
void resign_leaf_llrs(rc::DoorFitState& inst)
{
    const auto& L = inst.ai2_belief.params().leaf;
    if (inst.hinge_llr_ref.has_value() and *inst.hinge_llr_ref != L.hinge) inst.hinge_llr = -inst.hinge_llr;
    if (inst.swing_llr_ref.has_value() and *inst.swing_llr_ref * L.swing < 0.0f) inst.swing_llr = -inst.swing_llr;
    inst.hinge_llr_ref = L.hinge;
    inst.swing_llr_ref = L.swing;
}

// ─── cortex InnerGaussianAPI, the parts transform_point uses (cortex/api/dsr_inner_gaussian_api.cpp) ───────────────
using RTMat    = Eigen::Transform<double, 3, Eigen::Affine>;   // Mat::RTMat
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Cov6d    = Eigen::Matrix<double, 6, 6>;

Eigen::Matrix3d skew_symmetric(const Eigen::Vector3d& vector)
{
    Eigen::Matrix3d skew = Eigen::Matrix3d::Zero();
    skew(0, 1) = -vector.z();
    skew(0, 2) = vector.y();
    skew(1, 0) = vector.z();
    skew(1, 2) = -vector.x();
    skew(2, 0) = -vector.y();
    skew(2, 1) = vector.x();
    return skew;
}

Cov6d adjoint_matrix(const RTMat& transform)
{
    Cov6d adjoint = Cov6d::Zero();
    const auto rotation = transform.rotation();
    const auto translation = transform.translation();
    adjoint.block<3, 3>(0, 0) = rotation;
    adjoint.block<3, 3>(0, 3) = skew_symmetric(translation) * rotation;
    adjoint.block<3, 3>(3, 3) = rotation;
    return adjoint;
}

RTMat pose_vector_to_rtmat(const Vector6d& pose)
{
    auto rtmat = RTMat::Identity();
    rtmat.translate(pose.head<3>());
    rtmat.rotate(Eigen::AngleAxisd(pose(3), Eigen::Vector3d::UnitX()) *
                 Eigen::AngleAxisd(pose(4), Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(pose(5), Eigen::Vector3d::UnitZ()));
    return rtmat;
}

Vector6d rtmat_to_pose_vector(const RTMat& rtmat)
{
    Vector6d pose;
    const auto angles = rtmat.rotation().eulerAngles(0, 1, 2);
    pose << rtmat.translation().x(), rtmat.translation().y(), rtmat.translation().z(),
            angles.x(), angles.y(), angles.z();
    return pose;
}

template<int OutDim, int InDim, typename Function, typename Difference>
Eigen::Matrix<double, OutDim, InDim> numerical_jacobian(Function function, Difference difference, double epsilon = 1e-6)
{
    Eigen::Matrix<double, OutDim, InDim> jacobian = Eigen::Matrix<double, OutDim, InDim>::Zero();
    Eigen::Matrix<double, InDim, 1> delta = Eigen::Matrix<double, InDim, 1>::Zero();
    for (int column = 0; column < InDim; ++column)
    {
        delta.setZero();
        delta(column) = epsilon;
        const auto positive = function(delta);
        const auto negative = function(-delta);
        jacobian.col(column) = difference(positive, negative) / (2.0 * epsilon);
    }
    return jacobian;
}
}  // namespace

std::optional<Eigen::Matrix3d> chain_point_cov(const std::vector<RtChainStep>& recorded, const Eigen::Vector3d& p_room)
{
    if (recorded.empty())
        return std::nullopt;
    // cortex's PathSteps for (dest = room, orig = zed): the zed side ascending, then the room side descending
    // (inverted) — exactly the REVERSE of the recorded order (input_snapshot.cpp room_zed_chain).
    struct Step { RTMat edge_mean; Cov6d edge_covariance; bool invert; };
    std::vector<Step> steps;
    steps.reserve(recorded.size());
    for (auto it = recorded.rbegin(); it != recorded.rend(); ++it)
    {
        RTMat T;
        T.matrix() = it->T;
        steps.push_back({T, it->cov.value_or(Cov6d::Zero()), it->inverted});
    }
    // get_transformation_gaussian
    Vector6d mean = Vector6d::Zero();
    Cov6d covariance = Cov6d::Zero();
    auto prefix = RTMat::Identity();
    for (const auto& step : steps)
    {
        auto operation_covariance = step.edge_covariance;
        if (step.invert)
        {
            const auto inverse_map = adjoint_matrix(step.edge_mean);
            operation_covariance = inverse_map * operation_covariance * inverse_map.transpose();
        }
        covariance += adjoint_matrix(prefix.inverse()) * operation_covariance * adjoint_matrix(prefix.inverse()).transpose();
        const auto operation = step.invert ? step.edge_mean.inverse() : step.edge_mean;
        prefix = operation * prefix;
    }
    mean = rtmat_to_pose_vector(prefix);
    // the zed-frame point compute_chain_cov transformed the door centre into (inner_eigen_->transform(zed, c, room, ts))
    const Eigen::Vector3d point = prefix.inverse() * p_room;
    const Eigen::Matrix3d point_cov = Eigen::Matrix3d::Zero();
    // transform_point
    const auto rtmat = pose_vector_to_rtmat(mean);
    const auto transform_jacobian = numerical_jacobian<3, 6>(
        [&](const Vector6d& delta) { return (rtmat * pose_vector_to_rtmat(delta) * point.homogeneous()).eval(); },
        [](const Eigen::Vector3d& lhs, const Eigen::Vector3d& rhs) { return lhs - rhs; });
    const auto point_jacobian = numerical_jacobian<3, 3>(
        [&](const Eigen::Vector3d& delta) { return (rtmat * (point + delta).homogeneous()).eval(); },
        [](const Eigen::Vector3d& lhs, const Eigen::Vector3d& rhs) { return lhs - rhs; });
    Eigen::Matrix3d out = transform_jacobian * covariance * transform_jacobian.transpose()
                        + point_jacobian * point_cov * point_jacobian.transpose();
    return out;
}

std::string phi_csv_path(const std::string& ai2_csv_path)
{
    std::string p = ai2_csv_path;
    const auto dot = p.rfind('.');
    return (dot == std::string::npos) ? p + "_phi" : p.substr(0, dot) + "_phi" + p.substr(dot);
}

rc::DoorBeliefParams DoorFit::make_belief_params() const
{
    rc::DoorBeliefParams p;
    p.sigma_base_m       = cfg_.ai2_sigma_base_m;
    p.clutter_frac       = cfg_.ai2_clutter_frac;
    p.clutter_scale_m    = cfg_.ai2_clutter_scale_m;
    p.floor_z            = cfg_.ai2_floor_z;
    p.floor_std          = cfg_.ai2_floor_std;
    p.thickness          = cfg_.door_thickness_m;
    // No constant process noise: Q is inferred around the door's permanence prior (door_permanence.h).
    p.move_rate_per_day  = cfg_.door_move_rate_per_day;
    p.move_scale_m       = cfg_.door_move_scale_m;
    p.predict_period_s = cfg_.volatility_period_s;   // > 0 (checked at load)
    p.common_mode_s_std  = cfg_.ai2_common_mode_pos_std;
    p.common_mode_wh_std = cfg_.ai2_common_mode_size_std;
    // Strong panel priors (w,h) + broad along-wall offset prior (s). tpl_{w,h} = the fixed non-drifting
    // template anchor mean (see DoorBelief::accumulate_extra).
    p.prior_s_std        = cfg_.door_prior_s_std;
    p.prior_w_std        = cfg_.door_prior_w_std;
    p.prior_h_std        = cfg_.door_prior_h_std;
    p.tpl_w              = cfg_.door_prior_w_m;
    p.tpl_h              = cfg_.door_prior_h_m;
    p.gn_iters           = cfg_.ai2_gn_iters;
    // Leaf plane depth d beyond the wall line: mean 0 (free-space polygon closes on a shut leaf), variance
    // T^2/12 + sigma_b^2 (wall thickness T and polygon registration sigma_b). See DoorBeliefParams::recess_prior_m.
    {
        const auto band = room_band();
        p.recess_prior_m   = 0.0f;
        p.recess_prior_std = cfg_.door_recess_prior_std >= 0.0f
                           ? cfg_.door_recess_prior_std
                           : std::sqrt(band.wall_thickness_m * band.wall_thickness_m / 12.0f + band.sigma_m * band.sigma_m);
    }
    // ── Leaf articulation (openable door, M0) ──
    // The ONE place the leaf state is authored, so the M0 pin cannot drift. With Openable.Enabled false
    // phi is the literal 0.0f, which makes every geometry consumer reduce EXACTLY to the wall-plane
    // behaviour (see door_geometry.h). phi becomes a fitted DOF in M1; hinge/swing hypotheses are M2.
    p.leaf.phi   = cfg_.openable_enabled ? cfg_.openable_phi_init : 0.0f;
    p.leaf.hinge = (cfg_.openable_enabled and cfg_.openable_hinge_side == 1) ? door::HingeSide::Far
                                                                            : door::HingeSide::Near;
    p.leaf.swing = (cfg_.openable_enabled and cfg_.openable_swing_dir < 0.0f) ? -1.0f : +1.0f;
    return p;
}

rc::DoorModelParams DoorFit::make_model_params() const
{
    rc::DoorModelParams p;
    p.sigma_obs = cfg_.sigma_obs;
    return p;
}

// ─── The SINGLE authoring point for a door's geometry ────────────────────────────────────────────
// Refresh the cached aperture / leaf / leaf_pose from the belief, then write the room-frame read-back
// into DoorState. Every geometry consumer in the agent reads one of these; nothing reconstructs the
// panel rectangle for itself. Called from ensure_instance (pre-belief), the bearing seed, and the
// per-cycle write-back — the only three places a door's shape can change.
void DoorFit::refresh_geometry(rc::DoorFitState& inst)
{
    // Align the aperture plane to its carrying wall line (rc::door::door_carrying_run, replaced each cycle):
    // - Provisional room outlines are frontiers, not walls, so no wall-line term applies while room_is_proto_.
    // - Every wall is a soft candidate weighted by wall_membership (1 within wall thickness, Gaussian tail
    //   under BoundarySigmaM (+) aperture across sd). Frame takes the posterior mode (reframe_onto_line),
    //   re-expressing d so leaf data stay fixed; along-wall support below is tempered by `member` while
    //   carrying the previous support at (1 - member).
    // ⚑ sigma_psi and sigma_e do not move the mean (wall line is the sole plane factor) and are logged.
    float member = 1.0f;
    rc::door::CarryingWall cw_soft;
    if (inst.ai2_initialized and not inst.is_bearing_hypothesis)
    {
        const rc::DoorBelief::FieldNuisance band{};
        const rc::door::CarryingWall cw = (has_room_polygon() and not room_is_proto_)
            ? rc::door::door_carrying_run(inst.ai2_belief.aperture(), room_polygon_, band.depth_lo, band.depth_hi, true)
            : rc::door::CarryingWall{};
        cw_soft = cw;
        if (cw.ok)
        {   // the aperture's own across-wall sd relative to THIS wall: its plane sits on its last line (σ_e) and, skewed, its centre's
            // along-wall σ turns across
            const auto& S = inst.ai2_belief.covariance();
            const float var_c = std::max(0.0f, S(0, 0) + 0.25f * S(1, 1) + S(0, 1));
            const float sk = std::sin(cw.skew), ck = std::cos(cw.skew);
            const float sd_ap = std::sqrt(cfg_.exist_boundary_sigma_m * cfg_.exist_boundary_sigma_m * ck * ck + var_c * sk * sk);
            member = rc::door::wall_membership(cw.offset, room_band(), sd_ap);
        }
        const int carried = cw.ok ? (cw.in_band ? 1 : 2) : 0;
        if (cw.ok)
        {
            // Frame takes the two-mode posterior mode (on-line vs current); ⚑ argmax at omega = 0.5 is a
            // posterior decision rule, while the wall-support information below is weighted by `member`.
            const auto [off, rot] = inst.ai2_belief.reframe_onto_line(cw.O, cw.u, member >= 1.0f - member ? 1.0f : 0.0f);
            inst.dbg_wall_line_off = off;
            inst.dbg_wall_line_rot = rot;
            inst.dbg_wall_line_sd_off = cfg_.exist_boundary_sigma_m;
            inst.dbg_wall_line_sd_yaw = cw.edge_len > 0.0f ? std::numbers::sqrt2_v<float> * cfg_.exist_boundary_sigma_m / cw.edge_len
                                                           : std::numeric_limits<float>::infinity();
            if (inst.wall_line_carried != carried or std::abs(off) > inst.dbg_wall_line_sd_off or std::abs(rot) > inst.dbg_wall_line_sd_yaw)
                say(std::format("door_concept: [wall-line] {} {}: membership {:.3g} (offset {:+.3f} m), moved {:+.3f} m across, turned "
                                "{:+.1f} deg (line σ {:.3f} m, {:.2f} deg; run [{:.2f}, {:.2f}] m)\n", inst.node_name,
                                cw.in_band ? "on its wall's line" : "off its wall's band (the along-wall posterior carries over)",
                                member, cw.offset, -off, rot * 180.0f / std::numbers::pi_v<float>, inst.dbg_wall_line_sd_off,
                                inst.dbg_wall_line_sd_yaw * 180.0f / std::numbers::pi_v<float>, cw.lo, cw.hi));
        }
        else
        {
            inst.dbg_wall_line_off = inst.dbg_wall_line_rot = 0.0f;
            inst.dbg_wall_line_sd_off = inst.dbg_wall_line_sd_yaw = 0.0f;
            if (inst.wall_line_carried != 0)
                say(std::format("door_concept: [wall-line] {}: no wall carries it ({}) — no wall-line term, its plane stays as fitted\n",
                                inst.node_name, not has_room_polygon() ? "no room outline"
                                                : room_is_proto_ ? "the room is provisional: its outline is a frontier"
                                                : "no wall's run reaches it"));
        }
        inst.wall_line_carried = carried;
    }

    // ★PHI FIRST. Every projection below is built from the leaf pose, and the leaf pose is a function of
    // phi — so the angle has to be estimated before anything reads it, or the whole cycle runs on last
    // cycle's door.
    if (phi_done_this_cycle_) phi_done_this_cycle_ = false;   // ★ run_inference already stepped the leaf channel THIS cycle (below)
    else estimate_phi(inst);

    // Apply the carrying wall segment extent as a static factor replaced each cycle (door_wall_support.h,
    // sigma = Existence.BoundarySigmaM); omitted while room_is_proto_ because a frontier is not a wall.
    if (inst.ai2_initialized)
    {
        rc::door::WallSupport ws;
        if (has_room_polygon() and not room_is_proto_ and inst.is_bearing_hypothesis)
        {   // a bearing hypothesis has no wall-line step above: its support as it always was
            const rc::DoorBelief::FieldNuisance band{};   // the doorway plane's depth band: the one own-wall definition
            std::tie(ws.lo, ws.hi) = rc::door::door_carrying_wall(inst.ai2_belief.aperture(), room_polygon_, band.depth_lo, band.depth_hi);
            ws.sigma = cfg_.exist_boundary_sigma_m;
        }
        else if (has_room_polygon() and not room_is_proto_ and cw_soft.ok)
        {   // the soft carrying wall found above (the frame has moved member of the way onto it: its run re-projected on the axis)
            std::tie(ws.lo, ws.hi) = rc::door::carrying_run_on_axis(inst.ai2_belief.aperture(), cw_soft);
            ws.sigma = cfg_.exist_boundary_sigma_m;
        }
        inst.dbg_wall_support = inst.ai2_belief.apply_wall_support(ws, &inst.along_wall.b, &inst.along_wall.Pb, &inst.along_wall.c, member);
    }

    rc::DoorState ms = inst.model.state();
    if (inst.ai2_initialized)
    {
        inst.aperture  = inst.ai2_belief.aperture();
        inst.leaf      = inst.ai2_belief.params().leaf;
        inst.leaf_pose = inst.ai2_belief.leaf_pose();
        ms.cz        = inst.ai2_belief.cz();
        ms.w         = inst.ai2_belief.width();
        ms.h         = inst.ai2_belief.height();
        ms.thickness = inst.ai2_belief.thickness();
        const Eigen::Vector2f ap = inst.ai2_belief.center_xy();
        ms.ap_cx = ap.x(); ms.ap_cy = ap.y(); ms.ap_yaw = inst.ai2_belief.yaw();
        ms.phi   = inst.phi_est;   // no longer pinned: the UI and the graph report what is estimated
    }
    else
    {
        // Pre-belief (a node adopted from the graph, or a fresh birth before its first mask): the only
        // geometry we have is the published box (door_model.h pre_belief_geometry — shared with the DoorCore's
        // replay world, which must build a newborn exactly like this).
        const rc::PreBeliefGeometry g = rc::pre_belief_geometry(ms);
        inst.leaf_pose = g.leaf_pose;
        inst.leaf      = g.leaf;
        inst.aperture  = g.aperture;
    }
    rc::read_back_leaf(ms, inst.leaf_pose, inst.leaf);
    inst.model.set_state(ms);
}

// Associate the door to the room-polygon wall holding its aperture (rc::door::associate_wall, door_standpoint.h):
// each observed point votes for the wall its camera sightline leaves the room through (falling back to nearest wall
// when no camera pose is available), collinear-merged with normal pointing into the room regardless of winding.
// Sightlines avoid mis-associating an open leaf near a corner onto the perpendicular wall.
DoorFit::WallFrame DoorFit::associate_wall(std::span<const Eigen::Vector2f> pts_xy,
                                           const std::optional<Eigen::Vector2f>& cam_xy) const
{
    WallFrame w;
    // A doorway recess no deeper than the wall belongs to the wall (door_standpoint.h, wall_run_of_edge).
    if (const auto r = door::associate_wall(room_polygon_, pts_xy, cam_xy, room_band().wall_thickness_m); r.ok)
    { w.O = r.O; w.u = r.u; w.len = r.len; w.ok = true; w.seen_at = r.seen_at; }
    return w;
}

void DoorFit::seed_bearing_hypothesis(rc::DoorFitState& inst, const Eigen::Vector2f& robot_xy, float azimuth,
                                      float nominal_range, float along_std, float across_std, float yaw_std)
{
    // Bearing-only birth does not fit the wall-anchored door model (a door is placed by wall association,
    // not by a peripheral ray). Kept as a dormant stub (cfg_.bearing_birth_enabled defaults OFF): seed a
    // broad panel on the ray so the scene-graph/viewer show the hypothesis, and flag it for the Orient
    // affordance. A subsequent depth mask replaces it with a wall-associated fit in run_inference.
    (void) along_std; (void) across_std; (void) yaw_std;
    rc::DoorBeliefParams p = make_belief_params();
    p.wall_O = robot_xy;
    p.wall_u = {std::cos(azimuth), std::sin(azimuth)};
    p.prior_s_std = std::max(p.prior_s_std, along_std);   // range unknown → broad along the ray
    rc::DoorBeliefState s0;
    s0.s = std::max(0.0f, nominal_range);   // along the ray from the robot
    s0.w = cfg_.door_prior_w_m;
    s0.h = cfg_.door_prior_h_m;
    inst.ai2_belief = rc::DoorBelief(s0, p);
    inst.ai2_initialized       = true;
    inst.is_bearing_hypothesis = true;
    inst.hypothesis_azimuth    = azimuth;   // Orient affordance target yaw = the bearing to look toward
    // Write the room-frame read-back into the model so the scene-graph publish / viewer show it on the ray.
    refresh_geometry(inst);
}

float DoorFit::birth_across_var(const Eigen::Vector2f& xy) const
{
    const auto band = room_band();
    const float sd = cfg_.door_recess_prior_std >= 0.0f ? cfg_.door_recess_prior_std   // the same expression make_belief_params writes into recess_prior_std
                   : std::sqrt(band.wall_thickness_m * band.wall_thickness_m / 12.0f + band.sigma_m * band.sigma_m);
    float chain = 0.0f;
    if (cfg_.rt_cov_add_chain and masks_ != nullptr)
        if (const auto g = chain_point_cov(masks_->packet().room_zed_chain, Eigen::Vector3d(xy.x(), xy.y(), 0.5 * cfg_.door_prior_h_m)); g.has_value())
            chain = 0.5f * static_cast<float>((*g)(0, 0) + (*g)(1, 1));
    return sd * sd + chain;
}

void DoorFit::compute_chain_cov(rc::DoorFitState& inst)
{
    inst.chain_cov_xx = 0.0f;
    inst.chain_cov_yy = 0.0f;
    inst.chain_cov_xy = 0.0f;
    if (not cfg_.rt_cov_add_chain or masks_ == nullptr)
        return;
    // Localization/chain term J·Σ_chain·Jᵀ at the door centre: transform it to the measurement frame,
    // then back to room with ZERO input cov — InnerGaussianAPI returns exactly the chain contribution,
    // pinned to the mask capture stamp. ★Over the chain the snapshot recorded WITH the packet whose stamp this is
    // (last_mask_timestamp_ms is set from that very packet in observe(), on this same fresh cycle).
    const auto& s = inst.model.state();
    const auto g = chain_point_cov(masks_->packet().room_zed_chain, Eigen::Vector3d(s.cx, s.cy, s.cz));
    if (not g.has_value())
        return;
    inst.chain_cov_xx = static_cast<float>((*g)(0, 0));
    inst.chain_cov_yy = static_cast<float>((*g)(1, 1));
    inst.chain_cov_xy = static_cast<float>((*g)(0, 1));
}

// ─── Instance lifecycle ──────────────────────────────────────────────────────

void DoorFit::init_instance(rc::DoorFitState& inst, std::uint64_t id, std::string name, rc::DoorState init_state)
{
    // Tracker birth seed: a freshly born node's room→door RT may not compose this cycle, so prefer the
    // detection XY the tracker handed us (consumed once) over a possibly-0,0 RT read.
    if (auto it = birth_seeds_.find(id); it != birth_seeds_.end())
    {
        init_state.cx = it->second.x();
        init_state.cy = it->second.y();
        birth_seeds_.erase(it);
    }

    // Sanitize: a NaN/Inf from a corrupted RT edge would poison the SDF; replace any non-finite field
    // with a safe default before it reaches the model.
    {
        const auto fix = [&](float& v, float fallback, const char* field)
        {
            if (not std::isfinite(v))
            {
                say(std::format("door_concept: WARNING non-finite {} for '{}' → reset to {:.3f}\n", field, name, fallback));
                v = fallback;
            }
        };
        fix(init_state.cx, 0.0f, "cx");
        fix(init_state.cy, 0.0f, "cy");
        fix(init_state.cz, 0.0f, "cz");
        fix(init_state.yaw, 0.0f, "yaw");
        fix(init_state.w, cfg_.door_prior_w_m, "w");
        fix(init_state.h, cfg_.door_prior_h_m, "h");
        fix(init_state.thickness, cfg_.door_thickness_m, "thickness");
    }

    inst = rc::DoorFitState{};
    inst.node_id   = id;
    inst.node_name = std::move(name);
    inst.model     = rc::DoorModel(init_state, make_model_params());
    // Seed the cached geometry from the published box: the belief is not initialised yet, but observe()
    // needs a valid leaf_pose for its candidate/residual split on this very cycle.
    refresh_geometry(inst);
}

// ─── Observation ─────────────────────────────────────────────────────────────

DoorObservation DoorFit::observe(rc::DoorFitState& inst)
{
    DoorObservation observation;

    // Detection-aliveness ages every cycle; a fresh door mask below resets it to 0.
    if (inst.frames_since_detection < 1000000) ++inst.frames_since_detection;

    // Primary path: YOLO "masks" (room frame), masks-only. Classify-don't-destroy SDF split keeps
    // inliers as candidates and the rest as residuals that drive model expansion.
    if (masks_ == nullptr)
        return observation;
    const auto& masks_packet = masks_->packet();
    if (masks_packet.valid and masks_packet.frame_id > inst.last_masks_frame_seen)
    {
        // Mask for this instance = ONLY the §3.1 gated assignment. No greedy-nearest fallback: when this
        // instance has no association this frame (its door occluded / another instance won the slice), it
        // must FREEZE, not grab the nearest door's mask — that fallback teleported a far-born instance onto
        // a near door when its own door was momentarily undetected (→ merge, so the far door never
        // persisted). Freeze-on-no-association is the information-filter axiom; mirrors table_concept.
        std::optional<MaskSlice> selected_mask;
        if (const auto& sl = masks_packet.slices;
            inst.assigned_mask_idx >= 0 and inst.assigned_mask_idx < static_cast<int>(sl.size()))
            selected_mask = sl[static_cast<std::size_t>(inst.assigned_mask_idx)];
        if (selected_mask.has_value())
        {
            const auto& slice = selected_mask.value();
            // YOLO fired for this door on a fresh frame → detection is alive.
            inst.frames_since_detection = 0;
            // WHAT detected it, and how much that detection is worth: a ZED slice is a full observation; a ricoh one
            // is worth its LiDAR-range variance and its agreement with the wall its bearing meets (ricoh_door_birth.h)
            // — the SAME weight its birth evidence carried. The existence channel scales "observed" by it.
            inst.last_source = slice.source;
            inst.last_detect_w = 1.0f;
            if (slice.source != 0)
            {
                // A ricoh slice was ASSOCIATED to this door by the tracker's gate; how much that association is worth is its
                // Mahalanobis likelihood under the door's position variance + the slice's own (bearing lever + fused range
                // variance): exp(-m2/2), continuous, 1 for a slice dead on the door. (The wall-ray agreement is a BIRTH
                // test - where a door may be created; an existing door's position is already known.)
                const auto rr = ricoh_origin_.has_value()
                    ? ricoh_range(room_polygon_, ricoh_origin_.value(), Eigen::Vector2f(slice.centroid.x(), slice.centroid.y()),
                                  slice.depth_var, cfg_.ai2_sigma_base_m, cfg_.ai2_range_noise_lat_per_m,
                                  cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m,
                                  cfg_.ricoh_plane_std_m * cfg_.ricoh_plane_std_m, true)   // as the birth path (niche-aware)
                    : RicohRange{};
                const Eigen::Vector2f e = Eigen::Vector2f(slice.centroid.x(), slice.centroid.y()) - inst.aperture.centre_xy();
                const float v = std::max(0.0f, inst.ai2_belief.covariance()(0, 0)) + std::max(0.0f, rr.var);
                inst.last_detect_w = (rr.var >= 0.0f and v > 0.0f) ? std::exp(-0.5f * e.squaredNorm() / v) : 0.0f;
            }
            inst.last_detection_wall_ms = t_wall_ms_;   // age of what the identity row remembers
            inst.last_mask_confidence = slice.confidence;
            inst.last_mask_timestamp_ms = masks_packet.timestamp_ms;   // chain-cov pinning (Part B)
            inst.last_motion_var  = slice.motion_var;     // AI2 ego-motion / range / truncation channels
            inst.last_motion_dotd = slice.motion_dotd;
            inst.last_trunc_frac  = slice.trunc_frac;
            inst.last_range       = slice.range;
            inst.last_centroid_radius = slice.centroid_radius;   // image-centredness (moving-update exception)
            inst.last_depth_var   = slice.depth_var;             // 0=ZED, >0=ricoh LiDAR-depth → downweights the fit (added to R)
            inst.last_slice_sensor = slice.source;
            // Minimum-height evidence (room frame; floor = 0): a mask's top is a lower bound on the door's
            // height because clipping, occlusion, and split-mask fragments only push it down. Track obs_top_z
            // as a one-sided running max over untruncated views while accumulating obs_top_conf on every
            // untruncated look. Trade-off: a single spurious tall mask pins obs_top_z high permanently, failing
            // conservatively rather than deleting real doors on fragments.
            if (slice.has_depth and slice.bbox_max.allFinite())
            {
                const float top = slice.bbox_max.z();
                const float wgt = std::clamp(1.0f - slice.trunc_frac, 0.0f, 1.0f);
                inst.obs_top_last = top;
                if (wgt > 0.0f)
                {
                    constexpr float kEwma = 0.05f;   // confidence accrual rate over untruncated views
                    const float a = kEwma * wgt;
                    if (std::isnan(inst.obs_top_z) or top > inst.obs_top_z)
                        inst.obs_top_z = top;
                    inst.obs_top_conf = (1.0f - a) * inst.obs_top_conf + a;
                }
            }
            if (slice.source == 0)   // ZED mask horizontal pixel bounds (DoorObservation::mask_cols)
            {
                const std::size_t pb = std::min<std::size_t>(slice.pixel_begin, masks_packet.mask_pixels.size());
                const std::size_t pe = std::min<std::size_t>(slice.pixel_end, masks_packet.mask_pixels.size());
                if (pe > pb)
                {
                    float c0 = std::numeric_limits<float>::infinity(), c1 = -std::numeric_limits<float>::infinity();
                    for (std::size_t i = pb; i < pe; ++i)
                    { c0 = std::min(c0, masks_packet.mask_pixels[i].x()); c1 = std::max(c1, masks_packet.mask_pixels[i].x()); }
                    observation.mask_cols = std::make_pair(c0, c1);
                }
            }
            const std::size_t begin = std::min<std::size_t>(slice.support_begin, masks_packet.support_points.size());
            const std::size_t end = std::min<std::size_t>(slice.support_end, masks_packet.support_points.size());

            std::vector<Eigen::Vector3f> candidate_pts;
            std::vector<Eigen::Vector3f> residual_pts;
            candidate_pts.reserve(end > begin ? end - begin : 0);
            residual_pts.reserve(end > begin ? end - begin : 0);

            for (std::size_t i = begin; i < end; ++i)
            {
                const auto& p = masks_packet.support_points[i];
                // Drop points already explained by another object's 3-D volume claim (common/exclusion).
                if (claims_ != nullptr and rc::exclusion::explained_by_other(p.x(), p.y(), p.z(), *claims_))
                {
                    // NOT gated on a verbose flag: this is the one line that says whether the rule is running at
                    // all, which is the first thing anyone asks. Throttled rather than silenced.
                    if ((n_explained_away_++ % 200) == 0)
                        say(std::format("[{}] [exclusion] point dropped — already explained by another object "
                                        "({} so far this run)\n", inst.node_name, n_explained_away_));
                    continue;
                }
                // Same leaf SDF used by DoorBelief (door_geometry.h), evaluated at the cached leaf pose.
                const float sdf = door::leaf_sdf(inst.leaf_pose, p);
                if (std::abs(sdf) < cfg_.sdf_threshold_for_storage)
                    candidate_pts.push_back(p);
                else
                    residual_pts.push_back(p);
            }

            observation.has_fresh_data = true;
            observation.candidate_pts = std::move(candidate_pts);
            observation.residual_pts = std::move(residual_pts);

            if (not observation.candidate_pts.empty() or not observation.residual_pts.empty())
            {
                const float total = static_cast<float>(observation.candidate_pts.size() + observation.residual_pts.size());
                observation.explanation_ratio = total > 0.0f
                    ? static_cast<float>(observation.candidate_pts.size()) / total : 0.0f;

                inst.last_masks_frame_seen = masks_packet.frame_id;

                if (should_log(inst))
                    say(std::format("[{}] masks={} label='{}' conf={:.2f} support={} cand={} resid={} centroid=({:.2f},{:.2f},{:.2f})\n",
                                    inst.node_name, masks_packet.frame_id, slice.label, slice.confidence,
                                    end - begin, observation.candidate_pts.size(), observation.residual_pts.size(),
                                    slice.centroid.x(), slice.centroid.y(), slice.centroid.z()));
                return observation;
            }
        }
    }

    observation.has_fresh_data = false;
    return observation;
}

bool DoorFit::should_log(const rc::DoorFitState& inst) const
{
    const int period = std::max(1, cfg_.door_log_period_frames);
    return (inst.processed_cycles % period) == 0;
}

// ─── AI2 inference (shared recursive-Laplace belief; mirrors table run_inference) ───────────────
float DoorFit::run_inference(rc::DoorFitState& inst, const DoorObservation& observation)
{
    const int npts = static_cast<int>(observation.candidate_pts.size() + observation.residual_pts.size());

    // Re-associate doors framed while the room was provisional once the room promotes and its outline
    // becomes walls, using this cycle's mask or the stored provisional evidence points/camera. Carry over
    // hinge/swing articulation (relabelled if wall_u reverses).
    std::optional<door::LeafState> carried_leaf;
    std::optional<Eigen::Vector2f> carried_u;
    if (inst.ai2_initialized and inst.framed_in_proto and not room_is_proto_ and has_room_polygon()
        and (npts > 0 or not inst.proto_evidence_pts.empty()) and not inst.is_bearing_hypothesis)
    {
        carried_leaf = inst.ai2_belief.params().leaf;
        carried_u = inst.ai2_belief.params().wall_u;
        inst.ai2_initialized = false;
        say(std::format("door_concept: [{}] the room is promoted: re-associating the door framed in the provisional room to its wall "
                        "from {}\n", inst.node_name, npts > 0 ? "this mask's sightlines" : "the sightlines it was framed from"));
    }

    // Lazy belief init: associate the door to the room-polygon wall it was seen through (fixes yaw / lateral / floor),
    // then seed the along-wall offset s from the mask centroid. w,h start at their strong template priors;
    // the belief works in the wall frame θ=[s,w,h].
    if (not inst.ai2_initialized)
    {
        const auto& m = inst.model.state();
        Eigen::Vector2f centroid_xy(m.cx, m.cy);
        std::vector<Eigen::Vector2f> pts_xy;   // plan-view mask points: each votes for the wall it was seen through
        if (npts > 0)
        {
            pts_xy.reserve(static_cast<std::size_t>(npts));
            Eigen::Vector3f sum = Eigen::Vector3f::Zero();
            const auto scan = [&](const std::vector<Eigen::Vector3f>& v)
            { for (const auto& p : v) { sum += p; pts_xy.emplace_back(p.head<2>()); } };
            scan(observation.candidate_pts); scan(observation.residual_pts);
            centroid_xy = (sum / static_cast<float>(npts)).head<2>();
        }
        else
            pts_xy.push_back(centroid_xy);
        // Only observed mask points vote by camera sightline; restored/carried doors with npts == 0 use the
        // nearest-wall rule so a ray from the robot's current pose cannot cross an intervening partition.
        std::optional<Eigen::Vector2f> cam_xy;
        if (room_T_zed_.has_value() and npts > 0)
            cam_xy = Eigen::Vector2f(static_cast<float>(room_T_zed_->coeff(0, 3)), static_cast<float>(room_T_zed_->coeff(1, 3)));
        const bool from_kept_evidence = carried_leaf.has_value() and npts == 0 and not inst.proto_evidence_pts.empty();
        if (from_kept_evidence)
        {   // re-association at promotion with no mask this cycle: the points the provisional frame came from, seen from where they were
            pts_xy = inst.proto_evidence_pts;
            cam_xy = inst.proto_evidence_cam;
            Eigen::Vector2f sum = Eigen::Vector2f::Zero();
            for (const auto& q : pts_xy) sum += q;
            centroid_xy = sum / static_cast<float>(pts_xy.size());
        }
        rc::DoorBeliefParams p = make_belief_params();
        rc::DoorBeliefState s0;
        s0.w = inst.seed_wh_from_box ? m.w : cfg_.door_prior_w_m;
        s0.h = inst.seed_wh_from_box ? m.h : cfg_.door_prior_h_m;
        inst.seed_wh_from_box = false;
        // Wall association: the belief's centre = O + (s + w/2)·u, so seed s so the panel centre lands on the
        // detection centroid. Off the wall (no polygon) → keep the identity frame and s = along-x of centroid.
        WallFrame wf;
        if (room_is_proto_)
        {
            // Provisional room outlines are free-space frontiers, not walls: frame the door from its own
            // evidence (door::frame_from_evidence) and keep a strided point sample + camera pose for
            // re-association once the room promotes.
            std::optional<Eigen::Vector2f> room_side;
            if (room_T_zed_.has_value())
                room_side = Eigen::Vector2f(static_cast<float>(room_T_zed_->coeff(0, 3)), static_cast<float>(room_T_zed_->coeff(1, 3)));
            const auto ef = door::frame_from_evidence(pts_xy, centroid_xy, cam_xy.has_value() ? cam_xy : room_side, room_side,
                                                      npts == 0 and std::isfinite(m.ap_yaw) ? std::optional<float>(m.ap_yaw) : std::nullopt);
            wf.O = ef.O; wf.u = ef.u; wf.len = 0.0f; wf.ok = true;
            inst.dbg_birth_yaw_sd = ef.yaw_sd;
            // kept for the re-association at promotion (above): a stride sample of the points (the vote is a count, so a uniform
            // sample keeps its proportions) and the camera they were seen from; none when they were not seen (a remembered door)
            inst.proto_evidence_pts.clear();
            inst.proto_evidence_cam.reset();
            if (npts > 0)
            {
                const std::size_t stride = std::max<std::size_t>(1, pts_xy.size() / 64);
                for (std::size_t i = 0; i < pts_xy.size(); i += stride) inst.proto_evidence_pts.push_back(pts_xy[i]);
                inst.proto_evidence_cam = cam_xy;
            }
            say(std::format("door_concept: [{}] framed in a PROVISIONAL room from its own evidence: centre ({:.2f},{:.2f}) yaw {:.1f} deg "
                            "σ {:.1f} deg ({} point(s)) — no outline edge (a frontier is no wall)\n", inst.node_name, centroid_xy.x(),
                            centroid_xy.y(), std::atan2(ef.u.y(), ef.u.x()) * 180.0f / std::numbers::pi_v<float>,
                            ef.yaw_sd * 180.0f / std::numbers::pi_v<float>, npts));
        }
        else
        {
            wf = associate_wall(pts_xy, cam_xy);
            if (npts == 0 and not from_kept_evidence and std::isfinite(m.ap_yaw))   // remembered door's place and yaw pick its wall
                if (const auto r = door::associate_wall_remembered(room_polygon_, centroid_xy, m.ap_yaw, 0.5f * s0.w,
                                                                   room_band().wall_thickness_m); r.ok)
                { wf.O = r.O; wf.u = r.u; wf.len = r.len; wf.ok = true; }
        }
        if (wf.ok)
        {
            p.wall_O = wf.O; p.wall_u = wf.u; p.wall_len = wf.len;
            // Seed s where the mask sightlines meet the wall (wf.seen_at) rather than the centroid's perpendicular
            // foot, which shifts by (off-wall depth * tan obliquity) when depth lands through the opening or on an occluder.
            const Eigen::Vector2f place = wf.seen_at.value_or(centroid_xy);
            s0.s = (place - wf.O).dot(wf.u) - 0.5f * s0.w;   // not clamped to the run: see apply_constraints
            s0.d = p.recess_prior_m;   // 0: see DoorBeliefParams::recess_prior_m
        }
        else
            s0.s = centroid_xy.x() - 0.5f * s0.w;
        if (inst.leaf_side_hint.has_value())
        {
            // The hinge is the aperture edge nearer the remembered hinge point; the swing is the side of THIS wall the
            // remembered opening direction points to. Both follow from geometry, so a reversed wall frame flips them.
            const auto& [hinge_pt, open_dir] = *inst.leaf_side_hint;
            const Eigen::Vector2f near_edge = p.wall_O + s0.s * p.wall_u;
            const Eigen::Vector2f far_edge  = near_edge + s0.w * p.wall_u;
            const Eigen::Vector2f n(-p.wall_u.y(), p.wall_u.x());
            p.leaf.hinge = (hinge_pt - near_edge).norm() <= (hinge_pt - far_edge).norm() ? door::HingeSide::Near
                                                                                           : door::HingeSide::Far;
            p.leaf.swing = inst.leaf_swing_hint.has_value() ? (*inst.leaf_swing_hint >= 0.f ? +1.0f : -1.0f)   // frame-free
                                                            : (n.dot(open_dir) >= 0.0f ? +1.0f : -1.0f);
            say(std::format("door_concept: [{}] leaf side inherited from the other room: hinge {} swing {:+.0f} (opens {} this room)\n",
                            inst.node_name, p.leaf.hinge == door::HingeSide::Near ? "near" : "far", p.leaf.swing,
                            p.leaf.swing > 0.0f ? "INTO" : "OUT OF"));
            inst.leaf_side_hint.reset();
            inst.leaf_swing_hint.reset();
        }
        if (inst.leaf_memory.has_value())
        {
            // THE GRAPH IS AUTHORITATIVE (door_leaf_memory.h): the node's own remembered side replaces the cache's hint. The swing
            // is relative to THIS room (+1 = into it), frame-free. The hinge is stated in the NODE's frame (x = the node's yaw);
            // the belief's jambs are along wall_u, so the +x end is the Far jamb iff the node's x axis points along wall_u.
            const auto [p_into, p_plus] = *inst.leaf_memory;
            const auto sw = rc::door::leafmem::swing_from_into_room(p_into);
            p.leaf.swing = sw.swing;
            inst.swing_llr = sw.llr;
            const Eigen::Vector2f node_x(std::cos(m.yaw), std::sin(m.yaw));
            const bool plus_is_far = not wf.ok or node_x.dot(p.wall_u) >= 0.0f;
            const auto hg = rc::door::leafmem::hinge_from_plus(p_plus, plus_is_far);
            p.leaf.hinge = hg.far ? door::HingeSide::Far : door::HingeSide::Near;
            inst.hinge_llr = hg.llr;
            inst.hinge_llr_ref.reset(); inst.swing_llr_ref.reset();   // relative to the belief built just below
            inst.leaf_side_hint.reset(); inst.leaf_swing_hint.reset();
            say(std::format("door_concept: [{}] leaf side from the graph{}: P(into this room)={:.2f} P(hinge at +x)={:.2f} -> swing {:+.0f} hinge {}\n",
                            inst.node_name, inst.leaf_memory_from_recall ? " (recall)" : "", p_into, p_plus, p.leaf.swing, hg.far ? "far" : "near"));
            inst.leaf_memory.reset();
            inst.leaf_memory_from_recall = false;
            inst.leaf_graph_seeded = true;
        }
        if (carried_leaf.has_value())
        {   // the hinge is named along wall_u: a reversed wall direction swaps Near and Far; the swing is relative to across_u, which
            // both frames point INTO the room, so it keeps its sign
            p.leaf = *carried_leaf;
            if (carried_u.has_value() and carried_u->dot(p.wall_u) < 0.0f)
                p.leaf.hinge = p.leaf.hinge == door::HingeSide::Near ? door::HingeSide::Far : door::HingeSide::Near;
        }
        if (inst.birth_aperture.has_value())
        {   // leaf-born: the hypothesis' own frame-wall aperture and leaf pose, not the leaf mask's plane
            const auto& [bap, bleaf] = *inst.birth_aperture;
            p.wall_O = bap.wall_O; p.wall_u = bap.wall_u;
            s0.s = bap.s; s0.w = bap.w; s0.h = bap.h; s0.d = 0.0f;
            p.leaf = bleaf;
            inst.birth_aperture.reset();
        }
        inst.framed_in_proto = room_is_proto_;
        inst.ai2_belief = rc::DoorBelief(s0, p);
        // Seed a restored door's along-wall placement std from remembered place_sd (+) BoundarySigmaM (centre
        // uncertainty s + w/2 applied conservatively to s with zero cross terms) instead of the broad birth prior.
        if (inst.remembered_place_sd.has_value())
        {
            const float sd = *inst.remembered_place_sd, sb = cfg_.exist_boundary_sigma_m;
            inst.ai2_belief.set_placement_sd(std::sqrt(sd * sd + sb * sb));
            inst.remembered_place_sd.reset();
        }
        inst.ai2_initialized = true;
        resign_leaf_llrs(inst);
    }

    if (observation.has_fresh_data)
    {
        rc::support_bank::ingest(inst, observation.candidate_pts, observation.residual_pts, cfg_);
        // The glance paid off: a real depth mask arrived → this is no longer a bearing-only hypothesis. The
        // belief update below collapses the broad along-ray Σ to the observed position; the affordance
        // switches from Orient to the normal one next cycle.
        inst.is_bearing_hypothesis = false;
    }

    const auto now = now_;   // cycle clock (door_fit.h)

    // Elapsed time since last belief touch for inferred-Q prediction (negative on first touch -> one period).
    const float dt_touch = inst.last_belief_touch.time_since_epoch().count() != 0
                         ? std::chrono::duration<float>(now - inst.last_belief_touch).count() : -1.0f;
    if (not observation.has_fresh_data)   // stale: age via inferred Q
    {
        if (dt_touch >= 0.0f)
            inst.ai2_belief.inflate_for_age(dt_touch, cfg_.volatility_period_s);
        inst.last_belief_touch = now;
        inst.dbg_gate_fresh = false;   // no mask reached the fit ⇒ the gate flags below are STALE this cycle
        // Still refresh leaf angle and ROI on mask-less cycles: phi is LiDAR-driven and must not freeze
        // when the camera detector misses the door.
        refresh_geometry(inst);
        compute_projected_roi(inst);
        return inst.dbg_energy;   // HOLD last FE — an aged cycle took no measurement (no new energy)
    }
    // Fresh path: update()/predict() below integrate inferred Q over dt_touch.
    inst.ai2_belief.elapse(dt_touch);
    inst.last_belief_touch = now;

    // Static range weighting + ego-motion downweight (mirror table): a far / moving view widens the
    // along-wall common-mode so it can only CONFIRM the door's position, not slide it; continuous, no gate.
    const float range         = std::max(0.0f, inst.last_range);
    const float range_lat_var = (cfg_.ai2_range_noise_lat_per_m * range) * (cfg_.ai2_range_noise_lat_per_m * range);
    // depth_var (0 for a ZED slice, >0 for a ricoh LiDAR-depth slice) enters R in the SAME currency as motion_var:
    // a ricoh point's along-ray depth uncertainty inflates its measurement noise, so it barely moves the belief
    // mean (ZED drives geometry, ricoh only confirms). Mirrors table_concept's R = σ²+motion_var+depth_var+range.
    const float R = cfg_.ai2_sigma_base_m * cfg_.ai2_sigma_base_m + std::max(0.0f, inst.last_motion_var)
                    + std::max(0.0f, inst.last_depth_var) + range_lat_var;
    // The wall fixes yaw/lateral/floor, so there is no orientation to observe — the backrest-obliquity yaw
    // cap (chair) is gone. Only the along-wall offset s and the panel size w,h are inferred.
    inst.dbg_obliquity_cos = 1.0f;

    // "Be-still-to-update" invariant: a truncated view (gated) OR a MOVING robot may only CONFIRM the door, never
    // move/reshape it. A moving frame's mask is a shared smear whose centroid is unreliable — predict-only here
    // (mean held, Σ carries its one-step Q); the existence belief still confirms it (its mask reset stops vacate).
    // kept: the lifecycle UPDATE invariant (CONCEPT_AGENT_LIFECYCLE.md): a frame must be resolvable, centred and still to MOVE geometry. A contract,
    // not a patch; no model term replaces it. One-model (S4) removed only the existence cliff (frame_admissible), not this gate.
    const bool trunc_gated  = inst.last_trunc_frac > cfg_.ai2_trunc_gate_frac;
    const bool motion_gated = confirm_only(inst);
    const bool gated = trunc_gated or motion_gated;
    inst.dbg_gated = gated;   // the existence channel needs this verdict (removal requires an admissible frame)
    // …split by mechanism, and stamped as computed from THIS frame's mask — see DoorFitState.
    inst.dbg_trunc_gated = trunc_gated; inst.dbg_motion_gated = motion_gated; inst.dbg_gate_fresh = true;
    compute_chain_cov(inst);

    float energy = inst.dbg_energy;   // default = HOLD last FE (a gated cycle takes no measurement)
    if (gated)
        inst.ai2_belief.predict();
    else
    {
        // Credit each mask frame by view novelty (credit_view) so a static camera does not recount the same
        // mask and pose error across repeated frames. Without a camera pose, credit = 1.
        float credit = 1.0f;
        std::optional<Eigen::Vector2f> view_cam;
        if (room_T_zed_.has_value())
        {
            view_cam = Eigen::Vector2f(static_cast<float>(room_T_zed_->coeff(0, 3)), static_cast<float>(room_T_zed_->coeff(1, 3)));
            credit = credit_view(inst.bearing_view_cam, inst.bearing_view_credit, *view_cam, inst.aperture);
        }
        // ONE-MODEL: this door explains only mask_rho of the mask (door_mask_causes.h); the rest belongs to another door, a new one or
        // clutter, so the support sample's weight is its share (a mask two doors share counts once in total, not twice)
        if (cfg_.exist_one_model) credit *= std::clamp(inst.mask_rho, 0.0f, 1.0f);   // clamp: ρ is a probability (domain, not a threshold)
        inst.dbg_view_credit = credit;
        rc::DoorFrame frame;
        frame.points.reserve(static_cast<std::size_t>(npts));
        frame.points.insert(frame.points.end(), observation.candidate_pts.begin(), observation.candidate_pts.end());
        frame.points.insert(frame.points.end(), observation.residual_pts.begin(), observation.residual_pts.end());
        frame.weight = credit;
        frame.R.assign(frame.points.size(), credit > 0.0f ? R / credit : R);
        // Mask side bearings (rc::MaskBearings): censor sides within one 6 px mask cell of the image border.
        // Per-side variance (px^2) = (fx^2 * R / r^2 + 1/12) / credit; shared pose-chain variance perpendicular
        // to the ray = (fx^2 * chain_perp / r^2) / credit.
        if (credit > 0.0f and observation.mask_cols.has_value() and room_T_zed_.has_value() and cam_.present
            and cam_.projection_model == 0 and cam_.width > 0 and cam_.focal_x > 0.0f)
        {
            rc::MaskBearings mb;
            mb.zed_T_room = room_T_zed_->inverse().topRows<3>().cast<float>();
            mb.fx = cam_.focal_x;
            mb.cx = static_cast<float>(static_cast<int>(static_cast<float>(cam_.width / 2u)));   // camera_project's centre
            mb.jamb_depth = inst.wall_reg.ok ? inst.wall_reg.depth : 0.0f;
            constexpr float kCellPx = 6.0f;
            const float W = static_cast<float>(cam_.width);
            const auto [c0, c1] = *observation.mask_cols;
            mb.lo = c0 > kCellPx ? c0 : std::numeric_limits<float>::quiet_NaN();
            mb.hi = c1 < W - 1.0f - kCellPx ? c1 : std::numeric_limits<float>::quiet_NaN();
            const Eigen::Vector2f ray = inst.aperture.centre_xy() - *view_cam;
            const float brange = std::max(0.3f, ray.norm());
            const Eigen::Vector2f perp = Eigen::Vector2f(-ray.y(), ray.x()) / std::max(1e-6f, ray.norm());
            const float chain_perp = perp.x() * perp.x() * inst.chain_cov_xx + 2.0f * perp.x() * perp.y() * inst.chain_cov_xy
                                   + perp.y() * perp.y() * inst.chain_cov_yy;
            const float px_per_m = mb.fx / brange;
            mb.var = (px_per_m * px_per_m * R + 1.0f / 12.0f) / credit;
            mb.var_common = px_per_m * px_per_m * std::max(0.0f, chain_perp) / credit;
            // Add uniform hull-vs-mask midpoint mismatch variance (DeltaW^2 / 12) to var_common so a partial mask
            // does not compress fitted width `w` to match its midpoint. Evaluated at the pre-update mean (not
            // inside the GN loop) so narrowing the hull cannot self-tighten its own likelihood.
            if (not cfg_.replay_ablate_hull_midpoint)   // replay probe only
                mb.var_common += inst.ai2_belief.hull_mismatch_var(mb) / credit;
            frame.bearings = mb;
        }
        // AIF "be-still-to-update" as CONTINUOUS PRECISION: a frame's authority to MOVE the mean is capped via the
        // per-frame common-mode (NOT per-point R), by a variance that grows with MOTION × OFF-AXIS position. Still
        // (motion→0) OR well-centred (periphery→0) ⇒ ~0 common-mode ⇒ full authority; moving AND peripheral ⇒ large
        // common-mode ⇒ the frame can only CONFIRM. No gate — "confirmation-only" is the precision→0 limit. The
        // periphery factor is why a centred mask stays trustworthy while moving (the user's exception, emergent).
        // The along-wall position uncertainty is the pose-chain XY variance projected onto u, plus range/motion.
        const float motion_mag  = motion_magnitude(inst);
        const float periph      = periphery_penalty(inst);
        const float mot_pos_var = std::pow(cfg_.motion_cm_pos_gain * motion_mag, 2.0f) * periph;   // m² (along-wall s)
        const Eigen::Vector2f u = inst.ai2_belief.params().wall_u;
        const float chain_s = u.x() * u.x() * inst.chain_cov_xx + 2.0f * u.x() * u.y() * inst.chain_cov_xy
                            + u.y() * u.y() * inst.chain_cov_yy;   // proj onto u
        // Across-wall pose-chain projection for d (DoorFrame::chain_cov_n).
        const float chain_n = u.y() * u.y() * inst.chain_cov_xx - 2.0f * u.x() * u.y() * inst.chain_cov_xy
                            + u.x() * u.x() * inst.chain_cov_yy;
        frame.chain_cov_s = chain_s + range_lat_var + mot_pos_var;
        frame.chain_cov_n = chain_n + range_lat_var + mot_pos_var;
        // When the along-wall registration offset `b` is active, pose-chain + range uncertainty belongs to `b`
        // (door_opening_edges.h) and the mask updates s + b via update_sharing_offset, keeping only motion smear in s.
        const bool share_offset = inst.along_wall.init;
        if (share_offset)
            frame.chain_cov_s = mot_pos_var;   // b is along-wall only; across common mode keeps the chain
        // Step the LiDAR leaf channel BEFORE the mask update (once matched_frames > 0) so the mask's
        // hinge-marginalised s-update uses this cycle's updated P(hinge) and four-filter mixture phi_sigma.
        // ⚑ Volatility ordering note: estimate_phi's along-wall fuse runs before the mask update's predict(),
        // so its factor lands in the previous interval's window entry (one-cycle attribution lag; not reordered
        // because the leaf channel must step first).
        if (inst.matched_frames > 0 and not inst.is_bearing_hypothesis)
        {
            estimate_phi(inst);
            phi_done_this_cycle_ = true;
        }
        inst.ai2_belief.set_hinge_prob(1.0f / (1.0f + std::exp(-inst.hinge_llr)));
        inst.ai2_belief.set_leaf_phi_sigma(inst.phi_sigma);   // …and under the leaf ANGLE's own uncertainty
        if (credit <= 0.0f)
            inst.ai2_belief.predict();   // nothing new from this view: the belief carries its one-step Q only
        else if (share_offset)
            inst.ai2_belief.update_sharing_offset(frame, inst.along_wall.b, inst.along_wall.Pb, inst.along_wall.c);
        else
            inst.ai2_belief.update(frame);   // MAP mean + posterior Σ; its surface-only return is NOT the FE (below)
        // NOTE: refine_extent (coverage/extent likelihood) DISABLED — coverage without a free-space
        // counter-force is positive feedback: it inflated the footprint to cover contamination/neighbours
        // (seat → 2–5.8 m) and spawned phantom instances. Kept in the belief for reference; see Fable review.

        // FREE ENERGY = the clutter-INCLUSIVE mixture NLL, NOT the engine's surface-only return: a misfit point
        // routes to clutter (r_surface≈0) and contributes ≈0 to the surface energy, so a badly-fit door would
        // read F≈0 — blind to exactly the errors that matter (TABLE.md §3, "do NOT reintroduce"). mixture_nll
        // includes the clutter term so F RISES with misfit; it is the same quantity association/orientation use.
        energy = inst.ai2_belief.mixture_nll(frame.points, inst.ai2_belief.state(), R);

        // (No orientation resolution: the containing wall fixes the door's yaw — there is no front/back
        // 180° ambiguity to correct.)

        // FE-surprise attention (TABLE.md §9): baseline tracks DOWN fast (consolidate a better fit) / UP slow (a
        // sustained rise = the door moved surfaces as surprise before the baseline accepts it); surprise = the
        // smoothed positive gap F−baseline. Updated only on this accepted-measurement branch.
        if (inst.fe_baseline < 0.0f)
            inst.fe_baseline = energy;
        else
        {
            const float a = (energy < inst.fe_baseline) ? cfg_.ai2_fe_baseline_adapt_down
                                                        : cfg_.ai2_fe_baseline_adapt_up;
            inst.fe_baseline += a * (energy - inst.fe_baseline);
        }
        const float gap = std::max(0.0f, energy - inst.fe_baseline);
        inst.fe_surprise += cfg_.ai2_fe_surprise_smooth * (gap - inst.fe_surprise);

        // Clutter diagnostic: how much of the assigned mask the model can't explain (off-model points —
        // e.g. the table bleeding into a door mask, which drags the centroid). High + a position jump ⇒
        // contamination the clutter component didn't fully reject.
        inst.last_clutter_frac = inst.ai2_belief.clutter_fraction(frame.points, R);
        // Existence channel `sup` scores the door place marginalised over leaf angle (all four hinge x swing
        // hypotheses under exist_one_model, else phi_curve), while last_clutter_frac keeps the point-state fit share.
        float one_model_x = std::numeric_limits<float>::quiet_NaN();
        if (cfg_.exist_one_model and not frame.points.empty())
            one_model_x = inst.ai2_belief.clutter_fraction_leaf_marginal(frame.points, R, inst.leaf_channel, cfg_.phi_max_rad);
        if (not std::isfinite(one_model_x) and not frame.points.empty())
            one_model_x = inst.ai2_belief.clutter_fraction_leaf_marginal(frame.points, R, inst.phi_curve);
        if (not frame.points.empty())   // the existence channel `sup`: x is undefined with no support (no default)
            inst.pending_fit_support = rc::door::core::FitSupport{one_model_x,
                                                                  inst.last_slice_sensor,
                                                                  rc::door::aperture_coverage(inst.ai2_belief.aperture(), frame.points),
                                                                  rc::door::aperture_overlap(inst.ai2_belief.aperture().w,
                                                                      std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(0, 0)))),
                                                                  inst.last_trunc_frac, inst.last_mask_confidence};
    }
    inst.dbg_energy = energy;   // remember for the next gated/aged cycle to HOLD
    inst.dbg_resid_pts = static_cast<int>(observation.residual_pts.size());   // HELD, see door_fit_state.h

    // Write belief → cached aperture/leaf geometry + room-frame DoorState (the single authoring point).
    const auto& bs = inst.ai2_belief.state();
    const Eigen::Vector2f c = inst.ai2_belief.center_xy();
    refresh_geometry(inst);
    const rc::DoorState& ms = inst.model.state();

    ++inst.matched_frames;
    inst.detection_alive = inst.frames_since_detection < cfg_.detection_alive_max_frames;
    compute_projected_roi(inst);

    if (should_log(inst))
        say(std::format("[{}] AI2 npts={} clutter={:.0f}% mask_assoc={:.2f} R={:.4f} range={:.2f} trunc={:.2f}{} | FE={:.2f} base={:.2f} surprise={:.2f} | s={:.2f} w={:.2f} h={:.2f} @({:.2f},{:.2f}) ψ={:.2f}\n",
                        inst.node_name, npts, 100.0f * inst.last_clutter_frac, inst.ai2_belief.last_mask_assoc(), R, range, inst.last_trunc_frac, gated ? " GATED" : "",
                        energy, inst.fe_baseline, inst.fe_surprise,
                        bs.s, bs.w, bs.h, c.x(), c.y(), ms.yaw));

    log_ai2_csv(inst, npts, R, gated, energy);
    return energy;
}

void DoorFit::log_ai2_csv(const rc::DoorFitState& inst, int npts, float R, bool gated, float energy)
{
    if (cfg_.ai2_csv_path.empty() or not diag_)
        return;
    // Formatted through the classic locale, as the old ofstream (global C++ locale "C") formatted it.
    std::ostringstream row;
    row.imbue(std::locale::classic());
    const auto& s = inst.ai2_belief.state();
    const Eigen::Vector2f c = inst.ai2_belief.center_xy();   // APERTURE centre (see DoorBelief) — unchanged by phi
    const auto& S = inst.ai2_belief.covariance();
    const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };
    row << inst.processed_cycles << ',' << inst.node_name << ',' << npts << ',' << (gated ? 1 : 0) << ','
        << energy << ',' << inst.fe_baseline << ',' << inst.fe_surprise << ',' << R << ',' << inst.last_motion_var << ',' << inst.last_depth_var << ',' << inst.last_trunc_frac << ',' << inst.last_range << ',' << inst.last_clutter_frac << ','
        << s.s << ',' << s.w << ',' << s.h << ','
        << c.x() << ',' << c.y() << ',' << inst.ai2_belief.yaw() << ','
        << sd(0) << ',' << sd(1) << ',' << sd(2) << ',' << inst.leaf.phi << ','
        << inst.dbg_leaf_pts << ',' << inst.dbg_w_sdf << ',' << inst.dbg_w_mask << ','
        << inst.dbg_w_edge << ',' << inst.phi_sigma << ',' << (inst.phi_measured ? 1 : 0) << ','
        << inst.dbg_leaf_off_plane << ',' << inst.dbg_phi_cv << ','
        << inst.dbg_ray_hit0 << ',' << inst.dbg_ray_expl0 << ','
        << inst.dbg_ray_signed0 << ','
        << inst.dbg_phi_ninf << ',' << inst.dbg_phi_beta << ',' << inst.dbg_phi_lat << ','
        << inst.ai2_belief.recess() << ',' << inst.ai2_belief.recess_sd() << ',';
    const auto& we = inst.ai2_belief.last_width_error();
    row << we.r_w << ',' << we.r_w_jambs << ',' << we.J_w << ',' << we.R_w << ',' << we.var_model_w << ',' << we.var_post_w << ','
        << inst.ai2_belief.last_mask_assoc() << '\n';
    diag_({"ai2_log.csv", row.str()});
}

// One row per estimate_phi() call (including mask-less LiDAR cycles). Path = ai2 path with "_phi" suffix.
void DoorFit::log_phi_csv(const rc::DoorFitState& inst, const rc::ai::LidarRays& rays,
                          const std::vector<std::pair<float, float>>& loglik,
                          float prior_mean, float prior_sigma, float post_mean, float post_sigma, bool measured)
{
    if (cfg_.ai2_csv_path.empty() or not diag_)
        return;
    std::ostringstream row;
    row.imbue(std::locale::classic());
    const Eigen::Vector3f origin = leaf_sweep_present() ? sweep_->origin() : Eigen::Vector3f::Zero();
    // Cycle wall clock (diagnostic column).
    row << t_wall_ms_ << ',' << inst.node_name << ',' << origin.x() << ',' << origin.y() << ','
        << rays.endpoints.size() << ',' << inst.dbg_leaf_off_plane << ',' << inst.dbg_phi_ninf << ','
        << inst.dbg_phi_beta << ',' << inst.dbg_phi_lat << ',' << prior_mean << ',' << prior_sigma << ','
        << post_mean << ',' << post_sigma << ',' << (measured ? 1 : 0) << ','
        << inst.dbg_ray_hit0 << ',' << inst.dbg_ray_expl0 << ',' << inst.dbg_ray_signed0 << ','
        << inst.ai2_belief.state().s << ',' << std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(0, 0))) << ','
        << (inst.dbg_reg.ok ? 1 : 0) << ',' << inst.dbg_reg.eps << ',' << inst.dbg_reg.depth << ','
        << inst.dbg_reg.n_inliers << ',' << inst.dbg_along.n_runs << ',' << inst.dbg_along.z << ','
        << inst.dbg_along.R << ',' << inst.dbg_along.nu << ',' << inst.dbg_along.beta << ','
        << inst.dbg_along.p_detect << ',' << inst.along_wall.b << ','
        << std::sqrt(std::max(0.0f, inst.along_wall.Pb)) << ','
        << inst.hinge_llr << ',' << inst.swing_llr << ',' << inst.leaf_channel.views.views.size() << ','
        << inst.leaf_channel.views.epoch << ',' << inst.dbg_leaf_p_ok << ',' << inst.dbg_leaf_pi_move << ','
        << inst.leaf_channel.hazard() << ',';
    for (std::size_t k = 0; k < loglik.size(); ++k)
        row << (k ? ";" : "") << loglik[k].second;
    row << '\n';
    diag_({"ai2_log_phi.csv", row.str()});
}

// Combined ego-motion magnitude (m/s): the per-mask corruption speed OR'd with the robot's own measured speed
// (linear + a lever-arm conversion of angular), so it works whether or not the producer populated motion_dotd.
float DoorFit::motion_magnitude(const rc::DoorFitState& inst) const
{
    return std::max(std::abs(inst.last_motion_dotd),
                    ego_lin_mps_ + cfg_.ai2_ang_lever_m * ego_ang_radps_);
}

// Off-axis penalty ∈ [0,1]: 0 on the optical axis (a centred mask has no peripheral smear/distortion), → 1 at
// centroid radius ai2_periph_ref. This is the "well-centred masks stay trustworthy" lever, expressed continuously.
float DoorFit::periphery_penalty(const rc::DoorFitState& inst) const
{
    const float ref = std::max(1e-6f, cfg_.ai2_periph_ref);
    const float r = std::max(0.0f, inst.last_centroid_radius) / ref;
    return std::clamp(r * r, 0.0f, 1.0f);
}

bool DoorFit::confirm_only(const rc::DoorFitState& inst) const
{
    if (not cfg_.ai2_motion_confirm_only)
        return false;
    const bool moving = ego_lin_mps_   > cfg_.ai2_still_lin_mps
                     or ego_ang_radps_ > cfg_.ai2_still_ang_radps
                     or std::abs(inst.last_motion_dotd) > cfg_.ai2_still_dotd;
    if (not moving)
        return false;
    // EXCEPTION: a well-centred mask (near the principal point) is trustworthy even while moving → allow the update.
    if (cfg_.ai2_moving_update_center_radius >= 0.0f
        and inst.last_centroid_radius <= cfg_.ai2_moving_update_center_radius)
        return false;
    return true;   // moving AND the mask is off-centre → confirmation only
}

// ─── M1: PHI AS A FITTED DOF ─────────────────────────────────────────────────────────────────────
//
// Score candidate leaf angles against the door mask that is actually in the image, and take the best.
// Three things make this honest rather than a way of believing whatever we commanded:
//
//  1. ★THE COMMAND IS A PRIOR, NOT AN ANSWER. While a swing we requested is in flight, the expected
//     angle is known exactly — start, target and the provider's advertised rate — so it centres the
//     search and wins ties. But every candidate is still scored against the image, and if the door did
//     not move the evidence says so and the estimate stays put. That is the difference between
//     anticipating a change you caused and asserting it.
//
//  2. ★NO EVIDENCE ⇒ NO MOVEMENT OF THE ESTIMATE. With no door mask in the frame every candidate
//     scores 0 and the search is uninformative; the estimate then follows the command prior if one is
//     live, and otherwise holds. It must never drift on an empty scoreboard — a flat likelihood is not
//     a measurement.
//
//  3. ★RATE-LIMITED. A leaf is a rigid body on a hinge: it cannot jump 90 degrees between frames. The
//     step cap is the provider's own swing rate (or a generic bound when nobody is actuating), so a
//     single bad frame cannot teleport the model onto a spurious match.
void DoorFit::estimate_phi(rc::DoorFitState& inst)
{
    // ★CLEAR FIRST, BEFORE ANY EARLY RETURN. The curve is consumed by the silhouette channel in the
    // SAME cycle; leaving last cycle's behind on a frame that could not score phi would marginalise
    // this frame's absence over a stale posterior — evidence carried forward under the name of a
    // measurement that was never taken. An empty curve is the honest state and the consumer handles it.
    inst.phi_curve.clear();
    inst.phi_curve_log.clear();
    if (not inst.ai2_initialized)
        return;
    // No camera precondition: phi is LiDAR-driven and updates even when the door is out of the camera's view.

    // Predicted angle from any active open/close command.
    const auto now = now_;
    float phi_prior = inst.phi_est;
    bool  have_prior = false;
    // Commanded swing prior width: compounds with swing_rate * dt_phi while a command runs. Without a command,
    // rc::door::leaf_channel_step holds phi and moves it under its inferred hazard rather than diffusing at 2 rad/s.
    const float swing_rate = inst.phi_cmd_rate > 1e-3f ? inst.phi_cmd_rate : 2.0f;   // commanded swing rate (rad/s)
    const float dt_phi = inst.phi_last_t.time_since_epoch().count() == 0
                       ? std::numeric_limits<float>::infinity()
                       : std::chrono::duration<float>(now - inst.phi_last_t).count();
    inst.phi_last_t = now;
    const float sigma_phi = rc::door::phi_prior_sigma(inst.phi_sigma, swing_rate, dt_phi,
                                                      cfg_.phi_step_rad, cfg_.phi_max_rad);
    if (inst.phi_cmd_active)
    {
        const float dt = std::chrono::duration<float>(now - inst.phi_cmd_t0).count();
        const float span = inst.phi_cmd_to - inst.phi_cmd_from;
        if (inst.phi_cmd_rate > 1e-3f and std::abs(span) > 1e-3f)
        {
            const float travelled = std::min(std::abs(span), inst.phi_cmd_rate * dt);
            phi_prior = inst.phi_cmd_from + std::copysign(travelled, span);
            if (travelled >= std::abs(span) - 1e-4f)
                inst.phi_cmd_active = false;   // the swing should be over; evidence owns it from here
        }
        else
            phi_prior = inst.phi_cmd_to;
        have_prior = true;
    }
    // Hold a crossing-backed leaf (fact_hold_leaf) regardless of prior so doorway views cannot re-judge it;
    // only an active actuation command moves it.
    if (inst.fact_hold_leaf and not inst.phi_cmd_active)
        return;

    // Leaf angle is scored purely from LiDAR rays (the camera semantic mask labels the doorway frame, not the
    // moving leaf, and serves as existence evidence). Select rays whose segments pass through the leaf's swept
    // cylinder (including through-rays ending in the next room). Grid definition is shared via rc::door::phi_grid.
    const auto grid_phi = rc::door::phi_grid(cfg_.phi_max_rad, cfg_.phi_step_rad);
    const float PHI_MIN = grid_phi.lo;
    const float PHI_MAX = grid_phi.hi;
    const int   NSTEP   = grid_phi.n;

    // The low-LiDAR sweep (core/sensing.h LeafSweep): the newest room-frame sweep and its sensor.
    const std::vector<Eigen::Vector3f>* leaf_pts = leaf_sweep_present() ? &sweep_->points() : nullptr;
    const Eigen::Vector3f leaf_origin = leaf_sweep_present() ? sweep_->origin() : Eigen::Vector3f::Zero();

    // Along-wall slide nuisance over [-w/2, +w/2] with prior variance var(s + b) (rc::door::field_slide_sigma).
    rc::DoorBelief::FieldNuisance nz = rc::door::phi_field_nuisance(inst.aperture);
    nz.exhaustive_leaf = cfg_.replay_phi_exhaustive;   // replay-only reference path (false in the agent)
    if (inst.ai2_initialized)
        nz.lat_sigma = rc::door::field_slide_sigma(inst, leaf_sweep_present() ? std::optional<Eigen::Vector2f>(leaf_origin.head<2>())
                                                                              : std::nullopt,
                                                   cfg_.ai2_range_noise_lat_per_m);   // 0 = known, never "uniform"
    // Include adjacent room walls (with BoundarySigmaM common-mode uncertainty) so returns on them are
    // explained as wall rather than leaf, and sweep registration attributes them to their own wall.
    if (has_room_polygon())
    {
        nz.room_walls = rc::door::room_walls_beside(inst.aperture, room_polygon_, nz.depth_lo, nz.depth_hi);
        nz.room_wall_sigma = cfg_.exist_boundary_sigma_m;
        std::tie(nz.wall_seg_lo, nz.wall_seg_hi) = rc::door::door_wall_segment(inst.aperture, room_polygon_, nz.depth_lo, nz.depth_hi);
    }
    rc::ai::LidarRays rays;
    // Register the sweep to the wall beside the opening about the sensor (door_opening_edges.h) to remove
    // room-pose heading and across-wall misregistration; fall back to the raw sweep if unregistrable.
    rc::door::RegisteredSweep reg_sweep;
    inst.dbg_reg = {};
    if (leaf_pts and not leaf_pts->empty() and inst.ai2_initialized)
    {
        reg_sweep = rc::door::register_sweep(inst.ai2_belief.aperture(), leaf_origin, *leaf_pts, nz.room_walls);
        inst.dbg_reg = reg_sweep.reg;
        // Keep the last valid registration unless the sweep covered the wall window beside the aperture and failed to register.
        if (reg_sweep.reg.ok or reg_sweep.reg.wall_in_view)
            inst.wall_reg = reg_sweep.reg.ok ? reg_sweep.reg : door::WallRegistration{};
    }
    // Express the leaf plane's depth in the wall-registered frame: d + reg.depth (reg.depth > 0 is into the
    // room, d > 0 out of it).
    rc::DoorBelief field_belief = inst.ai2_belief;
    if (reg_sweep.reg.ok)
    {
        rc::DoorBeliefState st = field_belief.state();
        st.d += reg_sweep.reg.depth;
        field_belief.set_state(st);
    }
    if (leaf_pts and not leaf_pts->empty() and inst.ai2_initialized)
    {
        // Select rays by path through the aperture slab plus the jamb band (rc::door::select_doorway_rays).
        auto sel = rc::door::select_doorway_rays(inst.aperture, reg_sweep.origin, reg_sweep.pts,
                                                 std::max(std::abs(nz.lat_lo), std::abs(nz.lat_hi)),
                                                 cfg_.lidar_bpearl_precision);
        rays = std::move(sel.rays);
        // ★THE DIAGNOSTIC, TAKEN BEFORE ANY MODEL CHANGE. Tolerance is 3 sigma of the range noise: a ray
        // that stops within that of where a SHUT leaf would be is explained by one. On a closed door this
        // ratio should be near 1; anything near 0 says the selection is not looking at the leaf.
        {
            const auto ex = field_belief.phi_ray_explain(rays, 0.0f, 3.0f * rays.robust_c_m);
            inst.dbg_ray_hit0     = ex.n_hit;
            inst.dbg_ray_expl0    = ex.n_explained;
            inst.dbg_ray_signed0  = ex.mean_signed_m;
        }
        inst.dbg_leaf_pts       = static_cast<int>(rays.endpoints.size());
        inst.dbg_leaf_off_plane = sel.off_plane;
    }
    else
    {
        inst.dbg_leaf_pts = 0;
        inst.dbg_leaf_off_plane = 0;
    }

    // ─── LiDAR leaf-angle likelihood (DoorBelief::phi_field_loglik) ───────────────────────────────
    // Marginalises slide over [-w/2, +w/2], tempers log-likelihood by n_eff/n_inf, and marginalises
    // across hinge and swing (4 hypotheses).
    // ⚑ Compute budget (not a model level): score the other jamb/swing every cycle while hinge_question_live,
    // else every kHingeStride cycles.
    constexpr int kHingeStride = 5;
    nz.other_hinge = inst.hinge_question_live or (inst.phi_calls++ % kHingeStride == 0);
    nz.other_swing = nz.other_hinge;
    // Marginalise leaf depth over recess_sd() and wall offset over the active wall uncertainty (registration
    // depth_var, else BoundarySigmaM, else uniform grid spread (hi - lo) / sqrt(12)).
    if (inst.ai2_initialized)
    {
        nz.leaf_depth_sd = inst.ai2_belief.recess_sd();
        nz.wall_depth_sd = reg_sweep.reg.ok ? std::sqrt(std::max(0.0f, reg_sweep.reg.depth_var))
                         : nz.room_wall_sigma > 0.0f ? nz.room_wall_sigma
                         : (nz.depth_hi - nz.depth_lo) / std::sqrt(12.0f);
    }
    std::vector<std::pair<float, float>> ll_this, ll_other, ll_swing, ll_both;
    inst.dbg_field_cells = 0; inst.dbg_field_dn = 0;   // diagnostic: this cycle's grid (0 = field not scored)
    if (not rays.endpoints.empty())
    {
        auto fr = field_belief.phi_field_loglik(rays, PHI_MIN, PHI_MAX, NSTEP, nz);
        inst.dbg_phi_ninf  = fr.n_inf;
        inst.dbg_phi_beta  = fr.beta;
        inst.dbg_phi_lat   = fr.lat_map;
        inst.dbg_field_cells   = fr.n_cells;
        inst.dbg_field_dn      = fr.depth_n;
        inst.dbg_field_leaf_sd = nz.leaf_depth_sd;
        inst.dbg_field_wall_sd = nz.wall_depth_sd;
        // fr.lat_loglik stays a nuisance of the phi curve only; along-wall s evidence comes from along_wall_update below.
        ll_this  = std::move(fr.loglik);
        ll_other = std::move(fr.loglik_other);
        ll_swing = std::move(fr.loglik_swing);
        ll_both  = std::move(fr.loglik_both);
    }
    else
    {
        inst.dbg_phi_ninf = 0.0f;
        inst.dbg_phi_beta = 1.0f;
    }
    // Add the passage anchor's phi likelihood on the same grid (door_anchor_open.h), consumed once;
    // swap curves if the MAP jamb flipped since the anchor computed them.
    if (inst.anchor_phi_ll.size() == static_cast<std::size_t>(NSTEP)
        and inst.anchor_phi_ll_other.size() == static_cast<std::size_t>(NSTEP))
    {
        const bool same = inst.anchor_phi_hinge == inst.ai2_belief.params().leaf.hinge;
        const auto& a_this  = same ? inst.anchor_phi_ll : inst.anchor_phi_ll_other;
        const auto& a_other = same ? inst.anchor_phi_ll_other : inst.anchor_phi_ll;
        const bool have_leaf = ll_this.size() == static_cast<std::size_t>(NSTEP);
        const bool have_other = ll_other.size() == static_cast<std::size_t>(NSTEP);
        // Anchor scores swing via anchor_swing_llr below rather than these curves, so drop unmatched other-swing curves.
        ll_swing.clear();
        ll_both.clear();
        for (int k = 0; k < NSTEP; ++k)
        {
            const float phi = PHI_MIN + (PHI_MAX - PHI_MIN) * static_cast<float>(k) / static_cast<float>(NSTEP - 1);
            if (not have_leaf) ll_this.emplace_back(phi, 0.0f);
            ll_this[static_cast<std::size_t>(k)].second += a_this[static_cast<std::size_t>(k)];
        }
        // The other jamb is joined only when the leaf channel scored it too (or there is no leaf frame at all): a
        // mixture of a two-source curve with a one-source one would weigh the hinges on different evidence.
        if (have_other or not have_leaf)
        {
            if (not have_other)
                for (int k = 0; k < NSTEP; ++k)
                    ll_other.emplace_back(PHI_MIN + (PHI_MAX - PHI_MIN) * static_cast<float>(k) / static_cast<float>(NSTEP - 1), 0.0f);
            for (int k = 0; k < NSTEP; ++k) ll_other[static_cast<std::size_t>(k)].second += a_other[static_cast<std::size_t>(k)];
        }
    }
    inst.anchor_phi_ll.clear();
    inst.anchor_phi_ll_other.clear();
    // Robot body inside the aperture (door_body_evidence.h): add common phi log-likelihood across all four
    // (hinge x swing) hypotheses so body presence supports passable angles.
    if (body_xy_.has_value() and body_cov_.has_value())
    {
        const auto& ap = inst.aperture;
        // The LEAF's plane (Aperture::depth), not the wall line: the body must pass where the leaf hangs.
        const Eigen::Vector2f ax = ap.wall_u, ay = ap.across_u();
        const Eigen::Vector2f d = body_xy_.value() - (ap.centre_xy() + ap.depth * ay);
        const Eigen::Matrix2f C = body_cov_.value();
        // Robot pose spread: isotropic at the LARGER eigenvalue (the rt_cov axes are not guaranteed to be the room's, so be
        // conservative) PLUS the door belief's own uncertainty of where the opening is — along the wall (centre = s + w/2)
        // and across it (the leaf plane's depth): the body is compared with a door whose place is itself a belief.
        const float lam = Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f>(0.5f * (C + C.transpose())).eigenvalues().maxCoeff();
        const auto& S = inst.ai2_belief.covariance_full();
        const float var_u = std::max(0.0f, S(0, 0) + 0.25f * S(1, 1) + S(0, 1));
        const float var_d = std::max(0.0f, S(3, 3));
        Eigen::Matrix2f Cuy = Eigen::Matrix2f::Identity() * std::max(0.0f, lam);
        Cuy(0, 0) += var_u;
        Cuy(1, 1) += var_d;
        const float p_in = rc::door::body_in_aperture_prob(d.dot(ax), d.dot(ay), Cuy, 0.5f * ap.w, 0.5f * ap.thickness);
        const auto bl = rc::door::body_phi_loglik(p_in, ap.w, cfg_.pragmatic.robot_passage_width_m, PHI_MIN, PHI_MAX, NSTEP);
        rc::door::add_common_phi_term({&ll_this, &ll_other, &ll_swing, &ll_both}, bl, PHI_MIN, PHI_MAX);
    }
    // Consume this frame's anchor swing log-odds (signed relative to current MAP swing) and combine with the
    // field's swing evidence inside leaf_channel_step so both share one contamination step.
    double anchor_swing_delta = 0.0;
    if (std::isfinite(inst.anchor_swing_llr))
    {
        const float cur = inst.ai2_belief.params().leaf.swing;
        anchor_swing_delta = (inst.anchor_phi_swing * cur > 0.0f ? 1.0 : -1.0) * double(inst.anchor_swing_llr);
        inst.anchor_swing_llr = std::numeric_limits<float>::quiet_NaN();
    }
    // Leaf channel update (rc::door::leaf_channel_step): hinge x swing x phi with per-frame contamination,
    // viewpoint pooling, and inferred motion hazard. Geometry hangs from the MAP hinge/swing (⚑ P = 0.5).
    rc::door::LeafChannelInput lin;
    lin.bb = std::move(ll_this); lin.ob = std::move(ll_other); lin.bs = std::move(ll_swing); lin.os = std::move(ll_both);
    lin.anchor_swing_delta = anchor_swing_delta;
    lin.have_sensor = leaf_pts != nullptr;   // leaf_origin is the sweep's sensor, in the room frame the aperture is in
    lin.sensor = leaf_origin.head<2>();
    lin.dt = dt_phi;
    lin.cmd_active = have_prior;
    lin.cmd_mean = phi_prior;
    lin.cmd_sigma = sigma_phi;
    lin.phi_min = PHI_MIN; lin.phi_max = PHI_MAX; lin.nstep = NSTEP;
    lin.view_rad = cfg_.phi_step_rad;
    // Shared across-wall geometry variance (leaf depth + wall registration) marginalised across views.
    lin.common_var = double(nz.leaf_depth_sd) * double(nz.leaf_depth_sd) + double(nz.wall_depth_sd) * double(nz.wall_depth_sd);
    // Wall occlusion of each swing hypothesis at the current angle: if walls hide both swings, visibility -> 0.
    double occ_plus = 0.0, occ_minus = 0.0;
    if (lin.have_sensor and inst.ai2_initialized)
    {
        const auto ap0 = inst.ai2_belief.aperture();
        door::LeafState lp0 = inst.ai2_belief.params().leaf, lm0 = lp0;
        lp0.swing = +1.0f; lm0.swing = -1.0f;
        lp0.phi = lm0.phi = std::isfinite(inst.phi_est) ? inst.phi_est : 0.0f;
        occ_plus  = rc::door::leaf_wall_occlusion(ap0, lp0, lin.sensor, nz.room_walls, nz.wall_seg_lo, nz.wall_seg_hi);
        occ_minus = rc::door::leaf_wall_occlusion(ap0, lm0, lin.sensor, nz.room_walls, nz.wall_seg_lo, nz.wall_seg_hi);
        lin.swing_visibility = 1.0 - occ_plus * occ_minus;
    }
    // Predictive P(open) BEFORE this sweep updates the leaf posterior (avoids positive feedback when scoring
    // this sweep's LiDAR opening existence likelihood below).
    double cf_pre = std::numeric_limits<double>::quiet_NaN();
    if (cfg_.exist_one_model)
    {
        if (inst.ai2_initialized) cf_pre = inst.ai2_belief.leaf_p_open(inst.leaf_channel, cfg_.phi_max_rad);
        if (not std::isfinite(cf_pre)) cf_pre = cfg_.ricoh_birth_p_open;   // the one open prior the agent has, as observe_place's camera
        cf_pre = std::clamp(cf_pre, 0.0, 1.0);   // clamp: domain of a share
    }
    const auto lr = rc::door::leaf_channel_step(inst.leaf_channel, inst.ai2_belief, inst.hinge_llr, inst.swing_llr,
                                                inst.phi_est, inst.phi_sigma, lin);
    inst.hinge_llr_ref = inst.ai2_belief.params().leaf.hinge;
    inst.swing_llr_ref = inst.ai2_belief.params().leaf.swing;
    inst.dbg_leaf_pi_move = static_cast<float>(lr.pi_move);
    // Log one diagnostic row per view-frame of swing evidence (side, wall occlusions, pooled lambda and g).
    if (not cfg_.ai2_csv_path.empty() and diag_ and lin.have_sensor)
    {
        const auto ap = inst.ai2_belief.aperture();
        const Eigen::Vector2f sxy = lin.sensor;
        const auto vb = rc::door::view_bearings(ap, sxy);
        const double occ_p = occ_plus, occ_m = occ_minus;
        std::ostringstream row;
        row.imbue(std::locale::classic());
        row << t_wall_ms_ << ',' << inst.node_name << ',' << lr.view << ',' << inst.leaf_channel.views.views.size() << ','
            << (lr.new_view ? 1 : 0) << ',' << sxy.x() << ',' << sxy.y() << ',' << ap.across_u().dot(sxy - ap.centre_xy()) << ','
            << (sxy - ap.centre_xy()).norm() << ',' << vb.a << ',' << vb.b << ',' << inst.phi_est << ',' << inst.phi_sigma << ','
            << inst.ai2_belief.params().leaf.swing << ',' << (inst.ai2_belief.params().leaf.hinge == door::HingeSide::Near ? 0 : 1) << ','
            << lr.frame_swing_field << ',' << lr.frame_swing_anchor << ',' << lr.view_lam_before << ',' << lr.view_lam_after << ','
            << lr.view_g_before << ',' << lr.view_g_after << ',' << inst.leaf_channel.swing.prior << ',' << inst.leaf_channel.swing.sum_g << ','
            << inst.leaf_channel.swing.llr() << ',' << inst.dbg_leaf_pts << ',' << inst.dbg_phi_ninf << ',' << inst.dbg_phi_beta << ','
            << (inst.dbg_reg.ok ? 1 : 0) << ',' << occ_p << ',' << occ_m << ',' << nz.room_walls.size() << ','
            << lin.common_var << ',' << lr.frame_sep2 << ',' << lin.swing_visibility << '\n';
        diag_({"leaf_swing_views.csv", row.str()});
    }
    inst.dbg_leaf_p_ok    = static_cast<float>(lr.p_ok);
    if (lr.swing_flipped)
        // Log pooled swing evidence in its absolute frame (along-normal log-odds) alongside this frame's contribution.
        say(std::format("door_concept: [{}] SWING FLIPPED — the leaf now opens {} the wall's normal (pooled log-odds of along "
                        "{:+.2f} over {} viewpoints, this frame {:+.2f} for the side it was scored under; phi {:.0f} deg)\n",
                        inst.node_name, inst.ai2_belief.params().leaf.swing > 0.0f ? "along" : "against",
                        inst.leaf_channel.swing.llr(), inst.leaf_channel.views.views.size(), lr.frame_swing,
                        inst.phi_est * 57.2958f));
    if (lr.hinge_flipped)
        // Log hinge flip with current aperture sigma_s.
        say(std::format("door_concept: [{}] HINGE FLIPPED — now the {} jamb, the leaf is better explained hung there "
                        "(log-odds {:+.1f} over {} viewpoints; phi {:.0f} deg; aperture s {:.2f} m σ_s {:.3f} m)\n",
                        inst.node_name, inst.ai2_belief.params().leaf.hinge == door::HingeSide::Near ? "near" : "far",
                        inst.hinge_llr, inst.leaf_channel.views.views.size(), inst.phi_est * 57.2958f,
                        inst.ai2_belief.state().s, std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(0, 0)))));
    const auto& post = lr.post;
    inst.phi_curve  = post.curve;
    inst.phi_curve_log = post.log_curve;
    inst.dbg_phi_cv = post.cv;
    inst.dbg_w_sdf  = post.w_lik_best;
    inst.dbg_w_mask = 0.0f;   // kept in the log schema; the camera no longer votes on phi
    inst.dbg_w_edge = 0.0f;

    // Carried belief: phi_est / phi_sigma are the posterior mean and width (not argmax or rate-clamped).
    inst.phi_measured = post.measured;
    if (post.measured)
    {   // Record leaf observation timestamp and interval (core/open_attempt.h).
        const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (std::isfinite(inst.leaf_obs_s)) inst.leaf_obs_interval_s = static_cast<float>(now_s - inst.leaf_obs_s);
        inst.leaf_obs_s = now_s;
    }

    // Along-wall update (door_opening_edges.h): fuse the registered sweep's through-span into s jointly with
    // the persistent along-wall registration offset b, weighted by E[1 - cos phi] and pose-chain + range variance.
    inst.dbg_along = {};
    inst.opening_runs.clear();
    if (inst.ai2_initialized and leaf_pts and not leaf_pts->empty())
    {
        const auto ap = inst.ai2_belief.aperture();
        const auto runs = rc::door::measure_openings(ap, reg_sweep.origin, reg_sweep.pts);
        inst.opening_runs = rc::door::measure_openings(ap, reg_sweep.origin, reg_sweep.pts, ap.w);   // "clear": past the leaf's reach
        // ★THE LiDAR OPENING AS EXISTENCE EVIDENCE (one-model, spec §3.3): this sweep's reading of the span against solid wall, with this
        //  door's leaf posterior as P(open), for the next existence update (channel `lid`). An open door the ZED cannot see still shows its
        //  opening here; a phantom's span reads wall. One term per sweep; the ledger makes it one trial per view.
        if (cfg_.exist_one_model)
        {
            const std::pair<float, float> pre{std::acos(static_cast<float>(1.0 - cf_pre)), 1.0f};   // the one-point curve whose clear fraction is cf_pre
            // the other live doors' spans in THIS aperture's along-wall coordinate (the aperture moved in this cycle's inference: converted here)
            std::vector<rc::door::OpeningClaim> claims;
            for (const auto& c : inst.lidar_claims)
            {
                const float a = (c.centre - ap.wall_O).dot(ap.wall_u);
                claims.push_back({a - c.half_w, a + c.half_w, c.r});
            }
            inst.pending_lidar = rc::door::core::LidarOpening{rc::door::opening_view_llr(ap, reg_sweep, lidar_through_open_, lidar_through_wall_,
                                                                                         std::span<const std::pair<float, float>>(&pre, 1), claims),
                                                                reg_sweep.origin.head<2>()};
        }
        const Eigen::Vector2f u = ap.wall_u;
        const float chain_s = u.x() * u.x() * inst.chain_cov_xx + 2.0f * u.x() * u.y() * inst.chain_cov_xy
                            + u.y() * u.y() * inst.chain_cov_yy;
        const float range = (ap.centre_xy() - reg_sweep.origin.head<2>()).norm();
        const float rl = cfg_.ai2_range_noise_lat_per_m * range;
        const float dt_aw = inst.along_wall_t.time_since_epoch().count() == 0
                          ? 0.0f : std::chrono::duration<float>(now - inst.along_wall_t).count();
        inst.along_wall_t = now;
        // Restrict the aperture to its wall's extent only when the room is promoted (a provisional room's
        // polygon is a free-space frontier, not walls, so its edges are not wall endpoints).
        float wall_lo = std::numeric_limits<float>::quiet_NaN(), wall_hi = wall_lo;
        if (has_room_polygon() and not room_is_proto_)
            std::tie(wall_lo, wall_hi) = rc::door::door_wall_extent(ap, room_polygon_, nz.depth_lo, nz.depth_hi);
        // Credit along-wall span observations by viewpoint novelty (credit_view); an empty sweep consumes no credit.
        inst.dbg_along_credit = runs.empty() ? 0.0f : credit_view(inst.along_view_cam, inst.along_view_credit, reg_sweep.origin.head<2>(), ap);
        inst.dbg_along = rc::door::along_wall_update(inst.ai2_belief, inst.along_wall, runs, reg_sweep.reg,
                                                     rc::door::clear_fraction(post.curve), chain_s + rl * rl, range, dt_aw,
                                                     wall_lo, wall_hi, cfg_.exist_boundary_sigma_m, inst.dbg_along_credit);
    }
    log_phi_csv(inst, rays, lr.frame_loglik, lr.prior_mean, lr.prior_sigma, post.mean, post.sigma, post.measured);
    // phi_support was the camera mask overlap at the claimed angle; -1 = "the camera does not score phi".
    inst.phi_support = -1.0f;

    inst.phi_est = std::clamp(inst.phi_est, PHI_MIN, PHI_MAX);
    inst.leaf.phi = inst.phi_est;
    if (inst.ai2_initialized)
        inst.ai2_belief.set_leaf_phi(inst.phi_est);
}

// ─── RGB-mask ROI projection (active-perception aid) ──────────────────────────
// The camera is the snapshot's: room ← zed recorded at the top of the cycle and the zed intrinsics (was the ts=0
// cortex query and DSR::CameraAPI, read here mid-cycle).
void DoorFit::compute_projected_roi(rc::DoorFitState& inst)
{
    inst.roi_valid = false;
    if (not cam_.present)
        return;

    if (not room_T_zed_.has_value())
        return;
    const Eigen::Matrix4d zed_T_room = room_T_zed_.value().inverse();   // room point → camera frame

    const float fx = cam_.focal_x;
    const float fy = cam_.focal_y;
    const float W  = static_cast<float>(cam_.width);
    const float H  = static_cast<float>(cam_.height);
    if (fx <= 0.f or fy <= 0.f or W <= 0.f or H <= 0.f)
        return;
    const float cx_px = W * 0.5f, cy_px = H * 0.5f;

    // Project the leaf box into the camera frame (X=right, Y=forward, Z=up; col=cx+X/Y*fx, row=cy-Z/Y*fy),
    // clipping all 12 box edges to the near plane kNear so close corners do not explode X/Y. All behind => fill 0.
    constexpr double kNear = 0.20;
    std::array<Eigen::Vector3d, 8> P{};
    {
        const auto corners = door::leaf_corners(inst.leaf_pose);
        for (std::size_t i = 0; i < corners.size(); ++i)
            P[i] = (zed_T_room * Eigen::Vector4d(corners[i].x(), corners[i].y(), corners[i].z(), 1.0)).head<3>();
    }
    float min_col = 1e9f, min_row = 1e9f, max_col = -1e9f, max_row = -1e9f;
    int in_front = 0;
    const auto add = [&](const Eigen::Vector3d& q)
    {
        const float col = cx_px + static_cast<float>(q.x() / q.y()) * fx;
        const float row = cy_px - static_cast<float>(q.z() / q.y()) * fy;
        min_col = std::min(min_col, col); max_col = std::max(max_col, col);
        min_row = std::min(min_row, row); max_row = std::max(max_row, row);
    };
    for (const auto& q : P) if (q.y() >= kNear) { add(q); ++in_front; }
    for (int i = 0; i < 8; ++i)   // corner k = 4·ix + 2·iy + iz: an edge joins two corners one bit apart
        for (const int bit : {1, 2, 4})
        {
            if (i & bit) continue;
            const Eigen::Vector3d& a = P[i]; const Eigen::Vector3d& b = P[i | bit];
            if ((a.y() >= kNear) == (b.y() >= kNear)) continue;
            const double t = (kNear - a.y()) / (b.y() - a.y());
            add(a + t * (b - a));
        }
    if (in_front == 0)   // the whole leaf is behind the camera: not projectable, nothing to see
    {
        inst.roi_fill = inst.roi_fill_h = inst.roi_fill_v = 0.f;
        return;
    }
    // Centring (door_roi_offset, the base's err_vec) keeps the near-clipped box in the REAL camera, so a door
    // off to one side still says which way to turn; |offset| > 1 ⇒ the door's centre is off the image.
    const float roi_cx = 0.5f * (min_col + max_col);
    const float roi_cy = 0.5f * (min_row + max_row);
    const float off_x = (roi_cx - cx_px) / (0.5f * W);   // [-1,1] on the image, 0 = centred
    const float off_y = (roi_cy - cy_px) / (0.5f * H);

    // Compute apparent fill using the APERTURE box (w x h x thickness in the wall plane) projected into a
    // virtual ZED camera aimed at the aperture centre, so fill reflects range/size independent of camera gaze
    // or an edge-on open leaf. Centring above keeps the real camera and leaf box.
    std::array<Eigen::Vector3d, 8> V{};
    {
        const auto& ap = inst.aperture;
        const Eigen::Vector2f c = ap.centre_xy(), u = ap.wall_u.normalized(), n = ap.across_u().normalized();
        int k = 0;
        for (const float su : {-0.5f, 0.5f})
            for (const float sn : {-0.5f, 0.5f})
                for (const float sz : {0.f, 1.f})
                {
                    const Eigen::Vector2f q = c + su * ap.w * u + sn * ap.thickness * n;
                    V[k++] = (zed_T_room * Eigen::Vector4d(q.x(), q.y(), ap.floor_z + sz * ap.h, 1.0)).head<3>();
                }
    }
    Eigen::Vector3d ctr = Eigen::Vector3d::Zero();   // the virtual camera aims at the APERTURE's centre
    for (const auto& q : V) ctr += q;
    ctr /= static_cast<double>(V.size());
    float fh = 0.f, fv = 0.f;
    if (ctr.norm() > 1e-6)
    {
        const Eigen::Vector3d fwd = ctr.normalized();
        Eigen::Vector3d right = fwd.cross(Eigen::Vector3d::UnitZ());
        if (right.norm() < 1e-6) right = Eigen::Vector3d::UnitX();   // door straight above/below: any roll
        right.normalize();
        const Eigen::Vector3d up = right.cross(fwd);
        float lo_c = 1e9f, hi_c = -1e9f, lo_r = 1e9f, hi_r = -1e9f;
        const auto add_v = [&](const Eigen::Vector3d& q)
        {
            const double X = q.dot(right), Y = q.dot(fwd), Z = q.dot(up);
            const float col = static_cast<float>(X / Y) * fx, row = -static_cast<float>(Z / Y) * fy;
            lo_c = std::min(lo_c, col); hi_c = std::max(hi_c, col);
            lo_r = std::min(lo_r, row); hi_r = std::max(hi_r, row);
        };
        int n_front = 0;
        for (const auto& q : V) if (q.dot(fwd) >= kNear) { add_v(q); ++n_front; }
        for (int i = 0; i < 8; ++i)
            for (const int bit : {1, 2, 4})
            {
                if (i & bit) continue;
                const double ya = V[i].dot(fwd), yb = V[i | bit].dot(fwd);
                if ((ya >= kNear) == (yb >= kNear)) continue;
                add_v(V[i] + (kNear - ya) / (yb - ya) * (V[i | bit] - V[i]));
            }
        if (n_front > 0) { fh = (hi_c - lo_c) / W; fv = (hi_r - lo_r) / H; }
    }
    const bool sane = std::isfinite(off_x) and std::isfinite(off_y) and std::isfinite(fh) and std::isfinite(fv);
    inst.roi_offset_x = std::clamp(sane ? off_x : 0.f, -3.0f, 3.0f);
    inst.roi_offset_y = std::clamp(sane ? off_y : 0.f, -3.0f, 3.0f);
    inst.roi_fill_h   = sane ? std::clamp(fh, 0.f, 4.f) : 0.f;
    inst.roi_fill_v   = sane ? std::clamp(fv, 0.f, 4.f) : 0.f;
    inst.roi_fill     = std::max(inst.roi_fill_h, inst.roi_fill_v);
    inst.roi_valid    = sane;
}

}  // namespace rc::door::core
