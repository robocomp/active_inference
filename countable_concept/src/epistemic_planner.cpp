/*
 * epistemic_planner.cpp  —  Σ-based D-optimal next-best-view over the bed's vertical faces,
 *                           weighted by the probability the detector fires from where we propose to stand.
 *
 * Only the four vertical faces (±X, ±Y in bed frame) are considered: a floor-navigating robot cannot
 * observe the top face from above or the bottom face at all. Each face is scored by the expected entropy
 * reduction ½·ln det(I₆ + Σ·ΔI) on the belief's full covariance — the information a detection WOULD yield —
 * and `rc::nbv` multiplies that by P(detect | framing) at that face's own stand-off, so the winner is the most
 * informative view we can actually GET. The scalar affordance value stays bounded by the adequacy gap to Σ*.
 *
 * ★WHAT WAS WRONG BEFORE (fixed 2026-08-07). The stand-off inverted a HORIZONTAL-ONLY framing model:
 * d = R_circ / (fill·tan(hfov/2)), with R_circ the footprint's circumscribed radius. But `roi_fill` — the
 * quantity the detector envelope is a function of, and the one countable_projection.cpp measures — is
 * max(Δcol/W, Δrow/H), a max over BOTH image axes, and for a 1.7 m box seen from a camera mounted at 0.945 m
 * the VERTICAL axis binds by ~4×. Measured on the live rig (ZED 1280×720, hfov 110°, fx=fy=448): the planner
 * proposed 1.21 m from the face, where the predicted fill is 0.87 and P(detect) = 0.010. The robot was being
 * sent to the one place a mask could not form, and the removal channel then read the resulting absence as
 * evidence the bed was gone. Two smaller errors pushed the same way — the fill inversion was
 * small-angle (~12 % high at fill≈0.4) and R_circ was added to a FACE-relative stand-off. All three now live
 * in common/nbv/viewpoint_score.h, which projects the box corners exactly as the projector does.
 */

#include "epistemic_planner.h"
#include "countable_dof.h"   // kCountableDofs: names/units/σ* — shared with the dashboard
#include "../../common/nbv/viewpoint_score.h"   // rc::nbv — the shared detection-weighted NBV core
#include "../../common/robot_footprint/robot_footprint.h"   // rc::RobotFootprint — G6: the body the offer must fit

#include <algorithm>
#include <array>
#include <cmath>
#include <print>
#include <vector>

// ─── Face sampler ────────────────────────────────────────────────────────────

namespace rc {

namespace
{
// Samples surface points on one vertical face of the 6-DOF CountableBeliefState [cx,cy,H,w,h,yaw], for ΔI.
std::vector<Eigen::Vector3f> sample_face_surface(const CountableBeliefState& s, int face_idx, rc::countable::VerticalSpan span)
{
    constexpr int kTangent = 10, kVert = 6;
    const float hw = s.w * 0.5f, hh = s.h * 0.5f;
    const float cyaw = std::cos(s.yaw), syaw = std::sin(s.yaw);
    std::vector<Eigen::Vector3f> pts; pts.reserve(kTangent * kVert);
    for (int m = 0; m < kTangent; ++m)
    {
        const float t = (kTangent > 1) ? (-1.0f + 2.0f * m / (kTangent - 1)) : 0.0f;
        float lx = 0.0f, ly = 0.0f;
        switch (face_idx)
        {
            case 0: lx =  hw;     ly =  t * hh; break;   // +x
            case 1: lx = -hw;     ly =  t * hh; break;   // -x
            case 2: lx =  t * hw; ly =  hh;     break;   // +y
            default: lx = t * hw; ly = -hh;     break;   // -y
        }
        const float rx = s.cx + cyaw * lx - syaw * ly;
        const float ry = s.cy + syaw * lx + cyaw * ly;
        for (int k = 0; k < kVert; ++k)
        {
            const float z = span.z0(s.H) + span.height(s.H) * ((kVert > 1) ? static_cast<float>(k) / (kVert - 1) : 1.0f);
            pts.emplace_back(rx, ry, z);
        }
    }
    return pts;
}

}  // namespace

// ─── EpistemicPlanner ────────────────────────────────────────────────────────

// AI2-native Σ-based D-optimal next-best-view: score the four faces, return the best framed viewpoint.
EpistemicProposal EpistemicPlanner::compute(const CountableBelief& belief, float lat_rate, float sigma_base,
                                            const rc::nbv::Sensor& sensor_in,
                                            const std::vector<EpistemicPlanner::Obstacle>& obstacles,
                                            const std::vector<Eigen::Vector2f>& room_polygon,
                                            const std::optional<rc::ai::offer::OfferLidar>& offer_lidar,
                                            const rc::OccupiedCells* occupied,
                                            const std::optional<rc::exist::ExistenceLook>& existence) const
{
    // The robot's own silhouette (a robot property; SHADOW's — another robot needs its own polygon). Its circumscribed radius is the
    // wall/object clearance, replacing the 0.30 m constant this path carried (the other agents' planners keep theirs until their ports).
    static const rc::RobotFootprint body = rc::RobotFootprint::shadow();
    const float kRobotRadiusM = body.circumscribed_radius();

    // The sensor arrives from the caller with the camera's real FoVs + mount height; the detector envelope is
    // ours (the same one the removal channel weights absence by, so create and remove agree on "could we have
    // seen it?"). One model, both directions.
    const rc::nbv::Sensor sensor = with_envelope(sensor_in);

    // ★NO SENSOR MODEL ⇒ NO PROPOSAL. A bed is a TALL box, so the VERTICAL axis is the one that binds:
    // without vfov the fill model silently reverts to horizontal-only and proposes ~0.9 m, which is precisely
    // the "no mask can form here" pose this whole rewrite exists to prevent. Degrading to a horizontal answer
    // looks graceful and is not — and it is WORSE than no answer, because countable_affordance freezes the
    // target pose for the duration of an executing claim, so one proposal made in the startup window (before
    // robot_concept has published cam_rgb_focaly, or before the room→zed chain resolves) is locked in for the
    // whole execution. "I do not know the camera yet" must stay silent, not guess.
    // The condition itself is rc::nbv::Sensor::complete() — ONE definition, shared with the choke point inside
    // plan_faces() that refuses for every agent. Kept here as well only to name the COUNTABLE in the log and
    // to skip the belief work; it is deliberately the same predicate, not a second opinion.
    if (not sensor.complete())
    {
        static bool warned = false;
        if (not warned)
        {
            warned = true;
            std::print("[epistemic-NBV] NO PROPOSAL: incomplete sensor model (vfov={:.3f} rad, mount_z={:.3f} m). "
                       "Waiting for the ZED intrinsics + room→zed transform; a horizontal-only stand-off would "
                       "be locked in by the affordance freeze.\n", sensor.vfov_rad, sensor.height_m);
        }
        return {};
    }

    // REPORTED covariance: Σ with the yaw entry inflated by the discrete-mode entropy (p(1−p)(π/2)²), so a
    // near-square bed whose orientation mode is unresolved shows a large yaw variance → the D-optimal NBV
    // scores a mode-discriminating (side/leg) view highly and drives the orbit that resolves it.
    const Eigen::Matrix<float, 6, 6> S = belief.covariance_reported().topLeftCorner<6, 6>();   // [cx,cy,H,w,h,yaw] (drop the tilt-calibration DOF)
    const CountableBeliefState& s = belief.state();

    // ── Adequacy gap (active-perception step 1, COUNTABLE.md) ─────────────────────────────────
    // Target precision Σ* and the gap formula now live in countable_dof.h /
    // common/ai_belief/dof_spec.h — ONE table shared with the dashboard, so the demands the planner acts
    // on are exactly the ones the BeliefInspector shows. Same values, same per-DOF clamp, same result.
    // A mode-ambiguous bed (marginal σyaw≈45°) stays inadequate on the yaw DOF until the mode
    // resolves, so the robot keeps gathering evidence on it before releasing.
    const float adequacy_gap = adequacy_gap_nats(kCountableDofs, [&](std::size_t j) { return S(j, j); });

    // ── The object as the belief holds it — estimate AND uncertainty ────────────────────────────
    // σ_pos/σ_extent are what make the FRAMING precision-aware: rc::nbv marginalises P(detect) over them, so a
    // poorly-known bed asks for a safer framing on its own. That is the model-level replacement for the
    // hand-picked stand-off margin this planner used to carry.
    rc::nbv::Target target;
    target.cx = s.cx; target.cy = s.cy; target.yaw = s.yaw;
    target.w  = s.w;  target.h  = s.h;
    target.z0 = belief.params().span().z0(s.H); target.z1 = s.H;   // the body's band (floor or hanging); z1 binds the framing
    target.sigma_pos_m    = std::sqrt(std::max(0.0f, 0.5f * (S(0, 0) + S(1, 1))));
    target.sigma_extent_m = std::sqrt(std::max(0.0f, 0.5f * (S(3, 3) + S(4, 4))));

    // ── The belief half: what a detection from face i at range d would tell us ───────────────────
    // Legacy path: Rᵢ = σ_base² + (lat_rate·d)² — range-aware, so the same face is worth less from further away. Persistent
    // path: the engine's look (below) puts every point at the model's standing_point_variance at the look's mean range — the
    // same σ_base² + (lat_rate·d)², the fitter's R with its motion term 0 — and adds the rays and the extra terms. rc::nbv
    // calls this at each face's own stand-off, so the trade "further ⇒ detectable but less informative" is
    // resolved with the real numbers on both sides instead of one shared range.
    // On the persistent path the belief runs on the shared engine, and so does its offer (spec shared-engine G5): face i at its
    // stand-off is the standpoint plan_faces publishes (rc::nbv::face_viewpoint), and its raw gain is the engine's predicted
    // θ-marginal entropy drop of a look from there — the camera the planner scores (sensor), the occluders it sees
    // (obstacles) and the Helios as the fitter stages it (offer_lidar; absent ⇒ camera-only). The flag that selects the engine
    // for the update selects it for the offer: one switch, one engine.
    const rc::ai::offer::OfferSensors offer_cam{sensor, obstacles, offer_lidar};
    const auto engine_gain = rc::nbv::raw_gain_from_standpoints(target, [&](const Eigen::Vector2f& pos, float yaw)
    { return standpoint_gain(belief, pos, yaw, offer_cam); });
    const bool persistent = belief.params().persistent;
    const auto raw_gain = [&](int face_idx, float standoff) -> float
    {
        if (persistent) return engine_gain(face_idx, standoff);
        const float Ri = sigma_base * sigma_base + (lat_rate * standoff) * (lat_rate * standoff);
        const Eigen::Matrix<float, 6, 6> dI =
            belief.predicted_information(sample_face_surface(s, face_idx, belief.params().span()), Ri).topLeftCorner<6, 6>();
        return std::max(0.0f, rc::nbv::d_optimal_gain<6>(S, dI));   // single-view D-optimal info (nats)
    };

    // ★The room polygon is what kills the through-the-wall faces. A bed is wall-anchored, so its back
    // (and often one side) presents a perfectly VISIBLE face whose viewpoint is outside the room — and the raw
    // information term cannot tell front from back. Without the polygon `is_reachable` returns true for every
    // pose and such a face can win outright; nothing downstream refuses it either, because an unroutable goal
    // is REPAIRED, not rejected. Passing it turns "the target is behind the wall" into "that face is not a
    // viewpoint", which is a feasibility fact, not a preference.
    // The shared core (common/nbv/countable_planner.h): plan_faces, REFUSE on no usable face (the raw argmax would
    // stand in the wall and the controller would repair it to the floor at the object), scale the winner by the
    // useful fraction of its raw information (adequacy gap to Σ*), refuse a non-finite result.
    // G6: P(the body stands and turns at each offered standpoint) from the SHARED standpoint oracle (K3) — the controller's own
    // rasterisation and fit (common/standpoint/standpoint_oracle.h), on the inputs this agent holds: the room polygon, the obstacle
    // boxes, residual's cells priced by its published field. What differs from the controller is the INPUT, not the model:
    //   · cell = residual's grid_cell_size and margin 0 — the controller's Planner.CellSize and FootprintSafetyMarginM are its own
    //     config, not readable here (spec: no constant beyond the robot footprint), so this side is slightly more permissive;
    //   · obstacles = the graph's object boxes; the controller's are its tracker's polygons (+ temporary/virtual obstacles);
    //   · no passages (the controller's crossing corridor) and no live LiDAR hardening — the Planning-stage verdict the controller
    //     makes on an offered standpoint also ignores live-only cells (persistent_only).
    bool stand = false;
    if (occupied != nullptr and occupied->cell_size_m > 0.0f)
    {
        if (stand_oracle_.cell() != occupied->cell_size_m) stand_oracle_.configure(body, occupied->cell_size_m, /*margin_m=*/0.0f);
        // CS1: the SAME split the controller makes — a certain object (p = 1, or no stated belief) is the hard polygon it always was; an
        // uncertain one is an ObjectObstacle priced −log(1 − p) with its footprint convolved with its pose Gaussian. A p = 0.02
        // phantom is a toll, not a wall (OX1), and a wide-sigma object is spread thin instead of stamped at its mean.
        const auto split = rc::nbv::oracle_obstacles(obstacles);
        stand_oracle_.set_world(room_polygon, {}, split.hard, *occupied, split.soft);
        stand = stand_oracle_.has_world();
    }
    rc::nbv::CountableInputs in{sensor, kRobotRadiusM, obstacles, room_polygon};
    if (stand) in.stand = &stand_oracle_;
    in.existence = existence;   // EG1: each face also offers I(E;Y) at its own P(detect)
    // ★NO CONSUMER ⇒ NO EPISTEMIC BID (owner ruling for hood, 2026-11-13, applied to this clone 2026-11-14):
    // countable_dof.h declares no σ*, so useful = 0. The pose and the per-face ranking are still planned and
    // published; only the SHAPE part of the scalar gain is 0, so this agent never out-bids one whose gain is gap-bounded on shape.
    // EG1: the EXISTENCE part is not a shape DOF and has no σ*; it is bounded by ln 2 and falls by itself as P(exists) settles.
    const auto useful = [](float) { return 0.0f; };
    const auto res = rc::nbv::plan_countable(target, in, raw_gain, useful);
    if (res.refused_no_usable_face)
    {
        static int shouted = 0;
        if (shouted++ < 5)
            std::print("{}: [NBV] no usable face — every viewpoint is inside an obstacle or "
                       "outside the room. REFUSING (the raw argmax would stand in the wall).\n", agent_name_);
        return {};
    }
    if (not res.proposal.valid)
        return {};
    const rc::nbv::Plan& plan = res.plan;
    const int   bi        = plan.best_face;
    const float best_raw  = plan.face_raw_gains[bi];
    const float best_gain = res.proposal.epistemic_gain;

    static int dbg = 0;
    if (++dbg % 30 == 0)
    {
        // Dominant-uncertainty DOF, normalised by a common scale (10 cm / 0.1 rad) so metres and radians
        // are comparable — "which DOF is least known relative to its natural scale". (The gain decision
        // itself uses the unit-invariant log-det; this is only a readable diagnostic label.)
        constexpr float kRef = 0.10f;   // common scale: 10 cm / 0.1 rad
        static const char* fn[4] = {"+x", "-x", "+y", "-y"};
        int dom = 0; float best = -1.0f;
        for (int j = 0; j < S.rows(); ++j)
        {
            const float n = std::sqrt(std::max(0.0f, S(j, j))) / kRef;
            if (n > best) { best = n; dom = j; }
        }
        // Emit the ACTUAL stand-off, the framing it realises and the detection probability there, so
        // "the affordance is too close" is a readable number rather than something inferred from the viewer.
        // The stand-off is FACE-relative; dist_from_centre is what the viewer shows.
        const float fill = rc::nbv::predicted_fill(target, plan.best_pos, sensor, plan.best_yaw);
        std::print("[epistemic-NBV] standoff={:.2f}m band=[{:.2f},{:.2f}] fov=({:.0f},{:.0f})deg cam_z={:.2f} "
                   "fill={:.2f}→p_det={:.3f} vis={:.2f} target=({:.2f},{:.2f}) dist_from_centre={:.2f}m\n",
                   plan.best_standoff_m, plan.standoff_min_m, plan.standoff_max_m,
                   sensor.hfov_rad * 57.29578f, sensor.vfov_rad * 57.29578f, sensor.height_m,
                   fill, plan.face_p_detect[bi], plan.face_visible[bi],
                   plan.best_pos.x(), plan.best_pos.y(),
                   std::hypot(plan.best_pos.x() - s.cx, plan.best_pos.y() - s.cy));
        std::print("[epistemic-NBV] face={} gain={:.3f}(raw {:.3f}, existence {:.3f}) adq_gap={:.3f} | Σ dom-unc={} σ={:.3f}{} | "
                   "expected +x={:.2f} -x={:.2f} +y={:.2f} -y={:.2f} (p_det {:.2f},{:.2f},{:.2f},{:.2f})\n",
                   fn[bi], best_gain, best_raw, res.existence_nats, adequacy_gap, kCountableDofs[dom].name,
                   std::sqrt(std::max(0.0f, S(dom, dom))), kCountableDofs[dom].unit,
                   plan.face_gains[0], plan.face_gains[1], plan.face_gains[2], plan.face_gains[3],
                   plan.face_p_detect[0], plan.face_p_detect[1], plan.face_p_detect[2], plan.face_p_detect[3]);
    }

    EpistemicProposal proposal{res.proposal.epistemic_target_x_m, res.proposal.epistemic_target_y_m,
                               res.proposal.epistemic_target_yaw_rad, best_gain, true};
    // Object-relative viewpoint constraint (authoritative): publish ALL four faces with their EXPECTED per-face
    // gains (the ranking — P(detect)-weighted so an undetectable face cannot out-bid travel cost, and NOT
    // adequacy-clamped, else they tie) + the winning face's stand-off band + the framing the servo must drive
    // to + Σ*, so the controller picks the best FEASIBLE face itself. Face order matches [+x,-x,+y,-y].
    proposal.offer_parts    = res.parts;
    rc::nbv::refresh_existence(proposal, existence);   // face_gains, epistemic_gain, existence_nats: one definition (offer_gains)
    proposal.standoff_min_m = plan.standoff_min_m;
    proposal.standoff_max_m = plan.standoff_max_m;
    // The framing the servo advances to is the argmax of the SAME envelope the stand-off realises. Publishing a
    // different constant (this shipped 0.45) makes the servo drive the robot off the pose the planner chose.
    proposal.framing_fill   = plan.framing_fill;
    proposal.sigma_star     = sigma_star_array<6>(kCountableDofs);   // the SAME demands the adequacy gap used
    proposal.chosen_standoff_m = plan.best_standoff_m;
    proposal.chosen_p_detect   = plan.face_p_detect[bi];
    proposal.promised_nats     = best_raw;
    proposal.p_stand           = res.p_stand;
    proposal.sensor_vfov_rad   = sensor.vfov_rad;
    if (not proposal.is_finite())
        return {};
    return proposal;
}

// The engine's offer gain at ONE given standpoint (shared-engine plan rev 2, P1 follow-up): the call compute() makes for every
// face, with the same sensor (the caller's camera + this planner's detector envelope), obstacles and Helios. At the planner's own
// winning standpoint it IS the proposal's promised_nats, bit for bit (gain_query_test).
float EpistemicPlanner::gain_at(const CountableBelief& belief, const Eigen::Vector2f& pos, float yaw,
                                const rc::nbv::Sensor& sensor_in, const std::vector<Obstacle>& obstacles,
                                const std::optional<rc::ai::offer::OfferLidar>& offer_lidar) const
{
    const rc::nbv::Sensor sensor = with_envelope(sensor_in);
    const rc::ai::offer::OfferSensors offer_cam{sensor, obstacles, offer_lidar};
    return standpoint_gain(belief, pos, yaw, offer_cam);
}

}  // namespace rc
