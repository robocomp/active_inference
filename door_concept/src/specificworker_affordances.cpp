// door_concept pragmatic affordances: interaction state, DoorControl actuation, door reports, and transitable edges.
#include "specificworker.h"
#include "door_close_clear.h"
#include "door_leaf_memory.h"
#include "door_note_reader.h"
#include "../../common/room_resolve/room_resolve.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <print>
#include <vector>
#include <dsr/api/dsr_api.h>

namespace {
// door-passable spec step 0: the parts of P(passable), appended to the approach and cross why-lines.
std::string passable_parts(const rc::door::InteractionState& st)
{
    const double l0 = st.p_open_logit_w0;
    const double p0 = std::isfinite(l0) ? (l0 >= 0 ? 1.0 / (1.0 + std::exp(-l0)) : std::exp(l0) / (1.0 + std::exp(l0))) : -1.0;
    return std::format(" | P(passable) parts: σ_w {:.3f} m (post {:.3f}, model {:.3f}); at σ_w 0: {:.2f}; φ curve {} pts",
                       std::sqrt(st.sigma_w_post * st.sigma_w_post + st.sigma_w_model * st.sigma_w_model),
                       st.sigma_w_post, st.sigma_w_model, p0, st.phi_curve_n);
}

rc::door::core::ActuatorPending to_core(const rc::DoorActuator::Pending& p)
{ return {p.id, p.door_name, p.opening, p.state, p.settled}; }

rc::door::core::ActuatorCaps to_core(const rc::DoorActuator::Caps& c)
{
    rc::door::core::ActuatorCaps o;
    o.available = c.available; o.continuous_angle = c.continuous_angle; o.requires_human = c.requires_human;
    o.typical_latency_s = c.typical_latency_s; o.n_doors = c.n_doors; o.note = c.note;
    for (const auto& d : c.doors) o.doors.push_back({d.id, d.xy_mm, d.angle});
    return o;
}
}  // namespace

const rc::DoorActuator::Caps& SpecificWorker::actuator_refresh_caps()
{
    const auto& c = door_actuator_.refresh_caps();
    if (input_snapshot_.armed())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::RefreshCaps;
        call.caps = to_core(c);
        input_snapshot_.on_actuator_call(std::move(call));
    }
    return c;
}

std::optional<rc::DoorActuator::Pending> SpecificWorker::actuator_request(const std::string& door_name,
    const Eigen::Vector2f& xy_m, float yaw, float width_m, bool open, const Eigen::Matrix4d& world_T_room,
    const std::string& purpose, const std::string& provider_id)
{
    auto reply = door_actuator_.request(door_name, xy_m, yaw, width_m, open, world_T_room, purpose, provider_id);
    if (input_snapshot_.armed())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::Request;
        call.door_name = door_name; call.xy_m = xy_m; call.yaw = yaw; call.width_m = width_m; call.open = open;
        call.world_T_room = world_T_room; call.purpose = purpose; call.provider_id = provider_id;
        if (reply.has_value()) call.pending = to_core(reply.value());
        input_snapshot_.on_actuator_call(std::move(call));
    }
    return reply;
}

void SpecificWorker::actuator_poll(rc::DoorActuator::Pending& p)
{
    std::optional<rc::door::core::ActuatorPending> in;
    if (input_snapshot_.armed()) in = to_core(p);
    door_actuator_.poll(p);
    if (in.has_value())
    {
        rc::door::core::ActuatorCall call;
        call.kind = rc::door::core::ActuatorCallKind::Poll;
        call.poll_in = std::move(in);
        call.pending = to_core(p);
        input_snapshot_.on_actuator_call(std::move(call));
    }
}

// ─── Door actuation ──────────────────────────────────────────────────────────
//
// Which door a button press means. NEAREST TO THE ROBOT, and its name is put on the button, because
// "the door" is ambiguous the moment two are alive and a silent pick can open one across the flat.
std::optional<SpecificWorker::ActuationTarget> SpecificWorker::nearest_door_for_actuation() const
{
    if (not fitter_ or not inner_eigen_)
        return std::nullopt;
    const auto rtb = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return std::nullopt;
    const Eigen::Vector2f robot(static_cast<float>(rtb.value()(0, 3)),
                                static_cast<float>(rtb.value()(1, 3)));
    std::optional<ActuationTarget> best;
    for (const auto& [id, inst] : fitter_->instances())
    {
        if (inst.is_bearing_hypothesis)
            continue;   // a proto-object is a place to go and look, not a door to ask about
        const auto& st = inst.model.state();
        ActuationTarget t;
        t.name    = inst.node_name;
        // Use the aperture centre, not the leaf centre (which jumps on hinge flips and moves with phi).
        t.xy      = Eigen::Vector2f(st.ap_cx, st.ap_cy);
        t.yaw     = st.ap_yaw;
        t.width_m = st.w;
        t.range_m = (t.xy - robot).norm();
        // ★THE LEAF ANGLE, and whether it is a MEASUREMENT. In M0 phi is PINNED at 0 — it is not fitted
        // from anything, so a UI reading "0.0°" would be an assertion the robot has never checked. That
        // pin is also why a door that really opens reads as absent: the silhouette keeps predicting a
        // flush leaf. Showing the state and its provenance together is the difference between "the door
        // is shut" and "we have assumed the door is shut".
        t.phi = st.phi;                 // DoorState::phi — the belief's leaf angle (LeafPose has no phi)
        t.phi_fitted = true;    // M1: estimated per cycle from silhouette support (DoorFitter::estimate_phi)
        if (not best.has_value() or t.range_m < best->range_m)
            best = std::move(t);
    }
    return best;
}

// Reported evidence: poll the ltom_report_* nodes (metaconcept, LTOM-owned) about doors, at most once a second, on the main thread.
// Read only: a report never creates a node here. A scored report (report_outcome) keeps folding with its survival weight until LTOM sweeps its node.
// The stamp is the node-name suffix (ltom_report_<stamp>), which is LTOM's ReportRecord::stamp and what door_report_stamp must echo.
void SpecificWorker::poll_door_reports()
{
    const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count());
    if (not G or now_ms < door_reports_polled_ms_ + 1000)
        return;
    door_reports_polled_ms_ = now_ms;
    constexpr std::string_view prefix = "ltom_report_";
    door_reports_.clear();
    for (const auto& n : G->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(prefix))
            continue;
        const auto pred = G->get_attrib_by_name<report_predicate_att>(n);
        const auto target = G->get_attrib_by_name<report_target_att>(n);
        const auto llr = G->get_attrib_by_name<report_llr_att>(n);
        const auto said = G->get_attrib_by_name<report_said_ms_att>(n);
        if (not pred or not target or not llr or not said or not std::isfinite(*llr))
            continue;
        const bool open = *pred == "door_open";
        if (not open and *pred != "door_shut")
            continue;   // an object report: LTOM's
        const std::string_view tail = std::string_view(n.name()).substr(prefix.size());
        std::uint64_t stamp = 0;
        const auto [end, ec] = std::from_chars(tail.data(), tail.data() + tail.size(), stamp);
        if (ec != std::errc{} or end != tail.data() + tail.size() or stamp == 0)
            continue;
        door_reports_[*target].push_back({.stamp = stamp, .said_ms = *said, .says_open = open, .llr = static_cast<double>(*llr),
                                       .scored = G->get_attrib_by_name<report_outcome_att>(n).has_value()});
    }
}

std::span<const rc::door::DoorReport> SpecificWorker::reports_about(const std::string& door_name) const
{
    const auto it = door_reports_.find(door_name);
    return it == door_reports_.end() ? std::span<const rc::door::DoorReport>{} : std::span<const rc::door::DoorReport>(it->second);
}

// What the agent believes about INTERACTING with one door, this cycle. Every field carries its own
// `*_known`: "could not compute" is a different fact from "computed and it is false", and conflating
// the two is how a standing offer gets withdrawn by a missing input.
rc::door::InteractionState SpecificWorker::compute_interaction_state(const rc::DoorInstance& inst) const
{
    rc::door::InteractionState st;
    const auto& pg = cfg_.pragmatic;
    // A bearing-only hypothesis has no located aperture — there is nothing to approach, open or cross
    // yet, only a direction to look in. That is the epistemic affordance's job, and it already has it.
    if (not inst.ai2_initialized or inst.is_bearing_hypothesis)
        return st;

    const auto& ap = inst.aperture;
    st.phi_rad       = inst.phi_est;
    st.phi_known     = true;
    // Expectation of clear width over the full leaf-angle posterior (falls back to mean angle when no curve).
    st.clear_width_m = inst.phi_curve_log.empty() ? rc::door::clear_width(ap.w, inst.phi_est)
                                                  : rc::door::clear_width_expected(inst.phi_curve_log, ap.w);

    // P(passable): marginalised in log space over both the leaf-angle posterior and the reported aperture
    // width sigma (avoiding float underflow of collapsed curves and noisy argmax decisions).
    const float needed = pg.robot_passage_width_m + pg.passage_margin_m;
    const float sigma_w_rep = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance_reported()(1, 1)));
    st.sigma_w_post  = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(1, 1)));
    st.sigma_w_model = std::sqrt(std::max(0.0f, inst.ai2_belief.model_error_var().second));
    st.phi_curve_n   = static_cast<int>(inst.phi_curve_log.size());
    // Fold the latest person report into p_open_reported (for offers only; p_open stays perception-only)
    // weighted by survival under the leaf channel's inferred push hazard (door_report.h).
    const auto fold_door_report = [&](rc::door::InteractionState& s, const rc::DoorInstance& d)
    {
        const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
        rc::door::fold_door_report(s, reports_about(d.node_name), now_ms, d.leaf_channel.hazard());   // the belief's own push hazard per second (Gamma posterior), no new constant
    };
    // The opening the LiDAR measured this cycle (door_opening_edges.h): the body fits through what the beams crossed, whatever the leaf model reads.
    const float p_opening_seen = rc::door::measured_passable(inst.opening_runs, needed);
    if (const auto l0 = rc::door::passable_logit(inst.phi_curve_log, ap.w, needed, 0.0f); l0.has_value()) st.p_open_logit_w0 = rc::door::fuse_measured_opening(*l0, p_opening_seen);
    if (const auto l = rc::door::passable_logit(inst.phi_curve_log, ap.w, needed, sigma_w_rep); l.has_value())
    {
        st.p_open_logit = rc::door::fuse_measured_opening(*l, p_opening_seen);
        fold_door_report(st, inst);
        st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
        st.p_open_known = true;
        st.p_open_from_curve = true;
    }
    else if (const auto p = rc::door::passable_prob(inst.phi_curve, ap.w, needed); p.has_value())
    {
        st.p_open = *p;   // a curve carried without its log weights (a mirror's memory): the linear form
        st.p_open_logit = std::log(std::max(1e-300, double(*p))) - std::log(std::max(1e-300, 1.0 - double(*p)));
        fold_door_report(st, inst);
        st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
        st.p_open_known = true;
        st.p_open_from_curve = true;
    }
    else if (pg.phi_sigma_rad > 0.0f and not inst.phi_from_command)
    {
        // ★NOT REACHED WHILE phi_est IS OUR OWN COMMAND. See DoorInstance::phi_from_command: with no
        // curve AND an armed anticipation, marginalising over N(phi_est, sigma) would report the door
        // wide open because we ASKED for it to be, satisfy the `open` contract's own completion
        // predicate, and return Satisfied for a leaf that may not have moved. p_open_known then stays
        // false, write_interaction_state publishes the neutral 0, and `open` can only complete on a real
        // observation — or time out, which is the honest outcome when nobody ever saw the door open.
        // ★NO CURVE THIS CYCLE IS THE NORMAL CASE AT THE MOMENT IT MATTERS, which is why this branch is
        // not a fallback but part of the design. estimate_phi() clears phi_curve and refills it only from
        // a fresh mask — and this agent's own config records that the ADE20K posterior over a plainly
        // visible closed door collapses 0.995 → 0.048 as the robot CLOSES on it. So the door stops being
        // segmented exactly when the robot is in the actuation zone: read off the curve alone, `open`
        // would vanish at the only range from which it can be taken.
        // What stands in is the BELIEF about the angle, which is maintained across cycles: phi_est is a
        // rate-limited posterior mean carrying estimate_phi's own persistence prior. Its width is not
        // tracked, so it is supplied (phi_sigma_rad) and the SAME passability question is asked under a
        // discretised Gaussian about phi_est. Still a marginalisation, still no angle threshold — the
        // difference from the branch above is only where the weights come from, and the published
        // door_open_prob_from_curve flag says which so the two can never be confused in a log.
        std::vector<std::pair<float, float>> prior_curve;
        prior_curve.reserve(17);
        for (int i = -8; i <= 8; ++i)
        {
            const float z   = 0.25f * static_cast<float>(i);            // ±2σ in quarter-σ steps
            const float phi = std::clamp(inst.phi_est + z * pg.phi_sigma_rad,
                                          0.0f, static_cast<float>(M_PI) * 0.5f);
            prior_curve.emplace_back(phi, std::exp(-0.5f * z * z));
        }
        if (const auto p = rc::door::passable_prob(prior_curve, ap.w, needed); p.has_value())
        {
            st.p_open = *p;
            st.p_open_logit = std::log(std::max(1e-300, double(*p))) - std::log(std::max(1e-300, 1.0 - double(*p)));
            fold_door_report(st, inst);
            st.p_open = static_cast<float>(rc::door::sigmoid(st.p_open_logit));
            st.p_open_known = true;
            st.p_open_from_curve = false;
        }
    }

    // ── P(the robot is in the actuation zone), and which SIDE it is on ───────────────────────────
    if (not inner_eigen_)
        return st;
    const auto rtb = inner_eigen_->get_transformation_matrix(rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return st;   // ALWAYS check the optional (CLAUDE.md); no pose ⇒ nothing below is knowable
    const Eigen::Vector2f robot(static_cast<float>(rtb.value()(0, 3)),
                                 static_cast<float>(rtb.value()(1, 3)));
    const Eigen::Vector2f centre = ap.centre_xy();
    const Eigen::Vector2f normal = ap.across_u();
    const Eigen::Vector2f delta  = robot - centre;

    st.robot_side    = normal.dot(delta);      // signed distance to the aperture PLANE
    st.robot_range_m = delta.norm();

    // σ of that range: the door's own along-wall uncertainty projected onto the radial direction, plus
    // the robot↔door pose-chain uncertainty. The floor is what keeps this a probability rather than a
    // step function — with σ == 0, P(d ≤ R) is exactly the distance threshold this design avoids.
    const Eigen::Vector2f radial = st.robot_range_m > 1e-4f ? Eigen::Vector2f(delta / st.robot_range_m)
                                                             : normal;
    const float sigma_s  = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(0, 0)));  // θ = [s,w,h]
    const float var_door = std::pow(radial.dot(ap.wall_u) * sigma_s, 2.0f);
    const float var_pose = radial.x() * radial.x() * inst.chain_cov_xx
                         + radial.y() * radial.y() * inst.chain_cov_yy;
    const float sigma    = std::sqrt(var_door
                                     + std::max(var_pose, pg.pose_sigma_floor_m * pg.pose_sigma_floor_m));
    // ★THE ACTUATION ZONE IS A BAND. Near edge = the leaf's own swept arc: a door hinged on the aperture
    // edge reaches a full aperture-width out from the wall plane at 90 degrees, and since `LeafState::swing`
    // is NEVER FITTED (door_fitter sets it from config and it stays there) we cannot claim it opens away
    // from us. A robot inside that arc is struck by the door it just asked to be opened. Far edge = beyond
    // it a request is not unambiguously about THIS door. Both edges are physical; the old disc modelled
    // only the far one, so `open` stayed on offer right up against the leaf — failing toward the danger.
    const float d_arc = rc::door::safe_standoff(ap.w, pg);   // the FULL swept arc: the leaf surely swings toward the robot
    // The leaf's side as the node publishes it (door_leaf_memory.h): the same probabilities the memory stores.
    {
        const bool swing_same_ = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        const bool hinge_same_ = not inst.hinge_llr_ref.has_value() or *inst.hinge_llr_ref == inst.leaf.hinge;
        st.leaf_into_room_prob = rc::door::leafmem::p_into_room(inst.leaf.swing, swing_same_ ? inst.swing_llr : -inst.swing_llr);
        // the node's +x end (its yaw = the aperture's) is the belief's FAR jamb iff x_node . wall_u >= 0
        const bool plus_is_far = Eigen::Vector2f(std::cos(inst.model.state().ap_yaw), std::sin(inst.model.state().ap_yaw))
                                     .dot(ap.wall_u) >= 0.0f;
        st.leaf_hinge_plus_prob = rc::door::leafmem::p_hinge_plus((inst.leaf.hinge == rc::door::HingeSide::Far) == plus_is_far,
                                                                  hinge_same_ ? inst.hinge_llr : -inst.hinge_llr);
    }
    // First pass at the FULL arc: it only picks the side of the wall to stand on.
    float d_min = d_arc;
    float d_max = std::max(pg.actuation_reach_m, d_min + 0.30f);   // a band, never empty
    st.safe_standoff_m = d_min;
    // Stand in the MIDDLE of the actuation band: furthest from both failure modes (inside the leaf's arc on
    // one side, too far to be about this door on the other) and so the most tolerant of the pose error that
    // put us there. ★NOT ApproachStandoffM when that is inside the arc — a configured distance cannot know
    // how wide this particular door is.
    st.approach_standoff_m = 0.5f * (d_min + d_max);
    // Pick the approach side whose stand-off lies in the same region of the room polygon as the robot (rc::door::approach_side).
    st.approach_side = rc::door::approach_side(ap, robot, st.robot_side, st.approach_standoff_m,
                                               fitter_->room_polygon());
    // Weight the safe standoff arc by P(leaf swings toward approach side): full arc if toward/unknown,
    // body clearance if away (door_leaf_memory.h swing_weighted_arc).
    {
        const float p_toward = rc::door::leafmem::p_leaf_toward(st.leaf_into_room_prob, st.approach_side > 0.0f ? 1.0f : 0.0f);
        d_min = rc::door::leafmem::swing_weighted_arc(d_arc, 0.5f * pg.robot_passage_width_m, sigma, p_toward,
                                                      rc::door::kCloseContactRiskMax);
        d_max = std::max(pg.actuation_reach_m, d_min + 0.30f);
        st.safe_standoff_m = d_min;
        st.approach_standoff_m = 0.5f * (d_min + d_max);
    }
    // Include viewing angle in "at the door": P(w * |cos theta| >= needed) under the same sigma.
    const float cos_t = rc::door::facing_cos(delta.x(), delta.y(), normal.x(), normal.y());
    st.p_facing   = rc::door::prob_facing_opening(cos_t, ap.w, needed, sigma);
    st.facing_deg = std::acos(std::clamp(std::abs(cos_t), 0.0f, 1.0f)) * 57.2958f;
    st.p_band        = rc::door::prob_in_band(st.robot_range_m, d_min, d_max, sigma) * st.p_facing;
    // Marginalise the near edge over the door's state (see InteractionState::p_reach). Without a leaf-angle
    // posterior this cycle the door is treated as one that may need swinging: the band alone, as before.
    const float p_open_now = st.p_open_known ? std::clamp(st.p_open, 0.0f, 1.0f) : 0.0f;
    st.p_within      = rc::door::prob_within(st.robot_range_m, d_max, sigma) * st.p_facing;
    // Shared definition of the contract's reach measurement (door_passability.h door_reach_prob).
    st.p_reach       = rc::door::door_reach_prob(st.robot_range_m, d_min, d_max, sigma, st.p_facing, p_open_now);
    st.p_reach_known = true;
    st.range_sigma_m = sigma;
    // P(clear of the leaf's swing) for `close`, the swing SIDE included (door_close_clear.h): the MAP side's log-odds read as
    // the cross corridor reads them (signed against the reference they were accumulated for).
    {
        const bool swing_same = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        st.p_close_clear = rc::door::prob_clear_of_swing(st.robot_range_m, st.robot_side, d_arc, sigma, inst.leaf.swing,
                                                          swing_same ? inst.swing_llr : -inst.swing_llr,
                                                          0.5f * pg.robot_passage_width_m);
    }

    // ── P(the cross is executable from HERE): at the door x corridor clear of the leaf x passable ────────────────
    // The run is robot -> through-pose (the far side of the room being LEFT, the same side the cross offer latches).
    if (st.p_open_known and not inst.phi_curve_log.empty())
    {
        const float leave_side = rc::door::interior_side(ap, st.approach_standoff_m, fitter_->room_polygon(), st.approach_side);
        const float cross_standoff = std::max(pg.cross_standoff_m, 2.0f * inst.leaf_pose.half_w
                                              + 0.5f * pg.robot_passage_width_m + pg.swing_clearance_m);
        const auto thr = rc::door::through_pose(ap, leave_side, cross_standoff);
        rc::door::CrossCorridorBelief cb;
        cb.ap = ap; cb.phi_curve_log = inst.phi_curve_log;
        cb.hinge = inst.leaf.hinge; cb.swing = inst.leaf.swing;
        // the log-odds are signed against the reference they were last accumulated for (hinge_llr_ref / swing_llr_ref): read
        // them as the odds of the MAP leaf, exactly as the anchor does (specificworker_anchor.cpp)
        const bool hinge_same = not inst.hinge_llr_ref.has_value() or *inst.hinge_llr_ref == inst.leaf.hinge;
        const bool swing_same = not inst.swing_llr_ref.has_value() or (*inst.swing_llr_ref > 0.f) == (inst.leaf.swing > 0.f);
        cb.hinge_llr = hinge_same ? inst.hinge_llr : -inst.hinge_llr;
        cb.swing_llr = swing_same ? inst.swing_llr : -inst.swing_llr;
        // body half-width + the passage margin's half: the same body the passability uses; the gap's σ is the range's own
        st.p_corridor_clear = rc::door::prob_corridor_clear(cb, robot, Eigen::Vector2f(thr.x, thr.y),
                                                            0.5f * needed, sigma);
        // a measured span is a corridor the beams themselves crossed: the same evidence, the same OR
        st.p_corridor_clear = 1.0f - (1.0f - st.p_corridor_clear) * (1.0f - rc::door::measured_passable(inst.opening_runs, needed));
        st.corr_lateral_m = (robot - ap.centre_xy()).dot(ap.wall_u);
        st.corr_hinge_llr = cb.hinge_llr; st.corr_swing_llr = cb.swing_llr;
        // For cross executability, "at the door" uses P(facing) (apparent opening span) rather than actuation reach p_within.
        st.p_cross_exec = rc::door::cross_exec_prob(st.p_facing, st.p_corridor_clear, st.p_open);
        st.p_cross_exec_known = true;
    }

    // ── crossing progress, signed against the side latched when the claim was made ───────────────
    // "Crossed" is a CHANGE of side, not a position, so it is only defined while a claim is outstanding.
    // Outside one it stays 0 and unknown, and write_interaction_state publishes the neutral 0.
    if (std::isfinite(inst.cross_side0))
    {
        const float sgn = inst.cross_side0 < 0.0f ? -1.0f : +1.0f;
        st.crossing_progress = std::clamp(-sgn * st.robot_side
                                          / std::max(1e-3f, pg.cross_clearance_m), -1.0f, 1.0f);
        st.crossing_known = true;
    }
    return st;
}

// Decision log: the instance is being torn down — every affordance still offered is withdrawn WITH it (the node goes with
// the door), and the per-door transition memory is dropped so it cannot grow for ever.
void SpecificWorker::log_instance_teardown(const rc::DoorInstance& inst, const char* why)
{
    if (decision_log_.enabled())
    {
        using K = rc::door::DoorDecisionKind;
        const std::pair<const char*, const rc::pragmatic::PragmaticAffordance*> pr[] = {
            {"approach", &inst.aff_approach}, {"open", &inst.aff_open}, {"cross", &inst.aff_cross}, {"close", &inst.aff_close}};
        for (const auto& [kind, aff] : pr)
            if (aff->is_offered())
                decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, aff->epoch(), aff->last_p(), 0, 0,
                                     std::string(kind) + ":" + why);
        if (inst.affordance.node_id() != 0)
            decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, 0, 0, 0, 0, std::string("epistemic:") + why);
    }
    for (const char* k : {"approach", "open", "cross", "close", "epistemic"})
        aff_seen_.erase({inst.node_id, k});
}

// Decision log: the epistemic aff_door_N (ObjectAffordance) offered / withdrawn, seen after step_epistemic.
void SpecificWorker::log_epistemic_transition(const rc::DoorInstance& inst)
{
    if (not decision_log_.enabled())
        return;
    auto& seen = aff_seen_[{inst.node_id, "epistemic"}];
    const bool offered = inst.affordance.node_id() != 0;
    if (offered != seen.offered)
        decision_log_.record(offered ? rc::door::DoorDecisionKind::AffOffered : rc::door::DoorDecisionKind::AffWithdrawn,
                             inst.node_id, inst.node_name, 0, 0, 0, 0, "epistemic");
    seen.offered = offered;
}

// Decision log: an affordance's state TRANSITIONS, once each, as seen right after the cycle's update(). OFFERED/WITHDRAWN
// follow is_offered() (the node exists), EXECUTING follows claimed() (the consumer took it). a = the epoch on our node,
// b = P(precondition) last measured, c = P(claimed epoch) unused (0). Pure observation — decides nothing.
void SpecificWorker::log_affordance_transitions(const rc::DoorInstance& inst, const char* kind,
                                                const rc::pragmatic::PragmaticAffordance& aff)
{
    if (not decision_log_.enabled())
        return;
    auto& seen = aff_seen_[{inst.node_id, kind}];
    using K = rc::door::DoorDecisionKind;
    const bool offered = aff.is_offered(), claimed = aff.claimed();
    if (offered and not seen.offered)
        decision_log_.record(K::AffOffered, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    if (claimed and not seen.claimed)
        decision_log_.record(K::AffExecuting, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    if (not offered and seen.offered)
        decision_log_.record(K::AffWithdrawn, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(), 0, 0, kind);
    seen = {offered, claimed};
}

// consume_completion() + the decision-log row (a = epoch, b = P(precondition), c = the outcome code).
bool SpecificWorker::consume_completion_logged(const rc::DoorInstance& inst, const char* kind,
                                               rc::pragmatic::PragmaticAffordance& aff)
{
    if (not aff.consume_completion())
        return false;
    decision_log_.record(rc::door::DoorDecisionKind::AffCompleted, inst.node_id, inst.node_name, aff.epoch(), aff.last_p(),
                       static_cast<double>(static_cast<int>(aff.outcome())), 0, kind);
    return true;
}

void SpecificWorker::step_pragmatic_affordances(rc::DoorInstance& inst)
{
    if (not G or not scene_graph_)
        return;
    auto node_opt = G->get_node(inst.node_id);
    if (not node_opt.has_value())
        return;   // the door node is gone this cycle; del_node_slot will reset the affordances

    poll_door_reports();
    const auto& pg = cfg_.pragmatic;
    if (not inst.pragmatic_inited)
    {
        const rc::pragmatic::PragmaticAffordance::Policy pol{.offer_prob    = pg.offer_prob,
                                                              .withdraw_prob = pg.withdraw_prob,
                                                              .stable_cycles = pg.stable_cycles};
        inst.aff_approach.init(G, inst.node_id, inst.node_name, "approach", pol);
        inst.aff_open    .init(G, inst.node_id, inst.node_name, "open",     pol);
        inst.aff_cross   .init(G, inst.node_id, inst.node_name, "cross",    pol);
        inst.aff_close   .init(G, inst.node_id, inst.node_name, "close",    pol);
        inst.pragmatic_inited = true;
    }

    // Measure once, publish once, decide on exactly what was published. The dashboard, the log and the
    // three offers therefore cannot disagree about which cycle they are describing.
    inst.interaction = compute_interaction_state(inst);
    const auto& st = inst.interaction;
    // The first fresh leaf measurement after the person spoke scores the report, once: door_report_stamp / door_report_outcome =
    // P(the reported state | perception only) go on the door node and LTOM reads them. The report keeps folding (with its survival) until LTOM sweeps its node.
    if (inst.phi_measured and st.p_open_from_curve and not inst.phi_from_command)
    {
        const auto now_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch()).count());
        // ONE stamp/outcome slot per door node, for the latest report: it stays in it until LTOM has scored it. Committed only
        // after a successful write; a stamp no longer on the node (failed write, node recreated) is written again (M1).
        auto& slot = report_slots_[inst.node_name];
        const auto on_node = G->get_attrib_by_name<door_report_stamp_att>(*node_opt);
        if (const auto r = slot.next(reports_about(inst.node_name), now_ms,
                                     on_node.has_value() ? std::optional<std::uint64_t>{*on_node} : std::nullopt); r.has_value())
        {
            G->add_or_modify_attrib_local<door_report_stamp_att>(*node_opt, r->stamp);
            G->add_or_modify_attrib_local<door_report_outcome_att>(
                *node_opt, static_cast<float>(rc::door::report_outcome(st.p_open_logit_perception, r->says_open)));
            if (G->update_node(*node_opt)) slot.written(r->stamp);
            else std::print("door_concept: [report] {} update_node failed for report {}: retried next cycle\n", inst.node_name, r->stamp);
        }
    }
    // Score the second jamb every cycle only while a hinge-sensitive affordance or passage anchor is active.
    inst.hinge_question_live = inst.aff_approach.claimed() or inst.aff_open.claimed() or inst.aff_cross.claimed()
                               or inst.aff_close.claimed()
                               or (passage_anchor_.has_value()
                                   and (passage_anchor_->door_id == inst.node_id or passage_anchor_->door_name == inst.node_name));
    scene_graph_->write_interaction_state(node_opt.value(), st);
    // The existence memory rides the same update_node, and only what CHANGED: the ledger string (O(views) formats, KBs on the wire)
    // is rebuilt only when ViewLedger::version() / its view count moved since the last write.
    if (inst.ai2_initialized and not inst.is_bearing_hypothesis)
    {
        auto& pub = memory_published_[inst.node_id];
        const auto& led = inst.belief.ledger;
        const bool ledger_moved = not pub.has_ledger_sig or pub.ledger_version != led.version() or pub.ledger_views != led.views().size();
        // covariance()(2, 2) is the height: theta = [s, w, h, d]
        auto now = rc::door::memnote::note_of(identity_of(inst, ledger_moved),
                                              std::sqrt(std::max(0.0f, inst.ai2_belief.covariance()(2, 2))));
        const auto d = rc::door::memnote::changed_since(now, pub.has_ledger_sig ? &pub.last : nullptr);
        const auto gone = rc::door::memnote::gone_since(now, pub.has_ledger_sig ? &pub.last : nullptr, ledger_moved);
        if (rc::door::memnote::any_change(d))
        {
            scene_graph_->write_memory_state(node_opt.value(), d);
            rc::door::memnote::apply_changes(pub.last, d);
        }
        if (gone.any())   // a field written before and absent now (a lost leaf, an emptied ledger): its stale attribute goes
            rc::door::memnote::erase_gone(*G, node_opt.value(), pub.last, gone);
        pub.ledger_version = led.version(); pub.ledger_views = led.views().size(); pub.has_ledger_sig = true;
    }
    G->update_node(node_opt.value());

    // The public assertion about this doorway, decided on the SAME measurement the offers below use.
    step_transitable_edge(inst, st);

    const bool located = st.phi_known and st.p_reach_known;   // a real aperture AND a robot pose

    // A node appearing or disappearing changes the graph's shape, so the viewer's layout has to be
    // recomputed — the same reason the epistemic step has an on_affordance_created hook.
    const bool had_any = inst.aff_approach.is_offered() or inst.aff_open.is_offered()
                      or inst.aff_cross.is_offered() or inst.aff_close.is_offered();

    // ── approach ─────────────────────────────────────────────────────────────────────────────────
    // ★UNCONDITIONAL (p = 1) for a located door: a door can always be walked up to. What falls away as
    // the robot arrives is its VALUE, not its availability — approaching a door you are already at is
    // worth nothing, and saying so as a value rather than as a withdrawal is what stops the
    // complete→re-offer→complete ping-pong a preconditioned version would produce at the doorway. Its
    // completion predicate is door_reach_prob. For a door believed SHUT that is the band, i.e. `open`'s own
    // precondition, so "approach succeeded" and "open became possible" are one measurement; for a door
    // believed OPEN the leaf's arc no longer matters and anywhere within reach counts (InteractionState::p_reach).
    {
        rc::pragmatic::Offer o;
        o.known = located;
        // Best standpoint in the actuation band on the robot's side given remembered hand-backs
        // (door_approach_pose.h): P(complete) * P(inside) * P(not refused). The remaining unrefused share
        // drives the offer probability (independent of robot position so it cannot ping-pong at the doorway).
        const std::int64_t now_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
        inst.approach_memory.prune(now_ms, pg.approach_refusal_memory_s);
        rc::door::ApproachProblem apb;
        apb.side = st.approach_side;
        apb.d_min = st.safe_standoff_m;
        apb.d_max = std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f);
        // Evaluate pose and availability at the nominal pose floor sigma to avoid epoch churn; scale value
        // by the arrival pose sigma (localiser covariance at the standpoint).
        apb.sigma = pg.pose_sigma_floor_m;
        apb.sigma_arrival = rc::door::arrival_sigma(robot_pose_cov_in_room().value_or(Eigen::Matrix3f::Zero()),
                                                    0.5f * (apb.d_min + apb.d_max), pg.pose_sigma_floor_m);
        apb.needed_w = pg.robot_passage_width_m + pg.passage_margin_m;
        apb.sigma_w = std::sqrt(std::max(0.0f, inst.ai2_belief.covariance_reported()(1, 1)));   // width uncertainty nodes w, w +/- sqrt(3)*sigma_w
        apb.memory_s = pg.approach_refusal_memory_s;
        apb.footprint_r = 0.5f * pg.robot_passage_width_m + pg.passage_margin_m;
        apb.room = G ? rc::room::current_room_frame(*G) : std::string{};
        apb.polygon = fitter_->room_polygon();
        // Search on-axis inward to the body's reach, mixing P(complete) over the door's open state.
        apb.p_open = st.p_open_known ? std::clamp(st.p_open, 0.0f, 1.0f) : 0.0f;
        apb.s_floor = apb.footprint_r;
        const auto choice = rc::door::choose_approach_pose(inst.aperture, apb, inst.approach_memory, now_ms);
        const auto free_choice = rc::door::choose_approach_pose(inst.aperture, apb, rc::door::ApproachMemory{}, now_ms);
        const auto& pose = choice.pose;
        // Offer probability is the unrefused share of band serviceability times P(exists), except for a door
        // restored from memory and not yet seen: its approach carries P(exists) in value rather than offer
        // so going to the standpoint settles whether it still exists (open/cross still multiply by P(exists)).
        const bool settle_by_going = rc::door::restored_unseen(inst);
        o.p   = rc::door::approach_offer_prob(choice, free_choice) * (settle_by_going ? 1.0f : inst.belief.p());
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        inst.approach_offered_xy = {pose.x, pose.y};
        inst.approach_offered_valid = true;
        inst.approach_room = apb.room;
        inst.approach_side = apb.side;
        // M-3: the pose the consumer CLAIMED (what it is driving to, after its own repairs) is the one a hand-back refers to.
        if (inst.aff_approach.claimed() and inst.aff_approach.claim().has_value())
        {
            const auto& cl = inst.aff_approach.claim().value();
            if (not inst.approach_claimed_valid or cl.epoch != inst.approach_claimed_epoch)   // a NEW claim replaces the old
                inst.approach_claimed_epoch = cl.epoch;
            inst.approach_claimed_xy = {cl.x, cl.y};
            inst.approach_claimed_valid = true;
        }
        else if (inst.approach_claimed_valid and inst.aff_approach.epoch() != inst.approach_claimed_epoch)
            inst.approach_claimed_valid = false;   // the claimed proposal was replaced and nobody claims the new one
        // Value (nats): ValueApproach * P(complete at arrival sigma and reported width sigma); does not
        // multiply by (1 - P(reach)) because pragmatic offers are selected only when named by a passage.
        o.value    = pg.value_approach * choice.p_complete_live * (settle_by_going ? inst.belief.p() : 1.0f);   // P(exists) once
        o.contract = rc::door::approach_contract(pg);
        o.why      = std::format("P(complete at arrival σ {:.2f}) {:.2f}; P(served)={:.2f} = P(complete) {:.2f} × P(inside) {:.2f} × P(not refused) {:.2f} at standoff {:.2f} "
                                 "lateral {:+.2f} ({} hand-back(s) remembered); robot P(reach)={:.2f} = P(open) {:.2f} mix of "
                                 "P(band) {:.2f} ⇒ value {:.3f} nats; range {:.2f} m "
                                 "in band [{:.2f},{:.2f}] σ {:.2f}, w {:.2f}", apb.sigma_arrival, choice.p_complete_live, choice.score, choice.p_complete, choice.p_inside,
                                 1.0f - choice.p_refused, choice.standoff, choice.lateral, inst.approach_memory.refused.size(),
                                 st.p_reach, st.p_open_known ? st.p_open : 0.0f, st.p_band, o.value, st.robot_range_m,
                                 st.safe_standoff_m, std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f),
                                 st.range_sigma_m, inst.aperture.w);
        o.why += std::format(" × P(exists) {:.2f}{}", inst.belief.p(),
                             settle_by_going ? " in the VALUE (restored, unseen: going there settles it)" : "");
        o.why += passable_parts(st);
        inst.aff_approach.update(o);
        log_affordance_transitions(inst, "approach", inst.aff_approach);
        // Publish the on-axis standoff interval where reach_prob_at meets kApproachCompleteProb (at the offer's
        // arrival sigma) on aff_<door>_approach as aff_view_standoff_min/max (updated on change only; lo > hi = empty).
        if (located and G and inst.aff_approach.node_id() != 0)
        {
            const auto [lo, hi] = rc::door::approach_band(inst.aperture, apb);
            if (auto an = G->get_node(inst.aff_approach.node_id()); an.has_value())
            {
                const auto lo_old = G->get_attrib_by_name<aff_view_standoff_min_att>(an.value());
                const auto hi_old = G->get_attrib_by_name<aff_view_standoff_max_att>(an.value());
                if (not lo_old.has_value() or not hi_old.has_value() or lo_old.value() != lo or hi_old.value() != hi)
                {
                    G->add_or_modify_attrib_local<aff_view_standoff_min_att>(an.value(), lo);
                    G->add_or_modify_attrib_local<aff_view_standoff_max_att>(an.value(), hi);
                    G->update_node(an.value());
                }
            }
        }
    }

    // ── open ─────────────────────────────────────────────────────────────────────────────────────
    // Possible when the robot is believed to be IN the actuation zone AND the aperture is believed NOT
    // passable. Both halves are needed: offering "open" from across the room is a request the consumer
    // would have to chain by itself, and offering it for a door already standing open is asking for a
    // no-op. The product is the joint probability under the two independent beliefs — no gate on either.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known and not cfg_.door_control_endpoint.empty();
        // Offer probability is availability P(shut) * P(exists); robot band position is enforced by the contract's `pre:` clause.
        o.p     = std::clamp(1.0f - st.p_open_reported, 0.0f, 1.0f) * inst.belief.p();   // a phantom affords no `open`; the person's report counts (I1)
        if (inst.actuation_refused)
        {
            // ★A REFUSAL IS INFORMATION, and this kind is permanent: UnknownDoor / NotActuable mean never
            // ask again. Keeping the affordance on the wire would advertise an action that can only fail,
            // and an impossible offer with a plausible price is worse than silence.
            o.p   = 0.0f;
            o.why = "the provider cannot actuate this door: " + inst.actuation_note;
        }
        else
            o.why = std::format("P(in band)={:.2f} (incl. P(facing)={:.2f} at {:.0f} deg off the normal) × P(shut)={:.2f}{}",
                                 st.p_band, st.p_facing, st.facing_deg,
                                 1.0f - st.p_open_reported, st.p_open_from_curve ? "" : " (phi from the belief, no curve)");
        if (st.report_stamp != 0)
            o.why += std::format(" [the person's report {} folded in; perception alone P(shut)={:.2f}]", st.report_stamp, 1.0f - st.p_open);
        const auto pose = rc::door::front_pose(inst.aperture, st.approach_side, st.approach_standoff_m);
        // Orient policy: the (x,y) is informational — the consumer does not navigate, it turns to face
        // the leaf and waits for the world to change. The YAW is the part that acts.
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_open;
        o.contract = rc::door::open_contract(pg);
        o.why += std::format(" × P(exists) {:.2f}", inst.belief.p());
        inst.aff_open.update(o);
        log_affordance_transitions(inst, "open", inst.aff_open);
    }

    // ── cross ────────────────────────────────────────────────────────────────────────────────────
    // Possible exactly while the aperture is believed passable for THIS robot's body. The target is on
    // the far side and the heading carries the robot through; completion is the change of side.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known;
        // D3: the OFFER is availability (P(passable)); the robot's pose enters only through the contract's `pre:`
        // (door_cross_exec_prob), which makes the controller re-approach. See rc::door::cross_offer_prob.
        o.p     = rc::door::cross_offer_prob(st.p_open_reported) * inst.belief.p();   // a phantom affords no `cross`; the person's report counts (I1)
        if (not inst.aff_cross.claimed() or inst.cross_side_latched == 0.0f)
            inst.cross_side_latched = rc::door::interior_side(inst.aperture, st.approach_standoff_m,
                                                              fitter_->room_polygon(), st.approach_side);   // leave THIS room
        // Through-pose depth on the far side: DoorAffordance.CrossTargetM when set, else past the leaf's
        // swept radius (width + half body + swing clearance, floored at CrossStandoffM).
        const float cross_standoff = rc::door::cross_target_depth(pg.cross_target_m, pg.cross_standoff_m, inst.leaf_pose.half_w,
                                                                    pg.robot_passage_width_m, pg.swing_clearance_m);
        inst.cross_standoff_m = cross_standoff;
        const auto pose = rc::door::through_pose(inst.aperture, inst.cross_side_latched, cross_standoff);
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_cross;
        o.contract = rc::door::cross_contract(pg);
        o.why      = std::format("P(passable)={:.2f} (log-odds {:+.1f}) — clear span {:.2f} m at phi={:.2f} rad vs {:.2f} m of body"
                                 " × P(at the door)={:.2f} [actuation band; the cross uses P(facing) {:.2f} at {:.0f} deg] (range {:.2f} m ≤ {:.2f}, σ {:.2f})"
                                 " × P(corridor clear of the leaf)={:.2f} (robot {:+.2f} m along the wall, hinge llr {:+.1f}, swing llr {:+.1f}) ⇒ P(cross executable)={:.2f} [pre: only; the offer is P(passable)]",
                                 st.p_open, st.p_open_logit, st.clear_width_m, st.phi_rad,
                                 pg.robot_passage_width_m + pg.passage_margin_m, st.p_within, st.p_facing, st.facing_deg,
                                 st.robot_range_m,
                                 std::max(pg.actuation_reach_m, st.safe_standoff_m + 0.30f), st.range_sigma_m,
                                 st.p_corridor_clear, st.corr_lateral_m, st.corr_hinge_llr, st.corr_swing_llr, st.p_cross_exec);
        o.why += std::format(" × P(exists) {:.2f}", inst.belief.p());
        if (st.report_stamp != 0)
            o.why += std::format(" [offer P(passable)={:.2f} with the person's report {} folded in]", st.p_open_reported, st.report_stamp);
        o.why += passable_parts(st);
        inst.aff_cross.update(o);
        log_affordance_transitions(inst, "cross", inst.aff_cross);
    }

    // ── close ────────────────────────────────────────────────────────────────────────────────────
    // Possible while the door is believed open. Reach to a standpoint clear of the leaf's swing
    // (door_close_clear.h); the close request waits below until the robot is clear so the door never
    // closes onto the robot. Pragmatic, selected only when a mission asks for `close`.
    {
        rc::pragmatic::Offer o;
        o.known = located and st.p_open_known and not cfg_.door_control_endpoint.empty();
        o.p     = st.p_open_reported;   // the person's report counts in the offer, never in the contract's completion (I1)
        if (inst.actuation_refused)
        {
            o.p   = 0.0f;   // never-ask-again from the provider: see `open`
            o.why = "the provider cannot actuate this door: " + inst.actuation_note;
        }
        else
            o.why = std::format("P(open)={:.2f}; P(clear of the swing)={:.2f} here (range {:.2f} m vs swept {:.2f} m, side {:+.2f} m, "
                                "swing {:+.0f} llr {:+.1f}, σ {:.2f})", st.p_open, st.p_close_clear, st.robot_range_m,
                                st.safe_standoff_m, st.robot_side, inst.leaf.swing, inst.swing_llr, st.range_sigma_m);
        // the standpoint: where the robot is if it is already clear, else the middle of the actuation band (beyond the arc)
        // clear here: stay; else far enough that the close can go out WHEREVER the robot stops (door_close_clear.h close_standoff)
        const float standoff = st.p_close_clear >= 1.0f - rc::door::kCloseContactRiskMax
                                   ? st.robot_range_m : rc::door::close_standoff(st.robot_range_m, st.safe_standoff_m, st.range_sigma_m);
        const auto pose = rc::door::front_pose(inst.aperture, st.approach_side, standoff);
        o.x_m = pose.x; o.y_m = pose.y; o.yaw_rad = pose.yaw;
        o.value    = pg.value_open;
        o.contract = rc::door::close_contract(pg);
        inst.aff_close.update(o);
        log_affordance_transitions(inst, "close", inst.aff_close);
    }

    if (const bool has_any = inst.aff_approach.is_offered() or inst.aff_open.is_offered()
                          or inst.aff_cross.is_offered() or inst.aff_close.is_offered(); has_any != had_any)
        trigger_graph_layout_twopi();

    // ── Claim side effects ───────────────────────────────────────────────────────────────────────
    // One-shot claim latch: keep `open_claim_unserved` armed until served or the consumer drops the claim,
    // so a request is neither fired repeatedly nor lost if it cannot run on the first cycle.
    if (inst.aff_open.consume_claim())
        inst.open_claim_unserved = true;
    if (inst.open_claim_unserved and not inst.aff_open.claimed())
        inst.open_claim_unserved = false;
    if (inst.open_claim_unserved)
    {
        // The claim is on this instance's `open` node, so no extra epoch or distance gate is applied here;
        // provider door matching uses this door's own aperture pose (request_door_actuation).
        if (not pg.autonomous_actuation)
        {
            inst.open_claim_unserved = false;
            inst.actuation_note = "autonomous actuation is disabled (DoorAffordance.AutonomousActuation)";
            std::print("door_concept: [open] {} was CLAIMED but autonomous actuation is off — "
                       "the request must come from the strip button\n", inst.node_name);
        }
        else
        {
            inst.open_claim_unserved = false;   // served: one request per claim, whatever the provider says
            std::string why;
            // No provider id from here: the request path CHOOSES the provider door per door (nearest by
            // place); pg.actuation_provider_id is only its fallback when no frame resolves.
            if (request_door_actuation(inst, /*open=*/true, /*provider_id=*/std::string{},
                                        "robot needs to pass through", why)
                and (inst.open_actuated = true))
                std::print("door_concept: [open] {} claimed → asked the provider to OPEN it "
                           "(request {} of this run)\n", inst.node_name, inst.actuation_requests);
            else
            {
                inst.actuation_note = why;
                std::print("door_concept: [open] {} claimed but the request was refused LOCALLY: {}\n",
                           inst.node_name, why);
            }
        }
    }
    // `close`, served like `open` (one request per claim). No stale-epoch question: the claimed pose is where the
    // robot already stands, beside THIS door.
    if (inst.aff_close.consume_claim())
        inst.close_claim_unserved = true;
    if (inst.close_claim_unserved and not inst.aff_close.claimed())
        inst.close_claim_unserved = false;
    if (inst.close_claim_unserved and st.p_close_clear < 1.0f - rc::door::kCloseContactRiskMax)
    {
        if (not std::exchange(inst.close_wait_logged, true))
            std::print("door_concept: [close] {} claimed — the request waits until the robot is clear of the swing "
                       "(P(clear) {:.2f})\n", inst.node_name, st.p_close_clear);
    }
    else if (inst.close_claim_unserved)
    {
        inst.close_claim_unserved = false;
        inst.close_wait_logged = false;
        if (not pg.autonomous_actuation)
        {
            inst.actuation_note = "autonomous actuation is disabled (DoorAffordance.AutonomousActuation)";
            std::print("door_concept: [close] {} was CLAIMED but autonomous actuation is off\n", inst.node_name);
        }
        else if (std::string why; request_door_actuation(inst, /*open=*/false, /*provider_id=*/std::string{},
                                                          "the robot has gone through; closing the door behind it", why)
                 and (inst.close_actuated = true))
            std::print("door_concept: [close] {} claimed → asked the provider to CLOSE it (request {} of this run)\n",
                       inst.node_name, inst.actuation_requests);
        else
        {
            inst.actuation_note = why;
            std::print("door_concept: [close] {} claimed but the request was refused LOCALLY: {}\n", inst.node_name, why);
        }
    }
    // A door that changes state on our command provides positive existence evidence (Existence.ActuationLlr),
    // applied once at the next existence update via ViewLedger::add_actuation.
    const auto actuation_evidence = [&](const char* kind, bool& actuated, const rc::pragmatic::PragmaticAffordance& aff)
    {
        if (actuated and aff.outcome() == rc::affordance::Outcome::Satisfied)
        {
            inst.pending_actuation_llr += cfg_.exist_actuation_llr;
            std::print("door_concept: [existence] {} changed state on our {} — P(exists) {:.2f}, +{:.2f} nats at the next update\n",
                       inst.node_name, kind, inst.belief.p(), cfg_.exist_actuation_llr);
        }
        actuated = false;
    };
    if (consume_completion_logged(inst, "close", inst.aff_close))
    {
        std::print("door_concept: [close] {} finished, outcome = {} (P(passable) is now {:.2f})\n", inst.node_name,
                   rc::affordance::to_string(inst.aff_close.outcome()), st.p_open);
        actuation_evidence("close", inst.close_actuated, inst.aff_close);
    }
    if (consume_completion_logged(inst, "open", inst.aff_open))
    {
        std::print("door_concept: [open] {} finished, outcome = {} (P(passable) is now {:.2f}{})\n",
                   inst.node_name, rc::affordance::to_string(inst.aff_open.outcome()),
                   st.p_open, st.p_open_known ? "" : ", unmeasured");
        // Judge an issued open request against the leaf belief (core/open_attempt.h), kept live until the next
        // actuation. If no provider door existed at this place, apply the negative likelihood ratio once.
        if (inst.open_actuated)
        {
            const float d = inst.open_attempt.start(inst.open_due_s, st.p_open, inst.leaf_obs_s, inst.leaf_obs_interval_s, cfg_.exist_actuation_llr);
            inst.pending_actuation_llr += d;
            std::print("door_concept: [existence] {} open attempt judged against the belief: P(open) {:.2f}, {:.1f} s of leaf looks since "
                       "the swing's end (look interval {:.2f} s) — {:+.2f} nats, live until this door's next actuation\n",
                       inst.node_name, st.p_open, std::max(0.0, inst.leaf_obs_s - inst.open_due_s), inst.leaf_obs_interval_s, d);
        }
        else if (const float l = rc::door::core::open_attempt_llr(false, inst.open_request_no_door, false, cfg_.exist_actuation_llr); l < 0.0f)
        {
            inst.pending_actuation_llr += l;
            std::print("door_concept: [existence] {} did not open on our attempt (nothing that opens is at this place) — P(exists) {:.2f}, "
                       "{:.2f} nats at the next update\n", inst.node_name, inst.belief.p(), l);
        }
        inst.open_request_no_door = false;
        inst.open_actuated = false;   // judged above (the attempt term replaces the old satisfied/failed pair)
    }
    if (inst.open_attempt.live)
    {   // the attempt's term follows the belief (replaced, never accumulated) until this door's next actuation
        const float before = inst.open_attempt.applied;
        const float d = inst.open_attempt.update(st.p_open, inst.leaf_obs_s, inst.leaf_obs_interval_s, cfg_.exist_actuation_llr);
        inst.pending_actuation_llr += d;
        if (std::abs(d) > 0.0f and std::signbit(before) != std::signbit(inst.open_attempt.applied))
            std::print("door_concept: [existence] {} open attempt now {:+.2f} nats (P(open) {:.2f})\n", inst.node_name,
                       inst.open_attempt.applied, st.p_open);
    }

    if (inst.aff_cross.consume_claim())
    {
        // ★LATCH THE SIDE, ONCE, HERE. door_crossing_progress is signed against it, so re-latching per
        // cycle would make the measure its own input and read 0 for ever — the crossing could never
        // complete and the contract would always time out.
        //
        // ★AND LATCH IT AGAINST THE CONSUMER'S OWN TARGET WHERE WE HAVE IT (protocol invariant 2: the
        // producer measures progress against executing_target_*, NEVER against its own latest
        // publication). The through-pose we published says which side we EXPECT the robot to end up on;
        // the claim says which side it is actually driving to, after its own repairs. If the consumer
        // repaired our target to the opposite side of the aperture — which it may legitimately do when
        // ours is unreachable — then progress signed against our expectation would count the crossing
        // backwards and the contract could only ever time out. With no edge (a pre-rollout consumer) we
        // fall back to the robot's measured side, which is what this did before.
        inst.cross_side0 = st.robot_side;
        if (const auto& c = inst.aff_cross.claim(); c.has_value())
        {
            const Eigen::Vector2f n = inst.aperture.across_u();
            const Eigen::Vector2f centre = inst.aperture.centre_xy();
            const float target_side = n.dot(Eigen::Vector2f(c->x, c->y) - centre);
            // The robot must END on the far side of the plane from where it starts. If the consumer's
            // committed target is on the SAME side as the robot, this claim is not a crossing at all.
            if (target_side * st.robot_side > 0.0f)
                std::print("door_concept: [cross] ⚠{} claimed, but the consumer is driving to "
                           "({:.2f},{:.2f}), which is on the robot's OWN side of the aperture "
                           "(side {:+.2f} vs robot {:+.2f}) — this claim cannot complete as a crossing\n",
                           inst.node_name, c->x, c->y, target_side, st.robot_side);
        }
        std::print("door_concept: [cross] {} claimed from side {:+.2f} m — through-pose ({:.2f},{:.2f})\n",
                   inst.node_name, inst.cross_side0,
                   rc::door::through_pose(inst.aperture, inst.cross_side_latched, inst.cross_standoff_m).x,
                   rc::door::through_pose(inst.aperture, inst.cross_side_latched, inst.cross_standoff_m).y);
    }
    if (consume_completion_logged(inst, "cross", inst.aff_cross))
    {
        std::print("door_concept: [cross] {} finished, outcome = {} (progress {:+.2f})\n",
                   inst.node_name, rc::affordance::to_string(inst.aff_cross.outcome()),
                   st.crossing_progress);
        inst.cross_side0 = std::numeric_limits<float>::quiet_NaN();
    }
    if (consume_completion_logged(inst, "approach", inst.aff_approach))
    {
        const auto outcome = inst.aff_approach.outcome();
        std::print("door_concept: [approach] {} finished, outcome = {} (P(reach)={:.2f})\n",
                   inst.node_name, rc::affordance::to_string(outcome), st.p_reach);
        // Remember a handed-back standpoint (Unreachable/Infeasible/OutsideRoom) as decaying blocked evidence
        // using the consumer's claimed pose (or the offered pose if none) so the next offer re-solves around it.
        if ((outcome == rc::affordance::Outcome::Unreachable or outcome == rc::affordance::Outcome::Infeasible
             or outcome == rc::affordance::Outcome::OutsideRoom)
            and (inst.approach_claimed_valid or inst.approach_offered_valid))
        {
            const Eigen::Vector2f xy = inst.approach_claimed_valid ? inst.approach_claimed_xy : inst.approach_offered_xy;
            inst.approach_memory.refuse(inst.aperture, inst.approach_side, inst.approach_room, xy,
                                        static_cast<std::int64_t>(rc::provenance::now_ms()));
            std::print("door_concept: [approach] {} {} standpoint ({:.2f},{:.2f}) handed back — remembered as blocked "
                       "(decays on {:.0f} s); the next offer is re-solved around it\n", inst.node_name,
                       inst.approach_claimed_valid ? "claimed" : "offered", xy.x(), xy.y(),
                       cfg_.pragmatic.approach_refusal_memory_s);
        }
        inst.approach_claimed_valid = false;   // a completion ends that claim
    }
}

// ─── ONE request path: ask a provider to move a door ─────────────────────────────────────────────
//
// Called by the strip buttons AND by the `open` affordance when the consumer claims it. Everything that
// can go wrong about frames, identity and anticipation is decided here, once.
//
// ★NOTHING IN HERE EVER CONCLUDES THAT A DOOR IS OPEN. `Delivered` means the provider did what it was
// asked, not that the world changed; that stays a perceptual question, answered by door_open_prob from
// the image. Wiring a protocol event into a belief is the mistake the affordance work spent a month
// removing.
// The single request path, wrapped so the decision log sees EVERY request, including the ones refused locally.
bool SpecificWorker::request_door_actuation(rc::DoorInstance& inst, bool open, const std::string& provider_id,
                                             const std::string& purpose, std::string& why)
{
    const bool sent = request_door_actuation_impl(inst, open, provider_id, purpose, why);
    decision_log_.record(rc::door::DoorDecisionKind::ActuatorRequest, inst.node_id, inst.node_name, open ? 1.0 : 0.0, sent ? 1.0 : 0.0,
                         double(inst.actuation_requests), 0,
                         purpose + "|" + (sent ? inst.actuation_note : why));
    return sent;
}

bool SpecificWorker::request_door_actuation_impl(rc::DoorInstance& inst, bool open,
                                                  const std::string& provider_id,
                                                  const std::string& purpose, std::string& why)
{
    why.clear();
    if (cfg_.door_control_endpoint.empty())
    { why = "no DoorControl endpoint configured"; return false; }

    // ★THE APERTURE, NOT THE LEAF. What a provider is asked to move is identified by the DOORWAY — the
    // static hole in the wall — and the leaf is the part that moves. At phi == 0 the two coincide
    // exactly, so this is identical to the previous behaviour today, and it stops the quoted pose
    // wandering by w/2 the moment a leaf actually swings, which is precisely when we ask again.
    const auto& ap        = inst.aperture;
    const Eigen::Vector2f xy = ap.centre_xy();
    const float yaw       = ap.yaw();
    const float width_m   = ap.w;

    // Resolve world<-room without using `root` (root->Shadow is identity and Shadow->room is robot-local,
    // so root<-room moves with the robot). Sources in priority order:
    //   1. Simulator witness: world<-body from robot_gt_* composed with body<-room.
    //   2. Learned registration for this room from explicit operator picks only.
    const std::string room_name = rc::room::current_room_frame(*G);
    Eigen::Matrix4d world_T_room = Eigen::Matrix4d::Identity();
    bool have_tf = false;
    std::string tf_source;
    if (inner_eigen_)
        if (const auto robots = G->get_nodes_by_type("robot"); not robots.empty())
        {
            const auto gx = G->get_attrib_by_name<robot_gt_x_att>(robots.front());
            const auto gy = G->get_attrib_by_name<robot_gt_y_att>(robots.front());
            const auto ga = G->get_attrib_by_name<robot_gt_angle_att>(robots.front());
            if (gx.has_value() and gy.has_value() and ga.has_value())
                if (const auto rtb = inner_eigen_->get_transformation_matrix(room_name, "body", 0); rtb.has_value())
                {
                    world_T_room = rc::world_T_body_from_sim_gt(gx.value(), gy.value(), ga.value())
                                 * rtb.value().matrix().inverse();
                    have_tf = true;
                    tf_source = std::format("sim witness: robot_gt ({:.3f}, {:.3f}) m ∘ body←{}", gx.value(),
                                            gy.value(), room_name);
                }
        }
    if (not have_tf)
        if (const auto& f = door_registration_.solve(room_name); f.valid)
            if (const auto reg = door_registration_.world_T_room(); reg.has_value())
            {
                world_T_room = *reg;
                have_tf = true;
                tf_source = std::format("learned registration of {} ({} pair(s), residual {:.3f} m{})", room_name,
                                        f.n_pairs, f.residual_m, f.provisional ? ", PROVISIONAL" : "");
            }

    // Provider door selection: explicit operator pick > nearest advertised door in world frame >
    // DoorAffordance.ActuationProviderId fallback (only when no world<-room transform is available).
    const bool operator_pick = not provider_id.empty();
    std::string chosen_id = provider_id;
    std::string id_reason = operator_pick ? "operator pick (strip)" : "";
    const Eigen::Vector2f ours_world = (world_T_room * Eigen::Vector4d(xy.x(), xy.y(), 0.0, 1.0))
                                           .head<2>().cast<float>();
    if (not operator_pick and have_tf)
    {
        if (door_actuator_.caps().doors.empty())
            actuator_refresh_caps();   // the strip UI normally refreshes these; a headless run may not have
        if (const auto m = rc::nearest_provider_door(door_actuator_.caps().doors, ours_world); m.has_value())
        {
            if (m->dist_m > cfg_.pragmatic.actuation_match_max_m)
            {
                why = std::format("nearest advertised door {} is {:.2f} m from {} at world ({:.2f}, {:.2f}) m "
                                  "(> DoorAffordance.ActuationMatchMaxM {:.2f}) — not asking to open some other "
                                  "door [{}]", m->id, m->dist_m, inst.node_name, ours_world.x(), ours_world.y(),
                                  cfg_.pragmatic.actuation_match_max_m, tf_source);
                std::println("door_concept: [actuator] REFUSED locally: {}", why);
                if (open) inst.open_request_no_door = true;
                return false;
            }
            chosen_id = m->id;
            id_reason = m->runner_up_m >= 0.0f
                ? std::format("nearest by place: {:.2f} m (runner-up {:.2f} m)", m->dist_m, m->runner_up_m)
                : std::format("nearest by place: {:.2f} m (only advertised door)", m->dist_m);
        }
        else
            id_reason = "provider advertises no ids — it resolves by the pose sent";
    }
    if (chosen_id.empty() and not have_tf)
    {
        if (cfg_.pragmatic.actuation_provider_id.empty())
        {
            why = std::format("no world←{} transform (no sim witness, no registration for this room) and no "
                              "DoorAffordance.ActuationProviderId fallback — pick a provider door in the strip",
                              room_name);
            return false;
        }
        chosen_id = cfg_.pragmatic.actuation_provider_id;
        id_reason = "⚠CONFIGURED FALLBACK (DoorAffordance.ActuationProviderId): no frame to match by place";
    }
    std::println("door_concept: [actuator] {} {} -> provider door '{}' — {}; our door at world ({:.3f}, {:.3f}) m "
                 "[{}]", open ? "OPEN" : "CLOSE", inst.node_name, chosen_id.empty() ? "(by place)" : chosen_id,
                 id_reason, ours_world.x(), ours_world.y(), have_tf ? tf_source : "no transform");

    door_pending_ = actuator_request(inst.node_name, xy, yaw, width_m, open, world_T_room,
                                     purpose, chosen_id);
    if (not door_pending_.has_value())
    { why = "no provider"; return false; }
    ++inst.actuation_requests;
    inst.actuation_note = door_pending_->state;

    // ★A REFUSAL IS INFORMATION, AND THE KINDS DIFFER (door_actuator.h). UnknownDoor / NotActuable mean
    // never ask again, and the `open` affordance reads this to stop offering an action that can only
    // fail. TemporarilyBusy and Declined are NOT latched: "later" and "a person said no this time" are
    // different beliefs from "this door cannot be actuated", and collapsing them into one would retire a
    // perfectly good affordance on a transient.
    if (door_pending_->settled)
    {
        const auto& st = door_pending_->state;
        // Match DoorActuator::refusal_text strings ("unknown door" / "not actuable"), not enum names.
        if (st.find("unknown door") != std::string::npos or st.find("not actuable") != std::string::npos)
        {
            inst.actuation_refused = true;
            std::print("door_concept: [actuator] {} is NOT ACTUABLE by this provider ({}) — "
                       "the `open` affordance will stop being offered for it\n", inst.node_name, st);
        }
    }

    // Record a room-scoped registration correspondence only on explicit operator picks (never on
    // configured fallbacks or self-selected matches), so bad correspondences cannot pollute the fit.
    if (operator_pick and not door_pending_->settled)
        for (const auto& d : door_actuator_.caps().doors)
            if (d.id == provider_id)
            {
                // The pair carries BOTH yaws, so a one-pair fit can recover rotation and the result is
                // identical after a restart instead of silently assuming none.
                door_registration_.add({xy, d.xy_mm / 1000.0f, inst.node_name, d.id, yaw, d.angle, room_name},
                                       "etc/door_world_registration.csv");
                const auto& f = door_registration_.solve(room_name);
                std::println("door_concept: [registration] {} pair(s) -> theta {:+.3f} rad "
                             "t ({:+.3f}, {:+.3f}) m, residual {:.3f} m{}",
                             f.n_pairs, f.theta, f.t.x(), f.t.y(), f.residual_m,
                             f.provisional ? "  ⚠PROVISIONAL (one pair: rotation from yaws)" : "");
                break;
            }

    // Arm leaf-angle anticipation as a time-varying prior on phi while the swing executes; still scored
    // against perceptual evidence every cycle (never suppresses observations).
    if (not door_pending_->settled)
    {
        inst.phi_cmd_from   = inst.phi_est;
        inst.phi_cmd_to     = open ? std::min(cfg_.pragmatic.actuation_open_rad, cfg_.phi_max_rad) : 0.0f;
        inst.phi_cmd_rate   = cfg_.pragmatic.actuation_swing_rate;   // MUST match the bridge; see the config
        inst.phi_cmd_t0     = std::chrono::steady_clock::now();
        inst.phi_cmd_active = true;
        // Freeze any prior open attempt's window on a new actuation; an open starts the next due-time clock.
        inst.open_attempt.freeze();
        if (open)
            inst.open_due_s = std::chrono::duration<double>(inst.phi_cmd_t0.time_since_epoch()).count()
                            + (inst.phi_cmd_rate > 0.0f ? std::abs(inst.phi_cmd_to - inst.phi_cmd_from) / inst.phi_cmd_rate : 0.0f);
        std::println("door_concept: [phi] anticipating {} swing {:.2f} -> {:.2f} rad at {:.2f} rad/s",
                     inst.node_name, inst.phi_cmd_from, inst.phi_cmd_to, inst.phi_cmd_rate);
        // Propagate the commanded leaf angle to other faces sharing the same physical provider door id
        // (door_provider_faces.h) so unseen opposite faces update their remembered leaf state.
        if (not chosen_id.empty())
        {
            const std::string face_room = current_room_name();
            provider_faces_.note(chosen_id, face_room, xy);
            bool changed = false;
            for (const auto& other : provider_faces_.others(chosen_id, face_room))
                if (rc::door::apply_actuation_to_face(identities_, other, inst.phi_cmd_to, cfg_.phi_max_rad,
                                                      static_cast<std::int64_t>(rc::provenance::now_ms()),
                                                      identity_radius_m(), core_->places().hazard_per_s()))
                {
                    changed = true;
                    std::println("door_concept: [phi] {} '{}' of provider door '{}' -> its other face in '{}' told: leaf commanded to "
                                 "{:.2f} rad (obeyed p={:.2f})", open ? "OPEN" : "CLOSE", inst.node_name, chosen_id, other.room,
                                 inst.phi_cmd_to, rc::door::kActuationObeyed);
                }
            if (changed)
            {
                // The core's place table follows (one source of L and age for a candidate seeded from it): same aged evidence and
                // stamp as the identity row. The last SIGHTING is untouched - the command is not one.
                for (const auto& r : identities_)
                    if (auto* pr = core_->places().find(r.room, r.name); pr != nullptr and r.seen_wall_ms.has_value()
                        and pr->last_seen_wall_ms != *r.seen_wall_ms)
                    {
                        if (r.exist_logodds.has_value()) pr->L_evidence = *r.exist_logodds;
                        if (r.exist_physical.has_value()) pr->physical = *r.exist_physical;
                        pr->last_seen_wall_ms = *r.seen_wall_ms;
                    }
                save_identities();
            }
        }
    }
    return true;
}

// ─── door --[transitable]--> door ────────────────────────────────────────────────────────────────
//
// A SELF-EDGE on the door's own node, present exactly while this agent believes the robot can get
// through. It exists so a consumer can ask the GRAPH whether a doorway is passable instead of fetching
// the door's geometry, the leaf angle and the robot's own width and re-deriving the answer — which is
// three transforms and a model each, and three chances to derive it differently from us.
//
// ★WHY A SELF-EDGE AND NOT AN ATTRIBUTE. An attribute would ride on `update_node`, which is a WHOLE-NODE
// REPLACE on both sync engines: any writer refreshing this node from a stale copy silently reverts — or
// destroys — a flag another writer had just set. That is the same reasoning that put the affordance
// protocol's execution claim on an edge rather than on the affordance node, and it applies here for the
// same mechanical reason. An edge is its own object with its own key, so asserting and retracting it
// cannot race the door's per-cycle geometry republish.
//
// ★"transitable", NOT "open". The belief is P(clear span >= THIS ROBOT'S passage width), so the edge says
// "this body fits", not "the leaf has moved". A door ajar by 20 cm is open and not transitable. Naming it
// after the quantity actually computed is what stops a consumer reading it as a claim about the mechanism.
//
// Unmeasured cycles hold: when p_open_known is false neither streak advances and the edge is left unchanged
// (door_open_prob uses -1 for unmeasured rather than 0, which means shut).
void SpecificWorker::step_transitable_edge(rc::DoorInstance& inst, const rc::door::InteractionState& st)
{
    if (not G)
        return;
    const auto& pg = cfg_.pragmatic;

    // HOLD on an unmeasured cycle — see the header comment. Not a gate on the belief: a gate on whether
    // there IS one this cycle.
    if (not st.p_open_known)
        return;

    // Inside the Schmitt band neither streak grows; the assert streak advances only on measured cycles
    // (phi_measured), never on command anticipation alone.
    rc::door::TransitableStreaks sk{inst.transitable_streak, inst.not_transitable_streak};
    const auto dec = rc::door::transitable_step(sk, inst.transitable_asserted, st.p_open, inst.phi_measured,
                                                pg.transitable_prob, pg.not_transitable_prob,
                                                pg.transitable_stable_cycles);
    inst.transitable_streak     = sk.yes;
    inst.not_transitable_streak = sk.no;

    if (dec.assert_now)
    {
        auto edge = DSR::Edge::create<transitable_edge_type>(inst.node_id, inst.node_id);
        if (G->insert_or_assign_edge(edge))
        {
            inst.transitable_asserted = true;
            std::print("door_concept: [transitable] {} ASSERTED — P(passable)={:.3f} held {} measured "
                       "cycles (clear span {:.2f} m at phi={:.1f} deg vs {:.2f} m of body)\n",
                       inst.node_name, st.p_open, inst.transitable_streak, st.clear_width_m,
                       st.phi_rad * 180.0f / static_cast<float>(M_PI),
                       pg.robot_passage_width_m + pg.passage_margin_m);
        }
        else
            std::print("door_concept: [transitable] {} could NOT assert the edge (node {} missing?)\n",
                       inst.node_name, inst.node_id);
    }
    else if (dec.retract_now)
    {
        G->delete_edge(inst.node_id, inst.node_id, "transitable");
        inst.transitable_asserted = false;
        std::print("door_concept: [transitable] {} RETRACTED — P(passable)={:.3f} held {} measured "
                   "cycles below {:.2f} (clear span {:.2f} m at phi={:.1f} deg)\n",
                   inst.node_name, st.p_open, inst.not_transitable_streak, pg.not_transitable_prob,
                   st.clear_width_m, st.phi_rad * 180.0f / static_cast<float>(M_PI));
    }
}
