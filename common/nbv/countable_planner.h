/*
 * common/nbv/countable_planner.h — ONE epistemic (next-best-view) planner core for every countable concept agent.
 *
 * chair / table / bottle / hood / refrigerator each carried their own copy of the same twenty lines around
 * rc::nbv::plan_faces: build a Target, call plan_faces, REFUSE when no face is usable, bound the winner's gain by the
 * consumer's adequacy gap (only when a σ* is published), refuse a non-finite result. Those lines live here now.
 *
 * What stays the AGENT's, because it is a statement about that object and not about planning:
 *   - the Target (the object as its belief holds it: pose, extent, vertical span, σ);
 *   - raw_gain_of(face, standoff) — its own ΔH given a detection: the legacy belief's D-optimal gain (d_optimal_gain;
 *     chair adds its discrete mode term), or, on the shared persistent engine (spec shared-engine G5), the engine's offer
 *     gain at the face's standpoint (raw_gain_from_standpoints + PersistentEngine::predicted_gain), capped by the same
 *     shared errors the update is capped by;
 *   - useful(best_raw) — the fraction of the winner's raw gain that is still worth having (see useful_fraction).
 *
 * Header-only, Eigen only (plus viewpoint_score.h / dof_spec.h). Pinned by countable_planner_test.cpp.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>

#include <Eigen/Core>
#include <Eigen/LU>

#include "viewpoint_score.h"
#include "../standpoint/standpoint_oracle.h"   // G6: the shared standpoint oracle (K3)
#include "../ai_belief/dof_spec.h"
#include "../existence_belief/existence_information.h"   // EG1: rc::exist::ExistenceLook — what one look is worth to existence

namespace rc::nbv
{

// Field names IDENTICAL to the per-agent EpistemicProposal it replaces, so common/epistemic_step keeps compiling.
struct CountableProposal
{
    float epistemic_target_x_m     = 0.0f;
    float epistemic_target_y_m     = 0.0f;
    float epistemic_target_yaw_rad = 0.0f;
    float epistemic_gain           = 0.0f;
    bool  valid                    = false;

    bool is_finite() const
    {
        return std::isfinite(epistemic_target_x_m) and std::isfinite(epistemic_target_y_m) and
               std::isfinite(epistemic_target_yaw_rad) and std::isfinite(epistemic_gain);
    }
};

// ★CS1: the obstacles an agent hands the shared standpoint oracle, split by what their producers believe — the SAME split the
// controller makes (controller_obstacle_tracker.cpp: p unstated or 1 ⇒ the hard polygon, else an ObjectObstacle priced −log(1 − p) with
// the footprint's pose covariance). `hard` are polygons for Oracle::set_world's `obstacles`, `soft` its `objects`.
struct OracleObstacles
{
    std::vector<std::vector<Eigen::Vector2f>> hard;
    std::vector<rc::ObjectObstacle>           soft;
};
inline OracleObstacles oracle_obstacles(std::span<const Obstacle> obstacles)
{
    OracleObstacles out;
    out.hard.reserve(obstacles.size());
    for (const auto& o : obstacles)
    {
        auto poly = rc::standpoint::box_polygon(o.cx, o.cy, o.w, o.h, o.yaw);
        if (not o.soft()) { out.hard.push_back(std::move(poly)); continue; }
        out.soft.push_back(rc::ObjectObstacle{.polygon = std::move(poly),
                                              .risk_nats = rc::object_existence_nats(o.p_exists),
                                              .live_hits = {},
                                              .pos_cov = o.pos_cov()});
    }
    return out;
}

struct CountableInputs
{
    Sensor                            sensor;
    float                             robot_radius_m = 0.0f;
    std::span<const Obstacle>         obstacles;
    std::span<const Eigen::Vector2f>  room_polygon;
    // G6: P(the body can stand at an offered standpoint and turn in place there), from the shared standpoint oracle
    // (common/standpoint/standpoint_oracle.h — the controller's own occupancy model and fit). Absent ⇒ no scaling. A countable
    // offer ends in a turn in place (every non-Reach contract), so it is judged through all headings.
    const rc::standpoint::Oracle*     stand = nullptr;
    // EG1: the object's existence belief and the model's clutter rate. Present ⇒ each face's offer carries I(E;Y) at its own
    // P(detect) on top of its detection-weighted belief gain (existence_information.h). Absent ⇒ shape only (unchanged).
    std::optional<rc::exist::ExistenceLook> existence;
};

// ★EG1: an offer split into the part a BELIEF update moves and the part an EXISTENCE update moves. The belief part is what costs
// (the engine's predicted gain per face, cached per update serial); the existence part is I(E;Y) at each face's P(detect), a
// closed form. Keeping the parts lets a cached plan be re-priced on the CURRENT P(exists) every tick (refresh_existence), so a
// look that just settled existence lowers the offer at once, not at the next belief update.
struct OfferParts
{
    std::array<float, 4> face_base{};                    // plan.face_base_gains: P(detect)·raw(·p_stand when ranked by it), 0 unusable
    std::array<float, 4> face_p_detect{};                // plan.face_p_detect (the envelope's: weights the BELIEF part)
    std::array<float, 4> face_p_exist{};                 // the P_D the EXISTENCE term is priced at: ExistenceLook::p_detect at the face's
                                                         // standpoint (the agent's own update P_D when it supplies p_detect_at)
    std::array<float, 4> face_weight{1.0f, 1.0f, 1.0f, 1.0f};   // what the face's existence term is weighted by in face_gains:
                                                         // its p_stand, as its belief gain is (1 when re-planned on unscaled gains)
    std::array<bool,  4> face_usable{};                  // not inside an obstacle and reachable (face_gains 0 otherwise)
    int   best       = 0;                                // the proposed face
    float best_shape = 0.0f;                             // its P(detect)·raw·useful — the belief part of the published gain
};
struct OfferGains
{
    std::array<float, 4> face_gains{};   // per face: belief part + existence part (the controller ranks faces on these)
    float gain           = 0.0f;         // the proposal's gain: best_shape + existence part at the best face (step applies p_stand)
    float existence_nats = 0.0f;         // I(E;Y) at the best face, for the log
};
// THE one place the existence term enters an offer.
inline OfferGains offer_gains(const OfferParts& o, const std::optional<rc::exist::ExistenceLook>& e)
{
    OfferGains g;
    for (std::size_t i = 0; i < 4; ++i)
        g.face_gains[i] = o.face_usable[i] ? o.face_base[i] + (e ? e->information(o.face_p_exist[i]) * o.face_weight[i] : 0.0f) : 0.0f;
    g.existence_nats = e ? e->information(o.face_p_exist[static_cast<std::size_t>(o.best)]) : 0.0f;
    g.gain = o.best_shape + g.existence_nats;
    return g;
}
// Re-price a held proposal (it carries `offer_parts`, `face_gains`, `epistemic_gain`, `existence_nats`) on the current existence.
template <class Proposal>
void refresh_existence(Proposal& p, const std::optional<rc::exist::ExistenceLook>& e)
{
    const OfferGains g = offer_gains(p.offer_parts, e);
    p.face_gains     = g.face_gains;
    p.epistemic_gain = g.gain;
    p.existence_nats = g.existence_nats;
}

// `plan` is returned so each agent keeps its own diagnostic log line.
struct CountableResult
{
    CountableProposal proposal;
    Plan              plan;
    float             p_stand = 1.0f;    // the winning face's P(stand and turn) ∈ [0, 1]; 1 when no world was given. NOT applied to
                                         // proposal.epistemic_gain: the step applies it once (epistemic_step.h)
    bool              refused_no_usable_face = false;
    OfferParts        parts;             // EG1: the offer's belief and existence parts (refresh_existence re-prices them)
    float             existence_nats = 0.0f;   // I(E;Y) at the winning face (0 without CountableInputs::existence)
};

// The D-optimal information gain of one look: ½ ln det(I + Σ·ΔI). The existing per-agent formula, verbatim
// (the 1e-9 is the log's domain guard, not a tuning value).
template <int D>
float d_optimal_gain(const Eigen::Matrix<float, D, D>& S, const Eigen::Matrix<float, D, D>& dI)
{
    const Eigen::Matrix<float, D, D> I = Eigen::Matrix<float, D, D>::Identity();
    return 0.5f * std::log(std::max(1e-9f, (I + S * dI).determinant()));
}

// The engine's offer gain as plan_countable's raw_gain_of (spec shared-engine G5): face i at stand-off d IS the standpoint
// face_viewpoint(t, i, d) — the pose plan_faces scores and publishes — and gain_at(pos, yaw) is the agent's predicted
// θ-marginal entropy drop of a look from there (PersistentEngine::predicted_gain). The legacy engine keeps d_optimal_gain.
template <class GainAtFn>
auto raw_gain_from_standpoints(const Target& t, GainAtFn gain_at)
{
    return [t, gain_at](int face, float standoff_m) -> float
    {
        const FaceViewpoint v = face_viewpoint(t, face, standoff_m);
        return static_cast<float>(gain_at(v.pos, v.yaw));
    };
}

// ★BOUND THE GAIN BY THE ADEQUACY GAP — but only if a consumer has actually stated one (chair's guard, verbatim).
// Information beyond σ* is worthless to the consumer, so an adequate object must STOP attracting. The guard matters
// as much as the bound: adequacy_gap_nats() returns 0 for a DOF table with no σ* anywhere — an empty sum — and 0 is
// the value meaning "adequate", so applying it unguarded would zero every gain. No demand ⇒ unbounded (fraction 1).
template <std::size_t N, class VarFn>
float useful_fraction(const std::array<DofSpec, N>& dofs, VarFn&& var, float best_raw)
{
    if (not any_sigma_star(dofs))
        return 1.0f;
    const float gap = adequacy_gap_nats(dofs, var);
    return best_raw > 1e-9f ? std::min(best_raw, gap) / best_raw : 0.0f;
}

// Plan the next view of one countable object. `raw_gain_of(int face, float standoff) -> float` is the agent's;
// `useful(float best_raw) -> float` scales the winner's DETECTION-WEIGHTED gain (useful_fraction, or 1).
template <class RawGainFn, class UsefulFn>
CountableResult plan_countable(const Target& t, const CountableInputs& in, RawGainFn&& raw_gain_of, UsefulFn&& useful)
{
    CountableResult r;
    // ★G6: an offer is worth what it is worth IF the robot can stand there. p_stand = P(stand and turn) at the face's standpoint —
    // the pose plan_faces scores and publishes — from the shared oracle the controller decides with (K3): 0 under a hard cell (the
    // controller hands such a standpoint back), exp(−soft nats) under residual cells it would only price. So the RANKING sees it
    // (a blocked face loses to a free one, a doubtful one to a clear one); face_gains, the published per-face ranking, carry it.
    // The PUBLISHED gain gets it from the step, once, after the verification floor (epistemic_step), because a floor placed under a
    // blocked standpoint would otherwise re-offer it at full value — so the proposal's own gain does NOT include it (below).
    // `useful` and face_raw_gains keep the unscaled belief gain.
    std::array<float, 4> unscaled{};
    std::array<float, 4> p_face{1.0f, 1.0f, 1.0f, 1.0f};
    // EG1: the existence term ranks the faces with the belief gain, weighted by the same P(stand) (`weight`: p_face while the
    // ranking is p-scaled, 1 in the unscaled re-plan below). plan_faces calls raw_gain_of(face) before extra(face), so
    // p_face[face] is this face's own.
    std::array<float, 4> weight{1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 4> standoff{}, p_exist{};   // each face's stand-off (raw_gain_of sees it first) and its existence P_D there
    bool scale_by_stand = true;
    const auto existence_extra = [&](int face, float p_detect) -> float
    {
        const auto f = static_cast<std::size_t>(face);
        weight[f] = scale_by_stand ? p_face[f] : 1.0f;
        if (not in.existence) return 0.0f;
        const FaceViewpoint v = face_viewpoint(t, face, standoff[f]);
        p_exist[f] = in.existence->p_detect(p_detect, v.pos.x(), v.pos.y(), v.yaw);
        return in.existence->information(p_exist[f]) * weight[f];
    };
    const auto reachable_gain = [&](int face, float standoff_m) -> float
    {
        const float raw = raw_gain_of(face, standoff_m);
        standoff[static_cast<std::size_t>(face)] = standoff_m;
        const FaceViewpoint v = face_viewpoint(t, face, standoff_m);
        const float p = in.stand != nullptr ? static_cast<float>(in.stand->p_stand_and_turn(v.pos)) : 1.0f;
        unscaled[static_cast<std::size_t>(face)] = raw;
        p_face[static_cast<std::size_t>(face)] = p;
        return raw * p;
    };
    r.plan = plan_faces(t, in.sensor, in.robot_radius_m, in.obstacles, reachable_gain, in.room_polygon, existence_extra,
                       /*soft_stand=*/in.stand == nullptr);
    // ★EVERY STANDPOINT BLOCKED ⇒ propose the BELIEF's best face (at gain 0), not whichever usable face the zero-gain tie happened to pick:
    // plan_faces ranks the p-scaled gains, which are all 0, so re-plan once on the unscaled gains. The step then publishes gain 0.
    if (r.plan.valid and r.plan.any_usable and p_face[static_cast<std::size_t>(r.plan.best_face)] == 0.0f)
    {
        const auto belief_gain = [&](int face, float standoff_m) -> float
        {
            const float raw = raw_gain_of(face, standoff_m);
            unscaled[static_cast<std::size_t>(face)] = raw;
            standoff[static_cast<std::size_t>(face)] = standoff_m;
            return raw;
        };
        scale_by_stand = false;
        r.plan = plan_faces(t, in.sensor, in.robot_radius_m, in.obstacles, belief_gain, in.room_polygon, existence_extra,
                           /*soft_stand=*/in.stand == nullptr);
    }
    // "as supplied by the belief": the promise/delivery log compares THIS with what a look delivered. When no face is usable the
    // plan's hint (best_face/pos/standoff) was derived from the scaled gains and the caller refuses; leave it self-consistent.
    if (r.plan.any_usable)
        r.plan.face_raw_gains = unscaled;
    if (not r.plan.valid)
        return r;
    // ★NO USABLE FACE ⇒ REFUSE, never publish the hint. plan.best_pos is then the raw argmax, which for a
    // wall-anchored object is a pose behind the wall; the controller would REPAIR it to the floor at the object.
    if (not r.plan.any_usable)
    {
        r.refused_no_usable_face = true;
        return r;
    }
    const int   best = r.plan.best_face;
    r.p_stand = p_face[static_cast<std::size_t>(best)];
    // ★p_stand ENTERS THE PUBLISHED GAIN ONCE (K3). The proposal carries the offer's value GIVEN the robot can stand there —
    // P(detect)·raw·useful, i.e. face_gains[best] with p_stand taken back out, computed from the unscaled raw so no division —
    // and p_stand beside it; the step multiplies them (epistemic_step.h). While p_stand ∈ {0,1} (Task 8) the old
    // `face_gains[best]·useful·p_stand` gave the same published number; with a continuous P it would square p here and the step
    // would cube it.
    // EG1: + I(E;Y) at the best face's P(detect) (offer_gains), NOT bounded by `useful`: σ* is a demand on the shape DOFs, and
    // existence has none — all of its information is wanted, and it runs out by itself as P(exists) settles.
    const auto bi = static_cast<std::size_t>(best);
    r.parts.face_base     = r.plan.face_base_gains;
    r.parts.face_p_detect = r.plan.face_p_detect;
    r.parts.face_p_exist  = in.existence ? p_exist : r.plan.face_p_detect;
    r.parts.face_weight   = weight;
    r.parts.face_usable   = r.plan.face_usable;
    r.parts.best          = best;
    r.parts.best_shape    = r.plan.face_p_detect[bi] * std::max(0.0f, unscaled[bi]) * useful(unscaled[bi]);
    const OfferGains g = offer_gains(r.parts, in.existence);
    r.existence_nats = g.existence_nats;
    const CountableProposal p{r.plan.best_pos.x(), r.plan.best_pos.y(), r.plan.best_yaw, g.gain, true};
    if (p.is_finite())
        r.proposal = p;
    return r;
}

}   // namespace rc::nbv
