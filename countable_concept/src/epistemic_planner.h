/*
 * epistemic_planner.h  —  AI2-native next-best-view proposal for the bed-concept agent.
 *
 * Scores each of the four vertical bed faces by the D-optimal expected entropy reduction on the belief's
 * FULL covariance Σ, weights each by the probability the detector actually FIRES from there, and proposes the
 * robot pose (viewpoint + heading) that observes the winning face. The viewpoint sits at
 * v* = face_centre + outward_normal × standoff (projected to floor z), heading facing the face centre.
 *
 * The stand-off is not a constant and not a horizontal framing formula: it is the argmax of the detector's
 * inverse model over BOTH image axes, found per face by `common/nbv/viewpoint_score.h`. This file owns the
 * BELIEF half (Σ, ΔI, the adequacy gap to Σ*); that module owns the SENSOR half. Reference: COUNTABLE.md §10.
 */

#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "../../common/nbv/countable_planner.h"        // rc::nbv::plan_countable — the shared countable planner core
#include "countable_belief.h"            // AI2 belief: Σ + predicted_information for the Σ-based NBV
#include "../../common/detectability/detectability.h"   // rc::detect::DetectorEnvelope
#include "../../common/nbv/viewpoint_score.h"           // rc::nbv — the shared detection-weighted NBV core

// ─── Proposal ────────────────────────────────────────────────────────────────

namespace rc {

// An epistemic viewpoint proposal. Two representations of the SAME next-best-view:
//   • the OBJECT-RELATIVE constraint (authoritative): the ranked candidate faces + per-face gain, the
//     sensor-model stand-off band, framing fill, and the precision demand Σ*. The controller resolves
//     these into a collision-free reachable pose (it owns global occupancy/reachability).
//   • the absolute room-frame pose (epistemic_target_*): a NON-authoritative HINT = the argmax face's
//     framed viewpoint, kept for the legacy controller path until it consumes the object-relative form.
struct EpistemicProposal
{
    // Absolute-pose HINT (argmax face) — legacy path.
    float epistemic_target_x_m = 0.0f;
    float epistemic_target_y_m = 0.0f;
    float epistemic_target_yaw_rad = 0.0f;
    float epistemic_gain = 0.0f;          // gain of the winning face (the hint pose's gain)
    bool  valid = false;

    // Object-relative viewpoint constraint (authoritative) — see common/affordance_protocol.h.
    std::array<float, 4> face_gains{};    // [+x,-x,+y,-y] EXPECTED ΔH (nats) = P(detect)·raw — NOT adequacy-clamped (clamping made all four faces tie; see .cpp), object frame
    float standoff_min_m = 0.0f;          // sensor-model stand-off band (FoV framing sweet spot), FACE-relative
    float standoff_max_m = 0.0f;
    float framing_fill   = 0.0f;          // projected fill the servo should drive to = argmax of the detector envelope
    std::array<float, 6> sigma_star{};    // [cx,cy,H,w,h,yaw] precision demand (m / rad)

    // Diagnostic mirror of the winning candidate, so the agent can LOG what it proposed instead of only
    // printing it. Not part of the affordance contract; nothing downstream reads these.
    float chosen_standoff_m = 0.0f;   // FACE-relative distance the proposal realises
    float chosen_p_detect   = 0.0f;   // P(detect) there — ~0 means we are proposing a blind spot
    float sensor_vfov_rad   = 0.0f;   // the vertical FoV actually used (0 ⇒ no proposal was made)
    // What the winning standpoint PROMISES (nats): its raw gain given a look, before P(detect) and before the adequacy
    // scaling — on the persistent path the engine's predicted θ-marginal entropy drop, the quantity <class>_delivered.csv
    // logs per update (shared-engine G5, promise/delivery log).
    float promised_nats     = 0.0f;
    // G6: P(the body stands at the winning standpoint and turns in place there) ∈ [0, 1], from the shared standpoint oracle (K3).
    // NOT in epistemic_gain: the step multiplies the PUBLISHED gain by it once.
    float p_stand           = 1.0f;
    // EG1: I(E;Y), the information one look from the winning standpoint buys about EXISTENCE (nats; part of epistemic_gain and
    // face_gains, existence_information.h), and the offer's parts so a held proposal is re-priced on the current P(exists)
    // (rc::nbv::refresh_existence) without re-planning the belief part.
    float existence_nats    = 0.0f;
    rc::nbv::OfferParts offer_parts{};

    bool is_finite() const
    {
        return std::isfinite(epistemic_target_x_m) and std::isfinite(epistemic_target_y_m) and std::isfinite(epistemic_target_yaw_rad) and std::isfinite(epistemic_gain);
    }
};

// ─── Planner ─────────────────────────────────────────────────────────────────

// Stateless next-best-view scorer over the four vertical bed faces.
class EpistemicPlanner
{
public:
    EpistemicPlanner() = default;

    // An obstacle the viewpoint must not be placed inside / must not look through: an oriented footprint from
    // the DSR graph (any other `object`/`box` node), already inflated by the robot radius by the caller. Same
    // type the shared NBV core takes, so it passes straight through.
    using Obstacle = rc::nbv::Obstacle;

    /// AI2-native next-best-view: the robot pose that best resolves the belief's dominant uncertainty.
    ///
    /// Each vertical face contributes the D-optimal expected entropy reduction on the belief's FULL covariance Σ:
    ///   raw(i) = ½·ln det( I₆ + Σ · ΔI(i) ),   ΔI(i) = Σₚ (1/Rᵢ) Jₚ Jₚᵀ  (belief.predicted_information)
    /// with Rᵢ = sigma_base² + (lat_rate·standoffᵢ)² — range-aware so far faces yield less information.
    /// On the persistent path (Model.LidarMeasuresOnGated: the belief runs on the shared engine) raw(i) is instead the
    /// engine's offer gain at face i's standpoint (CountableBelief::predicted_gain; spec shared-engine G5): the θ-marginal
    /// entropy drop of a look from there under the same shared errors the update is capped by.
    ///
    /// That raw number is the information a detection WOULD yield; what selection needs is the information we
    /// EXPECT TO GET, so `rc::nbv` weights it by P(detect | framing) and places each face at its own stand-off.
    /// A low but finite gain is NOT withdrawn here; the controller's EFE selection simply won't pick it.
    ///
    /// @param occupied   G6: residual's latched cells, priced by its published belief field (rc::standpoint::cells_from_xyz).
    ///                   With the room polygon and the obstacles they give p_stand = P(the body stands and turns at an offered
    ///                   standpoint), from the shared standpoint oracle the controller decides with (K3).
    ///                   nullptr or no cell size ⇒ no belief, no veto.
    /// @param sensor     the camera's REAL FoVs (h = 2·atan(W/2fx), v = 2·atan(H/2fy)) and mount height above
    ///                   the floor datum. The VERTICAL channel is not optional for a bed: a 1.7 m box
    ///                   overflows the frame vertically at 1.2 m, where it still fills only a quarter of it
    ///                   horizontally, so a horizontal-only stand-off parks the robot where no mask can form.
    ///                   Left default (vfov 0, height 0) the vertical channel is off and that failure returns.
    /// @param obstacles  other objects in the room: standing inside one is rejected outright, looking through
    ///                   one degrades the face's score continuously via visible_frac.
    /// @param room_polygon the REACHABLE region (room_concept's `delimiting_polygon_x/y`). NOT optional in
    ///                   practice for this concept: a bed stands against a wall, so the viewpoints of
    ///                   its back and side faces lie OUTSIDE the room. The raw information term is
    ///                   direction-blind — front and back look identical to it — so nothing else breaks that
    ///                   tie, and `rc::nbv::is_reachable` deliberately imposes no constraint when the polygon
    ///                   is empty (it refuses to guess). Passing nothing therefore lets a through-the-wall pose
    ///                   win outright; the controller then repairs the unroutable goal with nearest_reachable,
    ///                   measured FROM the robot, which snaps it to the floor right at the bed. That is how
    ///                   "the affordance target is too close to look at" is produced — see the live evidence in
    ///                   etc/archive/ai2_log_2026-08-08_live.csv (target 2.14 m out on the far side of the
    ///                   wall; realised robot range 0.69–0.90 m at predicted fill 1.35–4.0).
    /// @param existence  EG1: P(exists) and the clutter rate. Present ⇒ every face's offer adds I(E;Y) at its own P(detect)
    ///                   (common/existence_belief/existence_information.h): what a look is worth to the existence belief. It
    ///                   replaces the constant verification floor. Absent ⇒ the belief part alone.
    EpistemicProposal compute(const CountableBelief& belief, float lat_rate, float sigma_base,
                              const rc::nbv::Sensor& sensor = {},
                              const std::vector<Obstacle>& obstacles = {},
                              const std::vector<Eigen::Vector2f>& room_polygon = {},
                              const std::optional<rc::ai::offer::OfferLidar>& offer_lidar = std::nullopt,
                              const rc::OccupiedCells* occupied = nullptr,
                              const std::optional<rc::exist::ExistenceLook>& existence = std::nullopt) const;

    // The detector's operating envelope. The stand-off is the argmax of THIS, so the viewpoint we ask for is
    // the one where the detector is most likely to fire — the same model the removal channel weights absence by.
    void set_detector_envelope(const rc::detect::DetectorEnvelope& e) { det_env_ = e; }
    // [Agent] name for the log prefix (set once from the config by the worker).
    void set_agent_name(std::string n) { agent_name_ = std::move(n); }

    /// The engine's offer gain (nats) for a look from ONE given standpoint (room frame pos, heading yaw), on the persistent
    /// path: the same call compute() makes for each face (standpoint_gain), with the same sensor (+ this planner's detector
    /// envelope), obstacles and Helios. At the proposal's own standpoint it equals promised_nats bit for bit. The P1 A/B/A
    /// visit asks it at the scripted standpoints (SpecificWorker::serve_gain_queries).
    float gain_at(const CountableBelief& belief, const Eigen::Vector2f& pos, float yaw,
                  const rc::nbv::Sensor& sensor = {}, const std::vector<Obstacle>& obstacles = {},
                  const std::optional<rc::ai::offer::OfferLidar>& offer_lidar = std::nullopt) const;

private:
    // The ONE per-standpoint evaluation both compute() (through raw_gain_from_standpoints, which casts to float the same way)
    // and gain_at() use: PersistentEngine::predicted_gain, as float.
    static float standpoint_gain(const CountableBelief& belief, const Eigen::Vector2f& pos, float yaw,
                                 const rc::ai::offer::OfferSensors& cam)
    { return static_cast<float>(belief.predicted_gain(rc::ai::offer::Standpoint{pos, yaw}, cam)); }
    // The camera the planner scores with: the caller's FoVs and mount + this planner's detector envelope.
    rc::nbv::Sensor with_envelope(const rc::nbv::Sensor& in) const { rc::nbv::Sensor s = in; s.env = det_env_; return s; }

    rc::detect::DetectorEnvelope det_env_{};
    // G6: the shared standpoint oracle (K3). Reconfigured when residual's cell size changes; its world is re-rasterised only when
    // the room, the obstacle boxes or residual's priced cells changed (bit-identical inputs skip, Oracle::set_world).
    mutable rc::standpoint::Oracle stand_oracle_{};
    std::string                  agent_name_ = "countable_concept";
};

}  // namespace rc
