/*
 * door_anchor_update.h — Pure robot-frame measurement update of the interaction anchor.
 * Corrects the odometry-predicted opening pose (common/interaction_anchor/relative_pose.h) using
 * robot-frame LiDAR rays and camera door-mask points without reading any room frame.
 *
 * ─── FRAMES ──────────────────────────────────────────────────────────────────────────────────────────
 * Robot frame: forward = +y, side = +x (ROBOT_GEOMETRY.md). Anchor origin is the opening centre on
 * the wall mid-plane, +x along the wall, +y the wall normal (p_robot = R(yaw) p_anchor + (x, y)).
 * On approach the robot is on -y so rays travel toward +y; depth d is signed along ray travel so
 * both sides use the same model.
 *
 * ─── GENERATIVE MODEL ────────────────────────────────────────────────────────────────────────────────
 * Each ray projected to the floor plane crosses the wall line at abscissa u with endpoint depth d:
 *   L_through(d) = logistic((d - t/2)/σ) / R      (density over max range R, commensurable with L_wall)
 *   L_wall(d)    = N(d; -t/2, σ²)                 (beam stops on wall NEAR face, not mid-plane)
 *   L_leaf(d|δ)  = N(d; δ, σ²)                    (shut leaf at depth δ in [-t/2, t/2])
 *   p(ray | x, open)    = m(u) L_through(d) + (1 - m(u)) L_wall(d),  m(u) = logistic((w/2 - |u|_τ)/τ)
 *   p(ray | x, shut, δ) = m(u) L_leaf(d|δ)  + (1 - m(u)) L_wall(d)
 *   p_branch(ray) = (1 - 2ε)[above] + ε U(d; d_origin, -t/2) + ε/R   (FLAGGED ε = 0.05 occluder + bg)
 *   p(rays | x)   = π Π p(ray | x, open) + (1 - π) E_δ[ Π p(ray | x, shut, δ) ], π = 0.5, δ uniform.
 * ⚠ Both the open/shut latent and leaf depth δ (grid step <= σ/2) MUST be marginalised per frame,
 *   not per ray (per-ray spread breaks shut-door lateral invariance and yields indefinite Hessians).
 * ⚠ Wall term MUST sit on the near face (-t/2), not mid-plane (0).
 *   σ = 0.05 m (range noise), τ = σ (lateral jamb blur), |u|_τ = sqrt(u² + τ²). Proper log-sum
 *   mixture lets near-jamb rays pull/push the opening while a flat shut wall constrains nothing laterally.
 *
 * Mask: along-wall centroid ū of door-mask points is a Student-t (ν = 3) observation of 0 with
 * σ_m = spread(u)/sqrt(min(N, 30)) (cap 30 accounts for correlated mask pixels).
 *
 * Free energy: F(x) = 0.5 (x - x̄)^T P̄^-1 (x - x̄) - log p(rays | x) - log p(mask | x).
 *   - Predictive spread: widen σ and τ by J P J^T across two stages (prior P, stage-1 Laplace P),
 *     then converge a third LM stage at sensor σ alone before the final Laplace curvature.
 *   - Optimiser: <= 5 accepted LM steps/stage in prior metric, stop when undamped step < 1e-3 nats;
 *     central/corner finite differences in double precision; curvature = P̄^-1 + [I_L]_+.
 *   - Persistent bias (AnchorBias): sensor-σ finite-difference Hessian I_L + Schmidt consider gain
 *     with persistent mount/wall/misfit factor L so published P = P_z + L L^T never drops below one
 *     view's systematic error.
 *
 * ─── WALL RUN & VISIBILITY TEMPERING ─────────────────────────────────────────────────────────────────
 * Wall run [u_min, u_max] (anchor coords; unknown => aperture ± width) softly gates wall evidence:
 *   p_branch(ray) = e(u) * [door/wall/clutter] + (1 - e(u)) / R.
 * ⚠ Run membership is fixed ONCE per frame at the prior mean (with rays travelling toward the wall),
 *   so run ends never act as lateral landmarks.
 * Ray likelihood is tempered by prior p_lidar (doorway cell coverage × consistency × opening posterior)
 * and mask likelihood by prior p_cam_geom (soft frustum membership of both jambs). Reported p_view is
 * re-evaluated at the posterior (door_view).
 *
 * ─── DIAGNOSTIC COUNTS (posterior mean only; never feed back into pose) ──────────────────────────────
 *   1. Short rays: d < -(3σ + t/2). ⚠ Never drop short rays from F; the occluder term handles them.
 *   2. p_open: Beta(1, 1) posterior over tempered through/blocked counts inside |u| < w/2.
 *
 * Header-only, no DSR / Qt / OpenCV (relative_pose.h brings rt_twist.h).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "interaction_anchor/anchor_leaf.h"   // kLeafHalfThickM: shared with controller
#include "interaction_anchor/relative_pose.h"

namespace rc::door
{

struct AnchorEvidence
{
    int n_through = 0, n_blocked = 0, n_short = 0;   // ray classes against the predicted opening
    float p_open = 0.5f;                              // (β·n_through+1)/(β·(n_through+n_blocked)+2), rays inside the span
    float camera_nis = -1.f;                          // mask centroid's normalised innovation; -1 = no mask
    // Visibility diagnostics (see header)
    float v_lidar = 0.f;                              // predicted beams on the doorway neighbourhood (Σ membership)
    float o_lidar = 0.f;                              // of those, explained by the doorway's own structure (Σ m·r)
    float p_lidar = 0.f;                              // = lidar_open · lidar_door · lidar_wall (lidar_view)
    float lidar_open = 0.f, lidar_door = 0.f, lidar_wall = 0.f;
    int   n_budget = 0;                               // rays that entered F (after ray budget)
    float az_step = 0.f;                              // frame's measured azimuth step (rad)
    float p_cam   = 0.f;                              // P(opening in the zed frustum) when a mask was consumed, else 0
    float p_view  = 0.f;                              // P(door in view) = 1 − (1 − p_lidar)(1 − p_cam)
    float sig_bias_yaw = 0.f;                         // persistent bias yaw σ in published P (rad)
    // Fit-vs-prior alias test (alias_log_ratio / fit_is_opening).
    float fit_llr = 0.f;                              // log p(fit displacement | alias) − log p(… | opening)
    float p_fit = 1.f;                                // P(fit is the opening) — mixture weight on posterior
    // Persistent-bias diagnostics: model information I_L, score-space misfit J_s, Schmidt gain K.
    Eigen::Matrix3f info = Eigen::Matrix3f::Zero(), misfit = Eigen::Matrix3f::Zero(), gain = Eigen::Matrix3f::Zero();
    Eigen::Vector3f info_innov = Eigen::Vector3f::Zero();   // I_L ν: data-only optimum pull on prior mean
    // Posterior over swung-leaf configurations at the final pose (LeafModel::active / active_w),
    // summarised in LeafPrior terms (phi mean/spread within the MAP hinge × swing block).
    bool  leaf_post = false;
    float leaf_p_hinge = 0.5f, leaf_p_swing = 0.5f;   // P(hinge as stated), P(swing as stated)
    float leaf_phi = 0.f, leaf_phi_sigma = 0.f;       // within the MAP block (rad)
    float leaf_p_none = 0.f;                          // "no leaf in model" branch weight
};

// Running leaf-angle estimate over one passage: weighted average of per-frame leaf_phi (weighted by
// P(door in view), seeded by door_concept's belief as one pseudo-observation). Published sigma is
// the sample spread (plus prior pseudo-observation nu0 = 1), not standard error of the mean, so
// repeated views from the same pose do not shrink sigma as 1/sqrt(n).
struct LeafRunning
{
    double w_sum = 0.0, mean = 0.0, m2 = 0.0, p_hinge_sum = 0.0, p_swing_sum = 0.0;
    int n = 0;
    void reset() { *this = LeafRunning{}; }
    void seed(float phi) { if (n == 0 and w_sum == 0.0) { w_sum = 1.0; mean = double(phi); } }   // the belief: one observation
    void add(float phi, float p_hinge, float p_swing, float weight = 1.f)
    {
        const double w = std::clamp(double(weight), 0.0, 1.0);
        if (not (w > 0.0)) return;
        ++n;
        w_sum += w;
        const double d = double(phi) - mean;
        mean += w * d / w_sum;
        m2 += w * d * (double(phi) - mean);
        p_hinge_sum += p_hinge; p_swing_sum += p_swing;
    }
    [[nodiscard]] bool valid() const { return w_sum > 0.0; }
    [[nodiscard]] float phi() const { return float(mean); }
    [[nodiscard]] float sigma(float sigma_prior) const
    {
        const double nu0 = 1.0, s0 = double(std::max(0.f, sigma_prior));
        return float(std::sqrt((m2 + nu0 * s0 * s0) / (w_sum + nu0)));
    }
    [[nodiscard]] float p_hinge() const { return n > 0 ? float(p_hinge_sum / n) : 0.5f; }
    [[nodiscard]] float p_swing() const { return n > 0 ? float(p_swing_sum / n) : 0.5f; }
};

// Swung-leaf belief in anchor coordinates: segment of length len (or w) from (hinge_u, 0) along
// (dir_u*cos phi, swing_y*sin phi). update_door_anchor marginalises per frame over hinge side,
// swing side, phi in [0, phi_max], plus a p_not_as_believed branch (half no-leaf, half uniform).
struct LeafPrior
{
    bool  known = false;
    float hinge_u = 0.f;     // ±w/2: the hinge jamb (as believed)
    float dir_u = 1.f;       // along-wall direction from the hinge across the opening (−sign(hinge_u))
    float swing_y = -1.f;    // the side it opens toward (−1 = the robot's side at creation)
    float phi = 0.f;         // opening angle (rad), the door's estimate
    float phi_sigma = 0.f;   // its spread (rad); 0 = as sharp as the φ grid resolves
    bool  phi_known = true;  // false = no φ estimate: uniform over [0, phi_max]
    float phi_max = float(M_PI_2);   // the hinge's travel (rad): the door's real range, up to π
    float p_hinge = 0.5f;    // P(hinge on stated jamb); 0.5 = uninformed
    float p_swing = 0.5f;    // P(swings to stated side); 0.5 = uninformed
    // ⚑ FLAGGED CONSTANT: prior P(leaf not as believed) = 0.2 (unfitted; splits half no-leaf, half uniform).
    float p_not_as_believed = 0.2f;
    // Leaf length (m; 0 = opening width): clear width between inner casing faces.
    float len = 0.f;
};

// Clear passage width between inner casing faces (used for the leaf and controller servo; the
// anchor's thin-wall opening model uses the full wall gap).
[[nodiscard]] inline float anchor_clear_width(float wall_gap, float casing) { return std::max(0.f, wall_gap - 2.f * std::max(0.f, casing)); }

// Publication decision:
//   Seen      — doorway seen this cycle (p_view >= threshold); publish posterior.
//   Predicted — cross claimed, seen earlier in passage, charged unseen time <= kAnchorPredictMs (⚑ flagged).
//   None      — do not publish drivable pose; edge ages out.
enum class AnchorPublish : std::uint8_t { None, Seen, Predicted };
[[nodiscard]] inline AnchorPublish anchor_publish_decision(bool seen_now, bool cross_claimed, bool seen_in_passage,
                                                           std::int64_t since_seen_ms, std::int64_t predict_ms)
{
    if (seen_now) return AnchorPublish::Seen;
    if (cross_claimed and seen_in_passage and since_seen_ms >= 0 and since_seen_ms <= predict_ms) return AnchorPublish::Predicted;
    return AnchorPublish::None;
}

// Charge unseen time at rate (1 - P(|s| < half_depth)) so waiting inside the doorway band (where
// jambs sit inside LiDAR self-filter) stretches the predicted window while motion covariance still grows.
[[nodiscard]] inline float anchor_doorway_band(const rc::interaction::RelPose& pose, float half_depth)
{
    if (not pose.x.allFinite() or not pose.P.allFinite() or not (half_depth > 0.f)) return 0.f;
    const float psi = pose.x.z();
    const Eigen::Vector2f n(-std::sin(psi), std::cos(psi));
    const float s = -n.dot(pose.x.head<2>());
    const float sd = std::sqrt(std::max(1e-12f, n.dot(pose.P.topLeftCorner<2, 2>() * n)));
    const auto Phi = [](float z) { return 0.5f * std::erfc(-z * 0.70710678f); };
    return std::clamp(Phi((half_depth - s) / sd) - Phi((-half_depth - s) / sd), 0.f, 1.f);
}
[[nodiscard]] inline std::int64_t anchor_unseen_charge(std::int64_t charge_ms, std::int64_t dt_ms, float band)
{
    if (dt_ms <= 0) return charge_ms;
    return charge_ms + std::int64_t(std::llround(double(dt_ms) * double(1.f - std::clamp(band, 0.f, 1.f))));
}

// The zed frustum in the ROBOT frame, for the camera's visibility term. `known` false = no frustum (the mask is then
// not tempered by geometry — the pre-Task-7 behaviour).
struct CameraFrustum
{
    bool known = false;
    Eigen::Vector2f origin{0.f, 0.f};     // optical centre, robot frame (x, y)
    Eigen::Vector2f forward{0.f, 1.f};    // viewing direction, robot frame, unit (zed: its y axis = DEPTH)
    float half_fov  = 0.f;                // horizontal half field of view (rad)
    float max_range = 0.f;                // depth range (m)
};

// Initial prior covariance in anchor axes (along-wall, across-wall, yaw): sum of three independent
// sources — door belief variance, projected robot-room localisation covariance, and room-vs-sensor
// model discrepancy σ_model^2 (needed so room-frame misplacement stays within sensor capture reach).
inline Eigen::Matrix3f anchor_prior_cov(const Eigen::Matrix3f& belief, const Eigen::Matrix3f& robot_pose,
                                        const Eigen::Vector3f& sigma_model)
{
    return belief + robot_pose + Eigen::Matrix3f(sigma_model.cwiseAbs2().asDiagonal());
}

// Anchor-axes covariance → RelPose coordinates (x, y of the anchor origin IN THE ROBOT FRAME, yaw).
inline Eigen::Matrix3f anchor_axes_to_robot(const Eigen::Matrix3f& P_anchor, float anchor_yaw)
{
    Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
    R.topLeftCorner<2, 2>() << std::cos(anchor_yaw), -std::sin(anchor_yaw), std::sin(anchor_yaw), std::cos(anchor_yaw);
    return R * P_anchor * R.transpose();
}
inline Eigen::Matrix3f robot_to_anchor_axes(const Eigen::Matrix3f& P_robot, float anchor_yaw)
{
    return anchor_axes_to_robot(P_robot, -anchor_yaw);
}

// The localisation covariance projected onto the anchor, for the two ways the localisation edge can be anchored.
// `anchor` = the opening in the ROBOT frame (x, y, yaw); C = the edge's (x, y, yaw) pose covariance, in the
// edge's PARENT frame (dsr_rt_api.h: "the pose is written in the PARENT frame, so its covariance is too").
//
// Edge robot → room (parent = robot; this fleet's room_concept): the edge is the room's pose (t, θ) in the robot
// frame, and the anchor is p = R(θ)·p_room + t ⇒ ∂p/∂t = I, ∂p/∂θ = S·(p − t) = (−(p_y − t_y), p_x − t_x), ∂yaw/∂θ = 1.
inline Eigen::Matrix3f robot_pose_cov_on_anchor_from_room_in_robot(const Eigen::Matrix3f& C, const Eigen::Vector2f& room_in_robot,
                                                                   const Eigen::Vector3f& anchor)
{
    Eigen::Matrix3f J = Eigen::Matrix3f::Identity();
    J(0, 2) = -(anchor.y() - room_in_robot.y());
    J(1, 2) =  (anchor.x() - room_in_robot.x());
    return robot_to_anchor_axes(J * C * J.transpose(), anchor.z());
}
// Edge room → robot (parent = room): the edge is the robot's pose (t_r, θ_r) in the room, and the anchor is
// p = R(θ_r)ᵀ(p_room − t_r) ⇒ ∂p/∂t_r = −R(θ_r)ᵀ, ∂p/∂θ_r = (p_y, −p_x), ∂yaw/∂θ_r = −1.
inline Eigen::Matrix3f robot_pose_cov_on_anchor_from_robot_in_room(const Eigen::Matrix3f& C, float robot_yaw_in_room,
                                                                   const Eigen::Vector3f& anchor)
{
    const float c = std::cos(robot_yaw_in_room), s = std::sin(robot_yaw_in_room);
    Eigen::Matrix3f J = Eigen::Matrix3f::Zero();
    J.topLeftCorner<2, 2>() << -c, -s, s, -c;   // −R(θ_r)ᵀ
    J(0, 2) = anchor.y();
    J(1, 2) = -anchor.x();
    J(2, 2) = -1.f;
    return robot_to_anchor_axes(J * C * J.transpose(), anchor.z());
}

namespace anchor_detail
{
constexpr double kRangeSigma  = 0.05;   // beam range noise (m), as in door_phi_posterior.h
constexpr double kMaxRange    = 8.0;    // the scan's max range (m), as in select_doorway_rays
constexpr double kMaskNu      = 3.0;    // Student-t dof of the mask centroid
constexpr int    kMaskNCap    = 30;     // correlated mask pixels: √N gain capped here
constexpr int    kMaxIter     = 5;
constexpr double kFTol        = 1e-3;   // optimiser tolerance (nats): a step promising less is not taken — F's posterior scale is 1 nat
constexpr double kPriorOpen   = 0.5;    // P(door open) before this frame: uninformed (the interface carries no leaf belief)
// ⚑ FLAGGED CONSTANT — the clutter fraction: the share of beams explained by something that is not this doorway's
//   wall/opening/leaf. It weights BOTH extra components: an occluder in front of the plane (the leaf swung toward the
//   robot, a person) and a background return anywhere in range (another doorway in the same wall, the wall's end,
//   glass). No model term sets it from data yet; 0.05 is "one beam in twenty".
constexpr double kClutter     = 0.05;
// The per-frame COMMON MODE: every ray of one frame shares the LiDAR's extrinsic error and the wall's departure
// from a plane, so their evidence about the anchor's lateral/depth position is correlated at this σ (m).
constexpr double kCommonSigma = 0.02;
// ⚑ COMPUTE CUTOFF (not a model level): a term below 1e-6 of what it is added to is dropped (inside_negligible,
//   leaf_hit). The likelihood it changes moves by ≤ 1e-6 per ray; its x-gradient by less.
constexpr double kLogNegligible = -13.815510557964274;   // log(1e-6)
// Half-thickness of the door leaf slab (m; shared with controller). Beams strike the face turned
// toward the sensor; the slab hinges on the jamb's swing-side face.
constexpr double kLeafHalfThick = rc::interaction::kLeafHalfThickM;   // 0.02 m

using V3d = Eigen::Vector3d;
using M3d = Eigen::Matrix3d;

inline double log_sigmoid(double z) { return z >= 0 ? -std::log1p(std::exp(-z)) : z - std::log1p(std::exp(z)); }
inline double log_add_exp(double a, double b)
{
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}
// log(1 − e^a) for a ≤ 0, accurate at both ends.
inline double log1m_exp(double a)
{
    if (a >= 0.0) return -std::numeric_limits<double>::infinity();
    return a > -M_LN2 ? std::log(-std::expm1(a)) : std::log1p(-std::exp(a));
}

// A 2-D ray in ROBOT coordinates.
// floor: the return is on the FLOOR (below the caller's wall band): it hit no wall (Task 8, visibility only).
struct Ray2 { Eigen::Vector2d o, e; bool floor = false; std::uint32_t src = 0;   // src: index into the caller's rays
              double zo = 0, ze = 0; };   // the origin's / endpoint's heights (m): where the ray crosses the wall line, how HIGH

// The ray in anchor coordinates: along-wall crossing u, the endpoint's signed depth d and the ORIGIN's signed
// depth d_o (both along the ray's travel; d_o < 0 while the beam starts in front of the plane).
struct UD { double u, d, d_o, zc = 0; };   // zc: the height at which the ray's line crosses the wall plane (m)
inline UD to_anchor(const Ray2& r, const V3d& x)
{
    const double c = std::cos(x.z()), s = std::sin(x.z());
    const Eigen::Vector2d t(x.x(), x.y());
    auto inv = [&](const Eigen::Vector2d& p) { const Eigen::Vector2d q = p - t; return Eigen::Vector2d(c * q.x() + s * q.y(), -s * q.x() + c * q.y()); };
    const Eigen::Vector2d oa = inv(r.o), ea = inv(r.e);
    const double sgn = oa.y() <= 0 ? 1.0 : -1.0;   // which side the beam starts on: its travel is "past the plane"
    const double dy = ea.y() - oa.y();
    // Where the ray's LINE crosses y = 0. A ray parallel to the wall never crosses it: put its crossing far along
    // the wall (1e9 m, finite so differences stay finite), where m = 0 and only the depth terms speak.
    const double u = std::abs(dy) > 1e-12 ? oa.x() - oa.y() * (ea.x() - oa.x()) / dy : std::copysign(1e9, ea.x() - oa.x());
    const double lam = std::abs(dy) > 1e-12 ? -oa.y() / dy : 1.0;   // the crossing's fraction of the ray, origin -> endpoint
    return {u, sgn * ea.y(), sgn * oa.y(), r.zo + lam * (r.ze - r.zo)};
}

// The PREDICTIVE spread of one ray's (u, d) under the current pose belief P: J P Jᵀ, J by finite differences.
// The likelihood is evaluated against the innovation's spread, not the sensor's alone — the Kalman S = HPHᵀ + R.
struct Spread
{
    double su2 = 0, sd2 = 0;   // the pose's predictive variance of (u, d)
    // ...and of the ENDPOINT's own along-wall coordinate (fix round 1: the jamb-face test in view_visit asks where the
    // return IS, not where its line crosses the wall — for a beam nearly parallel to the wall the crossing's spread is
    // metres, and a far-wall return 3.5 m away passed as "on the jamb face").
    double se2 = 0;
    // Derived per ray once per stage (fix round 4, COST): the depth variance with the range noise, its σ, the jamb blur
    // τ and the Gaussian's log normaliser — constant while the spread is.
    double var_d = kRangeSigma * kRangeSigma, sd = kRangeSigma, tau = kRangeSigma,
           log_norm = 0.5 * std::log(2.0 * M_PI * kRangeSigma * kRangeSigma);
};
inline Spread derive(Spread s)
{
    s.var_d = kRangeSigma * kRangeSigma + s.sd2;
    s.sd = std::sqrt(s.var_d);
    s.tau = std::sqrt(kRangeSigma * kRangeSigma + s.su2);
    s.log_norm = 0.5 * std::log(2.0 * M_PI * s.var_d);
    return s;
}
inline Spread predictive_spread(const Ray2& r, const V3d& x, const M3d& P)
{
    Eigen::Matrix<double, 2, 3> J;
    for (int i = 0; i < 3; ++i)
    {
        V3d e = V3d::Zero(); e(i) = 1e-4;
        const UD p = to_anchor(r, x + e), m = to_anchor(r, x - e);
        J(0, i) = (p.u - m.u) / 2e-4;
        J(1, i) = (p.d - m.d) / 2e-4;
    }
    const Eigen::Matrix2d S = J * P * J.transpose();
    Spread sp{S(0, 0), S(1, 1)};
    if (not std::isfinite(sp.su2)) sp.su2 = 0;   // a ray parallel to the wall: its crossing is "far" either way
    if (not std::isfinite(sp.sd2)) sp.sd2 = 0;
    {
        // ea_u = R(−yaw)(e − t)·x̂ ⇒ ∂/∂t = (−cos yaw, −sin yaw), ∂/∂yaw = the endpoint's anchor y.
        const double c = std::cos(x.z()), s = std::sin(x.z());
        const Eigen::Vector2d q = r.e - x.head<2>();
        const Eigen::RowVector3d Je(-c, -s, -s * q.x() + c * q.y());
        sp.se2 = std::max(0.0, double(Je * P * Je.transpose()));
    }
    return derive(sp);
}

struct Model
{
    double w, t;                       // opening width, wall thickness (m)
    double u_min, u_max;               // the door's wall run along the wall, anchor coordinates (m)
    std::vector<double> leaf_depths;   // the δ grid
    double short_level, count_level;   // both 3σ + t/2 (see the header: counting only)
    // Opening height (m): rays crossing above lintel must hit the continuous wall (m(u) * P(zc < lintel)).
    // +inf disables the height cap (opening membership by u alone).
    double lintel = std::numeric_limits<double>::infinity();
    Model(double w_, double t_, double u_min_, double u_max_)
        : w(std::max(0.0, w_)), t(std::max(0.0, t_)),
          // the run always contains the opening itself (a run that excludes its own door is not this door's wall)
          u_min(std::min(u_min_, -0.5 * std::max(0.0, w_))), u_max(std::max(u_max_, 0.5 * std::max(0.0, w_))),
          short_level(3.0 * kRangeSigma + 0.5 * t), count_level(3.0 * kRangeSigma + 0.5 * t)
    {
        const int n = 1 + static_cast<int>(std::ceil(t / (0.5 * kRangeSigma)));
        for (int k = 0; k < n; ++k)
            leaf_depths.push_back(n == 1 ? 0.0 : -0.5 * t + t * double(k) / double(n - 1));
    }

    // Per-ray quantities shared by every branch (open, shut at each δ).
    //   In LINEAR terms every branch is  p = α·L_inside + β  with  α = run·(1 − 2ε)·m  and
    //   β = run·[(1 − 2ε)(1 − m)·L_wall + clutter] + (1 − run)/R  — so a branch costs ONE log-add once α, β are known
    //   (fix round 4, COST: the δ loop was three nested log-adds per node). log_K, log_O serve the swung leaf:
    //   p = run·(1 − 2ε)·h·L_leaf + (1 − h)·O + K,  O = run·(1 − 2ε)·(m·L_through + (1 − m)·L_wall),  K = run·clutter + (1 − run)/R.
    struct Terms
    {
        double log_in, log_out, log_wall, log_through, log_clutter, sd2, log_run, log_off_run;
        double log_alpha, log_beta, log_K, log_O, log_norm;
    };
    // log_run: the ray's membership of THIS door's wall run, fixed per frame at the prior (run_membership below).
    Terms terms(const UD& a, const Spread& sp, double log_run) const
    {
        const double sd2 = sp.var_d, sd = sp.sd, tau = sp.tau;                // depth: range noise + pose spread; jamb blur
        const double z   = (0.5 * w - std::hypot(a.u, tau)) / tau;           // |u| blurred by τ
        // Occluder: the return is anywhere between the origin and the near face, uniform in depth (soft edges
        // at the depth spread). Background: anywhere in range.
        const double near = -0.5 * t;
        const double log_occ = log_sigmoid((near - a.d) / sd) + log_sigmoid((a.d - a.d_o) / sd)
                               - std::log(std::hypot(near - a.d_o, sd));
        static const double log_bg = -std::log(kMaxRange), log_eps = std::log(kClutter), log_1m2e = std::log(1.0 - 2.0 * kClutter);
        Terms k;
        k.log_in      = log_sigmoid(z);
        k.log_out     = k.log_in - z;                                         // log σ(−z) = log σ(z) − z
        if (std::isfinite(lintel))   // the opening ends at the lintel: above it the wall closes the span (see `lintel`)
        {
            k.log_in  += log_sigmoid((lintel - a.zc) / kRangeSigma);
            k.log_out  = log1m_exp(std::min(k.log_in, -1e-12));
        }
        k.log_wall    = -0.5 * (a.d - near) * (a.d - near) / sd2 - sp.log_norm; // stops on the NEAR face
        k.log_through = log_sigmoid((a.d - 0.5 * t) / sd) + log_bg;           // beyond the far face
        k.log_clutter = log_eps + log_add_exp(log_occ, log_bg);
        k.sd2 = sd2; k.log_norm = sp.log_norm;
        k.log_run = log_run; k.log_off_run = log1m_exp(log_run);
        const double off = k.log_off_run + log_bg;
        k.log_alpha = log_run + log_1m2e + k.log_in;
        k.log_beta  = log_add_exp(log_run + log_add_exp(log_1m2e + k.log_out + k.log_wall, k.log_clutter), off);
        k.log_K     = log_add_exp(log_run + k.log_clutter, off);
        k.log_O     = log_run + log_1m2e + log_add_exp(k.log_in + k.log_through, k.log_out + k.log_wall);
        return k;
    }
    double log_gauss(double r, const Terms& k) const { return -0.5 * r * r / k.sd2 - k.log_norm; }
    // Every branch, on the run: (1 − 2ε)·[m·L_inside + (1 − m)·L_wall] + ε·L_occluder + ε·L_background;
    // off the run: the background alone (fix 2: no wall evidence).
    static double mix(const Terms& k, double log_inside) { return log_add_exp(k.log_alpha + log_inside, k.log_beta); }
    // The doorway structure's responsibility for this ray against the clutter components (visibility only), the
    // open/shut latent at its prior and δ averaged — per ray, which is what "is THIS beam explained by the door" asks.
    double responsibility(const Terms& k, const UD& a) const
    {
        double l_leaf = -std::numeric_limits<double>::infinity();
        for (const double dl : leaf_depths) l_leaf = log_add_exp(l_leaf, log_gauss(a.d - dl, k) - std::log(double(leaf_depths.size())));
        const double log_inside = log_add_exp(std::log(kPriorOpen) + k.log_through, std::log(1.0 - kPriorOpen) + l_leaf);
        const double core = std::log(1.0 - 2.0 * kClutter) + log_add_exp(k.log_in + log_inside, k.log_out + k.log_wall);
        return std::exp(core - log_add_exp(core, k.log_clutter));
    }
    // The door's wall RUN (fix 2): soft membership of [u_min, u_max] at the jamb blur, times "the beam travels TOWARD
    // the wall line" (its crossing lies ahead of the origin, d > d_o): a beam heading away never reaches this wall, so
    // its line's crossing is not a measurement of it. ★Without that factor, beams fired AWAY from the door crossed
    // the line (extended backwards) near the run's end and each paid log(1/ε) on the run: shifting the run to drop
    // them slid the opening along a shut wall (test turning_away_does_not_drag_anchor).
    double run_membership(const UD& a, const Spread& sp) const
    {
        const double sd = sp.sd, tau = sp.tau;
        return log_sigmoid((a.u - u_min) / tau) + log_sigmoid((u_max - a.u) / tau) + log_sigmoid((a.d - a.d_o) / sd);
    }
    // OPEN with a swung leaf: (1 − 2ε)·[h·L_leaf + (1 − h)·(m·L_through + (1 − m)·L_wall)] + clutter, on the run.
    static double loglik_open_swung(const Terms& k, double log_h, double log_l_leaf)
    {
        static const double log_1m2e = std::log(1.0 - 2.0 * kClutter);
        return log_add_exp(log_add_exp(k.log_run + log_1m2e + log_h + log_l_leaf, log1m_exp(std::min(log_h, -1e-12)) + k.log_O), k.log_K);
    }
    double loglik_open(const Terms& k) const { return mix(k, k.log_through); }
    // ⚑ COMPUTE CUTOFF (not a model level): whether the hypothesis INSIDE the opening (the gap, or a shut leaf at any δ)
    //  can matter for this ray. When log m + the largest inside likelihood lies below the rest of its mixture by more
    //  than log 1e6, every inside hypothesis gives the ray the same value to 1e-6 and the δ loop is skipped.
    bool inside_negligible(const Terms& k) const
    {
        const double l_max = std::max(-k.log_norm, -std::log(kMaxRange));
        return k.log_alpha + l_max < k.log_beta + kLogNegligible;
    }
    double loglik_shut(const Terms& k, const UD& a, double delta) const { return mix(k, log_gauss(a.d - delta, k)); }
};

// The swung leaf as the model sees it (fix round 4): every CONFIGURATION hinge × swing × φ is one hypothesis with its
// prior weight, plus the "no leaf" branch; one configuration holds for the whole frame (one leaf), so they are
// marginalised per FRAME, like δ. φ runs over the door's whole range on a grid whose step moves the leaf's free edge by
// one range σ (Δφ = σ / w): finer cannot be resolved by a beam, coarser would alias the edge between nodes.
struct LeafCfg
{
    double hu = 0, du = 1, sy = -1, phi = 0, log_prior = 0, Dx = 1, Dy = 0;   // D = the leaf's unit direction
    int block = 0, k = 0;                                                     // hinge × swing block, φ node
};
struct LeafModel
{
    double len = 0;
    std::vector<LeafCfg> cfgs;                 // empty = no swung-leaf component (LeafPrior::known false)
    double log_prior_none = -std::numeric_limits<double>::infinity();   // the "no leaf in the model" branch
    // The configurations this stage's F marginalises: those carrying the posterior at the stage's start (see
    // select_leaf_configs); index -1 = the no-leaf branch.
    std::vector<int> active;
    std::vector<double> active_w;   // their posterior weights, normalised over the active set (select_leaf_configs)
};
// Where this ray's segment-line meets the leaf segment at angle φ: log membership (soft at the leaf's ends, the hit
// AHEAD of the origin) and the hit's signed depth in the ray's own convention (as UD::d).
struct LeafHit { double log_h = -std::numeric_limits<double>::infinity(), d_hit = 0; };
// ⚑ COMPUTE CUTOFF (kLogNegligible): a leaf membership below 1e-6 is treated as 0, i.e. a ray whose line passes
//   outside the leaf's reach by more than ~14 jamb blurs is scored by the plain open mixture. The bound is the
//   logistic's own (log σ(z) ≤ min(0, z)), so the test costs no transcendental and the leaf's likelihood is evaluated
//   only for rays whose line passes near the leaf.
// oa, ea: the ray's origin and endpoint in ANCHOR coordinates.
inline LeafHit leaf_hit(const Eigen::Vector2d& oa, const Eigen::Vector2d& ea, const LeafCfg& L, double len, double half_t,
                        double tau, double sd)
{
    const Eigen::Vector2d v = ea - oa;
    const Eigen::Vector2d D(L.Dx, L.Dy);
    // The leaf is a SLAB of thickness 2·kLeafHalfThick turning about a hinge on the jamb's SWING-side face
    // (hu, sy·t/2), the slab on the side n_off of its hinge line — toward the opening when swung 90°, into the wall's
    // thickness when shut — and a beam meets the face turned toward its origin.
    const Eigen::Vector2d n_off = (L.du * L.sy) * Eigen::Vector2d(L.Dy, -L.Dx);
    const Eigen::Vector2d Hc = Eigen::Vector2d(L.hu, L.sy * half_t) + kLeafHalfThick * n_off;   // the slab's centre line
    const double side = n_off.dot(oa - Hc) >= 0.0 ? 1.0 : -1.0;
    const Eigen::Vector2d H = Hc + side * kLeafHalfThick * n_off;
    const double den = v.x() * D.y() - v.y() * D.x();
    LeafHit h;
    if (std::abs(den) < 1e-12) return h;                       // parallel: it never meets the leaf
    const Eigen::Vector2d q = H - oa;
    const double t   = (q.x() * D.y() - q.y() * D.x()) / den;  // along the ray (1 = its endpoint)
    const double lam = (q.x() * v.y() - q.y() * v.x()) / den;  // along the leaf (0 = hinge, len = free edge)
    const double vlen = v.norm();
    const double z1 = lam / tau, z2 = (len - lam) / tau, z3 = t * vlen / sd;
    if (std::min(0.0, z1) + std::min(0.0, z2) + std::min(0.0, z3) < kLogNegligible) return h;   // see the cutoff
    h.log_h = log_sigmoid(z1) + log_sigmoid(z2) + log_sigmoid(z3);
    const double sgn = oa.y() <= 0 ? 1.0 : -1.0;
    h.d_hit = sgn * (oa.y() + t * v.y());
    return h;
}
// P(the line of sight origin → target is BLOCKED by configuration L's leaf) (Task 8, visibility only): the sight line
// meets the leaf's centre line between its hinge and free edge, ahead of the origin and before the target — each of
// the four soft at the jamb blur τ, as leaf_hit is. oa, target: anchor coordinates.
inline double leaf_occlusion(const Eigen::Vector2d& oa, const Eigen::Vector2d& target, const LeafCfg& L, double len, double half_t,
                             double tau)
{
    const Eigen::Vector2d v = target - oa;
    const Eigen::Vector2d D(L.Dx, L.Dy);
    const Eigen::Vector2d n_off = (L.du * L.sy) * Eigen::Vector2d(L.Dy, -L.Dx);
    const Eigen::Vector2d H = Eigen::Vector2d(L.hu, L.sy * half_t) + kLeafHalfThick * n_off;   // the slab's centre line
    const double den = v.x() * D.y() - v.y() * D.x();
    if (std::abs(den) < 1e-12) return 0.0;
    const Eigen::Vector2d q = H - oa;
    const double t   = (q.x() * D.y() - q.y() * D.x()) / den;
    const double lam = (q.x() * v.y() - q.y() * v.x()) / den;
    const double vl  = v.norm();
    return std::exp(log_sigmoid(lam / tau) + log_sigmoid((len - lam) / tau) + log_sigmoid(t * vl / tau) + log_sigmoid((1.0 - t) * vl / tau));
}
// The configurations and their prior weights from the door's belief (see LeafPrior).
inline LeafModel make_leaf_model(const LeafPrior& lp, double w)
{
    LeafModel L;
    if (not lp.known or w <= 0.0) return L;
    L.len = lp.len > 0.f ? double(lp.len) : w;
    const double phi_max = std::clamp(double(lp.phi_max), 0.0, M_PI);
    const int n_phi = 1 + std::max(1, int(std::ceil(phi_max / (kRangeSigma / L.len))));
    const double rho = std::clamp(double(lp.p_not_as_believed), 0.0, 1.0);
    const double ph = std::clamp(double(lp.p_hinge), 0.0, 1.0), ps = std::clamp(double(lp.p_swing), 0.0, 1.0);
    // φ weights under the belief, normalised over the grid (a σ below the grid step is the grid's resolution).
    std::vector<double> wphi(std::size_t(n_phi), 1.0);
    if (lp.phi_known)
    {
        const double step = phi_max / double(n_phi - 1);
        const double s = std::max(double(lp.phi_sigma), 0.5 * step);
        for (int k = 0; k < n_phi; ++k) { const double z = (step * k - double(lp.phi)) / s; wphi[std::size_t(k)] = std::exp(-0.5 * z * z); }
    }
    double zphi = 0.0;
    for (const double v : wphi) zphi += v;
    if (not (zphi > 0.0)) { std::ranges::fill(wphi, 1.0); zphi = double(n_phi); }   // a belief outside the range: uniform
    const double n_cfg = 4.0 * double(n_phi);
    L.log_prior_none = rho > 0.0 ? std::log(0.5 * rho) : -std::numeric_limits<double>::infinity();
    for (const int hs : {1, -1})
        for (const int ss : {1, -1})
        {
            const double w_hs = (hs > 0 ? ph : 1.0 - ph) * (ss > 0 ? ps : 1.0 - ps);
            for (int k = 0; k < n_phi; ++k)
            {
                LeafCfg c;
                c.hu = hs * double(lp.hinge_u); c.du = hs * double(lp.dir_u); c.sy = ss * double(lp.swing_y);
                c.phi = phi_max * double(k) / double(n_phi - 1);
                c.Dx = c.du * std::cos(c.phi); c.Dy = c.sy * std::sin(c.phi);
                c.block = (hs > 0 ? 0 : 2) + (ss > 0 ? 0 : 1); c.k = k;
                const double p = (1.0 - rho) * w_hs * wphi[std::size_t(k)] / zphi + 0.5 * rho / n_cfg;
                if (p <= 0.0) continue;
                c.log_prior = std::log(p);
                L.cfgs.push_back(c);
            }
        }
    return L;
}

struct Mask
{
    std::vector<Eigen::Vector2d> pts;   // robot frame, x-y
    double sigma2 = 0;                  // σ_m², fixed at the prior (the spread is a property of the mask, not of x)
    bool   valid = false;
    double centroid_u(const V3d& x) const
    {
        const double c = std::cos(x.z()), s = std::sin(x.z());
        double acc = 0;
        for (const auto& p : pts) acc += c * (p.x() - x.x()) + s * (p.y() - x.y());
        return acc / double(pts.size());
    }
    double predictive_var(const V3d& x, const M3d& P) const   // σ_m² + J P Jᵀ
    {
        Eigen::RowVector3d J;
        for (int i = 0; i < 3; ++i) { V3d e = V3d::Zero(); e(i) = 1e-4; J(i) = (centroid_u(x + e) - centroid_u(x - e)) / 2e-4; }
        return sigma2 + J * P * J.transpose();
    }
    // −log Student-t(ū; 0, √var, ν), up to a constant
    static double neg_loglik(double r, double var) { return 0.5 * (kMaskNu + 1.0) * std::log1p(r * r / (kMaskNu * var)); }
};

// ⚑ COMPUTE BUDGET (not a model level): at most this many leaf configurations are marginalised inside one stage's F —
//   the most probable at the stage's start, which with hundreds of leaf returns carry all but ~1e-6 of the posterior
//   (select_leaf_configs). A flat posterior (no beam reaches any leaf) keeps the first ones by prior weight, all of
//   which then score alike.
constexpr int kMaxLeafConfigs = 4;

struct Problem
{
    V3d xbar; M3d Pinv;
    Model model;
    std::vector<Ray2> rays;            // the frame's rays (after the ray budget: see budget_rays)
    const Mask* mask = nullptr;
    std::vector<Spread> spread;        // per-ray predictive spread, fixed for one iteration (empty = sensor only)
    // Per-ray log membership of the door's wall run, decided ONCE per frame at the prior mean under the prior's spread.
    // ★Fixed, not re-evaluated at x: a run that moved with the hypothesis made its two ENDS lateral evidence — the shut
    //  door "localised" along its wall to the room polygon's wall ends (σ_lat 0.30 → 0.04 on a flat wall) — and a
    //  template that can shed inconvenient rays by sliding is a template that slides. Which rays belong to this wall
    //  is a data-association decision taken under the prior; the pose is then inferred from those rays only.
    std::vector<double> run_log;
    std::vector<double> wt;            // per-ray weight: how many of the frame's beams this ray stands for (budget_rays)
    double mask_var = 0;
    double beta_lidar = 1.0, beta_cam = 1.0;   // visibility tempering (fix 1): P(door in view) per sensor
    LeafModel leaf;                            // the open branch's swung leaf configurations (fix round 4)
    double az_step = 0.0;                      // the frame's azimuth step (rad), measured from its rays (stage_rays); 0 = unknown

    // Fix the predictive spreads at the linearisation point x under belief P (P = 0: the measurement model alone).
    void linearise(const V3d& x, const M3d& P)
    {
        spread.assign(rays.size(), Spread{});
        if (not P.isZero())
            for (std::size_t i = 0; i < rays.size(); ++i) spread[i] = predictive_spread(rays[i], x, P);
        if (mask != nullptr and mask->valid) mask_var = mask->predictive_var(x, P);
    }

    // One ray at x, in anchor coordinates (cos/sin of the yaw hoisted out of the ray loop).
    struct RayAt { Eigen::Vector2d oa, ea; UD a; };
    static RayAt at(const Ray2& r, const V3d& x, double cz, double sz)
    {
        const Eigen::Vector2d qo = r.o - x.head<2>(), qe = r.e - x.head<2>();
        RayAt q{{cz * qo.x() + sz * qo.y(), -sz * qo.x() + cz * qo.y()}, {cz * qe.x() + sz * qe.y(), -sz * qe.x() + cz * qe.y()}, {}};
        const double sgn = q.oa.y() <= 0 ? 1.0 : -1.0;
        const double dy = q.ea.y() - q.oa.y();
        const double u = std::abs(dy) > 1e-12 ? q.oa.x() - q.oa.y() * (q.ea.x() - q.oa.x()) / dy : std::copysign(1e9, q.ea.x() - q.oa.x());
        const double lam = std::abs(dy) > 1e-12 ? -q.oa.y() / dy : 1.0;
        q.a = {u, sgn * q.ea.y(), sgn * q.oa.y(), r.zo + lam * (r.ze - r.zo)};
        return q;
    }
    // The open branch with configuration c's leaf, minus the plain open mixture, for one ray (0 when its line misses
    // the leaf by more than the compute cutoff — see leaf_hit).
    double leaf_delta(const RayAt& r, const Model::Terms& k, std::size_t i, const LeafCfg& c, double l_open) const
    {
        const LeafHit h = leaf_hit(r.oa, r.ea, c, leaf.len, 0.5 * model.t, spread[i].tau, spread[i].sd);
        if (h.log_h == -std::numeric_limits<double>::infinity()) return 0.0;
        return Model::loglik_open_swung(k, h.log_h, model.log_gauss(r.a.d - h.d_hit, k)) - l_open;
    }

    // log p(rays | x): the open/shut latent, the shut leaf's depth δ and the active leaf configurations marginalised
    // per FRAME; each ray weighted by how many beams it stands for.
    double frame_loglik(const V3d& x) const
    {
        const std::size_t nd = model.leaf_depths.size(), na = leaf.active.size();
        double c_open = 0, c_shut = 0;                                   // the parts every hypothesis shares
        std::vector<double> d_shut(nd, 0.0), d_open(na, 0.0);           // the parts that differ
        const double cz = std::cos(x.z()), sz = std::sin(x.z());
        for (std::size_t i = 0; i < rays.size(); ++i)
        {
            const RayAt r = at(rays[i], x, cz, sz);
            const auto k = model.terms(r.a, spread[i], run_log[i]);
            const double wi = wt[i];
            const double l_open = model.loglik_open(k);
            c_open += wi * l_open;
            if (model.inside_negligible(k)) c_shut += wi * l_open;     // every δ (and the gap) scores this ray alike
            else
                for (std::size_t j = 0; j < nd; ++j) d_shut[j] += wi * model.loglik_shut(k, r.a, model.leaf_depths[j]);
            for (std::size_t c = 0; c < na; ++c)
                if (leaf.active[c] >= 0) d_open[c] += wi * leaf_delta(r, k, i, leaf.cfgs[std::size_t(leaf.active[c])], l_open);
        }
        double l_open = c_open;
        if (not leaf.cfgs.empty())
        {
            l_open = -std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < na; ++c)
            {
                const double lp = leaf.active[c] < 0 ? leaf.log_prior_none : leaf.cfgs[std::size_t(leaf.active[c])].log_prior;
                l_open = log_add_exp(l_open, lp + c_open + d_open[c]);
            }
        }
        double l_shut = -std::numeric_limits<double>::infinity();   // E_δ over the uniform grid
        for (const double l : d_shut) l_shut = log_add_exp(l_shut, l - std::log(double(nd)));
        l_shut += c_shut;
        // The door is open or shut for the WHOLE frame: marginalise that latent at the frame level.
        return log_add_exp(std::log(kPriorOpen) + l_open, std::log(1.0 - kPriorOpen) + l_shut);
    }

    // ─── PER-RAY SCORES (Task 10) ────────────────────────────────────────────────────────────────────────────────
    // frame_loglik is a FRAME-level mixture over its hypotheses h (open × the active leaf configurations, shut × δ):
    //   log p(rays | x) = log Σ_h π_h exp(Σ_i w_i ℓ_i(h, x)).
    // Its gradient splits EXACTLY into per-ray terms (Fisher's identity): ∇ log p = Σ_i w_i Σ_h r_h ∇ℓ_i(h), r_h the frame's
    // posterior responsibility of h at x. ray_scores returns, per kept ray, the score of ONE of the beams it stands for,
    // tempered as F tempers it: s_i = β_lidar Σ_h r_h ∇ℓ_i(h). (The shut branch is scored exactly, without
    // inside_negligible's shortcut — the two agree to 1e-6 per ray.) Central differences at F's own 1e-3 step.
    std::vector<V3d> ray_scores(const V3d& x) const
    {
        const std::size_t n = rays.size(), nd = model.leaf_depths.size();
        const bool leafy = not leaf.cfgs.empty();
        const std::size_t no = leafy ? leaf.active.size() : 1, nh = no + nd;
        std::vector<double> lp(nh);
        for (std::size_t c = 0; c < no; ++c)
            lp[c] = std::log(kPriorOpen) + (leafy ? (leaf.active[c] < 0 ? leaf.log_prior_none : leaf.cfgs[std::size_t(leaf.active[c])].log_prior) : 0.0);
        for (std::size_t j = 0; j < nd; ++j) lp[no + j] = std::log(1.0 - kPriorOpen) - std::log(double(nd));
        auto per_ray = [&](const V3d& xx, std::size_t i, double* out)
        {
            const RayAt r = at(rays[i], xx, std::cos(xx.z()), std::sin(xx.z()));
            const auto k = model.terms(r.a, spread[i], run_log[i]);
            const double l_open = model.loglik_open(k);
            for (std::size_t c = 0; c < no; ++c)
                out[c] = l_open + ((leafy and leaf.active[c] >= 0) ? leaf_delta(r, k, i, leaf.cfgs[std::size_t(leaf.active[c])], l_open) : 0.0);
            for (std::size_t j = 0; j < nd; ++j) out[no + j] = model.loglik_shut(k, r.a, model.leaf_depths[j]);
            // −∞ − (−∞) inside a branch (a leaf the ray cannot meet) is that branch's impossibility, not a number.
            for (std::size_t h = 0; h < nh; ++h) if (std::isnan(out[h])) out[h] = -std::numeric_limits<double>::infinity();
        };
        std::vector<double> l0(n * nh);
        std::vector<double> Lh(lp);
        for (std::size_t i = 0; i < n; ++i)
        {
            per_ray(x, i, &l0[i * nh]);
            for (std::size_t h = 0; h < nh; ++h) Lh[h] += wt[i] * l0[i * nh + h];
        }
        double z = -std::numeric_limits<double>::infinity();
        for (const double v : Lh) z = log_add_exp(z, v);
        std::vector<double> resp(nh);
        for (std::size_t h = 0; h < nh; ++h) resp[h] = std::exp(Lh[h] - z);
        std::vector<V3d> s(n, V3d::Zero());
        std::vector<double> lpb(nh), lmb(nh);
        constexpr double h_ = 1e-3;
        for (std::size_t i = 0; i < n; ++i)
            for (int a = 0; a < 3; ++a)
            {
                V3d e = V3d::Zero(); e(a) = h_;
                per_ray(x + e, i, lpb.data());
                per_ray(x - e, i, lmb.data());
                double g = 0.0;
                for (std::size_t h = 0; h < nh; ++h)
                    if (const double d = lpb[h] - lmb[h]; resp[h] > 0.0 and std::isfinite(d)) g += resp[h] * d / (2.0 * h_);
                s[i](a) = beta_lidar * g;
            }
        return s;
    }

    // Which leaf configurations carry the posterior at x (under the spreads staged): all of them scored once, the most
    // probable kept until they hold 1 − 1e-6 of it (at most kMaxLeafConfigs). A configuration none of whose beams
    // reach its leaf scores like the no-leaf branch; the data separate the rest by tens of nats per frame.
    // global: score every configuration (the frame's first stage, under the prior's wide spreads, where the likelihood
    // in φ is broad enough that the whole grid can be searched without aliasing); otherwise only the neighbours (±2 φ
    // nodes, same hinge and swing) of the configurations active so far, and the no-leaf branch — a later stage refines
    // what the first found (fix round 4: COST, the full grid is ~130 configurations).
    void select_leaf_configs(const V3d& x, bool global)
    {
        if (leaf.cfgs.empty()) { leaf.active.clear(); leaf.active_w.clear(); return; }
        std::vector<int> cand;
        for (std::size_t c = 0; c < leaf.cfgs.size(); ++c)
        {
            bool take = global;
            for (const int a : leaf.active)
                if (not take and a >= 0 and leaf.cfgs[std::size_t(a)].block == leaf.cfgs[c].block
                    and std::abs(leaf.cfgs[std::size_t(a)].k - leaf.cfgs[c].k) <= 2)
                    take = true;
            if (take) cand.push_back(int(c));
        }
        leaf.active.clear();
        leaf.active_w.clear();
        const std::size_t nc = cand.size();
        std::vector<double> d(nc, 0.0);
        const double cz = std::cos(x.z()), sz = std::sin(x.z());
        for (std::size_t i = 0; i < rays.size(); ++i)
        {
            const RayAt r = at(rays[i], x, cz, sz);
            const auto k = model.terms(r.a, spread[i], run_log[i]);
            const double l_open = model.loglik_open(k);
            for (std::size_t c = 0; c < nc; ++c) d[c] += wt[i] * leaf_delta(r, k, i, leaf.cfgs[std::size_t(cand[c])], l_open);
        }
        std::vector<std::pair<double, int>> lw;
        lw.reserve(nc + 1);
        lw.emplace_back(leaf.log_prior_none, -1);
        for (std::size_t c = 0; c < nc; ++c) lw.emplace_back(leaf.cfgs[std::size_t(cand[c])].log_prior + d[c], cand[c]);
        std::ranges::stable_sort(lw, [](const auto& p, const auto& q) { return p.first > q.first; });
        double z = -std::numeric_limits<double>::infinity();
        for (const auto& [l, c] : lw) z = log_add_exp(z, l);
        double kept = 0.0;
        for (const auto& [l, c] : lw)
        {
            if (int(leaf.active.size()) >= kMaxLeafConfigs or kept >= 1.0 - 1e-6) break;
            leaf.active.push_back(c);
            leaf.active_w.push_back(std::exp(l - z));
            kept += std::exp(l - z);
        }
        for (double& w : leaf.active_w) w /= std::max(kept, 1e-300);
    }
    double F(const V3d& x) const
    {
        V3d dx = x - xbar;
        dx.z() = std::remainder(dx.z(), 2.0 * M_PI);
        double f = 0.5 * dx.dot(Pinv * dx);
        if (not rays.empty()) f -= beta_lidar * frame_loglik(x);
        if (mask != nullptr and mask->valid) f += beta_cam * Mask::neg_loglik(mask->centroid_u(x), mask_var);
        return f;
    }
    // Finite differences. Steps: 1 mm / 1 mrad — well below τ = 5 cm, the shortest scale in F. Gradient and diagonal
    // central; the off-diagonal from the one extra corner F(x + eᵢ + eⱼ) (fix round 4, COST: 10 evaluations instead of
    // 19 — its O(h) error is h × F's third derivative, 1e-3 against a 5 cm scale).
    void derivatives(const V3d& x, V3d& g, M3d& H, double* f_at_x = nullptr) const
    {
        const V3d h(1e-3, 1e-3, 1e-3);
        const double f0 = F(x);
        if (f_at_x != nullptr) *f_at_x = f0;
        V3d fp, fm;
        for (int i = 0; i < 3; ++i)
        {
            V3d ei = V3d::Zero(); ei(i) = h(i);
            fp(i) = F(x + ei); fm(i) = F(x - ei);
            g(i) = (fp(i) - fm(i)) / (2.0 * h(i));
            H(i, i) = (fp(i) - 2.0 * f0 + fm(i)) / (h(i) * h(i));
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < i; ++j)
            {
                V3d e = V3d::Zero(); e(i) = h(i); e(j) = h(j);
                H(i, j) = H(j, i) = (F(x + e) - fp(i) - fp(j) + f0) / (h(i) * h(j));
            }
    }
};
// The data's information I_L = H − P̄⁻¹, projected onto its positive-semidefinite part. Along a flat (shut) wall the
// exact curvature of the data term is ~0 and can come out slightly NEGATIVE (the soft jamb edges); taken at face
// value that makes the Newton step a jump of metres and a "belief" WIDER than the prior (σ_lat 0.5 → 2.2 m), which
// then widened the next stage's predictive spread. A Gaussian measurement cannot add uncertainty: negative
// directions carry no information. (This is the projection that keeps the Laplace belief a proper Gaussian, not a
// tuned floor.)
inline M3d psd_information(const M3d& H, const M3d& Pinv)
{
    Eigen::SelfAdjointEigenSolver<M3d> es(0.5 * ((H - Pinv) + (H - Pinv).transpose()));
    return es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose();
}

// ─── Visibility at the prior / posterior ──────────────────────────────────────────────────────────────────────
// Scores whether the doorway (opening + half-width of wall each side, |u| < w, cut into kRangeSigma cells)
// is observed AS PREDICTED: p = open_cover * p_door * wall.
//   - Walls (per side, weighted by (1 - m)*e(u)): beam ending in slab is consistent, passing through is not;
//     cells occluded by predicted swung leaf or missed by scanner azimuth step (vis) are not penalised for silence.
//     Wall factor is geometric mean of left/right sides.
//   - Opening: model posterior P(H_door | beams) comparing open(π)/shut(1-π) vs solid wall, times opening coverage.
// ⚠ Limit: a shut door shifted along its wall is unobservable by LiDAR; only the camera mask resolves it.
struct LidarView { double v = 0, o = 0, p = 0, open_cover = 0, p_door = 0, wall = 0; };   // p = open_cover · p_door · wall
// Under the spreads pb.linearise(x, P) staged (the prior's). pi_open = P(open) from the door's belief.
// The doorway region's cells: |u| < w in steps of the model's lateral resolution.
struct ViewGrid
{
    double w = 0;
    int n = 1;
    double cell = 0;
    explicit ViewGrid(double w_) : w(w_), n(std::max(1, int(std::ceil(2.0 * w_ / kRangeSigma)))), cell(2.0 * w_ / double(n)) {}
    int of(double u) const { return std::clamp(int(std::floor((u + w) / cell)), 0, n - 1); }
    double centre(int cc) const { return -w + (cc + 0.5) * cell; }
};
// The cells ONE beam observes (oa, ea: origin and endpoint in anchor coordinates; sd2: its depth spread; se2: its
// endpoint's along-wall variance under the pose), reported as observe(cell, weight, ends). The geometry described above; returns whether any cell was
// observed (a beam that observes none says nothing about the doorway's visibility).
// ★Task 8 — a FLOOR return (floor = true) never ENDS in a cell: the floor under a wall is hidden by the wall, so a beam
//  that reached the floor inside the slab PASSED every cell it crossed there, its last one included. Projected to the
//  floor plane and scored as an ending, a floor return inside a wall cell read as "the wall seen as predicted"; a pose
//  dragged 90° onto the swung leaf collected 35 % consistent endings on a wall that was not there from them.
template <class Observe>
bool view_visit(const Model& model, const ViewGrid& G, const Eigen::Vector2d& oa, const Eigen::Vector2d& ea, double sd2,
                double se2, bool floor, Observe&& observe, double sd2_path = -1.0)
{
    const double w = G.w;
    bool any = false;
    auto obs = [&](int cc, double g, bool ends) { any = true; observe(cc, g, ends); };
    // The segment's part inside the slab |y| ≤ hs, as a parameter interval [t0, t1] ⊂ [0, 1].
    const double hs = 0.5 * model.t + std::sqrt(sd2);
    const double dy = ea.y() - oa.y();
    double t0 = 0.0, t1 = 1.0;
    if (std::abs(dy) < 1e-12) { if (std::abs(oa.y()) > hs) return false; }
    else
    {
        double ta = (-hs - oa.y()) / dy, tb = (hs - oa.y()) / dy;
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(0.0, ta); t1 = std::min(1.0, tb);
        if (t0 > t1)
        {
            if (ta < 0.0 or floor) return false;                           // the slab is behind the beam's origin / floor in front
            const double u_in = oa.x() + ta * (ea.x() - oa.x());
            if (std::abs(u_in) >= w) return false;
            const double gap = std::abs(ea.y()) - hs;                      // stopped SHORT: "ends" there, softly
            obs(G.of(u_in), std::exp(-0.5 * gap * gap / sd2), true);
            return any;
        }
    }
    const bool ends_inside = t1 >= 1.0 and not floor;                       // the endpoint lies in the (outer) slab
    // near = the segment ran in the depth band beside the structure, not inside it: it observes the OPENING there (a gap is
    // seen free from just in front of it) but not a wall (passing 3 cm in front of a wall is not passing through it), so
    // each cell's observation is weighted by its opening membership m — continuous, the same m lidar_view scores with.
    auto pass_cells = [&](double pa_, double pb_, bool near = false)
    {
        if (pa_ > pb_) return;
        const double ua = oa.x() + pa_ * (ea.x() - oa.x()), ub = oa.x() + pb_ * (ea.x() - oa.x());
        const double lo = std::min(ua, ub), hi = std::max(ua, ub);
        if (hi > -w and lo < w)
            for (int cc = G.of(std::max(lo, -w)); cc <= G.of(std::min(hi, w)); ++cc)
                obs(cc, near ? std::exp(log_sigmoid((0.5 * model.w - std::abs(G.centre(cc))) / kRangeSigma)) : 1.0, false);
    };
    if (ends_inside)
    {
        if (std::abs(ea.x()) < w) obs(G.of(ea.x()), 1.0, true);
        // Its path before the return, where it ran INSIDE the structure's own band |y| ≤ t/2 (along the opening from
        // inside the doorway, say), passed free space — except its last range-σ, which is the return's own noise.
        // The depth-spread band in front of a face is NOT counted: a beam ending on a wall face crosses it, and that
        // says nothing about absence.
        const double hc = 0.5 * model.t;
        const double len = (ea - oa).norm();
        const double t_stop = len > kRangeSigma ? 1.0 - kRangeSigma / len : 0.0;
        // Only beams starting inside |y| <= t/2 count their pre-return path as passing through the slab
        // (prevents grazing beams entering from in front of a thick frame from marking walls absent).
        if (std::abs(oa.y()) <= hc)
        {
            if (std::abs(dy) < 1e-12) pass_cells(0.0, t_stop);
            else pass_cells(0.0, std::min(t_stop, std::max((-hc - oa.y()) / dy, (hc - oa.y()) / dy)));
        }
        // A return ON A JAMB FACE observes the wall's END: the wall cells beside that jamb.
        const double tau = std::sqrt(kRangeSigma * kRangeSigma + se2);
        if (std::abs(std::abs(ea.x()) - 0.5 * w) <= tau)
            for (int cc = 0; cc < G.n; ++cc)
            {
                const double uc = G.centre(cc);
                if (std::abs(uc) > 0.5 * w and (uc > 0) == (ea.x() > 0)) obs(cc, 1.0, true);
            }
    }
    else
    {
        // Through-slab path uses |y| <= t/2 + pose depth σ (excluding endpoint range noise kRangeSigma)
        // so beams starting just in front of the wall face do not mark the wall absent.
        const double hp = 0.5 * model.t + std::sqrt(std::max(0.0, sd2_path >= 0.0 ? sd2_path : sd2 - kRangeSigma * kRangeSigma));
        double p0 = t0, p1 = t1;
        if (std::abs(dy) < 1e-12) { if (std::abs(oa.y()) > hp) p1 = p0 - 1.0; }
        else
        {
            double pa_ = (-hp - oa.y()) / dy, pb_ = (hp - oa.y()) / dy;
            if (pa_ > pb_) std::swap(pa_, pb_);
            p0 = std::max(t0, pa_); p1 = std::min(t1, pb_);
        }
        if (p0 > p1) pass_cells(t0, t1, true);            // only ever in the band beside the structure
        else { pass_cells(p0, p1); pass_cells(t0, p0, true); pass_cells(p1, t1, true); }
    }
    return any;
}

inline LidarView lidar_view(const Problem& pb, const V3d& x, double pi_open)
{
    LidarView lv;
    const double w = pb.model.w;
    const ViewGrid G(w);
    const std::size_t nc = std::size_t(G.n);
    std::vector<double> N(nc, 0.0), C(nc, 0.0), m(nc, 0.0);
    const double lambda = std::log((1.0 - 2.0 * kClutter) / (2.0 * kClutter));
    double log_r = 0.0;   // log L(open) / L(wall) over the opening's observations
    for (int cc = 0; cc < G.n; ++cc)
        m[std::size_t(cc)] = std::exp(log_sigmoid((0.5 * w - std::abs(G.centre(cc))) / kRangeSigma));
    const double cz = std::cos(x.z()), sz = std::sin(x.z());
    // ─── PREDICTED VISIBILITY of each cell (Task 8) = P(detect) × P(no leaf stands between the sensor and the cell), the
    //     latter under the leaf configurations this frame's beams hold (select_leaf_configs; no leaf model ⇒ 1). A wall cell
    //     the door's OWN swung leaf hides, or that the scanner's beams are not expected to reach (grazing, far), is not
    //     expected to be observed, so its silence is not "the doorway is not seen": it does not count as MISSED (below).
    //     It cannot excuse a contradiction: a cell some beam PASSED through is scored by its beams, hidden or not.
    std::vector<double> vis(nc, 1.0);
    if (not pb.rays.empty())
    {
        const Eigen::Vector2d qo = pb.rays.front().o - x.head<2>();
        const Eigen::Vector2d oa(cz * qo.x() + sz * qo.y(), -sz * qo.x() + cz * qo.y());   // the LiDAR origin, anchor coords
        const double side = oa.y() <= 0.0 ? -1.0 : 1.0;
        for (int cc = 0; cc < G.n; ++cc)
        {
            // What the cell shows the sensor: the wall face turned toward it, one cell long.
            const double y_face = side * 0.5 * pb.model.t;
            const Eigen::Vector2d a(G.centre(cc) - 0.5 * G.cell, y_face), b(G.centre(cc) + 0.5 * G.cell, y_face);
            // P(detect): the beams the scanner puts on the face, its subtended angle over the measured azimuth step —
            // a face seen at grazing incidence, or far, is expected to catch none (Poisson, mean Δθ / step).
            double v = 1.0;
            if (pb.az_step > 0.0)
            {
                const Eigen::Vector2d da = a - oa, db = b - oa;
                const double dtheta = std::abs(std::atan2(da.x() * db.y() - da.y() * db.x(), da.dot(db)));
                v = -std::expm1(-dtheta / pb.az_step);
            }
            // ...times P(no swung leaf stands in the way), under the configurations this frame's beams hold.
            if (not pb.leaf.active.empty())
            {
                double lv_ = 0.0;
                const Eigen::Vector2d target(G.centre(cc), y_face);
                for (std::size_t q = 0; q < pb.leaf.active.size(); ++q)
                    lv_ += pb.leaf.active_w[q] * (pb.leaf.active[q] < 0 ? 1.0
                           : 1.0 - leaf_occlusion(oa, target, pb.leaf.cfgs[std::size_t(pb.leaf.active[q])], pb.leaf.len, 0.5 * pb.model.t, kRangeSigma));
                v *= lv_;
            }
            vis[std::size_t(cc)] = v;
        }
    }
    for (std::size_t i = 0; i < pb.rays.size(); ++i)
    {
        const auto r = Problem::at(pb.rays[i], x, cz, sz);
        const auto k = pb.model.terms(r.a, pb.spread[i], pb.run_log[i]);
        const double wi = pb.wt[i];
        // The doorway NEIGHBOURHOOD (visibility only): the opening and half a width of wall each side, |u| < w.
        const double log_nbhd = log_sigmoid((w - std::hypot(r.a.u, pb.spread[i].tau)) / pb.spread[i].tau);
        const double ne = std::exp(log_nbhd + k.log_run);
        lv.v += wi * ne;
        lv.o += wi * ne * pb.model.responsibility(k, r.a);
        // Each observation counts for the beams this ray stands for (budget_rays): N and log r are SUMS over beams.
        view_visit(pb.model, G, r.oa, r.ea, k.sd2, pb.spread[i].se2, pb.rays[i].floor, [&](int cc, double g, bool ends)
        {
            const double mm = m[std::size_t(cc)];
            const double kappa = ends ? 1.0 - mm : mm;   // the WALL hypothesis' consistency (wall factor)
            N[std::size_t(cc)] += wi * g;
            C[std::size_t(cc)] += wi * g * kappa;
            log_r += wi * g * mm * (ends ? -lambda : lambda);
        }, pb.spread[i].sd2);
    }
    // Wall factor per side (weighted by (1 - m) * run_membership so cells past the wall run's end
    // do not count as missed wall); combined across sides by geometric mean.
    double so = 0, wo = 0, miss[2] = {0, 0}, mass[2] = {0, 0};
    for (std::size_t c = 0; c < nc; ++c)
    {
        const double cover = 1.0 - std::pow(2.0 * kClutter, N[c]);
        so += m[c] * cover; wo += m[c];
        const double consistent = N[c] > 0 ? C[c] / N[c] : 1.0;
        const double uc = G.centre(int(c));
        const int side = uc < 0.0 ? 0 : 1;
        const double wall = (1.0 - m[c]) * std::exp(log_sigmoid((uc - pb.model.u_min) / kRangeSigma)
                                                    + log_sigmoid((pb.model.u_max - uc) / kRangeSigma));
        miss[side] += wall * (vis[c] * (1.0 - cover) + cover * (1.0 - consistent));
        mass[side] += wall;
    }
    // Compute P(H_door | beams) = A / (A + 1) in log domain so pi = 0 with large log_r never yields 0/0 NaN.
    {
        const double ninf = -std::numeric_limits<double>::infinity();
        const double pi = std::clamp(pi_open, 0.0, 1.0);
        const double log_A = log_add_exp(pi > 0.0 ? std::log(pi) + log_r : ninf, pi < 1.0 ? std::log1p(-pi) : ninf);
        lv.p_door = std::exp(log_sigmoid(log_A));   // A / (A + 1)
    }
    lv.open_cover = wo > 0 ? so / wo : 0.0;
    {
        const double a = std::max(0.0, mass[0] > 0 ? 1.0 - miss[0] / mass[0] : 1.0), b = std::max(0.0, mass[1] > 0 ? 1.0 - miss[1] / mass[1] : 1.0);
        lv.wall = std::sqrt(a * b);
    }
    lv.p = lv.open_cover * lv.p_door * lv.wall;
    return lv;
}
// Camera: both jambs inside the frustum (azimuth and range), blurred by their predictive spread under P.
inline double camera_view(const CameraFrustum& cam, double w, const V3d& x, const M3d& P)
{
    if (not cam.known) return 1.0;
    const Eigen::Vector2d o = cam.origin.cast<double>(), f = cam.forward.cast<double>().normalized();
    const Eigen::Vector2d right(f.y(), -f.x());
    const Eigen::Vector2d a(std::cos(x.z()), std::sin(x.z())), da(-std::sin(x.z()), std::cos(x.z()));
    double log_p = 0.0;
    for (const double sgn : {-1.0, 1.0})
    {
        const Eigen::Vector2d J = x.head<2>() + sgn * 0.5 * w * a;
        Eigen::Matrix<double, 2, 3> Jac; Jac << 1, 0, sgn * 0.5 * w * da.x(), 0, 1, sgn * 0.5 * w * da.y();
        const Eigen::Matrix2d S = Jac * P * Jac.transpose();
        const Eigen::Vector2d q = J - o;
        const double range = std::max(q.norm(), 1e-6);
        const Eigen::Vector2d u = q / range, n(-u.y(), u.x());
        const double az = std::atan2(q.dot(right), q.dot(f));
        const double s_az = std::sqrt(kRangeSigma * kRangeSigma + n.dot(S * n)) / range;
        const double s_r  = std::sqrt(kRangeSigma * kRangeSigma + u.dot(S * u));
        log_p += log_sigmoid((double(cam.half_fov) - std::abs(az)) / s_az) + log_sigmoid((double(cam.max_range) - range) / s_r);
    }
    return std::exp(log_p);
}

// ─── Stratified Horvitz-Thompson ray budget ───────────────────────────────────────────────────────────────────
// ⚑ FLAGGED COMPUTE BUDGET (not a model level): cap rays entering F at kRayBudget via deterministic
//   water-filling across (azimuth bin × ViewGrid cell) strata, weighting each kept ray by n_s / q_s.
constexpr std::size_t kRayBudget = 400;
constexpr double      kAzBin     = 2.0 * M_PI / 180.0;
struct Budget { std::vector<std::size_t> idx; std::vector<double> wt; };
inline Budget budget_rays(const std::vector<Ray2>& rays, const std::vector<std::size_t>& candidates, const V3d& x, double w,
                          std::size_t budget = kRayBudget)
{
    Budget B;
    if (candidates.size() <= budget)
    {
        B.idx = candidates;
        B.wt.assign(candidates.size(), 1.0);
        return B;
    }
    const ViewGrid G(w);
    const double cz = std::cos(x.z()), sz = std::sin(x.z());
    std::map<std::int64_t, std::vector<std::size_t>> strata;
    for (const std::size_t i : candidates)
    {
        const Eigen::Vector2d v = rays[i].e - rays[i].o;
        const auto az = std::int64_t(std::floor((std::atan2(v.y(), v.x()) + M_PI) / kAzBin));
        const UD a = Problem::at(rays[i], x, cz, sz).a;
        const int cell = (a.d > a.d_o and std::abs(a.u) < w) ? 1 + G.of(a.u) : 0;
        strata[az * (G.n + 1) + cell].push_back(i);
    }
    std::vector<std::vector<std::size_t>*> S;
    S.reserve(strata.size());
    for (auto& [key, v] : strata)
    {
        std::ranges::stable_sort(v, [&](std::size_t p, std::size_t q)
                                 { return (rays[p].e - rays[p].o).squaredNorm() < (rays[q].e - rays[q].o).squaredNorm(); });
        S.push_back(&v);
    }
    // Water level L: the largest with Σ min(n_s, L) ≤ budget.
    auto filled = [&](std::size_t L) { std::size_t t = 0; for (const auto* v : S) t += std::min(v->size(), L); return t; };
    std::size_t lo = 0, hi = budget;
    while (lo < hi) { const std::size_t mid = (lo + hi + 1) / 2; if (filled(mid) <= budget) lo = mid; else hi = mid - 1; }
    const std::size_t L = lo;
    std::vector<std::size_t> pool;   // strata with rays left above the level
    for (std::size_t k = 0; k < S.size(); ++k) if (S[k]->size() > L) pool.push_back(k);
    const std::size_t R = std::min(budget - filled(L), pool.size());
    std::vector<std::size_t> q(S.size());
    for (std::size_t k = 0; k < S.size(); ++k) q[k] = std::min(S[k]->size(), L);
    for (std::size_t j = 0; j < R; ++j) ++q[pool[(2 * j + 1) * pool.size() / (2 * R)]];
    // Below a level of one some strata go unsampled: the sampled ones of the pool then also stand for those.
    const double ht = (L == 0 and R > 0) ? double(pool.size()) / double(R) : 1.0;
    for (std::size_t k = 0; k < S.size(); ++k)
    {
        const auto& v = *S[k];
        if (q[k] == 0) continue;
        const double wk = double(v.size()) / double(q[k]) * (L == 0 ? ht : 1.0);
        for (std::size_t j = 0; j < q[k]; ++j)
        {
            B.idx.push_back(v[(2 * j + 1) * v.size() / (2 * q[k])]);
            B.wt.push_back(wk);
        }
    }
    return B;
}

// ─── One frame's inputs, shared by the update and by door_view ─────────────────────────────────────────────────
// Mask: the spread needs two points; one point has no measured σ and claims nothing. σ_m is measured along the wall of
// the pose x0 (the spread is a property of the mask, not of the hypothesis).
inline Mask make_mask(const std::vector<Eigen::Vector3f>& mask_pts_robot, const V3d& x0)
{
    Mask mask;
    if (mask_pts_robot.size() < 2) return mask;
    for (const auto& p : mask_pts_robot) mask.pts.push_back(p.head<2>().cast<double>());
    const double c = std::cos(x0.z()), s = std::sin(x0.z());
    double mu = 0, m2 = 0;
    for (const auto& q : mask.pts) mu += c * (q.x() - x0.x()) + s * (q.y() - x0.y());
    mu /= double(mask.pts.size());
    for (const auto& q : mask.pts) { const double du = c * (q.x() - x0.x()) + s * (q.y() - x0.y()) - mu; m2 += du * du; }
    const double spread2 = m2 / double(mask.pts.size() - 1);
    mask.sigma2 = spread2 / double(std::min<std::size_t>(mask.pts.size(), kMaskNCap));
    mask.valid = mask.sigma2 > 0;   // all points at one abscissa: no spread ⇒ no measured σ
    return mask;
}
// Rays from index n_first onward originate at origin2 (e.g. Helios above-lintel returns; never floor).
inline std::vector<Ray2> make_rays(const Eigen::Vector3f& lidar_origin_robot, const std::vector<Eigen::Vector3f>& rays_robot,
                                   float floor_below = -std::numeric_limits<float>::infinity(),
                                   const Eigen::Vector3f* origin2 = nullptr, std::size_t n_first = std::numeric_limits<std::size_t>::max())
{
    std::vector<Ray2> all_rays;
    all_rays.reserve(rays_robot.size());
    for (std::size_t i = 0; i < rays_robot.size(); ++i)
    {
        const bool second = origin2 != nullptr and i >= n_first;
        const Eigen::Vector3f& oo = second ? *origin2 : lidar_origin_robot;
        const Eigen::Vector2d o = oo.head<2>().cast<double>();
        if (const Eigen::Vector2d e = rays_robot[i].head<2>().cast<double>(); (e - o).squaredNorm() > 1e-12)   // a zero-length ray has no direction
            all_rays.push_back({o, e, not second and rays_robot[i].z() < floor_below, std::uint32_t(i), double(oo.z()), double(rays_robot[i].z())});
    }
    return all_rays;
}
// The scanner's azimuth step, MEASURED from the frame (Task 8): the median gap between its distinct beam azimuths. The
// elevation layers of one azimuth share it to float rounding (the same rigid transform moved every point), so azimuths
// closer than ⚑ 1e-5 rad (ARITHMETIC: float rounding of a direction at metres of range is ~1e-7 rad) are one azimuth.
inline double azimuth_step(const std::vector<Ray2>& rays)
{
    std::vector<double> az;
    az.reserve(rays.size());
    for (const auto& r : rays) { const Eigen::Vector2d v = r.e - r.o; az.push_back(std::atan2(v.y(), v.x())); }
    std::ranges::sort(az);
    std::vector<double> gaps;
    for (std::size_t i = 1; i < az.size(); ++i)
        if (const double g = az[i] - az[i - 1]; g > 1e-5) gaps.push_back(g);
    if (gaps.empty()) return 0.0;
    std::ranges::nth_element(gaps, gaps.begin() + std::ptrdiff_t(gaps.size() / 2));
    return gaps[gaps.size() / 2];
}
// The frame's rays staged on pb at belief (x, P): this door's wall RUN decided at x (fix 2) and the RAY BUDGET.
// A ray is a CANDIDATE when it is on this door's wall run (membership above 1e-9: below it the ray adds the
// background's x-independent constant to F to within 1e-9 relative — arithmetic, not modelling) OR it observes a
// doorway cell (view_visit: a beam travelling along the opening is off the run but is how the doorway is seen from
// inside it). Every other ray contributes nothing to F or to the visibility. The candidates are then cut to the
// budget by stratified, weighted, deterministic subsampling (budget_rays). Spreads: x's predictive ones under P.
inline void stage_rays(Problem& pb, const std::vector<Ray2>& all_rays, const V3d& x, const M3d& P)
{
    const ViewGrid G(pb.model.w);
    const double cz = std::cos(x.z()), sz = std::sin(x.z());
    std::vector<std::size_t> candidates;
    std::vector<Spread> sp_all(all_rays.size());
    std::vector<double> run_all(all_rays.size(), -std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < all_rays.size(); ++i)
    {
        sp_all[i] = predictive_spread(all_rays[i], x, P);
        const auto r = Problem::at(all_rays[i], x, cz, sz);
        run_all[i] = pb.model.run_membership(r.a, sp_all[i]);
        if (run_all[i] > std::log(1e-9) or view_visit(pb.model, G, r.oa, r.ea, sp_all[i].var_d, sp_all[i].se2, all_rays[i].floor, [](int, double, bool) {}))
            candidates.push_back(i);
    }
    pb.az_step = azimuth_step(all_rays);
    const Budget bud = budget_rays(all_rays, candidates, x, pb.model.w);
    pb.rays.clear(); pb.run_log.clear(); pb.spread.clear();
    pb.rays.reserve(bud.idx.size());
    for (const std::size_t i : bud.idx) { pb.rays.push_back(all_rays[i]); pb.run_log.push_back(run_all[i]); pb.spread.push_back(sp_all[i]); }
    pb.wt = bud.wt;
    if (pb.mask != nullptr and pb.mask->valid) pb.mask_var = pb.mask->predictive_var(x, P);
}
// The same staging from an ALREADY-budgeted set and its weights (the frame record's replay, fix round 1): per ray the
// spread and run membership stage_rays computes for the rays it keeps, so the two stagings are identical.
inline void stage_given(Problem& pb, const std::vector<Ray2>& rays, const std::vector<double>& wt, double az_step, const V3d& x, const M3d& P)
{
    const double cz = std::cos(x.z()), sz = std::sin(x.z());
    pb.rays = rays; pb.wt = wt; pb.az_step = az_step;
    pb.run_log.clear(); pb.spread.clear();
    for (const auto& r : rays)
    {
        pb.spread.push_back(predictive_spread(r, x, P));
        pb.run_log.push_back(pb.model.run_membership(Problem::at(r, x, cz, sz).a, pb.spread.back()));
    }
    if (pb.mask != nullptr and pb.mask->valid) pb.mask_var = pb.mask->predictive_var(x, P);
}

// ─── THE CAMERA TERM (fix round 1): the mask SEEN AS PREDICTED, not only the jambs in the frustum ───────────────────
// p_cam = P(both jambs in the frustum) × the agreement of the mask with the predicted opening, as seen from the camera:
// the intersection-over-union of two azimuth intervals — the mask's extent (its points' mean azimuth ± √3·sd, the
// extent of a uniform spread with that sd) and the predicted jambs' azimuths. Azimuth, not depth: an open doorway's mask
// pixels lie at the far room's depth, but every one of them is seen THROUGH the opening. ★The frustum alone (Task 7)
// read ≈ 1 for any pose whose jambs fell in the zed's 110° field — a prior yawed 90°, or 1.2 m in free space in front of
// the wall — so a held or fresh mask frame published a wrong pose whatever the LiDAR said (test held_mask_wrong_poses).
inline double camera_term(const CameraFrustum& cam, double w, const V3d& x, const M3d& P, const std::vector<Eigen::Vector2d>& pts)
{
    if (pts.size() < 2) return 0.0;
    const Eigen::Vector2d o = cam.known ? Eigen::Vector2d(cam.origin.cast<double>()) : Eigen::Vector2d(Eigen::Vector2d::Zero());
    const Eigen::Vector2d f = cam.known ? Eigen::Vector2d(cam.forward.cast<double>().normalized()) : Eigen::Vector2d(0.0, 1.0);
    const Eigen::Vector2d right(f.y(), -f.x());
    auto az = [&](const Eigen::Vector2d& p) { const Eigen::Vector2d q = p - o; return std::atan2(q.dot(right), q.dot(f)); };
    double mu = 0.0, m2 = 0.0;
    for (const auto& p : pts) mu += az(p);
    mu /= double(pts.size());
    for (const auto& p : pts) { const double d = az(p) - mu; m2 += d * d; }
    const double half = std::sqrt(3.0 * m2 / double(pts.size() - 1));
    const Eigen::Vector2d a(std::cos(x.z()), std::sin(x.z()));
    const double j1 = az(x.head<2>() - 0.5 * w * a), j2 = az(x.head<2>() + 0.5 * w * a);
    const double plo = std::min(j1, j2), phi = std::max(j1, j2), mlo = mu - half, mhi = mu + half;
    const double inter = std::max(0.0, std::min(phi, mhi) - std::max(plo, mlo));
    const double uni = std::max(phi, mhi) - std::min(plo, mlo);
    return camera_view(cam, w, x, P) * (uni > 0.0 ? inter / uni : 0.0);
}
}  // namespace anchor_detail

// The budgeted rays one staging consumed (robot frame, z kept: floor returns are told by it), their Horvitz-Thompson
// weights, the frame's measured azimuth step and the PRE-budget count (fix round 1: what the frame record stores).
struct StagedRays { std::vector<Eigen::Vector3f> rays; std::vector<double> wt; std::uint32_t n_pre = 0; double az_step = 0.0; };
// The update's two stagings — at the prior (the fit) and at the posterior (door_view: what is published). record: filled
// by the update. replay: consumed INSTEAD of staging rays_robot (the record's replay; rays_robot is then ignored).
struct AnchorStaging { bool replay = false; StagedRays prior, post; };
namespace anchor_detail
{
inline StagedRays export_staged(const Problem& pb, const std::vector<Eigen::Vector3f>& src, std::size_t n_pre)
{
    StagedRays s;
    s.n_pre = std::uint32_t(n_pre); s.az_step = pb.az_step; s.wt = pb.wt;
    for (const auto& r : pb.rays) s.rays.push_back(src[r.src]);
    return s;
}
}  // namespace anchor_detail

// ─── RAY SELECTION for the update (the caller's half, kept here so it is testable) ────────────────────────────────
// A FLOOR return (z below the wall band) is kept iff its beam went THROUGH THIS OPENING: it crossed the predicted
// door line between the sensor and the endpoint, at a height inside the doorway's band [z_lo, z_hi], within the
// opening (|u| < w/2 + τ at the prior, τ the jamb blur), and it landed beyond the predicted FAR face by more than the
// prior's own depth σ. The downward bpearl dome sees an open doorway almost only this way (its through-beams end on
// the next room's floor). ★The depth clause is what keeps a mis-predicted SHUT door shut: with the prior 0.25 m in
// front of the true wall, real floor returns between the predicted line and the wall crossed the line inside the band
// and read as "through" (review, fix round 1; test shut_door_reads_shut_with_floor). Beyond the far face by more than
// the prior's depth σ, the floor is behind the wall wherever the wall can be.
inline bool keep_floor_return(const rc::interaction::RelPose& prior, float w, float t, float z_lo, float z_hi,
                              const Eigen::Vector3f& origin, const Eigen::Vector3f& p)
{
    const Eigen::Vector2f c = prior.x.head<2>();
    const Eigen::Vector2f a(std::cos(prior.x.z()), std::sin(prior.x.z())), n(-a.y(), a.x());
    const float s_o = n.dot(origin.head<2>() - c), s_p = n.dot(p.head<2>() - c);
    if (not (s_o * s_p < 0.f)) return false;                                  // never crossed the line
    const float k = s_o / (s_o - s_p);
    const float z_cross = origin.z() + k * (p.z() - origin.z());
    if (z_cross < z_lo or z_cross > z_hi) return false;                       // under the floor band / over the lintel
    const float u_cross = a.dot(origin.head<2>() + k * (p.head<2>() - origin.head<2>()) - c);
    if (std::abs(u_cross) >= 0.5f * w + float(anchor_detail::kRangeSigma)) return false;   // not through the opening
    const float sigma_depth = std::sqrt(std::max(0.f, n.dot(prior.P.topLeftCorner<2, 2>() * n)));
    return std::abs(s_p) > 0.5f * t + sigma_depth;                            // beyond the far face by > the prior's σ
}

// The update's rays from one robot-frame sweep: the wall band [z_lo, z_hi], plus the floor returns that went through
// the opening (keep_floor_return), restricted to beams whose segment passes within `reach` of the predicted opening
// (COST only: farther beams cannot cross the opening or its jambs).
inline std::vector<Eigen::Vector3f> select_anchor_rays(const rc::interaction::RelPose& prior, float w, float t,
                                                       float z_lo, float z_hi, const Eigen::Vector3f& origin,
                                                       const std::vector<Eigen::Vector3f>& sweep, float reach)
{
    std::vector<Eigen::Vector3f> out;
    const Eigen::Vector2f c = prior.x.head<2>(), o = origin.head<2>();
    for (const auto& p : sweep)
    {
        if (p.z() > z_hi) continue;
        if (p.z() < z_lo and not keep_floor_return(prior, w, t, z_lo, z_hi, origin, p)) continue;
        const Eigen::Vector2f d = p.head<2>() - o;
        const float len2 = d.squaredNorm();
        if (len2 < 1e-6f) continue;
        const float u = std::clamp((c - o).dot(d) / len2, 0.0f, 1.0f);
        if ((o + u * d - c).norm() <= reach) out.push_back(p);
    }
    return out;
}

// Held camera mask view: carries last mask frame's points via robot odometry (never anchor posterior)
// while younger than kAnchorStaleMs, recomputing camera_seen at the current pose each cycle.
struct CameraViewHold { std::vector<Eigen::Vector3f> mask; std::int64_t stamp_ms = 0; bool valid = false; };
inline void hold_mask_frame(CameraViewHold& h, const std::vector<Eigen::Vector3f>& pts, std::int64_t frame_stamp_ms)
{
    h.mask = pts; h.stamp_ms = frame_stamp_ms; h.valid = true;
}
// The robot moved by (dx, dy, dyaw) in its own frame since the last cycle: the held points move by the inverse (the same
// algebra as relative_pose.h move_mean).
inline void carry_held_mask(CameraViewHold& h, float dx, float dy, float dyaw)
{
    for (auto& p : h.mask)
    {
        const Eigen::Vector3f q = rc::interaction::move_mean(Eigen::Vector3f(p.x(), p.y(), 0.f), dx, dy, dyaw);
        p = {q.x(), q.y(), p.z()};
    }
}
// The camera term of pose `at` from robot-frame mask points (0 with fewer than two): frustum × agreement (camera_term).
inline float camera_seen(const CameraFrustum& cam, float w, const rc::interaction::RelPose& at, const std::vector<Eigen::Vector3f>& mask_pts)
{
    std::vector<Eigen::Vector2d> pts;
    for (const auto& p : mask_pts) pts.push_back(p.head<2>().cast<double>());
    return float(anchor_detail::camera_term(cam, double(w), at.x.cast<double>(), at.P.cast<double>(), pts));
}
// The held frame's camera term at `at`, while the frame is younger than window_ms; else 0.
inline float held_camera_view(const CameraViewHold& h, std::int64_t now_ms, std::int64_t window_ms, const CameraFrustum& cam, float w,
                              const rc::interaction::RelPose& at)
{
    return (h.valid and now_ms - h.stamp_ms < window_ms) ? camera_seen(cam, w, at, h.mask) : 0.f;
}
// P(door in view) from the two sensors, either of which may see it: 1 − (1 − p_lidar)(1 − p_cam).
inline float combine_view(float p_lidar, float p_cam) { return 1.f - (1.f - p_lidar) * (1.f - p_cam); }

// ─── P(door in view) OF A GIVEN POSE (fix round 4) ─────────────────────────────────────────────────────────────
// The visibility of the doorway as predicted by the belief `at` (its mean and its covariance's predictive spread), from
// one frame's rays (+ mask): the v_lidar / o_lidar / p_lidar / p_cam / p_view fields of AnchorEvidence (the rest stay
// at their defaults). update_door_anchor reports THIS function of its POSTERIOR — the pose it returns for publication
// — so the published p_view and the published pose always belong together.
inline AnchorEvidence door_view(const rc::interaction::RelPose& at, float width, float thickness, float wall_u_min, float wall_u_max,
                                const Eigen::Vector3f& lidar_origin_robot, const std::vector<Eigen::Vector3f>& rays_robot,
                                const std::vector<Eigen::Vector3f>& mask_pts_robot, const CameraFrustum& cam = {},
                                float p_open_prior = 0.5f, const LeafPrior& leaf = {},
                                float floor_below = -std::numeric_limits<float>::infinity(),
                                const StagedRays* pre = nullptr, StagedRays* staged_out = nullptr)
{
    using namespace anchor_detail;
    AnchorEvidence ev;
    const V3d x = at.x.cast<double>();
    const M3d P = at.P.cast<double>();
    const Mask mask = make_mask(mask_pts_robot, x);
    // pre: an already-staged set (the record's replay) instead of staging rays_robot here.
    const std::vector<Ray2> all_rays = make_rays(lidar_origin_robot, pre != nullptr ? pre->rays : rays_robot, floor_below);
    if (all_rays.empty() and not mask.valid) return ev;
    Problem pb{x, P.inverse(), Model(width, thickness, wall_u_min, wall_u_max)};
    pb.mask = &mask;
    pb.leaf = make_leaf_model(leaf, pb.model.w);
    if (pre != nullptr) stage_given(pb, all_rays, pre->wt, pre->az_step, x, P);
    else
    {
        stage_rays(pb, all_rays, x, P);
        if (staged_out != nullptr) *staged_out = export_staged(pb, rays_robot, rays_robot.size());
    }
    ev.az_step = float(pb.az_step);
    pb.select_leaf_configs(x, true);   // the leaf configurations this frame's beams hold at x: who hides what (Task 8)
    const LidarView lv = lidar_view(pb, x, std::clamp(double(p_open_prior), 0.0, 1.0));
    const double pc = camera_term(cam, pb.model.w, x, P, mask.pts);
    ev.v_lidar = float(lv.v);
    ev.o_lidar = float(lv.o);
    ev.p_lidar = float(lv.p);
    ev.lidar_open = float(lv.open_cover); ev.lidar_door = float(lv.p_door); ev.lidar_wall = float(lv.wall);
    ev.p_cam   = mask.valid ? float(pc) : 0.f;
    ev.p_view  = combine_view(ev.p_lidar, ev.p_cam);
    return ev;
}

// ─── Persistent systematic bias (Schmidt consider filter) ─────────────────────────────────────────────────────
// Carries systematic per-view error as latent factor L (columns 0-2: persistent mount/wall physics;
// columns 3-5: view-dependent model misfit decorrelating with motion at scale ell = width/2).
// Published covariance P = P_z + L L^T never falls below one view's systematic error.
inline constexpr int kBiasCols = 6;
using BiasFactor = Eigen::Matrix<float, 3, kBiasCols>;
struct AnchorBias { BiasFactor L = BiasFactor::Zero(); };
// Transport bias factor through odometry step (L <- J L) and decorrelate misfit columns by exp(-Δ / (w/2)).
inline void transport_bias(AnchorBias& b, const Eigen::Vector3f& x_before, float side, float adv, float dth, float width)
{
    Eigen::Matrix3f J, G;
    rc::interaction::predict_jacobians(x_before, side, adv, dth, J, G);
    const Eigen::Vector3f moved = rc::interaction::move_mean(x_before, side, adv, dth);
    const float ell = 0.5f * std::max(width, 1e-3f);
    const float rho = std::exp(-(moved.head<2>() - x_before.head<2>()).norm() / ell);
    b.L = J * b.L;
    b.L.rightCols<3>() *= rho;
}
// ⚑ FLAGGED CONSTANT — LiDAR mount yaw prior (rad), matching ImageEdge.mountYawSigma (0.0035 rad).
constexpr double kMountYawSigma = 0.0035;

// Per-view systematic bias terms in robot frame: physics C (mount xy, range-levered mount yaw, wall
// straightness) and cluster-robust score-space excess misfit J_s (clusters of half-width × depth class;
// ⚑ cluster size = half opening width is a modelling definition).
struct BiasTerms { Eigen::Matrix3d C = Eigen::Matrix3d::Zero(), Js = Eigen::Matrix3d::Zero(); };
inline BiasTerms bias_terms(const anchor_detail::Problem& pb, const Eigen::Vector3d& x, const Eigen::Matrix3d& I_L,
                            const Eigen::Vector2d& lidar_o)
{
    using namespace anchor_detail;
    BiasTerms bt;
    M3d& B = bt.C;
    B(0, 0) = B(1, 1) = kCommonSigma * kCommonSigma;
    const V3d gy(-(x.y() - lidar_o.y()), x.x() - lidar_o.x(), 1.0);
    B += kMountYawSigma * kMountYawSigma * gy * gy.transpose();
    const double run = std::max(pb.model.u_max - pb.model.u_min, 1e-9);
    B(2, 2) += 2.0 * kCommonSigma * kCommonSigma / (run * run);

    std::map<std::int64_t, V3d> cl;
    if (not pb.rays.empty() and pb.beta_lidar > 1e-12)
    {
        const auto sc = pb.ray_scores(x);
        const double cz = std::cos(x.z()), sz = std::sin(x.z()), half = 0.5 * std::max(pb.model.w, 1e-9);
        for (std::size_t i = 0; i < sc.size(); ++i)
        {
            const auto q = Problem::at(pb.rays[i], x, cz, sz);
            const auto ub = std::int64_t(std::floor(std::clamp(q.ea.x() / half, -1e6, 1e6)));   // (clamp: integer range only)
            const int dc = q.a.d < -pb.model.count_level ? 0 : (q.a.d > pb.model.count_level ? 2 : 1);
            cl.try_emplace(ub * 3 + dc, V3d::Zero()).first->second += pb.wt[i] * sc[i] / std::sqrt(pb.beta_lidar);   // ÷√β per factor: J carries 1/β
        }
    }
    if (pb.mask != nullptr and pb.mask->valid and pb.beta_cam > 1e-12)
    {
        V3d sm;
        for (int a = 0; a < 3; ++a)
        {
            V3d e = V3d::Zero(); e(a) = 1e-3;
            sm(a) = -pb.beta_cam * (Mask::neg_loglik(pb.mask->centroid_u(x + e), pb.mask_var) - Mask::neg_loglik(pb.mask->centroid_u(x - e), pb.mask_var)) / 2e-3;
        }
        cl[std::numeric_limits<std::int64_t>::max()] = sm / std::sqrt(pb.beta_cam);
    }
    const std::size_t G = cl.size();
    if (G < 2) return bt;   // one cluster: its scatter is not measurable
    V3d mean = V3d::Zero();
    for (const auto& [k, v] : cl) mean += v;
    mean /= double(G);
    M3d J = M3d::Zero();
    for (const auto& [k, v] : cl) J += (v - mean) * (v - mean).transpose();
    J *= double(G) / double(G - 1);
    Eigen::SelfAdjointEigenSolver<M3d> es(0.5 * (I_L + I_L.transpose()));
    const double lmax = es.eigenvalues().maxCoeff();
    if (not (lmax > 0.0)) return bt;
    std::vector<int> r;
    for (int q = 0; q < 3; ++q) if (es.eigenvalues()(q) > 1e-9 * lmax) r.push_back(q);
    const int nr = int(r.size());
    Eigen::MatrixXd U(3, nr);
    for (int a = 0; a < nr; ++a) U.col(a) = es.eigenvectors().col(r[std::size_t(a)]);
    const Eigen::MatrixXd M = U.transpose() * (J - I_L) * U;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> em(0.5 * (M + M.transpose()));
    bt.Js = U * em.eigenvectors() * em.eigenvalues().cwiseMax(0.0).asDiagonal() * em.eigenvectors().transpose() * U.transpose();
    return bt;
}
// Fit-vs-prior alias log-likelihood ratio: compares displacement ν = x_fit - x̄ under N(0, S)
// (true opening) vs Cauchy(0, S + Σ_L) (alias at scale width × width × pi/2). Combined with
// alias_hazard in fit_is_opening to moment-match the posterior between fit and prior.
[[nodiscard]] inline double alias_log_ratio(const Eigen::Vector3d& nu_in, const Eigen::Matrix3d& S, double width, double* d2_out = nullptr)
{
    Eigen::Vector3d nu = nu_in;
    nu.z() = std::remainder(nu.z(), 2.0 * M_PI);
    const double wl = std::max(1e-3, width);
    const Eigen::Matrix3d SL = S + Eigen::Vector3d(wl * wl, wl * wl, M_PI * M_PI / 4.0).asDiagonal().toDenseMatrix();
    const Eigen::LLT<Eigen::Matrix3d> llt(S), lltL(SL);
    if (llt.info() != Eigen::Success or lltL.info() != Eigen::Success or not nu.allFinite()) return 0.0;
    const double d2 = nu.dot(llt.solve(nu)), dL2 = nu.dot(lltL.solve(nu));
    if (d2_out != nullptr) *d2_out = d2;
    const auto logdet = [](const Eigen::LLT<Eigen::Matrix3d>& c) { double l = 0; for (int i = 0; i < 3; ++i) l += 2.0 * std::log(c.matrixL()(i, i)); return l; };
    const double k = 3.0, v = 1.0;   // ⚑ Cauchy (ν = 1): "no scale" (kAnchorLostDof's convention)
    const double l_right = -0.5 * d2 - 0.5 * k * std::log(2.0 * M_PI) - 0.5 * logdet(llt);
    const double l_alias = std::lgamma(0.5 * (v + k)) - std::lgamma(0.5 * v) - 0.5 * k * std::log(v * M_PI) - 0.5 * logdet(lltL)
                         - 0.5 * (v + k) * std::log1p(dL2 / v);
    return l_alias - l_right;
}
// The probability that an update from this prior can be captured by an alias: the prior's mass outside its own basin,
// 1 − Π_axes P(|z| < ½ a_i / σ_i), σ the prior's marginal σ in anchor axes and a the alias scale above; ⚑ the basin = half
// that scale (a definition).
[[nodiscard]] inline double alias_hazard(const Eigen::Matrix3f& P, float yaw, float width)
{
    Eigen::Matrix3f R = Eigen::Matrix3f::Identity();
    R.topLeftCorner<2, 2>() << std::cos(yaw), std::sin(yaw), -std::sin(yaw), std::cos(yaw);
    const Eigen::Matrix3f Pa = R * P * R.transpose();   // robot → anchor axes
    const double wl = std::max(1e-3, double(width));
    const double half[3] = {0.5 * wl, 0.5 * wl, 0.5 * M_PI_2};
    double inside = 1.0;
    for (int i = 0; i < 3; ++i)
    {
        const double sd = std::sqrt(std::max(0.0, double(Pa(i, i))));
        inside *= sd > 0.0 ? std::erf(half[i] / (sd * M_SQRT2)) : 1.0;
    }
    return std::clamp(1.0 - inside, 0.0, 1.0);
}

// P(the update's fit is the opening) given its prior: σ(−(logit h + alias_log_ratio)), h the prior's capture hazard and the
// ratio scored on the fit's displacement under S = P̄ + P_fit (the block in update_door_anchor). `llr_out`: the alias log-ratio.
[[nodiscard]] inline double fit_is_opening(const rc::interaction::RelPose& prior, const rc::interaction::RelPose& fit, float width,
                                           double* llr_out = nullptr)
{
    const double h = alias_hazard(prior.P, prior.x.z(), width);
    const double llr = alias_log_ratio((fit.x - prior.x).cast<double>(), (prior.P + fit.P).cast<double>(), double(width));
    if (llr_out != nullptr) *llr_out = llr;
    if (not (h > 0.0)) return 1.0;
    const double lo = std::log(h) - std::log1p(-h) + llr;   // log-odds of "an alias"
    return std::isfinite(lo) ? 1.0 / (1.0 + std::exp(lo)) : (lo > 0 ? 0.0 : 1.0);
}

inline Eigen::Matrix3d sym_sqrt(const Eigen::Matrix3d& A)
{
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> e(0.5 * (A + A.transpose()));
    return e.eigenvectors() * e.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() * e.eigenvectors().transpose();
}

// One free-energy minimisation: prior = the predicted RelPose; likelihood = rays (+ mask). Levenberg-Marquardt on
// (x, y, yaw) against the predictive spread (two stages); Laplace at the sensor's σ; the frame's systematic error
// carried as a PERSISTENT bias (Task 10, AnchorBias above): `bias` in/out, nullptr = a single frame (L = 0 before it).
// wall_u_min/max: the door's wall run along the wall in ANCHOR coordinates (fix 2); `cam`: the zed frustum in the
// robot frame for the camera's visibility (fix 1; default unknown = the mask is not tempered by geometry);
// p_open_prior: the door's own P(open) (door_concept's leaf-angle belief), the structure the visibility check
// predicts in the opening (0.5 = unknown: a leaf and a gap are equally expected there).
inline std::pair<rc::interaction::RelPose, AnchorEvidence>
update_door_anchor(const rc::interaction::RelPose& prior, float width, float thickness, float wall_u_min, float wall_u_max,
                   const Eigen::Vector3f& lidar_origin_robot, const std::vector<Eigen::Vector3f>& rays_robot,
                   const std::vector<Eigen::Vector3f>& mask_pts_robot, const CameraFrustum& cam = {},
                   float p_open_prior = 0.5f, const LeafPrior& leaf = {},
                   float floor_below = -std::numeric_limits<float>::infinity(), AnchorStaging* staging = nullptr,
                   AnchorBias* bias = nullptr,
                   // Optional Helios above-lintel returns (robot frame), sensor origin, and lintel height.
                   const Eigen::Vector3f& helios_origin_robot = Eigen::Vector3f::Zero(),
                   const std::vector<Eigen::Vector3f>& helios_rays_robot = {},
                   float lintel = std::numeric_limits<float>::infinity())
{
    using namespace anchor_detail;
    // The bpearl's rays, then the Helios ones (src indices continue, so the frame record's mapping holds; ⚠ the record keeps
    // ONE origin, so a replay casts the Helios rays from the bpearl's — approximate for those frames).
    const bool use_helios = not helios_rays_robot.empty() and std::isfinite(lintel);
    std::vector<Eigen::Vector3f> rays_both;
    if (use_helios)
    {
        rays_both.reserve(rays_robot.size() + helios_rays_robot.size());
        rays_both = rays_robot;
        rays_both.insert(rays_both.end(), helios_rays_robot.begin(), helios_rays_robot.end());
    }
    const std::vector<Eigen::Vector3f>& rays_in = use_helios ? rays_both : rays_robot;
    AnchorEvidence ev;
    // Task 10: the data-space prior P_z = P − L Lᵀ. When the carried factor no longer fits under P (the caller re-set
    // or fused the belief without it), the bookkeeping restarts: L = 0, P is the data-space belief.
    Eigen::Matrix<double, 3, kBiasCols> L0 = Eigen::Matrix<double, 3, kBiasCols>::Zero();
    M3d Pz0 = prior.P.cast<double>();
    if (bias != nullptr)
    {
        L0 = bias->L.cast<double>();
        const M3d t = Pz0 - L0 * L0.transpose();
        if (Eigen::LLT<M3d>(0.5 * (t + t.transpose())).info() == Eigen::Success) Pz0 = 0.5 * (t + t.transpose());
        else L0.setZero();
    }

    const Mask mask = make_mask(mask_pts_robot, prior.x.cast<double>());

    // Fit runs under the full prior P (including bias) so jambs shifted by persistent bias stay
    // within predictive reach; P_z enters only the Schmidt gain below.
    Problem pb{prior.x.cast<double>(), prior.P.cast<double>().inverse(), Model(width, thickness, wall_u_min, wall_u_max)};
    pb.mask = &mask;
    pb.leaf = make_leaf_model(leaf, pb.model.w);
    // Replay (staging->replay): the record's prior-staged set stands for the frame (the counts below then see only it).
    const bool replay = staging != nullptr and staging->replay;
    const std::vector<Ray2> all_rays = make_rays(lidar_origin_robot, replay ? staging->prior.rays : rays_in, floor_below,
                                                 use_helios and not replay ? &helios_origin_robot : nullptr, rays_robot.size());
    if (std::isfinite(lintel)) pb.model.lintel = double(lintel);

    if (all_rays.empty() and not mask.valid)
        return {prior, ev};   // nothing measured: the prior IS the posterior, bit for bit

    V3d x = pb.xbar;
    M3d P = prior.P.cast<double>();
    // ─── THIS DOOR'S WALL RUN, decided at the prior (fix 2), and the RAY BUDGET (fix round 4): stage_rays ───────────
    if (replay) stage_given(pb, all_rays, staging->prior.wt, staging->prior.az_step, x, P);
    else
    {
        stage_rays(pb, all_rays, x, P);
        if (staging != nullptr) staging->prior = export_staged(pb, rays_in, rays_in.size());
    }
    ev.n_budget = int(pb.rays.size());
    ev.az_step = float(pb.az_step);
    pb.select_leaf_configs(x, true);
    // ─── VISIBILITY at the prior: how much of this frame's evidence is about THIS doorway (fix 1) — it TEMPERS the
    //     evidence. What is PUBLISHED (ev.p_view) is re-evaluated at the posterior below (fix round 4).
    {
        const LidarView lv = lidar_view(pb, x, std::clamp(double(p_open_prior), 0.0, 1.0));
        pb.beta_lidar = lv.p;
        pb.beta_cam   = camera_view(cam, pb.model.w, x, P);
    }
    M3d H = pb.Pinv;
    V3d g;
    // Two predictive-spread stages (prior P, then stage-1 Laplace P) followed by a third LM stage
    // at sensor σ alone (eliminates widened-objective lateral wander on shut walls before Laplace).
    for (int stage = 0; stage < 3; ++stage)
    {
        if (stage > 0)   // stage 0: staged above, at the prior
        {
            pb.linearise(x, stage < 2 ? P : M3d::Zero());
            pb.select_leaf_configs(x, false);
        }
        // LM in prior metric (damping mu * P̄^-1), accepted on gain ratio rho (Nielsen update).
        double mu = 1e-2, nu = 2.0;
        bool fresh = false;   // g, H were computed at the current x under the current spreads
        for (int it = 0; it < kMaxIter; ++it)
        {
            double f0 = 0;
            pb.derivatives(x, g, H, &f0);
            fresh = true;
            const M3d Hp = pb.Pinv + psd_information(H, pb.Pinv);   // positive definite by construction
            // Converged when even the undamped Newton step promises less than kFTol (fix round 4: a stage used to end
            // by failing up to 30 damped trials, ~30 F evaluations each, a quarter of the update's cost).
            {
                const V3d step = -Hp.llt().solve(g);
                if (-(g.dot(step) + 0.5 * step.dot(Hp * step)) < kFTol) break;
            }
            bool moved = false;
            for (int k = 0; k < 30 and not moved; ++k)
            {
                const V3d step = -(Hp + mu * pb.Pinv).llt().solve(g);
                const double predicted = -(g.dot(step) + 0.5 * step.dot(Hp * step));
                const double actual    = f0 - pb.F(x + step);
                if (predicted > 0 and actual > 0)
                {
                    const double rho = actual / predicted;
                    x += step;
                    mu *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                    nu = 2.0;
                    moved = true;
                    fresh = false;
                }
                else { mu *= nu; nu *= 2.0; }
            }
            x.z() = std::remainder(x.z(), 2.0 * M_PI);
            if (not moved) break;   // no step decreases F: at this stage's optimum (to the optimiser's resolution)
        }
        if (not fresh) pb.derivatives(x, g, H);
        P = (pb.Pinv + psd_information(H, pb.Pinv)).llt().solve(M3d::Identity());
    }
    // ─── Laplace at the measurement model's own σ, with the frame's common mode marginalised ─────────────────
    // H = P̄⁻¹ + I_L (I_L = the data's curvature, PSD part). The rays share one LiDAR extrinsic and one wall, so their
    // lateral/depth evidence carries a common offset b ~ N(0, C), C = σ_c² on (x, y): the data then inform the
    // anchor through I_eff = (I_L⁻¹ + C)⁻¹ = (I + I_L C)⁻¹ I_L (Woodbury: no inverse of I_L, which is singular
    // along a shut wall). Without it a frame of ~900 rays claimed a 2 mm depth σ. The mean is the same Gaussian
    // algebra: x = x̄ + P_post (I + I_L C)⁻¹ I_L (x_L − x̄), with I_L (x_L − x̄) = H (x − x̄) − g (one Newton step
    // on the true F, which also absorbs the iteration's residual gradient).
    pb.linearise(x, M3d::Zero());
    pb.select_leaf_configs(x, false);
    pb.derivatives(x, g, H);
    V3d dx = x - pb.xbar;
    dx.z() = std::remainder(dx.z(), 2.0 * M_PI);
    const M3d I_L = psd_information(H, pb.Pinv);
    H = pb.Pinv + I_L;
    if (pb.F(x + H.llt().solve(-g)) > pb.F(x))
        g.setZero();   // the true-F Newton step would not descend: x already is its optimum to our resolution
    // ─── Task 10: the PERSISTENT bias, and the covariance that is published ───────────────────────────────────────
    // The beams' own noise is what I_L describes, and it is independent from frame to frame: it accumulates in the
    // data-space belief (P_z). What does NOT average out is the frame's SYSTEMATIC error b — the LiDAR's extrinsic, the
    // wall's departure from a plane, and the structure this model does not describe (casings, a swung leaf off its
    // believed hinge) — because the next frame, 0.1 s later, sees the same wall through the same mount (see
    // AnchorBias). Its factor Γ is this view's (bias_terms); the posterior's sensitivity to the latent is L, updated with
    // the Schmidt gain K (see AnchorBias):  L ← (I − K) L + K Γ,  P_z ← (I − K) P_z (I − K)ᵀ + K I_L⁻¹ Kᵀ,  P = P_z + L Lᵀ.
    // Everything is formed in I_L's range, so no I_L⁻¹ appears. The mean: x̄ + K ν (b has zero mean).
    rc::interaction::RelPose post = prior;
    rc::interaction::RelPose post_z = prior;   // the data-space belief: what the beams predict the rays from
    using M3L = Eigen::Matrix<double, 3, kBiasCols>;
    M3L L_new = L0;
    {
        const M3d& Pz = Pz0;
        const BiasTerms bt = bias_terms(pb, x, I_L, lidar_origin_robot.head<2>().cast<double>());
        const M3d Ch = sym_sqrt(bt.C), Jh = sym_sqrt(bt.Js);
        Eigen::SelfAdjointEigenSolver<M3d> es(0.5 * (I_L + I_L.transpose()));
        const double lmax = es.eigenvalues().maxCoeff();
        std::vector<int> rr;
        for (int q = 0; q < 3; ++q) if (lmax > 0.0 and es.eigenvalues()(q) > 1e-9 * lmax) rr.push_back(q);
        const int nr = int(rr.size());
        M3d K = M3d::Zero(), KIp = M3d::Zero();   // the gain and K I_L⁺
        V3d Kv = V3d::Zero();
        M3L KG = M3L::Zero();
        if (nr > 0)
        {
            Eigen::MatrixXd U(3, nr);
            Eigen::VectorXd lam(nr);
            for (int a2 = 0; a2 < nr; ++a2) { U.col(a2) = es.eigenvectors().col(rr[std::size_t(a2)]); lam(a2) = es.eigenvalues()(rr[std::size_t(a2)]); }
            M3L GI;                                         // I_L Γ = [I_L C^{1/2}, J_s^{1/2}]
            GI.setZero();
            GI.leftCols<3>() = I_L * Ch;
            GI.rightCols<3>() = Jh;
            const M3L DI = GI - I_L * L0;                   // I_L (Γ − L)
            const Eigen::MatrixXd Nt = U.transpose() * (I_L * Pz * I_L + DI * DI.transpose()) * U;
            const Eigen::MatrixXd Q = (Nt + Eigen::MatrixXd(lam.asDiagonal())).llt().solve(Eigen::MatrixXd::Identity(nr, nr));
            const M3d T = Pz * I_L - L0 * DI.transpose();   // (P_z − L (Γ − L)ᵀ) I_L
            KIp = T * U * Q * U.transpose();
            K = KIp * I_L;
            Kv = KIp * (H * dx - g);                        // K ν, from I_L ν = H (x − x̄) − g (one Newton step on the true F)
            KG.leftCols<3>() = K * Ch;
            KG.rightCols<3>() = KIp * Jh;                   // K I_L⁺ J_s^{1/2}: Jh lies in I_L's range
        }
        const M3d IK = M3d::Identity() - K;
        const M3d Pz_new = IK * Pz * IK.transpose() + KIp * I_L * KIp.transpose();
        L_new = IK * L0 + KG;
        ev.info = I_L.cast<float>(); ev.misfit = bt.Js.cast<float>(); ev.gain = K.cast<float>(); ev.info_innov = (H * dx - g).cast<float>();
        V3d xp = pb.xbar + Kv;
        xp.z() = std::remainder(xp.z(), 2.0 * M_PI);
        post.x = xp.cast<float>();
        post_z.x = post.x;
        post_z.P = (0.5 * (Pz_new + Pz_new.transpose())).cast<float>();
        const M3d Pp = Pz_new + L_new * L_new.transpose();
        post.P = (0.5 * (Pp + Pp.transpose())).cast<float>();
        ev.sig_bias_yaw = float(std::sqrt(std::max(0.0, (L_new * L_new.transpose())(2, 2))));
    }
    if (bias != nullptr) bias->L = L_new.cast<float>();
    // ⚠ Non-finite guard: a non-finite posterior leaves the prior untouched and reports nothing in view
    // (propagating a NaN through odometry prediction would keep the anchor NaN permanently).
    if (not post.x.allFinite() or not post.P.allFinite() or not L_new.allFinite())
    {
        if (bias != nullptr) bias->L = L0.cast<float>();
        return {prior, AnchorEvidence{}};
    }
    // Alias check (fit_is_opening): moment-match posterior between fit and prior by P(fit is opening).
    {
        double llr = 0.0;
        const double a = fit_is_opening(prior, post, width, &llr);
        ev.fit_llr = float(llr);
        ev.p_fit = float(a);
        if (a < 1.0)
        {
            // The mixture (1 − a)·prior + a·fit, moment-matched (yaw wrapped about the fit), and the bias factor's convex
            // combination (P − L Lᵀ ⪰ 0 is kept: L Lᵀ is convex in L).
            const V3d xf = post.x.cast<double>(), x0 = prior.x.cast<double>();
            V3d dd = x0 - xf;
            dd.z() = std::remainder(dd.z(), 2.0 * M_PI);
            const V3d xm = xf + (1.0 - a) * dd;
            const V3d ef = xf - xm, e0 = (xf + dd) - xm;
            const M3d Pm = a * (post.P.cast<double>() + ef * ef.transpose()) + (1.0 - a) * (prior.P.cast<double>() + e0 * e0.transpose());
            post.x = xm.cast<float>();
            post.x.z() = float(std::remainder(double(post.x.z()), 2.0 * M_PI));
            post.P = (0.5 * (Pm + Pm.transpose())).cast<float>();
            L_new = a * L_new + (1.0 - a) * L0;
            if (bias != nullptr) bias->L = L_new.cast<float>();
        }
    }
    x = post.x.cast<double>();

    // Re-evaluate P(door in view) at the POSTERIOR so published visibility matches the published pose.
    {
        const AnchorEvidence vw = door_view(post, width, thickness, wall_u_min, wall_u_max, lidar_origin_robot, rays_robot,
                                            mask_pts_robot, cam, p_open_prior, leaf, floor_below,
                                            replay ? &staging->post : nullptr,
                                            (staging != nullptr and not replay) ? &staging->post : nullptr);
        ev.v_lidar = vw.v_lidar; ev.o_lidar = vw.o_lidar; ev.p_lidar = vw.p_lidar; ev.p_cam = vw.p_cam; ev.p_view = vw.p_view;
        ev.lidar_open = vw.lidar_open; ev.lidar_door = vw.lidar_door; ev.lidar_wall = vw.lidar_wall;
    }

    // ─── Evidence at the posterior mean (COUNTING ONLY — see the header) ─────────────────────────────────────
    for (const auto& r : all_rays)
    {
        const UD a = to_anchor(r, x);
        if (a.d < -pb.model.short_level) { ++ev.n_short; continue; }   // ended in front of the near face
        if (std::abs(a.u) >= 0.5 * pb.model.w) continue;               // crosses outside the span
        if (a.d > pb.model.count_level) ++ev.n_through;
        else ++ev.n_blocked;                                            // |d| ≤ 3σ + t/2
    }
    // Tempered like the pose evidence: a door out of view says nothing about whether it is open.
    ev.p_open = float((pb.beta_lidar * ev.n_through + 1.0) / (pb.beta_lidar * (ev.n_through + ev.n_blocked) + 2.0));
    if (mask.valid)
    {
        const double r = mask.centroid_u(x);
        ev.camera_nis = float(r * r / mask.sigma2);
    }
    // The leaf posterior at the final pose (select_leaf_configs ran there, above), in the prior's terms (see AnchorEvidence).
    if (not pb.leaf.cfgs.empty() and not pb.leaf.active.empty())
    {
        std::array<double, 4> wb{0, 0, 0, 0};
        double w_none = 0.0;
        for (std::size_t q = 0; q < pb.leaf.active.size(); ++q)
        {
            const int c = pb.leaf.active[q];
            if (c < 0) w_none += pb.leaf.active_w[q];
            else wb[std::size_t(pb.leaf.cfgs[std::size_t(c)].block)] += pb.leaf.active_w[q];
        }
        const double w_leaf = wb[0] + wb[1] + wb[2] + wb[3];
        if (w_leaf > 0.0)
        {
            // Read phi in block 0 (door_concept's stated hinge × swing belief) when populated, falling
            // back to the frame's MAP block only if block 0 has zero weight.
            const int map = wb[0] > 0.0 ? 0 : int(std::ranges::max_element(wb) - wb.begin());
            double m = 0.0, m2 = 0.0, z = 0.0;
            for (std::size_t q = 0; q < pb.leaf.active.size(); ++q)
                if (const int c = pb.leaf.active[q]; c >= 0 and pb.leaf.cfgs[std::size_t(c)].block == map)
                {
                    const double w = pb.leaf.active_w[q], ph = pb.leaf.cfgs[std::size_t(c)].phi;
                    m += w * ph; m2 += w * ph * ph; z += w;
                }
            m /= z;
            ev.leaf_post      = true;
            ev.leaf_p_hinge   = float((wb[0] + wb[1]) / w_leaf);
            ev.leaf_p_swing   = float((wb[0] + wb[2]) / w_leaf);
            ev.leaf_phi       = float(m);
            ev.leaf_phi_sigma = float(std::sqrt(std::max(0.0, m2 / z - m * m)));
            ev.leaf_p_none    = float(w_none);
        }
    }
    return {post, ev};
}

}  // namespace rc::door
