/*
 * object_approach_geometry.h — where to stand to approach an object, and from which sides. SHARED, PURE (Eigen only).
 * Tested in tests/test_object_approach_geometry.cpp. Plan: docs/superpowers/plans/2026-10-18-object-approach-affordance.md.
 *
 * ONE STANDOFF RULE FOR EVERY OBJECT. For an approach direction d (unit, from the object's centre outwards):
 *
 *     D(d) = h(d) + clearance + k·σ(d)
 *
 *   · h(d): the footprint box's SUPPORT FUNCTION, the exact centre-to-edge distance along d. The half diagonal (what
 *     chat used) is right only towards a corner and stands too far off every face.
 *   · clearance: half the robot body diagonal (0.46 × 0.65 m → 0.398 m). The approach ends with a facing rotation in
 *     place (an ORIENT contract since 2026-11-11 — as a REACH the controller arrived on position alone and never
 *     turned: commit 2f27fe12 made Reach purely positional), so the standpoint must leave the body's swept circle free.
 *   · min_standoff_m (2026-11-11, owner: "it should stop a little further back and face the chair"): the producer's
 *     own SENSING distance — chair_concept passes where its detector's P(detect) peaks (the pinhole inversion of its
 *     best fill, ChairFitter::best_view_distance). D = max(the clearance rule, it): two physical requirements, the
 *     body must be able to turn AND the object must be seen; 0 = clearance only (every other caller, unchanged). NOTHING ELSE IS ADDED: the controller's ComfortStandoff is an MPPI comfort cost,
 *     and stacking it is the 0.95 m mistake controller_types.h records. A person's clearance is social instead.
 *   · σ(d): the object's position spread along d plus the robot's own; k = 2 (~95 %), the figure residual_concept
 *     (PublishExtentSigmaK) and the controller's σ-padding use.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "../nbv/viewpoint_score.h"   // rc::nbv::is_reachable — the ONE "can the robot BE there" predicate

namespace rc::pragmatic::approach
{

using Vec2 = Eigen::Vector2f;

/// The footprint box (half sizes along the object's own x, y; rotated by yaw) measured from its centre along `dir`.
[[nodiscard]] inline float support(const Vec2& half_extent, float yaw, const Vec2& dir)
{
    const float phi = std::atan2(dir.y(), dir.x()) - yaw;
    return half_extent.x() * std::abs(std::cos(phi)) + half_extent.y() * std::abs(std::sin(phi));
}

/// σ along `dir`: the object's position covariance projected on it, plus the robot's own position σ.
[[nodiscard]] inline float sigma_along(const Eigen::Matrix2f& obj_cov, const Vec2& dir, float robot_sigma_m)
{
    const float v = dir.dot(obj_cov * dir) + robot_sigma_m * robot_sigma_m;
    return std::sqrt(std::max(0.0f, v));
}

struct StandCfg
{
    float clearance_m = 0.398f;   ///< half the robot body diagonal (see the header); a person's social distance
    float sigma_k     = 2.0f;
    float min_standoff_m = 0.0f;  ///< the producer's sensing distance (centre to centre); 0 = the clearance rule alone
};

struct Pose
{
    float x = 0.0f, y = 0.0f, yaw = 0.0f;
};

/// Where to stand to approach the object from `dir`, facing its centre.
[[nodiscard]] inline Pose standpoint(const Vec2& centre, float yaw, const Vec2& half_extent, const Vec2& dir,
                                     const Eigen::Matrix2f& obj_cov, float robot_sigma_m, const StandCfg& cfg)
{
    const Vec2  d = dir.normalized();
    // ★PRE-EXISTING SWITCH (chair, 2026-11-11), not new in AP1: max() of two physical requirements, the body must be able to
    // turn (clearance rule) AND the producer must see the object (min_standoff_m, its pinhole best-view distance). Whichever
    // is farther binds; a smooth blend would stand off a distance neither requirement asks for. 0 = clearance only.
    const float D = std::max(cfg.min_standoff_m,
                             support(half_extent, yaw, d) + cfg.clearance_m + cfg.sigma_k * sigma_along(obj_cov, d, robot_sigma_m));
    const Vec2  s = centre + D * d;
    return {s.x(), s.y(), std::atan2(-d.y(), -d.x())};
}

/// One side an object can be approached from: its name and its outward direction (room frame).
struct Dir
{
    std::string kind;
    Vec2        dir;
};

/// A fronted object's four sides. Left and right are the OBJECT's own: a chair's left as one sits in it.
[[nodiscard]] inline std::vector<Dir> fronted_sides(float front_yaw)
{
    constexpr float q = std::numbers::pi_v<float> / 2;
    const auto at = [](float a) { return Vec2{std::cos(a), std::sin(a)}; };
    return {{"front", at(front_yaw)}, {"left", at(front_yaw + q)}, {"back", at(front_yaw + 2 * q)},
            {"right", at(front_yaw - q)}};
}

/// P(side k is the object's true front) for the four sides of fronted_sides() (front, left, back, right), when the front's
/// yaw is known only as N(estimate, yaw_sigma²): the Gaussian error ε is integrated over each side's 90° sector
/// [k·π/2 − π/4, k·π/2 + π/4], wrapped on the circle (the images n·2π carry the tails past ±π). They sum to 1. A tight yaw
/// puts all the mass on side 0; a flat one (or a non-finite σ: no information) gives ¼ each — one continuous function of σ,
/// not a "front known / unknown" switch (σ = 0 divides to ±inf, and erfc(±inf) is exactly 0 / 2, so no floor is needed).
[[nodiscard]] inline std::array<float, 4> front_probabilities(float yaw_sigma)
{
    constexpr float q = std::numbers::pi_v<float> / 2;
    if (not std::isfinite(yaw_sigma)) return {0.25f, 0.25f, 0.25f, 0.25f};
    const auto cdf = [&](float x) { return 0.5f * std::erfc(-x / (yaw_sigma * std::numbers::sqrt2_v<float>)); };
    // images out to 5σ of the wrapped Gaussian (numerical truncation, not a model constant), renormalised over what was summed
    const int images = std::min(64, static_cast<int>(std::ceil(5.0f * yaw_sigma / (2.0f * std::numbers::pi_v<float>))) + 1);
    std::array<float, 4> p{};
    for (int k = 0; k < 4; ++k)
        for (int n = -images; n <= images; ++n)
        {
            const float c = static_cast<float>(k) * q + 2.0f * std::numbers::pi_v<float> * static_cast<float>(n);
            p[static_cast<std::size_t>(k)] += cdf(c + q / 2) - cdf(c - q / 2);
        }
    const float total = p[0] + p[1] + p[2] + p[3];
    for (auto& v : p) v /= total;
    return p;
}

/// A frontless object's four box faces, each named by the room axis its outward normal is nearest (xp, yp, xn, yn).
/// A table's fitted yaw has a 180° symmetry, so names from its own axes would swap on a refit; room-axis names do
/// not. Near 45° a face would be renamed on noise, so a name is kept until the yaw is past 45° by 2σ of itself.
class FaceFrame
{
public:
    std::vector<Dir> update(float yaw, float yaw_sigma)
    {
        constexpr float q = std::numbers::pi_v<float> / 2;
        const int best = static_cast<int>(std::lround(yaw / q));
        if (not branch_set_)
        {
            branch_     = best;
            branch_set_ = true;
        }
        else if (std::abs(wrap(yaw - static_cast<float>(branch_) * q)) > q / 2 + 2.0f * yaw_sigma)
            branch_ = best;
        static constexpr std::array<const char*, 4> names{"xp", "yp", "xn", "yn"};
        std::vector<Dir> out;
        for (int a = 0; a < 4; ++a)
        {
            // axis a takes the face normal yaw + (a − branch)·π/2: the box's true normal, not the room axis
            const float n = yaw + static_cast<float>(a - branch_) * q;
            out.push_back({names[static_cast<std::size_t>(a)], Vec2{std::cos(n), std::sin(n)}});
        }
        return out;
    }

private:
    static float wrap(float a) { return std::remainder(a, 2.0f * std::numbers::pi_v<float>); }
    int  branch_     = 0;
    bool branch_set_ = false;
};

/// The side whose direction points most towards the robot: a frontless object's default side.
[[nodiscard]] inline const Dir& facing(const std::vector<Dir>& sides, const Vec2& centre, const Vec2& robot)
{
    const Vec2 to_robot = robot - centre;
    std::size_t best = 0;
    for (std::size_t i = 1; i < sides.size(); ++i)
        if (sides[i].dir.dot(to_robot) > sides[best].dir.dot(to_robot)) best = i;
    return sides[best];
}

/// A side's precondition: its standpoint inside the room polygon and at least `margin_m` from every wall, so the
/// body can turn there.
[[nodiscard]] inline bool fits_in_room(const Vec2& p, const std::vector<Vec2>& polygon, float margin_m)
{
    if (polygon.size() < 3) return false;   // is_reachable imposes nothing on an absent room; an OFFER needs one
    return rc::nbv::is_reachable(p, polygon, margin_m);
}

/// P(d ≤ R) for a distance known to ±σ (normal CDF), as door_pragmatics.h's prob_within.
[[nodiscard]] inline float prob_within(float d, float R, float sigma)
{
    const float s = std::max(sigma, 1e-3f);
    return 0.5f * std::erfc(-(R - d) / (s * std::numbers::sqrt2_v<float>));
}

/// The offer's value falls as the robot arrives: arriving is what satisfies an approach, so an approach the robot
/// already stands at is worth nothing (the door's ping-pong lesson). `arrival_m` is the controller's goal threshold.
[[nodiscard]] inline float arrival_value(float value, float dist_m, float arrival_m, float sigma_m)
{
    return value * (1.0f - prob_within(dist_m, arrival_m, sigma_m));
}

}   // namespace rc::pragmatic::approach
