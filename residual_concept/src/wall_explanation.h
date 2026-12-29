#pragma once
// How probable it is that a point near a wall IS the wall (spec 2026-12-29-wall-explanation-design.md). The wall competes with "something else,
// anywhere in the room", as the floor competes with an obstacle:
//     p_wall(d) = pi N(d; 0, s2) / (pi N(d; 0, s2) + (1 - pi) u)
// d: distance to the nearest edge of the room's outline. u = perimeter / area: the density, near a wall, of the distance of a point placed
// uniformly in the room. s2: the edge's own variance at that spot, the robot's pose, and the sensor's, which the caller gives. No distance is
// set anywhere; the reach follows from the variances. Pure (std + Eigen): tests/test_wall_explanation.cpp.
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

namespace rc
{
struct WallModel
{
    std::vector<Eigen::Vector2f> outline;        // the room's polygon, room frame (m)
    std::vector<float>           edge_cov;       // delimiting_polygon_cov: per edge i -> i+1 (var_off, cov_off_phi, var_phi) about its midpoint
    Eigen::Vector2f              robot = Eigen::Vector2f::Zero();
    float                        var_pos = 0.0f, var_theta = 0.0f;   // the robot's pose in the room (m^2, rad^2)
    float                        prior = 0.5f;   // pi: no preference between the wall and something else

    /// Without the outline's covariance the wall would look perfectly known, hence sharp: the caller then keeps its old rule.
    [[nodiscard]] bool usable() const { return outline.size() >= 3 and edge_cov.size() == 3 * outline.size() and density() > 0.0f; }

    /// Perimeter over area (1/m).
    [[nodiscard]] float density() const
    {
        float area2 = 0.0f, per = 0.0f;
        for (std::size_t i = 0; i < outline.size(); ++i)
        {
            const auto &a = outline[i], &b = outline[(i + 1) % outline.size()];
            area2 += a.x() * b.y() - b.x() * a.y();
            per += (b - a).norm();
        }
        return std::abs(area2) > 0.0f ? 2.0f * per / std::abs(area2) : 0.0f;
    }

    struct At { float d = std::numeric_limits<float>::infinity(), var = 0.0f; };   // distance to the nearest edge, and its variance without the sensor's
    [[nodiscard]] At at(const Eigen::Vector2f& p) const
    {
        At best;
        for (std::size_t i = 0; i < outline.size(); ++i)
        {
            const Eigen::Vector2f a = outline[i], ab = outline[(i + 1) % outline.size()] - a;
            const float len = ab.norm();
            if (not (len > 0.0f)) continue;
            const float along = std::clamp((p - a).dot(ab) / len, 0.0f, len);
            const float d = (p - a - ab * (along / len)).norm();
            if (d >= best.d) continue;
            const float t = along - 0.5f * len;
            best = {d, edge_cov[3 * i] + 2.0f * t * edge_cov[3 * i + 1] + t * t * edge_cov[3 * i + 2]};
        }
        best.var = std::max(0.0f, best.var) + var_pos + (p - robot).squaredNorm() * var_theta;
        return best;
    }

    /// For a point INSIDE the outline (one outside is the wall's or another room's: the caller explains it).
    [[nodiscard]] float probability(const Eigen::Vector2f& p, float var_sensor) const
    {
        const At w = at(p);
        const float var = w.var + var_sensor;
        if (not (var > 0.0f)) return w.d > 0.0f ? 0.0f : 1.0f;
        const float wall = prior * std::exp(-0.5f * w.d * w.d / var) / std::sqrt(2.0f * std::numbers::pi_v<float> * var);
        return wall / (wall + (1.0f - prior) * density());
    }
};
}   // namespace rc
