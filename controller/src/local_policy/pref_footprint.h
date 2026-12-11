// pref_footprint.h — the world-frame footprint of an object a motion preference is about (clearance / slow_near).
// The pure preference header (common/preferences/motion_preferences.h) takes DISTANCES only; the controller owns this
// geometry: an oriented rectangle from the object node's RT pose and its width_m / depth_m. Eigen + std only.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "../../../common/preferences/motion_preferences.h"

namespace rc::policy
{
// Oriented rectangle: centre c (room frame), yaw (local x axis heading), half extents along local x / y.
struct PrefFootprint
{
    Eigen::Vector2f c{0.f, 0.f};
    float yaw = 0.f;
    Eigen::Vector2f half{0.f, 0.f};
    // Euclidean distance from a room-frame point to the rectangle; 0 inside it.
    float distance_to(const Eigen::Vector2f &p) const
    {
        const float cs = std::cos(yaw), sn = std::sin(yaw);
        const Eigen::Vector2f d = p - c;
        const Eigen::Vector2f l(cs * d.x() + sn * d.y(), -sn * d.x() + cs * d.y());
        return Eigen::Vector2f(std::max(0.f, std::abs(l.x()) - half.x()), std::max(0.f, std::abs(l.y()) - half.y())).norm();
    }
};
using SlowNearFootprint = std::pair<rc::pref::SlowNear, PrefFootprint>;
using ClearanceFootprint = std::pair<rc::pref::Clearance, PrefFootprint>;

// Resolve each preference's object to its footprint through `lookup` (name -> footprint, nullopt when the node or its pose is
// missing). A preference whose target is "" or whose object cannot be resolved contributes NOTHING: no cost, no crash.
using FootprintLookup = std::function<std::optional<PrefFootprint>(const std::string &)>;
inline std::vector<ClearanceFootprint> resolve_clearances(const std::vector<rc::pref::Clearance> &cl, const FootprintLookup &lookup)
{
    std::vector<ClearanceFootprint> out;
    for (const auto &c : cl)
        if (not c.object.empty())
            if (const auto fp = lookup(c.object); fp.has_value()) out.emplace_back(c, *fp);
    return out;
}
inline std::vector<SlowNearFootprint> resolve_slow_near(const std::vector<rc::pref::SlowNear> &sn, const FootprintLookup &lookup)
{
    std::vector<SlowNearFootprint> out;
    for (const auto &s : sn)
        if (not s.object.empty())
            if (const auto fp = lookup(s.object); fp.has_value()) out.emplace_back(s, *fp);
    return out;
}

// The nats-per-metre density the route and the cost-to-go pay at p: the sum of the clearance costs over every resolved object.
inline float clearance_density_at(const std::vector<ClearanceFootprint> &cl, const Eigen::Vector2f &p)
{
    float s = 0.f;
    for (const auto &[c, fp] : cl) s += rc::pref::clearance_density_nats_per_m(fp.distance_to(p), c);
    return s;
}
// The slow_near speed limit at p: the least over the resolved slow_near objects (v_machine when none).
inline float slow_near_limit_at(const std::vector<SlowNearFootprint> &sn, const Eigen::Vector2f &p, float v_machine)
{
    float v = v_machine;
    for (const auto &[s, fp] : sn) v = std::min(v, rc::pref::slow_near_speed(fp.distance_to(p), s, v_machine));
    return v;
}
}  // namespace rc::policy
