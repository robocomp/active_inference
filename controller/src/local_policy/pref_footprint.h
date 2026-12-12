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

// ★ Distances are from the robot's BODY, not its centre: "keep 1 m from the table" means the outline. body_r is the body's circumscribed radius
// (the centre-to-footprint distance less body_r, floored at 0 by geometry: the outline cannot be closer than touching).
inline float body_distance(const PrefFootprint &fp, const Eigen::Vector2f &p, float body_r)
{ return std::max(0.f, fp.distance_to(p) - body_r); }

// The nats-per-metre density the route and the cost-to-go pay at p: the sum of the clearance costs over every resolved object.
// position_sd_m: the body's expected offset from p (the route passes its curve's clear_sigma_m; the policy 0) — see
// rc::pref::clearance_density_nats_per_m.
inline float clearance_density_at(const std::vector<ClearanceFootprint> &cl, const Eigen::Vector2f &p, float body_r, float position_sd_m = 0.f)
{
    float s = 0.f;
    for (const auto &[c, fp] : cl) s += rc::pref::clearance_density_nats_per_m(body_distance(fp, p, body_r), c, position_sd_m);
    return s;
}
// The slow_near speed limit at p: the least over the resolved slow_near objects (v_machine when none).
inline float slow_near_limit_at(const std::vector<SlowNearFootprint> &sn, const Eigen::Vector2f &p, float v_machine, float body_r)
{
    float v = v_machine;
    for (const auto &[s, fp] : sn) v = std::min(v, rc::pref::slow_near_speed(body_distance(fp, p, body_r), s, v_machine));
    return v;
}
// What the cost-to-go field's density depends on: the clearance entries only (object, distance, level, footprint pose), the pose quantised at
// the field's own cell. Sub-cell jitter of an object's pose, or a change of speed / turn / slow_near preferences, leaves it unchanged, so the
// field is not rebuilt for them (a slow_near / speed cost is paid by the policy per candidate, not by the field).
inline std::string clearance_field_signature(const std::vector<ClearanceFootprint> &cl, float cell)
{
    const auto q = [cell](float x) { return static_cast<long>(std::lround(x / cell)); };
    std::string sig;
    for (const auto &[c, fp] : cl)
        sig += c.object + ':' + std::to_string(c.d) + ':' + std::to_string(int(c.level)) + ':' + std::to_string(q(fp.c.x())) + ',' +
               std::to_string(q(fp.c.y())) + ',' + std::to_string(q(fp.yaw)) + ',' + std::to_string(q(fp.half.x())) + ',' +
               std::to_string(q(fp.half.y())) + ';';
    return sig;
}
}  // namespace rc::policy
