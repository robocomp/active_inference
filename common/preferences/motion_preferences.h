#pragma once
/*
 * common/preferences/motion_preferences.h — HOW the person wants the robot to move, as a prior preference over the
 * outcomes of a motion (2026-12-11, docs/superpowers/specs/2026-12-08-person-preferences-design.md).
 *
 * Speed, turn rate, clearance to an object, speed near an object. Each is a COST in nats the policy adds to a candidate
 * motion; none is a limit in code. The policy credits progress at k_credit = horizon_s / progress_scale_m nats per
 * (m/s). A preference is the one-sided Gaussian  k·(v − v_pref)₊² / (2·tol·v_pref):  below the stated value it costs
 * nothing, above it the cost is quadratic. Its minimum against the progress credit is at exactly
 *     v* = v_pref·(1 + tol)
 * whatever k_credit is, so the card can say "about 0.33 m/s at most" and the tracker uses that same v*.
 *
 * ★MODEL CONSTANTS, flagged (CLAUDE.md): the three tolerances — how far over the stated value the person tolerates for a
 * gain in progress (rather 0.30, dont 0.10, never 0.02). Shown on the card, so the person confirms them.
 *
 * The cost functions take DISTANCES only (to the object's footprint); the controller owns the footprint. Pure stdlib.
 */

#include "place_preferences.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rc::pref
{

constexpr float overshoot_tolerance(Level l)
{
    switch (l)
    {
        case Level::rather: return 0.30f;
        case Level::dont: return 0.10f;
        case Level::never: return 0.02f;
    }
    return 0.10f;
}

struct Clearance { std::string object; float d = 0.f; Level level = Level::dont; };
struct SlowNear { std::string object; float v = 0.f; float radius = 0.f; Level level = Level::dont; };

struct MotionPrefs
{
    std::optional<float> v_pref{}, w_pref{};
    Level v_level = Level::dont, w_level = Level::dont;
    std::vector<Clearance> clear{};
    std::vector<SlowNear> slow{};
};

/// The latest preference per (kind, target), as listed (ties: the later in the list wins).
inline MotionPrefs motion_prefs(std::span<const PlacePreference> prefs)
{
    std::map<std::pair<Kind, std::string>, const PlacePreference*> latest;
    for (const auto& p : prefs)
    {
        if (not is_motion_kind(p.kind)) continue;
        auto& slot = latest[{p.kind, p.target}];
        if (slot == nullptr or p.said_ms >= slot->said_ms) slot = &p;
    }
    MotionPrefs m;
    for (const auto& [key, p] : latest)
        switch (p->kind)
        {
            case Kind::max_speed: m.v_pref = p->value; m.v_level = p->level; break;
            case Kind::max_turn_rate: m.w_pref = p->value; m.w_level = p->level; break;
            case Kind::clearance: m.clear.push_back({p->target, p->value, p->level}); break;
            case Kind::slow_near: m.slow.push_back({p->target, p->value, p->radius, p->level}); break;
            default: break;
        }
    return m;
}

/// k_credit·(v − v_pref)₊² / (2·tol·v_pref), nats. Its minimiser against k_credit·v is v_pref·(1 + tol).
inline float speed_cost_nats(float v, float v_pref, Level level, float k_credit)
{
    const float over = std::max(0.f, v - v_pref);
    return k_credit * over * over / (2.f * overshoot_tolerance(level) * v_pref);
}

/// The speed the cost above settles on against the progress credit, capped at what the machine can do.
inline float preferred_speed(float v_pref, Level level, float v_machine)
{
    return std::min(v_machine, v_pref * (1.f + overshoot_tolerance(level)));
}

/// The same form for the turn rate; the credit of turning is the arc a point of the outline sweeps per radian,
/// k_credit·body_radius. w* = w_pref·(1 + tol).
inline float turn_cost_nats(float w, float w_pref, Level level, float k_credit, float body_radius_m)
{
    return speed_cost_nats(w, w_pref, level, k_credit * body_radius_m);
}

/// Nats per metre travelled at `dist_to_object_m` (to the footprint): ½·(d − dist)₊² / s², s² = (tol·d)² + position_sd_m².
/// position_sd_m: how far the body's true distance may be from the one evaluated, when the caller prices a point the body
/// will only pass NEAR (a planned route: the tracker's cross-track + pose sigma, RouteOptimizerConfig::clear_sigma_m). The
/// person's tolerance and that offset are independent Gaussians, so the preference over the evaluated point is their
/// convolution, variance (tol·d)² + sd². 0 (the policy, which prices the robot's own rolled-out pose) is the stated form.
inline float clearance_density_nats_per_m(float dist_to_object_m, const Clearance& c, float position_sd_m = 0.f)
{
    const float inside = std::max(0.f, c.d - dist_to_object_m);
    const float tol_m = overshoot_tolerance(c.level) * c.d;
    return 0.5f * inside * inside / (tol_m * tol_m + position_sd_m * position_sd_m);
}

/// exp(−½·(dist/radius)²), precondition radius > 0 (decode_claim guarantees it): 1 at the object, falling smoothly with distance (no zone edge).
inline float proximity_weight(float dist_m, float radius_m)
{
    const float x = dist_m / radius_m;
    return std::exp(-0.5f * x * x);
}

inline float slow_near_cost_nats(float v, float dist_m, const SlowNear& s, float k_credit)
{
    return proximity_weight(dist_m, s.radius) * speed_cost_nats(v, s.v, s.level, k_credit);
}

/// The minimiser of slow_near_cost_nats against the progress credit: min(v_machine, v·(1 + tol/w)); w → 0 gives v_machine.
inline float slow_near_speed(float dist_m, const SlowNear& s, float v_machine)
{
    const float w = proximity_weight(dist_m, s.radius);
    if (w <= 0.f) return v_machine;
    return std::min(v_machine, s.v * (1.f + overshoot_tolerance(s.level) / w));
}

}   // namespace rc::pref
