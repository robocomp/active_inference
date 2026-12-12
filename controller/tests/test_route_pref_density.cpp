// Motion preferences in the route (2026-12-11): a clearance preference is a density in nats per metre the route pays along its
// curve (E_pref, at the clearance term's own rate, with the curve's clear_sigma_m marginalised), and slow_near is a
// position-dependent ceiling on the along-curve speed profile.
//   route_bends_away_from_preferred_object, slow_near_route_profile_dips_at_chair, never_clearance_beside_a_door_keeps_the_walls.
// Build+run (from controller/):
//   g++ -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -Isrc tests/test_route_pref_density.cpp src/route_spline.cpp src/route_optimizer.cpp -o /tmp/trpd && /tmp/trpd
#include "route_spline.h"
#include "local_policy/pref_footprint.h"
#include <cmath>
#include <cstdio>
using V = Eigen::Vector2f;
using namespace rc::policy;
static constexpr float kBodyR = 0.38f;   // the robot's circumscribed radius: preference distances are from the body's outline
static int fails = 0;
#define CHECK(name, cond) do { const bool ok_ = (cond); std::printf("%s %s\n", ok_ ? "PASS" : "FAIL", name); if (not ok_) ++fails; } while (0)

static rc::RouteOptimizerConfig open_floor()
{
    rc::RouteOptimizerConfig o;
    o.distance = [](const V &) { return 5.f; };   // open floor: no wall anywhere near
    o.distance_gradient = [](const V &) { return V(0.f, 0.f); };
    o.iterations = 60; o.verbose = false;
    return o;
}
static std::vector<V> straight(float len)
{
    std::vector<V> c;
    for (float x = 0.f; x <= len + 1e-4f; x += 0.4f) c.push_back({x, 0.f});
    return c;
}
static float min_dist(const std::vector<V> &c, const PrefFootprint &fp)
{
    float m = 1e9f;
    for (const auto &p : c) m = std::min(m, fp.distance_to(p));
    return m;
}

// ── A DOOR-WIDTH PASSAGE, THE ONLY WAY THROUGH (final review I1, 2026-12-12) ─────────────────────────────────────────────
// Two rooms; between them a wall 0.4 m thick at x in [2.8, 3.2] with a 0.8 m aperture (|y| < 0.4): 0.15 m a side for a 0.25 m body, as at a door.
// The route runs (0,0) -> (6,0) through it, anchored on the aperture axis like a door route. A table stands beside the door
// on the near side, and the person said "NEVER come within 1 m of it" (tol 0.02, the densest form). The preference cannot be
// honoured in the passage; the wall-clearance rows must still win there: the route keeps the body + safety margin off the
// walls, is not rejected, and still goes through the aperture.
static constexpr float kDoorBody = 0.25f, kDoorHalf = 0.4f, kDoorX0 = 2.8f, kDoorX1 = 3.2f, kDoorMargin = 0.10f;
static float box_dist(const V &p, float x0, float x1, float y0, float y1)
{
    const float dx = std::max({x0 - p.x(), 0.f, p.x() - x1}), dy = std::max({y0 - p.y(), 0.f, p.y() - y1});
    return std::hypot(dx, dy);
}
static float wall_dist(const V &p)   // two 3.5 x 4 m rooms (x in [-0.5, 6.5], |y| < 2) joined by the aperture
{
    const float outer = std::min({p.x() + 0.5f, 6.5f - p.x(), p.y() + 2.f, 2.f - p.y()});
    return std::min({outer, box_dist(p, kDoorX0, kDoorX1, kDoorHalf, 10.f), box_dist(p, kDoorX0, kDoorX1, -10.f, -kDoorHalf)});
}
static V wall_grad(const V &p)
{
    const float e = 0.01f;
    const V g((wall_dist({p.x() + e, p.y()}) - wall_dist({p.x() - e, p.y()})) / (2.f * e),
              (wall_dist({p.x(), p.y() + e}) - wall_dist({p.x(), p.y() - e})) / (2.f * e));
    return g.norm() > 1e-6f ? V(g / g.norm()) : V(V::Zero());
}
static rc::RouteOptimizerConfig door_config()
{
    rc::RouteOptimizerConfig o;   // the controller's own settings (make_route_optimizer_config + etc/config.toml)
    o.distance = wall_dist;
    o.distance_gradient = wall_grad;
    o.support_radius = [](float, const V &) { return kDoorBody; };
    o.safety_margin = kDoorMargin;
    o.clearance_barrier = true;
    o.clear_sigma_m = 0.20f;
    o.safety_bias = 0.75f;
    // A door cross's route (ControllerSession::smooth_plan, door_axis_anchors): anchors on the door's centreline every 0.4 m
    // from 0.8 m before the door line to 0.4 m short of the standpoint (here the goal, 3 m past the door), sigma_a = 5 cm.
    o.sigma_a = 0.05f;
    for (float x = 2.2f; x <= 5.6f + 1e-3f; x += 0.4f) { o.anchors.push_back({x, 0.f}); o.anchor_s.push_back(x); }
    o.iterations = 60; o.verbose = true;
    return o;
}
static std::vector<V> dense(const std::vector<V> &c)   // the clamped uniform cubic B-spline the optimiser shapes, 10 samples a span
{
    std::vector<V> pad{c.front(), c.front()};
    pad.insert(pad.end(), c.begin(), c.end());
    pad.push_back(c.back()); pad.push_back(c.back());
    std::vector<V> out;
    for (std::size_t s = 0; s + 3 < pad.size(); ++s)
        for (int q = 0; q < 10; ++q)
        {
            const float t = q / 10.f, t2 = t * t, t3 = t2 * t;
            out.push_back((1 - 3 * t + 3 * t2 - t3) / 6 * pad[s] + (4 - 6 * t2 + 3 * t3) / 6 * pad[s + 1]
                          + (1 + 3 * t + 3 * t2 - 3 * t3) / 6 * pad[s + 2] + t3 / 6 * pad[s + 3]);
        }
    return out;
}
static float min_wall(const std::vector<V> &c) { float m = 1e9f; for (const auto &p : dense(c)) m = std::min(m, wall_dist(p)); return m; }

int main()
{
    using rc::pref::Level;
    { // a straight route passing 0.5 m from a table; clearance 1.0 m dont
        const PrefFootprint table{.c = {3.f, -0.7f}, .yaw = 0.f, .half = {0.4f, 0.2f}};   // nearest face 0.5 m from the line y = 0
        const rc::pref::Clearance cl{.object = "table_1", .d = 1.0f, .level = Level::dont};
        auto ctrl0 = straight(6.f), ctrl1 = ctrl0;
        auto base = open_floor();
        rc::optimize_route(ctrl0, base);
        auto with = open_floor();
        const std::vector<ClearanceFootprint> fps{{cl, table}};
        // as ControllerSession::make_route_optimizer_config wires it: the curve's clear_sigma_m marginalised into the density
        with.extra_density = [&](const V &p) { return clearance_density_at(fps, p, kBodyR, with.clear_sigma_m); };
        const auto rep = rc::optimize_route(ctrl1, with);
        const float d0 = min_dist(ctrl0, table), d1 = min_dist(ctrl1, table);
        std::printf("  min distance: without %.3f  with %.3f  (E_pref after %.3f nats)\n", d0, d1, rep.e_pref);
        CHECK("route bends away from the preferred object: min distance rises by more than 0.1 m", d1 > d0 + 0.1f);
        CHECK("body distance: the outline, not the centre, keeps the 1.0 m (centre >= 1.38 m from the table)", d1 > 1.0f + kBodyR - 0.05f);
        CHECK("no extra_density: the solve is the one it always was (route stays straight)", std::abs(d0 - 0.5f) < 0.02f);
    }
    { // slow_near on a straight route passing 0.3 m from a chair
        const PrefFootprint chair{.c = {3.f, 0.45f}, .yaw = 0.f, .half = {0.15f, 0.15f}};   // nearest face 0.3 m from the line
        const rc::pref::SlowNear sn{.object = "chair_1", .v = 0.3f, .radius = 1.f, .level = Level::dont};
        const std::vector<SlowNearFootprint> v{{sn, chair}};
        rc::RouteSpline sp;
        sp.build({{0.f, 0.f}, {8.f, 0.f}}, 0.05f, {}, 0.4f, nullptr);
        const float vm = 0.6f;
        const auto prof = rc::position_speed_profile(sp, vm, 0.5f, [&](const V &p) { return slow_near_limit_at(v, p, vm, kBodyR); });
        const float step = std::max(0.02f, sp.spacing());
        auto at_x = [&](float x) { return prof[std::min(prof.size() - 1, std::size_t(std::lround(x / step)))]; };
        std::printf("  profile: at the chair %.3f, 0.5 m before %.3f, 4 m from it (x=7) %.3f\n", at_x(3.f), at_x(2.5f), at_x(7.f));
        CHECK("profile speed at the closest point <= 0.36", at_x(3.f) <= 0.36f);
        CHECK("profile speed 4 m from the chair >= 0.55", at_x(7.f) >= 0.55f);
        CHECK("profile speed 0.5 m before the closest point < 0.5 (the slowdown starts before)", at_x(2.5f) < 0.5f);
    }
    { // a NEVER clearance beside a door-width passage that is the only way to the goal
        const PrefFootprint table{.c = {2.4f, -0.9f}, .yaw = 0.f, .half = {0.3f, 0.3f}};   // nearest face 0.6 m from the line
        const rc::pref::Clearance cl{.object = "table_1", .d = 1.0f, .level = Level::never};
        auto ctrl0 = straight(6.f), ctrl1 = ctrl0;
        const auto rep0 = rc::optimize_route(ctrl0, door_config());
        auto with = door_config();
        const std::vector<ClearanceFootprint> fps{{cl, table}};
        with.extra_density = [&](const V &p) { return clearance_density_at(fps, p, kBodyR, with.clear_sigma_m); };
        const auto rep1 = rc::optimize_route(ctrl1, with);
        const float w0 = min_wall(ctrl0), w1 = min_wall(ctrl1);
        float y_at_door = 0.f;
        for (const auto &p : dense(ctrl1)) if (std::abs(p.x() - 3.f) < 0.05f) y_at_door = std::max(y_at_door, std::abs(p.y()));
        std::printf("  passage: wall clearance without %.3f  with %.3f (body+margin %.2f); rejected %d/%d uvd %d; |y| at door %.3f;"
                    " e_clear %.3f e_pref %.3f, min distance to the table %.3f -> %.3f\n",
                    w0, w1, kDoorBody + kDoorMargin, rep0.rejected, rep1.rejected, rep1.uvd_violated, y_at_door, rep1.e_clear, rep1.e_pref,
                    min_dist(ctrl0, table), min_dist(ctrl1, table));
        CHECK("passage: the route with the preference is accepted (not rejected, not deformed across an obstacle)", rep1.ran and not rep1.rejected and not rep1.uvd_violated);
        CHECK("passage: the route still goes through the aperture", y_at_door < kDoorHalf - kDoorBody);
        CHECK("passage: the wall rows win - the body + safety margin stays off the walls", w1 >= kDoorBody + kDoorMargin);
        CHECK("passage: the preference term is live in the solve (it is outweighed, not absent)", rep1.e_pref > 0.f);
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
