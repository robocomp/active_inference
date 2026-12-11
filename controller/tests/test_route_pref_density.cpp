// Motion preferences in the route (2026-12-11): a clearance preference is a density in nats per metre the route pays along its
// curve (E_pref, weight 1), and slow_near is a position-dependent ceiling on the along-curve speed profile.
//   route_bends_away_from_preferred_object, slow_near_route_profile_dips_at_chair.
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
        with.extra_density = [&](const V &p) { return rc::pref::clearance_density_nats_per_m(body_distance(table, p, kBodyR), cl); };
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
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
