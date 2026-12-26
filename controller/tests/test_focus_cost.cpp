// Standalone: cost of one rc::focus::select call at a realistic load, vs the control period.
// 20 objects (4-vertex boxes, some on the route), 8-vertex hull, 1.5 m of route at 0.05 m spacing (RouteFollower's default).
// Build + run (from the repo root):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_cost.cpp -o /tmp/test_focus_cost && /tmp/test_focus_cost
#include "../src/focus_log.h"
#include <chrono>
#include <cstdio>
#include <numbers>

int main()
{
    using namespace rc::focus;
    std::vector<Eigen::Vector2f> route;
    for (int i = 0; i <= 30; ++i) route.emplace_back(0.05f * i, 0.1f * std::sin(0.2f * i));   // 1.5 m
    std::vector<Eigen::Vector2f> hull;                                                          // 8-vertex octagon, r = 0.3
    for (int k = 0; k < 8; ++k) hull.emplace_back(0.3f * std::cos(k * std::numbers::pi_v<float> / 4), 0.3f * std::sin(k * std::numbers::pi_v<float> / 4));
    auto place = [&](const Eigen::Vector2f& p, float yaw) {
        std::vector<Eigen::Vector2f> o;
        const float c = std::cos(yaw), s = std::sin(yaw);
        for (const auto& v : hull) o.emplace_back(p.x() + c * v.x() - s * v.y(), p.y() + s * v.x() + c * v.y());
        return o;
    };
    std::vector<ObjectIn> objs;
    for (int i = 0; i < 20; ++i)
    {
        const float cx = 0.2f + 0.2f * i, cy = ((i % 3) - 1) * 0.5f;
        Eigen::Matrix2f cov = Eigen::Matrix2f::Identity() * 0.01f;
        objs.push_back({1000 + i, "obj_" + std::to_string(i), {{cx - .2f, cy - .2f}, {cx + .2f, cy - .2f}, {cx + .2f, cy + .2f}, {cx - .2f, cy + .2f}},
                        0.7f, cov});
    }
    double sink = 0;
    for (int w = 0; w < 50; ++w) sink += select(thin_route(route, kLogRouteStepM), 0.0, 1.5, place, objs, "obj_3").size();
    const int N = 2000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) sink += select(thin_route(route, kLogRouteStepM), 0.0, 1.5, place, objs, "obj_3").size();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    std::printf("select: %.1f us per call (20 objects, 8-vertex hull, 4-vertex boxes, 1.5 m route; sink %g)\n", us, sink);
    std::printf("1%% of the 50 ms control period (Period.Compute = 50 in controller/etc/config.toml) = 500 us -> %s\n", us < 500 ? "PASS" : "FAIL");
    return us < 500 ? 0 : 1;
}
