// Standalone: cost of one focus shadow-log cycle on the REAL call path at the route's native spacing (no spatial decimation):
// label parse + node-id cache lookup + ObjectIn build (polygon copies) + make_sweep (window copy) + the real RobotFootprint::shadow()
// hull via at_pose_yaw behind std::function + select() + CSV formatting of every row (std::format into an ostringstream, classic locale).
// The DSR get_node copy is NOT timed: the session resolves each object's id once per name and caches it (a cold miss is one-off).
// Load: 20 objects (4-vertex boxes, sigma 0.1) along a 10 m route at 0.05 m spacing, robot mid-route, L = 1.5 m (Controller.BlockageLookahead).
// Budget: 1 % of the control period (Period.Compute = 50 ms in controller/etc/config.toml) = 500 us.
// Build + run (from the repo root):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_cost.cpp common/robot_footprint/robot_footprint.cpp \
//       common/robot_footprint/mesh_hull.cpp -o /tmp/test_focus_cost && /tmp/test_focus_cost
#include "../src/focus_log.h"
#include "../../common/robot_footprint/robot_footprint.h"
#include <chrono>
#include <cstdio>
#include <sstream>
#include <unordered_map>

int main()
{
    using namespace rc::focus;
    std::vector<Eigen::Vector2f> route;
    for (int i = 0; i <= 200; ++i) route.emplace_back(0.05f * i, 0.4f * std::sin(0.03f * i));
    const rc::RobotFootprint body = rc::RobotFootprint::shadow();
    const auto place = [&body](const Eigen::Vector2f& p, float yaw) { return body.at_pose_yaw(p, yaw, false); };
    std::printf("hull vertices: %zu\n", body.at_pose_yaw({0, 0}, 0.f, false).size());
    struct Soft { std::vector<Eigen::Vector2f> polygon; float risk; Eigen::Matrix2f cov; };
    std::vector<Soft> soft;
    std::vector<std::string> labels;
    std::unordered_map<std::string, std::int64_t> ids;
    for (int i = 0; i < 20; ++i)
    {
        const float cx = 3.0f + 0.25f * i, cy = ((i % 3) - 1) * 0.35f;
        soft.push_back({{{cx - .2f, cy - .2f}, {cx + .2f, cy - .2f}, {cx + .2f, cy + .2f}, {cx - .2f, cy + .2f}}, 0.7f, Eigen::Matrix2f::Identity() * 0.01f});
        labels.push_back("object:obj_" + std::to_string(i));
        ids.emplace("obj_" + std::to_string(i), 100000000000000000LL + i);
    }
    std::ostringstream csv;
    csv.imbue(std::locale::classic());
    double sink = 0;
    auto cycle = [&](std::uint64_t n) {
        std::vector<ObjectIn> objects;
        objects.reserve(soft.size());
        for (size_t i = 0; i < soft.size(); ++i)
        {
            std::string name = labels[i].substr(7);
            objects.push_back({ids.find(name)->second, std::move(name), soft[i].polygon, soft[i].risk, soft[i].cov});
        }
        const auto rows = focus_cycle(&route, 3.2, 1.5, place, objects, "obj_3", 0.9);   // Planner.ClearancePref of the tour
        csv.str({});
        write_rows(csv, 1700000000000ULL + n, n, 3.2, 0.1, 0.2, 0.3, rows, "2:approach obj_3", "obj_3", 100000000000000003LL);
        sink += rows.size() + csv.str().size();
    };
    for (int w = 0; w < 100; ++w) cycle(w);
    const int N = 3000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; ++i) cycle(i);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    std::printf("focus cycle: %.1f us per call on the real path (sink %g)\n", us, sink);
    const double budget = 500.0;
    const long k = static_cast<long>(kFocusEveryCycles);
    std::printf("kFocusEveryCycles = %ld -> %.1f us per control cycle amortised\n", k, us / double(k));
    const bool ok = us / double(k) <= budget;
    std::printf("budget 500 us (1%% of 50 ms): %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
