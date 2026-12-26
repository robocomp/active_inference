// Standalone: the pure parts of the focus shadow log (focus_log.h): route window, absent progress, log columns.
// Build + run (from the repo root):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_log.cpp -o /tmp/test_focus_log && /tmp/test_focus_log
#include "../src/focus_log.h"
#include <cstdio>
#include <algorithm>
#include <random>
#include <sstream>

using namespace rc::focus;
static int fails = 0;
#define CHECK(c, ...) do { if (not (c)) { ++fails; std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static std::vector<Eigen::Vector2f> hull_at(const Eigen::Vector2f& p, float yaw)
{
    std::vector<Eigen::Vector2f> o;
    const float c = std::cos(yaw), s = std::sin(yaw);
    for (const auto& v : std::vector<Eigen::Vector2f>{{0.3f, 0.25f}, {0.3f, -0.25f}, {-0.3f, -0.25f}, {-0.3f, 0.25f}})
        o.emplace_back(p.x() + c * v.x() - s * v.y(), p.y() + s * v.x() + c * v.y());
    return o;
}

int main()
{
    // I3: no progress (the tracker hint is absent) => nothing is swept: empty route, progress NaN, rows with r NaN, NOT a sweep from s = 0.
    std::vector<Eigen::Vector2f> route;
    for (int i = 0; i <= 200; ++i) route.emplace_back(0.05f * i, 0.2f * std::sin(0.05f * i));
    std::vector<ObjectIn> objs = {{7, "chair_1", {{0.2f, -0.2f}, {0.6f, -0.2f}, {0.6f, 0.2f}, {0.2f, 0.2f}}, 1.0f, Eigen::Matrix2f::Identity() * 0.01f}};
    {
        const Sweep sw = make_sweep(&route, std::nullopt, 1.5);
        CHECK(sw.route.empty() and std::isnan(sw.progress_m), "absent progress must give an empty sweep");
        const auto rows = focus_cycle(&route, std::nullopt, 1.5, hull_at, objs, "", 0.4);
        CHECK(rows.size() == 1 and std::isnan(rows[0].r_touch) and not rows[0].path_focus, "absent progress: r must be NaN (a sweep from s=0 would give r>0 for the chair at x=0.2..0.6)");
        const auto start = focus_cycle(&route, 0.0, 1.5, hull_at, objs, "", 0.4);
        CHECK(start.size() == 1 and start[0].r_touch > 0.5, "control: progress 0 does touch the chair, r=%g", start[0].r_touch);
        CHECK(make_sweep(nullptr, 0.0, 1.5).route.empty(), "no curve");
        CHECK(make_sweep(&route, std::nan(""), 1.5).route.empty(), "NaN progress");
        std::ostringstream os;
        write_rows(os, 1, 5, std::nan(""), 0, 0, 0, rows, "", "", 0);
        CHECK(os.str().find(",nan,") != std::string::npos, "progress nan is written");
    }
    // The window cut is EXACT: select on the window == select on the whole route, bit for bit, at native spacing (no thinning).
    {
        std::mt19937_64 g(5);
        std::uniform_real_distribution<float> U(-1.f, 1.f);
        int diff = 0;
        for (int t = 0; t < 300; ++t)
        {
            std::vector<ObjectIn> os;
            for (int k = 0; k < 8; ++k)
            {
                const float cx = 5.f * std::abs(U(g)) + 0.5f, cy = 0.8f * U(g);
                os.push_back({k, "o" + std::to_string(k), {{cx - .2f, cy - .2f}, {cx + .2f, cy - .2f}, {cx + .2f, cy + .2f}, {cx - .2f, cy + .2f}}, 0.9f, Eigen::Matrix2f::Identity() * (0.0025f + 0.01f * std::abs(U(g)))});
            }
            const double prog = 6.0 * std::abs(U(g));
            const auto whole = select(route, prog, 1.5, hull_at, os, "", 0.4);
            const auto win = focus_cycle(&route, prog, 1.5, hull_at, os, "", 0.4);
            const double off = prog - make_sweep(&route, prog, 1.5).progress_m;   // arc length of the window's first sample
            for (size_t k = 0; k < os.size(); ++k)
            {
                const bool both_nan = std::isnan(whole[k].r_touch) and std::isnan(win[k].r_touch);
                if (not (both_nan or (whole[k].r_touch == win[k].r_touch and std::abs(whole[k].s_peak_m - (win[k].s_peak_m + off)) < 1e-9))
                    or whole[k].path_focus != win[k].path_focus)
                    ++diff;
            }
        }
        CHECK(diff == 0, "%d window-vs-whole mismatches", diff);
    }
    // Log columns: exact header, 21 fields per row, plan fields on every row, ',' in a plan step written as '_'.
    {
        CHECK(kLogHeader == "stamp_ms,cycle,progress_m,robot_x,robot_y,robot_yaw,node_id,node_name,p_exist,pos_var_m2,r_touch,s_peak_m,path_focus,target_focus,q_zone,s_enter_m,obj_cx,obj_cy,plan_step,plan_target,plan_target_id\n", "header");
        std::vector<ObjectIn> two = objs;
        two.push_back({8, "chair_2", {{1.f, 1.f}, {1.4f, 1.f}, {1.4f, 1.4f}, {1.f, 1.4f}}, 1.0f, Eigen::Matrix2f::Identity() * 0.01f});
        const auto rows = focus_cycle(&route, 0.0, 1.5, hull_at, two, "chair_1", 0.4);
        CHECK(rows.size() == 2 and rows[0].target_focus and not rows[1].target_focus, "plan_target sets target_focus");
        CHECK(std::abs(rows[0].cx - 0.4) < 1e-6 and std::abs(rows[0].cy) < 1e-6, "vertex mean cx=%g cy=%g", rows[0].cx, rows[0].cy);
        std::ostringstream os;
        write_rows(os, 1, 5, 0.0, 0, 0, 0, rows, "2:cross room_2, now", "chair_1", 7);
        std::istringstream is(os.str());
        std::string line;
        int n = 0;
        while (std::getline(is, line))
        {
            ++n;
            CHECK(std::count(line.begin(), line.end(), ',') == 20, "21 fields: %s", line.c_str());
            CHECK(line.find(",2:cross room_2_ now,chair_1,7") != std::string::npos, "plan fields on every row: %s", line.c_str());
        }
        CHECK(n == 2, "rows %d", n);
    }
    // plan target that is not a soft object (a door): plan columns on every row, no target_focus anywhere.
    {
        std::vector<ObjectIn> two = objs;
        two.push_back({8, "chair_2", {{1.f, 1.f}, {1.4f, 1.f}, {1.4f, 1.4f}, {1.f, 1.4f}}, 1.0f, Eigen::Matrix2f::Identity() * 0.01f});
        const auto rows = focus_cycle(&route, 0.0, 1.5, hull_at, two, "door_3", 0.4);
        CHECK(rows.size() == 2 and not rows[0].target_focus and not rows[1].target_focus, "door plan target is never target_focus");
        std::ostringstream os;
        write_rows(os, 1, 5, 0.0, 0, 0, 0, rows, "1:cross door_3", "door_3", 9);
        std::istringstream is(os.str());
        std::string line;
        int n = 0;
        while (std::getline(is, line))
        {
            ++n;
            CHECK(line.find(",1:cross door_3,door_3,9") != std::string::npos, "plan columns on every row: %s", line.c_str());
            CHECK(line.find(",chair_") != std::string::npos, "object row kept: %s", line.c_str());
        }
        CHECK(n == 2, "rows %d", n);
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
