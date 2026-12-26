// Standalone test. Build:
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_selector.cpp -o /tmp/test_focus_selector
#include "../src/focus_selector.h"
#include <cmath>
#include <cstdio>
#include <random>

using namespace rc::focus;
using V = Eigen::Vector2d;
static int fails = 0;
#define CHECK(c, ...) do { if (not (c)) { ++fails; std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
static bool inside(const std::vector<V>& p, const V& x)
{
    for (size_t i = 0; i < p.size(); ++i)
    {
        const V a = p[i], b = p[(i + 1) % p.size()];
        if ((b.x() - a.x()) * (x.y() - a.y()) - (b.y() - a.y()) * (x.x() - a.x()) < 0) return false;
    }
    return true;
}
static double monte_carlo(const std::vector<V>& poly, const Eigen::Matrix2d& cov)
{
    Eigen::LLT<Eigen::Matrix2d> llt(cov);
    const Eigen::Matrix2d L = llt.matrixL();
    std::mt19937_64 g(12345);
    std::normal_distribution<double> n(0, 1);
    int hit = 0;
    const int N = 1000000;
    for (int i = 0; i < N; ++i) hit += inside(poly, L * V(n(g), n(g))) ? 1 : 0;
    return double(hit) / N;
}
static std::vector<V> box(double cx, double cy, double hx, double hy)
{ return {{cx - hx, cy - hy}, {cx + hx, cy - hy}, {cx + hx, cy + hy}, {cx - hx, cy + hy}}; }

int main()
{
    for (double a : {0.5, 1.0, 2.0})
    {
        const double ex = std::pow(2 * Phi(a) - 1, 2);
        const double m = gaussian_polygon_mass(box(0, 0, a, a), Eigen::Matrix2d::Identity());
        CHECK(std::abs(m - ex) < 1e-6, "a=%g got %.9f want %.9f", a, m, ex);
    }
    Eigen::Matrix2d C; C << 0.04, 0.015, 0.015, 0.02;
    const std::vector<V> tri = {{-0.1, -0.1}, {0.3, -0.05}, {0.05, 0.25}};
    const std::vector<V> tri_out = {{0.2, 0.1}, {0.5, 0.1}, {0.3, 0.4}};
    std::vector<V> pent;
    for (int i = 0; i < 5; ++i) pent.emplace_back(0.3 * std::cos(2 * M_PI * i / 5 + 0.3), 0.25 * std::sin(2 * M_PI * i / 5 + 0.3));
    std::vector<V> pent_out;
    for (auto p : pent) pent_out.push_back(p + V(0.35, -0.1));
    int k = 0;
    for (const std::vector<V>* poly : std::vector<const std::vector<V>*>{&tri, &tri_out, &pent, &pent_out})
    {
        const double m = gaussian_polygon_mass(*poly, C), mc = monte_carlo(*poly, C);
        std::printf("shape %d: exact %.6f  MC %.6f  diff %.2e\n", k++, m, mc, m - mc);
        CHECK(std::abs(m - mc) < 2e-3, "exact %.6f mc %.6f", m, mc);
    }
    { // clockwise input gives the same mass
        auto cw = tri; std::reverse(cw.begin(), cw.end());
        CHECK(std::abs(gaussian_polygon_mass(cw, C) - gaussian_polygon_mass(tri, C)) < 1e-12, "cw");
    }
    { // cov = 0: indicator
        const Eigen::Matrix2d Z = Eigen::Matrix2d::Zero();
        CHECK(gaussian_polygon_mass(box(0, 0, 1, 1), Z) == 1.0, "in");
        CHECK(gaussian_polygon_mass(box(3, 0, 1, 1), Z) == 0.0, "out");
    }
    { // Minkowski difference of two squares
        const auto m = minkowski_difference(box(0, 0, 0.5, 0.5), box(0, 0, 0.25, 0.25));
        CHECK(m.size() == 4, "size %zu", m.size());
        double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
        for (auto& p : m) { x0 = std::min(x0, p.x()); x1 = std::max(x1, p.x()); y0 = std::min(y0, p.y()); y1 = std::max(y1, p.y()); }
        CHECK(std::abs(x0 + 0.75) < 1e-12 and std::abs(x1 - 0.75) < 1e-12 and std::abs(y0 + 0.75) < 1e-12 and std::abs(y1 - 0.75) < 1e-12, "extent");
    }
    // select
    using F = Eigen::Vector2f;
    std::vector<F> route;
    for (int i = 0; i <= 40; ++i) route.emplace_back(0.1f * i, 0.f);   // 4 m along +x
    auto place = [](const F& pos, float yaw) {
        std::vector<F> h;
        const F c(std::cos(yaw), std::sin(yaw)), n(-std::sin(yaw), std::cos(yaw));
        for (auto [x, y] : {std::pair{-0.3f, -0.3f}, {0.3f, -0.3f}, {0.3f, 0.3f}, {-0.3f, 0.3f}}) h.push_back(pos + x * c + y * n);
        return h;
    };
    auto obj = [](std::int64_t id, const char* nm, float cx, float cy, float hx, float risk) {
        ObjectIn o; o.node_id = id; o.name = nm;
        o.polygon = {{cx - hx, cy - hx}, {cx + hx, cy - hx}, {cx + hx, cy + hx}, {cx - hx, cy + hx}};
        o.risk_nats = risk; o.pos_cov = Eigen::Matrix2f::Identity() * 0.0025f; return o;
    };
    const float inf = std::numeric_limits<float>::infinity();
    const float r07 = -std::log(1.f - 0.7f);
    const double R = 0.9;
    auto objs = [](std::int64_t id, const char* nm, float cx, float cy, float hx, float risk, float sigma) {
        ObjectIn o; o.node_id = id; o.name = nm;
        o.polygon = {{cx - hx, cy - hx}, {cx + hx, cy - hx}, {cx + hx, cy + hx}, {cx - hx, cy + hx}};
        o.risk_nats = risk; o.pos_cov = Eigen::Matrix2f::Identity() * sigma * sigma; return o;
    };
    {   // r_touch unchanged; table row is target
        std::vector<ObjectIn> os = {obj(7, "chair", 1.0f, 0.f, 0.2f, r07), obj(3, "table", 1.0f, 1.0f, 0.2f, inf)};
        auto out = select(route, 0.0, 1.5, place, os, "table", R);
        CHECK(out.size() == 2, "n");
        CHECK(std::abs(out[0].r_touch - 0.7) < 1e-3, "r=%g", out[0].r_touch);
        CHECK(std::abs(out[0].p_exist - 0.7) < 1e-6, "p=%g", out[0].p_exist);
        CHECK(out[1].p_exist == 1.0, "inf risk");
        CHECK(out[1].r_touch < 1e-6, "off route r=%g", out[1].r_touch);
        CHECK(out[1].target_focus and not out[0].target_focus, "target");
        CHECK(std::abs(out[0].pos_var_m2 - 0.005) < 1e-6, "var");
        CHECK(out[0].s_peak_m > 0.4 and out[0].s_peak_m < 1.5, "s_peak %g", out[0].s_peak_m);
        auto sh = select(route, 0.0, 0.5, place, {obj(7, "chair", 1.0f, 0.f, 0.1f, r07)}, "", R);
        CHECK(sh[0].r_touch > 0 and sh[0].r_touch < 0.1, "short r=%g", sh[0].r_touch);
        CHECK(not sh[0].target_focus, "no target");
    }
    {   // in zone
        auto out = select(route, 0.0, 1.5, place, {objs(1, "in", 1.0f, 0.6f, 0.1f, inf, 0.02f)}, "", R);
        CHECK(out[0].q_zone > 0.99, "q=%g", out[0].q_zone);
        CHECK(std::isfinite(out[0].s_enter_m) and out[0].path_focus, "in zone");
    }
    {   // out of zone
        auto out = select(route, 0.0, 1.5, place, {objs(1, "out", 1.0f, 1.2f, 0.1f, inf, 0.02f)}, "", R);
        CHECK(out[0].q_zone < 1e-6, "q=%g", out[0].q_zone);
        CHECK(std::isnan(out[0].s_enter_m) and not out[0].path_focus, "out of zone");
    }
    {   // first reached wins
        std::vector<ObjectIn> os = {objs(1, "A", 1.2f, 0.3f, 0.1f, inf, 0.02f), objs(2, "B", 0.4f, 0.75f, 0.1f, inf, 0.02f)};
        auto out = select(route, 0.0, 1.5, place, os, "", R);
        CHECK(std::isfinite(out[0].s_enter_m) and std::isfinite(out[1].s_enter_m), "both in");
        CHECK(out[1].path_focus and not out[0].path_focus, "first reached s=%g vs %g", out[0].s_enter_m, out[1].s_enter_m);
    }
    {   // uncertainty does not pull in
        auto out = select(route, 0.0, 1.5, place, {objs(1, "u", 1.0f, 1.05f, 0.1f, inf, 0.3f)}, "", R);
        CHECK(out[0].q_zone < 0.5 and std::isnan(out[0].s_enter_m), "q=%g", out[0].q_zone);
    }
    {   // existence caps q
        auto out = select(route, 0.0, 1.5, place, {objs(1, "e", 1.0f, 0.0f, 0.1f, -std::log(0.6f), 0.02f)}, "", R);
        CHECK(out[0].q_zone <= 0.4 + 1e-9, "q=%g", out[0].q_zone);
        CHECK(std::isnan(out[0].s_enter_m) and not out[0].path_focus, "p<0.5");
    }
    {   // s_enter
        auto out = select(route, 0.0, 1.5, place, {objs(1, "s", 2.0f, 0.0f, 0.1f, inf, 0.02f)}, "", R);
        CHECK(std::abs(out[0].s_enter_m - 1.0) < 0.1, "s_enter=%g", out[0].s_enter_m);
    }
    {   // empty window
        auto out = select(route, 9.0, 1.5, place, {objs(1, "w", 1.0f, 0.0f, 0.2f, inf, 0.02f)}, "", R);
        CHECK(std::isnan(out[0].r_touch) and std::isnan(out[0].s_peak_m) and not out[0].path_focus, "empty window");
        CHECK(std::isnan(out[0].q_zone) and std::isnan(out[0].s_enter_m), "empty zone");
    }
    {   // tie on s_enter and q: lower node_id
        std::vector<ObjectIn> os = {objs(9, "a", 1.0f, 0.f, 0.2f, inf, 0.02f), objs(2, "b", 1.0f, 0.f, 0.2f, inf, 0.02f)};
        auto out = select(route, 0.0, 1.5, place, os, "", R);
        CHECK(out[1].path_focus and not out[0].path_focus, "tie");
    }
    {   // plan_matches
        CHECK(plan_matches("door_1@robot", "door_1"), "a");
        CHECK(not plan_matches("door_10", "door_1"), "b");
        CHECK(plan_matches("door_1", "door_1"), "c");
        CHECK(not plan_matches("x", ""), "d");
        std::vector<ObjectIn> os = {obj(1, "chair", 1.0f, 0.f, 0.2f, inf), obj(2, "table", 1.0f, 1.0f, 0.2f, inf)};
        auto out = select(route, 0.0, 1.5, place, os, "table", R);
        CHECK(not out[0].target_focus and out[1].target_focus, "plan target");
    }
    {   // an object with an empty polygon: NaN geometry, never a slot, no crash
        ObjectIn e = objs(5, "empty", 1.0f, 0.f, 0.2f, inf, 0.02f);
        e.polygon.clear();
        std::vector<ObjectIn> os = {e, objs(6, "real", 1.0f, 0.f, 0.2f, inf, 0.02f)};
        auto out = select(route, 0.0, 1.5, place, os, "", R);
        CHECK(std::isnan(out[0].cx) and std::isnan(out[0].cy) and std::isnan(out[0].r_touch) and std::isnan(out[0].q_zone) and std::isnan(out[0].s_enter_m), "empty polygon NaN");
        CHECK(not out[0].path_focus and out[1].path_focus, "empty polygon never a slot");
    }
    {   // zone_disc
        const auto d = zone_disc(0.9);
        CHECK(d.size() == 24, "n=%zu", d.size());
        for (size_t i = 0; i < d.size(); ++i)
        {
            CHECK(std::abs(d[i].norm() - 0.9 / std::cos(M_PI / 24)) < 1e-12, "vertex %zu", i);
            CHECK(std::abs(((d[i] + d[(i + 1) % d.size()]) * 0.5).norm() - 0.9) < 1e-12, "mid %zu", i);
        }
    }
    std::printf(fails ? "FAILED %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
