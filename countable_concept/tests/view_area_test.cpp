// UndetectedGrid::view_area with the room points worked out once per outline: the SAME float as testing every point of the bounding
// box every time, for any camera, and after the outline changes. Prints the time of both.
#include "../src/countable_pmb.h"
#include <chrono>
#include <cstdio>
#include <random>
using namespace rc::countable::pmb;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
using Poly = std::vector<Eigen::Vector2f>;
static float all_points(const Poly& g, const Poly& poly, float side, const View& v)   // g: outline the grid was built on; poly: the one in force
{
    Eigen::Vector2f lo = g[0], hi = g[0];
    for (const auto& p : g) { lo = lo.cwiseMin(p); hi = hi.cwiseMax(p); }
    const float h = side / kRes;
    const int nx = std::max(1, static_cast<int>(std::ceil((hi.x() - lo.x()) / h))), ny = std::max(1, static_cast<int>(std::ceil((hi.y() - lo.y()) / h)));
    const float dx = (hi.x() - lo.x()) / nx, dy = (hi.y() - lo.y()) / ny, a = dx * dy / 16;
    float A = 0.0f;
    for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) for (int p = 0; p < 4; ++p) for (int q = 0; q < 4; ++q)
    {
        const Eigen::Vector2f x = lo + Eigen::Vector2f((i + (p + 0.5f) / 4) * dx, (j + (q + 0.5f) / 4) * dy);
        if (inside(poly, x) and in_view(v, poly, x)) A += a;
    }
    return A;
}
int main()
{
    const Poly room{{0, 0}, {5.3f, 0.1f}, {5.2f, 3.1f}, {3.0f, 3.0f}, {3.1f, 6.2f}, {-0.1f, 6.0f}};
    Poly grown = room; grown[1].x() = grown[2].x() = 6.4f;
    std::mt19937 rng(7); std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const auto view = [&]
    {
        View v; v.cam = {-0.5f + 7.0f * u(rng), -0.5f + 7.0f * u(rng)}; v.heading = 6.2831853f * u(rng) - 3.1415927f; v.hfov = 0.6f + 1.6f * u(rng);
        const int n = static_cast<int>(4 * u(rng));
        for (int i = 0; i < n; ++i) 
        {
            const Eigen::Vector2f c{5.0f * u(rng), 6.0f * u(rng)}; const float t = 3.0f * u(rng), a = 0.15f + 0.5f * u(rng), b = 0.15f + 0.5f * u(rng);
            const Eigen::Vector2f e{std::cos(t), std::sin(t)}, f{-e.y(), e.x()};
            v.occluders.push_back({.corners = {c + a * e + b * f, c - a * e + b * f, c - a * e - b * f, c + a * e - b * f}, .z0 = 0.0f, .z1 = 0.4f + u(rng)});
        }
        return v;
    };
    UndetectedGrid g;
    View v0 = view();
    CHECK(g.view_area(v0) == 0.0f);                 // no room yet
    g.set_polygon(room, 0.45f);
    int seen = 0;
    for (int i = 0; i < 400; ++i) { const View v = view(); const float A = g.view_area(v); CHECK(A == all_points(room, room, 0.45f, v)); seen += A > 0.0f; }
    CHECK(seen > 100);
    g.set_polygon(grown, 0.45f);                    // the outline grew
    for (int i = 0; i < 200; ++i) { const View v = view(); CHECK(g.view_area(v) == all_points(grown, grown, 0.45f, v)); }
    g.set_polygon(grown, 0.9f);                     // another cell size, same outline
    for (int i = 0; i < 100; ++i) { const View v = view(); CHECK(g.view_area(v) == all_points(grown, grown, 0.9f, v)); }
    g.set_polygon(room, 0.0f);                      // no size: the outline changes, the cells stay
    for (int i = 0; i < 100; ++i) { const View v = view(); CHECK(g.view_area(v) == all_points(grown, room, 0.9f, v)); }
    const UndetectedGrid copy = g;
    v0 = view(); CHECK(copy.view_area(v0) == g.view_area(v0));
    g.set_polygon({}, 0.9f); CHECK(g.view_area(v0) == 0.0f);
    g.set_polygon(room, 0.45f);
    std::vector<View> vs; for (int i = 0; i < 200; ++i) vs.push_back(view());
    const auto us = [&](auto&& f) { const auto t = std::chrono::steady_clock::now(); float s = 0; for (const auto& v : vs) s += f(v); CHECK(s > 0); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / vs.size(); };
    std::printf("view_area %.0f us, every point %.0f us\n", us([&](const View& v) { return g.view_area(v); }), us([&](const View& v) { return all_points(room, room, 0.45f, v); }));
    std::printf("view_area_test: %s\n", bad ? "FAILED" : "ALL OK");
    return bad != 0;
}
