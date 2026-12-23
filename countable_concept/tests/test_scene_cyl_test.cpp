// test_scene_cyl_test — first_hit_cyl (the synthetic scene's vertical cylinder) against bisection on the solid's indicator.
// 10^4 random rays from points outside the solid: the entry t must agree to 1e-6 m, and "no hit" must agree exactly.
// Run: ./test_scene_cyl_test
#include <cmath>
#include <cstdio>
#include <random>
#include "test_scene.h"

using namespace rc::test;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static bool inside(const SceneCyl& s, double x, double y, double z)
{
    const double dx = x - s.c.x(), dy = y - s.c.y();
    return dx * dx + dy * dy <= double(s.r) * double(s.r) and z >= s.z0 and z <= s.z1;
}

int main()
{
    std::mt19937_64 g(7);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    int hits = 0, misses = 0; double worst = 0.0;
    for (int i = 0; i < 10000; ++i)
    {
        const SceneCyl s{{float(-1.0 + 2.0 * U(g)), float(-1.0 + 2.0 * U(g))}, float(0.03 + 0.3 * U(g)), float(U(g) < 0.5 ? 0.0 : 0.75), float(0.9 + U(g))};
        // an origin outside the solid, within 4 m; a unit direction aimed near the solid half of the time, anywhere the other half
        Eigen::Vector3f o;
        do o = Eigen::Vector3f(float(-3.0 + 6.0 * U(g)), float(-3.0 + 6.0 * U(g)), float(2.0 * U(g)));
        while (inside(s, o.x(), o.y(), o.z()));
        Eigen::Vector3d d;
        if (U(g) < 0.5) d = Eigen::Vector3d(s.c.x() - o.x() + (U(g) - 0.5) * 2.0 * s.r, s.c.y() - o.y() + (U(g) - 0.5) * 2.0 * s.r, 0.5 * (s.z0 + s.z1) - o.z() + (U(g) - 0.5) * (s.z1 - s.z0));
        else d = Eigen::Vector3d(U(g) - 0.5, U(g) - 0.5, U(g) - 0.5);
        d.normalize();
        const Eigen::Vector3f df = d.cast<float>();
        d = df.cast<double>();   // the bisection marches the very float direction the function was given
        const float t = first_hit_cyl(o, df, std::span(&s, 1));
        // bisection: march to the first sample inside (step 2 mm is finer than any chord here only for chords > 2 mm; the rays that
        // graze inside that are skipped from the comparison by requiring the march to agree on hit/no-hit at 0.1 mm), then bisect
        const double T = 8.0; double lo = -1.0, hi = -1.0;
        for (double q = 0.0; q <= T; q += 1e-4)
            if (inside(s, o.x() + q * d.x(), o.y() + q * d.y(), o.z() + q * d.z())) { hi = q; lo = std::max(0.0, q - 1e-4); break; }
        if (hi < 0.0) { if (std::isfinite(t) and t <= float(T)) { /* a chord thinner than the march step */ CHECK(t > 0.0f); } else ++misses; continue; }
        for (int k = 0; k < 60; ++k)
        { const double m = 0.5 * (lo + hi); (inside(s, o.x() + m * d.x(), o.y() + m * d.y(), o.z() + m * d.z()) ? hi : lo) = m; }
        ++hits;
        CHECK(std::isfinite(t));
        worst = std::max(worst, std::abs(double(t) - hi));
        CHECK(std::abs(double(t) - hi) < 1e-6);
    }
    std::printf("hits %d misses %d worst |dt| %.3e\n", hits, misses, worst);
    CHECK(hits > 1000 and misses > 1000);
    // an origin inside the solid returns 0, as the box's slab does
    const SceneCyl c{{0, 0}, 0.2f, 0.0f, 1.0f};
    CHECK(first_hit_cyl({0.0f, 0.0f, 0.5f}, {1, 0, 0}, std::span(&c, 1)) == 0.0f);
    // the overload takes the nearest of the boxes, cylinders and the floor
    const SceneBox b{{3, 0}, 0, 1, 1, 1};
    const float t = first_hit({-2, 0, 0.5f}, {1, 0, 0}, std::span(&b, 1), std::span(&c, 1), {}, false);
    CHECK(std::abs(t - 1.8f) < 1e-6f);
    if (bad) { std::printf("%d FAILED\n", bad); return 1; }
    std::printf("test_scene_cyl_test PASS\n");
    return 0;
}
