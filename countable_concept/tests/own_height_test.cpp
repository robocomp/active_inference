// own_height_test — the own height of a hanging object (mirror) is learned per object, outside the 6-DOF state (owner 2026-12-28).
// Run: ./own_height_test
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "countable_own_height.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
using rc::countable::OwnHeight;
using rc::countable::VerticalSpan;
using rc::countable::learns_own_height;
using rc::countable::observe_own_height;

static std::vector<float> face(double z0, double z1) { std::vector<float> v; for (int i = 0; i < 400; ++i) v.push_back(float(z0 + (z1 - z0) * (i + 0.5) / 400.0)); return v; }
static VerticalSpan mirror() { VerticalSpan s; s.extent_m = 0.80f; s.extent_var = 0.15f * 0.15f; return s; }
constexpr double kEdge = 0.0289, kBase = 0.01;

int main()
{
    {   // classes that state no spread, and classes that do not hang, are left as they are
        VerticalSpan hood; hood.extent_m = 0.5f;
        VerticalSpan floor, rest; rest.rests = true; rest.base_m = 0.7f;
        for (VerticalSpan s : {hood, floor, rest})
        {
            const VerticalSpan was = s;
            OwnHeight o;
            CHECK(not learns_own_height(s));
            CHECK(not observe_own_height(o, s, face(1.0, 2.0), kEdge, kBase, 0.0, 1.0, 1));
            CHECK(s.extent_m == was.extent_m and s.extent_var == was.extent_var and s.base_m == was.base_m);
        }
    }
    {   // one look: a Gaussian between the class and what is seen, the detector's error on both edges
        VerticalSpan s = mirror(); OwnHeight o;
        CHECK(learns_own_height(s));
        CHECK(observe_own_height(o, s, face(1.0, 2.025), kEdge, kBase, 0.0, 1.0, 1));
        const double r = 2 * kEdge * kEdge + 2 * kBase * kBase, v = 0.0225, k = v / (v + r);
        CHECK(std::abs(s.extent_m - (0.80 + k * 0.225)) < 0.004 and std::abs(s.extent_var - v * (1 - k)) < 1e-5);
        const VerticalSpan was = s;                                                    // the same picture twice is one look
        CHECK(not observe_own_height(o, s, face(1.0, 2.025), kEdge, kBase, 0.0, 1.0, 1) and s.extent_var == was.extent_var);
        CHECK(not observe_own_height(o, s, face(1.0, 1.3), kEdge, kBase, 0.0, 0.0, 2));   // cut by the image border: says nothing of the size
        CHECK(s.extent_m == was.extent_m and s.extent_var == was.extent_var);
    }
    {   // looks from the same place share the detector's error: they do not add up; looks from new places do
        VerticalSpan a = mirror(), b = mirror(); OwnHeight oa, ob;
        for (int i = 1; i <= 200; ++i) { observe_own_height(oa, a, face(1.0, 2.025), kEdge, kBase, 1.0, 1.0, i); observe_own_height(ob, b, face(1.0, 2.025), kEdge, kBase, 0.0, 1.0, i); }
        const double floor = 1.0 / (1.0 / 0.0225 + 1.0 / (2 * kEdge * kEdge));
        CHECK(a.extent_var >= 0.99 * floor and a.extent_var < 1.05 * floor);
        CHECK(b.extent_var < 0.05 * a.extent_var and std::abs(b.extent_m - 1.025) < 0.005);
    }
    {   // calibrated: over many objects drawn from the class, the error is what the variance claims
        std::mt19937 g(7); std::normal_distribution<double> n(0.0, 1.0);
        double z2 = 0; constexpr int N = 2000; constexpr double rho = 0.8;
        for (int k = 0; k < N; ++k)
        {
            VerticalSpan s = mirror(); OwnHeight o;
            const double e = 0.80 + 0.15 * n(g), sb = std::sqrt(2.0) * kEdge;
            double bias = sb * n(g);
            for (int i = 1; i <= 12; ++i)
            {
                if (i > 1) bias = rho * bias + std::sqrt(1 - rho * rho) * sb * n(g);
                const double y = std::max(0.05, e + bias + std::sqrt(2.0) * kBase * n(g));
                observe_own_height(o, s, face(1.0, 1.0 + y), kEdge, kBase, rho, 1.0, i);
            }
            z2 += (s.extent_m - e) * (s.extent_m - e) / s.extent_var;
        }
        std::printf("mean z^2 %.3f\n", z2 / N);
        CHECK(z2 / N > 0.87 and z2 / N < 1.13);   // chi2(2000)/2000 is 1 +- 0.032: four of them
    }
    {   // too few points say nothing
        VerticalSpan s = mirror(); OwnHeight o;
        CHECK(not observe_own_height(o, s, {}, kEdge, kBase, 0.0, 1.0, 1) and s.extent_m == 0.80f);
    }
    std::printf(bad ? "FAILED (%d)\n" : "own_height_test: all passed\n", bad);
    return bad ? 1 : 0;
}
