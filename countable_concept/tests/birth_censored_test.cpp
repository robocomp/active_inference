// birth_censored_test — step 3c (2026-12-20): the free seed's censored extent (countable_birth_censored.h).
// A sofa of 1.80 m (class prior 1.95 ± 0.25) seen whole, cut on the right, cut on the left, cut on both sides, and a cloud longer
// than the prior mean with one end cut.
#include <cmath>
#include <cstdio>
#include <vector>
#include "countable_birth_censored.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static std::vector<float> cloud(double lo, double hi)
{
    std::vector<float> a;
    for (int i = 0; i <= 400; ++i) a.push_back(float(lo + (hi - lo) * i / 400.0));
    return a;
}

int main()
{
    const double mu = 1.95, sd = 0.25;
    {   // the whole sofa, x ∈ [−0.9, 0.9]: the cloud's own extent and middle
        const auto a = cloud(-0.9, 0.9);
        const auto r = rc::censored_extent(a, 0.0, 0.0, mu, sd);
        std::printf("uncut:      w %.3f centre %+.3f\n", r.w, r.centre);
        CHECK(std::abs(r.w - 1.80) < 0.01 and std::abs(r.centre) < 0.01);
    }
    {   // cut on the right at x = 0.0: only [−0.9, 0] seen. Never the cut extent (0.9): the prior given w ≥ 0.9, anchored at −0.9
        const auto a = cloud(-0.9, 0.0);
        const auto r = rc::censored_extent(a, 0.0, 1.0, mu, sd);
        std::printf("right cut:  w %.3f centre %+.3f (left end %.3f)\n", r.w, r.centre, r.centre - 0.5 * r.w);
        CHECK(r.w > 1.8 and r.w < 2.1);
        CHECK(std::abs((r.centre - 0.5 * r.w) - (-0.9)) < 0.01);   // the left face stays where the data put it
    }
    {   // cut on the left: the mirror
        const auto a = cloud(0.0, 0.9);
        const auto r = rc::censored_extent(a, 1.0, 0.0, mu, sd);
        std::printf("left cut:   w %.3f centre %+.3f (right end %.3f)\n", r.w, r.centre, r.centre + 0.5 * r.w);
        CHECK(std::abs((r.centre + 0.5 * r.w) - 0.9) < 0.01);
    }
    {   // both ends cut: prior width, centre at the cloud's middle
        const auto a = cloud(-0.4, 0.4);
        const auto r = rc::censored_extent(a, 1.0, 1.0, mu, sd);
        std::printf("both cut:   w %.3f centre %+.3f\n", r.w, r.centre);
        CHECK(r.w > 1.9 and std::abs(r.centre) < 0.01);
    }
    {   // a cut cloud LONGER than the prior mean (2.4 m seen, still cut): at least what was seen
        const auto a = cloud(-1.2, 1.2);
        const auto r = rc::censored_extent(a, 0.0, 1.0, mu, sd);
        std::printf("long cut:   w %.3f (seen 2.40)\n", r.w);
        CHECK(r.w >= 2.40);
    }
    {   // half-certain cut: between the two answers
        const auto a = cloud(-0.9, 0.0);
        const auto r0 = rc::censored_extent(a, 0.0, 0.0, mu, sd), r1 = rc::censored_extent(a, 0.0, 1.0, mu, sd),
                   rh = rc::censored_extent(a, 0.0, 0.5, mu, sd);
        CHECK(rh.w > r0.w and rh.w < r1.w);
    }
    std::printf("birth_censored_test: %s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
