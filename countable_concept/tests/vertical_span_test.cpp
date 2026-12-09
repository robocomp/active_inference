// vertical_span_test — OF1 Task 6: the per-instance VerticalSpan (src/countable_vertical_span.h).
//   1. floor-anchored and hanging spans give, bit for bit, what the pre-OF1 struct gave (kept below as the oracle, verbatim) for
//      every accessor, in float and in double, over H ∈ {0.1, 0.5, 0.75, 2.0} — the floor and the hood must not move by one ulp;
//   2. a rests_on span with base 0.75 and top 0.85 has its underside at the support top: z0 0.75, height 0.10, zc 0.80, half 0.05,
//      ∂zc/∂H = ∂half/∂H = 0.5 (the top moves, the base stays: the body stretches like a floor-anchored one);
//   3. a rests_on span with base 0 IS the floor span (z0, z1, height, zc, half bit-identical);
//   4. the RT z variance (countable_size_std.h): 0 on the floor, S(2,2) hanging, the base's variance resting.
// Run: ./vertical_span_test
#include <cmath>
#include <cstdio>
#include <cstring>
#include <Eigen/Core>
#include "countable_vertical_span.h"
#include "countable_size_std.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace old
{
// The struct as it was at 3d12763c (before OF1 Task 6), verbatim: the bit-identity oracle.
struct VerticalSpan
{
    float extent_m = -1.0f;
    bool hangs() const { return extent_m > 0.0f; }
    template <class T> T z0(T H) const { return hangs() ? H - T(extent_m) : T(0); }
    template <class T> T z1(T H) const { return H; }
    template <class T> T zc(T H) const { return hangs() ? H - T(0.5) * T(extent_m) : T(0.5) * H; }
    template <class T> T half(T H) const { return hangs() ? T(0.5) * T(extent_m) : T(0.5) * H; }
    template <class T> T height(T H) const { return hangs() ? T(extent_m) : H; }
    double dzc_dH() const { return hangs() ? 1.0 : 0.5; }
    double dhalf_dH() const { return hangs() ? 0.0 : 0.5; }
};
}  // namespace old

template <class T> static bool same_bits(T a, T b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

template <class T> static void same_as_old(const rc::countable::VerticalSpan& n, const old::VerticalSpan& o, T H, const char* what)
{
    const bool ok = same_bits(n.z0(H), o.z0(H)) and same_bits(n.z1(H), o.z1(H)) and same_bits(n.zc(H), o.zc(H))
                    and same_bits(n.half(H), o.half(H)) and same_bits(n.height(H), o.height(H))
                    and same_bits(n.dzc_dH(), o.dzc_dH()) and same_bits(n.dhalf_dH(), o.dhalf_dH()) and n.hangs() == o.hangs();
    if (not ok) std::printf("  %s H=%.3f (%s): differs from the pre-OF1 span\n", what, double(H), sizeof(T) == 4 ? "float" : "double");
    CHECK(ok);
}

int main()
{
    using rc::countable::VerticalSpan;
    const VerticalSpan floor_span{};                       // extent ≤ 0, not resting: the default every class had
    const VerticalSpan hood_span{0.5f};                     // the hood's [model.geometry] extent
    CHECK(not floor_span.rests_on() and not hood_span.rests_on());
    for (const float H : {0.1f, 0.5f, 0.75f, 2.0f})
    {
        same_as_old(floor_span, old::VerticalSpan{}, H, "floor");
        same_as_old(floor_span, old::VerticalSpan{}, double(H), "floor");
        same_as_old(hood_span, old::VerticalSpan{0.5f}, H, "hood");
        same_as_old(hood_span, old::VerticalSpan{0.5f}, double(H), "hood");
    }

    // rests_on: a cup on a 0.75 m table, its top at 0.85
    VerticalSpan cup;
    cup.rests = true; cup.base_m = 0.75f; cup.base_var = 0.0004f;
    CHECK(cup.rests_on() and not cup.hangs());
    const float H = 0.85f;
    std::printf("  rests_on base 0.75, H 0.85: z0 %.6f z1 %.6f zc %.6f half %.6f height %.6f\n", cup.z0(H), cup.z1(H), cup.zc(H), cup.half(H),
                cup.height(H));
    CHECK(cup.z0(H) == 0.75f);
    CHECK(cup.z1(H) == H);
    CHECK(std::abs(cup.height(H) - 0.10f) < 1e-6f);
    CHECK(std::abs(cup.zc(H) - 0.80f) < 1e-6f);
    CHECK(std::abs(cup.half(H) - 0.05f) < 1e-6f);
    CHECK(std::abs(cup.z0(double(H)) - 0.75) < 1e-12 and std::abs(cup.height(double(H)) - (double(H) - 0.75)) < 1e-12);
    CHECK(cup.dzc_dH() == 0.5 and cup.dhalf_dH() == 0.5);
    CHECK(cup.z0(H) + cup.height(H) == H);                   // the body closes at the top: the band is [base, H]

    // rests_on with the base on the floor IS the floor span
    VerticalSpan on_floor;
    on_floor.rests = true;
    for (const float h : {0.1f, 0.5f, 0.75f, 2.0f})
    {
        CHECK(same_bits(on_floor.z0(h), floor_span.z0(h)) and same_bits(on_floor.z1(h), floor_span.z1(h)));
        CHECK(same_bits(on_floor.height(h), floor_span.height(h)));
        CHECK(same_bits(on_floor.zc(h), floor_span.zc(h)) and same_bits(on_floor.half(h), floor_span.half(h)));
        CHECK(same_bits(on_floor.z0(double(h)), floor_span.z0(double(h))) and same_bits(on_floor.height(double(h)), floor_span.height(double(h))));
    }

    // RT z variance: the base's
    Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Identity() * 0.01f;
    S(2, 2) = 0.09f;
    CHECK(rc::rt_var_z(S, floor_span) == 0.0f);
    CHECK(rc::rt_var_z(S, hood_span) == 0.09f);
    CHECK(rc::rt_var_z(S, cup) == 0.0004f);
    CHECK(rc::rt_var_z(S, on_floor) == 0.0f);

    std::printf("vertical_span_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
