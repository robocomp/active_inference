// size_std_test — S1: the published size std (size_std_m = {width_m, depth_m, height_m} 1-σ) and the neighbour reader's mapping.
// Every expected value is exact arithmetic on the belief's own Σ (state order cx, cy, H, w, h, yaw):
//   floor class : {√Σ33, √Σ44, √Σ22}      hanging : {√Σ33, √Σ44, 0} (height_m is the class constant e, not H)
//   c2v class   : the same entries (the state's own w, h are what is published)
//   reader      : {σ_w, σ_h} = the first two entries; absent / wrong size / negative / non-finite ⇒ nullopt (the manifest fallback).
// Run: ./size_std_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <tuple>
#include "countable_belief.h"
#include "countable_pose_cov.h"
#include "countable_size_std.h"
#include "../../common/support_parent/support_top.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static rc::CountableBelief make(float extent, bool c2v)
{
    rc::CountableBeliefParams p;
    p.vertical_extent_m = extent;
    p.symmetric = c2v;
    p.prior_footprint_std = 0.08f; p.prior_depth_std = 0.05f;   // the class prior makes w, h and H distinguishable in the engine's own Σ
    rc::CountableBelief b(rc::CountableBeliefState{1.0f, 2.0f, 0.75f, 0.90f, 0.50f, 0.3f}, p);
    return b;
}

int main()
{
    using rc::countable::VerticalSpan;
    for (const auto& [name, extent, c2v] : {std::tuple{"floor", -1.0f, false}, std::tuple{"hanging", 0.5f, false}, std::tuple{"c2v", -1.0f, true}})
    {
        const auto b = make(extent, c2v);
        const auto sd = rc::published_size_std(b.covariance(), VerticalSpan{extent});
        std::printf("  %-8s {%.4f %.4f %.4f}\n", name, sd[0], sd[1], sd[2]);
        CHECK(sd.size() == 3);
        const auto& S = b.covariance();                                         // the engine's own θθ Σ
        std::printf("  Sigma diag %.5g %.5g %.5g %.5g %.5g %.5g\n", S(0,0), S(1,1), S(2,2), S(3,3), S(4,4), S(5,5));
        CHECK(S(3, 3) > 0.0f and S(4, 4) > 0.0f and S(2, 2) > 0.0f and S(3, 3) != S(4, 4) and S(2, 2) != S(3, 3));   // axes distinguishable
        CHECK(sd[0] == std::sqrt(S(3, 3)));                                     // width_m  = state w
        CHECK(sd[1] == std::sqrt(S(4, 4)));                                     // depth_m  = state h
        CHECK(sd[2] == (extent > 0.0f ? 0.0f : std::sqrt(S(2, 2))));            // height_m = H floor-anchored; hanging: the constant e
    }
    // a rounding-negative variance is a zero std, not NaN
    { Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Zero(); S(3, 3) = -1e-12f;
      CHECK(rc::published_size_std(S, VerticalSpan{})[0] == 0.0f); }
    // publish policy (fix round 1): once after seeding even when the covariance gate did not fire; then only with the gate; σ follows Σ
    {
        const auto b = make(-1.0f, false);
        Eigen::Matrix<float, 6, 6> S = b.covariance();
        bool ever = false;
        const auto first = rc::size_std_to_publish(false, ever, S, VerticalSpan{});    // geometry settled, gate silent
        CHECK(first.has_value() and ever);
        CHECK(not rc::size_std_to_publish(false, ever, S, VerticalSpan{}).has_value()); // nothing moved ⇒ nothing written
        S(3, 3) *= 0.25f; S(4, 4) *= 0.25f; S(2, 2) *= 0.25f;                          // Σ shrinks, extents static; the gate fires
        const auto again = rc::size_std_to_publish(true, ever, S, VerticalSpan{});
        CHECK(again.has_value());
        CHECK(again and std::abs((*again)[0] - 0.5f * (*first)[0]) < 1e-6f and std::abs((*again)[2] - 0.5f * (*first)[2]) < 1e-6f);
    }
    {   // 12-28 a hanging body that learns its own height e: size_std_m's height is e's, and the underside H - e carries both variances
        const auto b = make(0.8f, false);
        const auto& S = b.covariance();
        VerticalSpan s{0.8f}; s.extent_var = 0.0025f;
        CHECK(rc::published_size_std(S, s)[2] == std::sqrt(0.0025f));
        CHECK(rc::rt_var_z(S, s) == S(2, 2) + 0.0025f);
        CHECK(rc::rt_var_z(S, VerticalSpan{0.8f}) == S(2, 2));
        const auto v = rc::published_pose_cov(S, 0.0f, Eigen::Vector2f::Zero(), s), c = rc::published_pose_cov(S, 0.0f, Eigen::Vector2f::Zero(), VerticalSpan{0.8f});
        CHECK(std::abs(v.xyz(2, 2) - (S(2, 2) + 0.0025f)) < 1e-7f and std::abs(c.xyz(2, 2) - S(2, 2)) < 1e-7f and v.xyz(0, 0) == c.xyz(0, 0));
    }
    // OF1 (2): the RT z variance is the BASE's — 0 floor-anchored, S(2,2) hanging; the support top variance is then exactly H's
    {
        Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Zero(); S(2, 2) = 9e-4f;
        CHECK(rc::rt_var_z(S, VerticalSpan{}) == 0.0f);
        CHECK(rc::rt_var_z(S, VerticalSpan{0.5f}) == S(2, 2));
        const auto size = rc::support::size_var_from(rc::published_size_std(S, VerticalSpan{}), std::nullopt);
        const auto top = rc::support::top_from(0.0f, 0.75f, rc::rt_var_z(S, VerticalSpan{}), size);
        CHECK(top.has_value());
        CHECK(top and std::abs(top->var - 9e-4f) <= 1e-9f);    // sqrt→square rounds by ≤ 1 ulp; was 9e-4 + 9e-4/4 before
    }
    // OF1 Task 8: a RESTING body publishes its base b̄ as the RT z (variance σ_b², rt_var_z) and its OWN height h = H − b̄ with h's
    // posterior σ in the generative model H = b + h, b ⟂ h a priori (σ_b² the staged base, σ_h² the own-height prior, V = σ_b² + σ_h²
    // the belief's H prior variance, S22 its posterior):  var_h = σ_h² − σ_h⁴ (V − S22)/V².  Exact arithmetic below; no clamp.
    {
        const float sb2 = 9e-4f, sh2 = 9e-4f, V = sb2 + sh2;
        const VerticalSpan rest{-1.0f, true, 0.74f, sb2};
        Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Zero();
        S(2, 2) = V;                                            // no data on H yet: the prior itself
        CHECK(rc::rt_var_z(S, rest) == sb2);                    // the RT z carries the base's variance
        const float v0 = rc::published_size_std(S, rest, sh2)[2];
        std::printf("  rests_on, no data: σ_h %.6f (prior %.6f)\n", v0, std::sqrt(sh2));
        CHECK(std::abs(v0 * v0 - sh2) <= 1e-9f);                // no H data ⇒ h's prior, and a reader's σ_b² + σ_h² = V = var(top) exactly
        S(2, 2) = 1e-4f;                                        // the data pinned the top (σ_H 1 cm) tighter than the base is known
        const float v1 = rc::published_size_std(S, rest, sh2)[2];
        const float expect = sh2 - sh2 * sh2 * (V - S(2, 2)) / (V * V);
        std::printf("  rests_on, top pinned: σ_h %.6f expect %.6f; reader's top var %.3g ≥ S22 %.3g\n", v1, std::sqrt(expect),
                    sb2 + v1 * v1, S(2, 2));
        CHECK(std::abs(v1 * v1 - expect) <= 1e-9f);
        CHECK(v1 * v1 > 0.0f and v1 * v1 < sh2);                // the own height is learnt, and stays a variance without a clamp
        CHECK(sb2 + v1 * v1 >= S(2, 2));                        // the additive reader is conservative (it drops cov(b, h) ≤ 0)
        // floor-anchored and hanging ignore the own-height argument: the pre-OF1 entries bit for bit
        CHECK(rc::published_size_std(S, VerticalSpan{}, sh2)[2] == std::sqrt(S(2, 2)));
        CHECK(rc::published_size_std(S, VerticalSpan{0.5f}, sh2)[2] == 0.0f);
    }
    // neighbour height σ: size σ published ⇒ √(var_z + σ_H²) (var_z is the base's); legacy only ⇒ 2√var_z
    {
        const auto size = rc::support::size_var_from(std::vector<float>{0.05f, 0.04f, 0.03f}, std::nullopt);
        CHECK(std::abs(rc::neighbour_height_std(0.0f, size) - 0.03f) <= 1e-7f);                 // floor-anchored: the size σ alone
        CHECK(std::abs(rc::neighbour_height_std(0.0016f, size) - 0.05f) <= 1e-6f);              // √(0.0016 + 0.0009)
        CHECK(std::abs(rc::neighbour_height_std(0.0025f, std::nullopt) - 0.1f) <= 1e-7f);       // legacy: 2·√0.0025
    }
    // reader mapping and fallback
    { const auto f = rc::neighbour_footprint_std({0.07f, 0.03f, 0.04f}); CHECK(f and (*f)[0] == 0.07f and (*f)[1] == 0.03f); }
    CHECK(not rc::neighbour_footprint_std({}));                                  // legacy agent: nothing published
    CHECK(not rc::neighbour_footprint_std({0.07f, 0.03f}));                      // wrong size
    CHECK(not rc::neighbour_footprint_std({0.07f, -0.03f, 0.04f}));              // negative
    CHECK(not rc::neighbour_footprint_std({0.07f, std::numeric_limits<float>::quiet_NaN(), 0.04f}));
    std::printf(bad ? "size_std_test: %d FAILED\n" : "size_std_test: OK\n", bad);
    return bad != 0;
}
