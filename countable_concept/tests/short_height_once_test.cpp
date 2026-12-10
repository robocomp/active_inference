// short_height_once_test — the short-height prior (CountableBelief::accumulate_short_height, the one-sided "own height ≥
// plaus_height_min" class prior) enters the persistent posterior ONCE (owner ruling 12-10, HP1: "enter once, all classes").
// On the persistent path the posterior information is cumulative: a prior re-entered on every update is counted N times
// (it collapsed σ_H in OF1's 50-seed NEES, 4.19, and pinned an under-table cup's H at +25σ). Statement tested: with no data on
// H, the prior's share of the posterior H information — the information of a run with the prior less that of the same run
// without it — is the same after 1 update and after N, not N times larger. Plus the hook itself: the θ-only channel carries
// the term until the class prior has entered (first_update_done) and nothing after.
// Run: ./short_height_once_test
#include <cmath>
#include <cstdio>
#include "countable_belief.h"
#include "beam_fixture.h"

using namespace rc;
using Mat6 = Eigen::Matrix<float, 6, 6>;
using Vec6 = Eigen::Matrix<float, 6, 1>;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static constexpr float tx = 0.30f, ty = -0.255f, tH = 0.62f, tw = 0.51f;

// The persistent nightstand of persistent_belief_test, with plaus_height_min ABOVE the box's height so the hinge is active.
static CountableBeliefParams params(float gain)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.80f; p.plaus_height_soft = 0.08f;
    p.plaus_height_prior_gain = gain;
    p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.persistent = true;
    p.beam       = rc::test::test_beam_config();
    return p;
}
static CountableBelief make_belief(float gain)
{
    CountableBelief b(CountableBeliefState{tx, ty, tH, tw, tw, 0.0f}, params(gain));
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    return b;
}
// Camera points on the front and left faces, LOW (z ≤ 0.3 m, the top 0.62 m away): the nearest face of every point is a side
// face, so the frame carries no information on H. No observed top (z_top_obs = -1), no wall, no room axis.
static CountableFrame side_frame()
{
    CountableFrame f;
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 6; ++j)
        f.points.emplace_back(tx - 0.5f * tw + tw * (i + 0.5f) / 12.0f, ty - 0.5f * tw, 0.05f + 0.05f * j);
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 6; ++j)
        f.points.emplace_back(tx - 0.5f * tw, ty - 0.5f * tw + tw * (i + 0.5f) / 8.0f, 0.05f + 0.05f * j);
    f.R.assign(f.points.size(), params(0.0f).sigma_base_m * params(0.0f).sigma_base_m);
    f.z_top_obs = -1.0f;
    return f;
}
static double info_H(const CountableBelief& b) { return double(b.covariance().cast<double>().inverse()(2, 2)); }

int main()
{
    const float gain = CountableBeliefParams{}.plaus_height_prior_gain;   // the class default (2000 /m²), unchanged
    const CountableFrame f = side_frame();
    constexpr int N = 20;

    // (1) the hook: the θ-only channel carries the hinge before the class prior has entered, nothing after
    {
        CountableBelief b = make_belief(gain);
        Mat6 I0 = Mat6::Zero(); Vec6 g0 = Vec6::Zero();
        CountableEngineModel{&b}.accumulate_extra(b.state(), f, I0, g0);
        b.set_first_update_done(true);
        Mat6 I1 = Mat6::Zero(); Vec6 g1 = Vec6::Zero();
        CountableEngineModel{&b}.accumulate_extra(b.state(), f, I1, g1);
        std::printf("  hook: I_HH before the first update %.1f, after %.1f\n", I0(2, 2), I1(2, 2));
        CHECK(I0(2, 2) == gain);
        CHECK(I1(2, 2) == 0.0f and g1(2) == 0.0f);
    }

    // (2) the posterior: the prior's share of the H information after 1 and after N updates
    CountableBelief on = make_belief(gain), off = make_belief(0.0f);
    on.update(f); off.update(f);
    CHECK(on.first_update_done() and off.first_update_done());
    const double d1 = info_H(on) - info_H(off);
    for (int k = 1; k < N; ++k) { on.update(f); off.update(f); }
    const double dN = info_H(on) - info_H(off);
    std::printf("  posterior H information: on %.1f off %.1f; prior share after 1 update %.2f, after %d %.2f (ratio %.3f)\n",
                info_H(on), info_H(off), d1, N, dN, dN / d1);
    CHECK(d1 > 0.0);                 // non-vacuous: the prior entered
    // counted once: the share does not grow with the update count. Re-entered per update it would be ~N·d1 (one more gain per
    // update); the forgetting of the predict can only shrink it
    CHECK(dN <= d1 * (1.0 + 1e-3));
    CHECK(dN < 2.0 * d1);

    std::printf(bad ? "short_height_once_test: %d FAILED\n" : "short_height_once_test: all passed\n", bad);
    return bad ? 1 : 0;
}
