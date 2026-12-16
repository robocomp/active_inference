// bed_prior_reset_test — a phantom sliver labelled "bed" must not be reset to the bare class prior (tourDYw / tourEAw, bed_29/bed_30).
//
// The fault: the fitter's innovation weighing (rc::fe::weigh_frame) was exempted for the FIRST measured update only
// (CountableBelief::step_bound_exempt, measured_updates_ == 0), while the engine keeps the class prior PENDING across capped updates
// (persistent_engine.h, first_update_done_ set on a converged update only). The third update of a sliver whose first two capped then
// started from x̄ = the class mean with P̄ = the class P, its step (the prior's correction of the data-fitted state) was weighed as an
// innovation, χ² ~ 1e7 ⇒ inlier weight 0, and the frame-free re-run left the bare class prior (1.75 × 2.1 m, σ 0.2 m), converged.
//
//  (1) sliver: 1.04 × 0.18 m footprint, top 0.78 m. Two updates capped at one GN step, then one free update — the size stays within
//      3σ of the data, not the class prior; the frame is not tempered (weight ≥ ½, a Bayes decision).
//  (2) a real bed-sized cloud (1.75 × 2.1 m): the same sequence converges to the data, as before.
// The update sequence is the fitter's (countable_fitter.cpp guard_one): first = pre.step_bound_exempt(), update, weigh_frame.
// Run: ./bed_prior_reset_test   (BPR_V=1 for per-update lines)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "countable_belief.h"
#include "countable_frame_fe.h"
#include "test_scene.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static const bool V = std::getenv("BPR_V") != nullptr;

// The robot passes the object: frames alternate between two standpoints either side of it, so both END faces are seen (from one
// standpoint a box's width is bounded from below only — the far end is hidden — and the class prior would hold it).
static const Eigen::Vector2f kRobotL(-1.2f, 0.0f), kRobotR(1.2f, 0.0f);
static constexpr double kOutRate = 0.2, kOutSpread = 0.50;   // GF1's π_o and σ_o as gf1_gates_fe_test states them

// the bed's class prior (common/concept_manifest/bed.concept.toml [prior.footprint], [prior.height])
static CountableBeliefParams params(int gn_iters_max = 25)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 1.75f; p.prior_depth_m = 2.10f; p.prior_footprint_std = 0.20f;
    p.prior_height_m = 0.65f; p.prior_height_std = 0.10f;
    p.room_axis_std = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    p.persistent = true;
    p.gn_iters_max = gn_iters_max;
    return p;
}

// A parked camera frame of `box` from `robot`, white noise σ_base per point (the model's own R).
static CountableFrame frame_of(const rc::test::SceneBox& box, const Eigen::Vector2f& robot, std::mt19937& rng)
{
    const std::vector<rc::test::SceneBox> boxes{box};
    const Eigen::Vector3f o(robot.x(), robot.y(), 0.945f);
    std::vector<float> el; for (float a = -40.0f; a <= 5.0f; a += 0.4f) el.push_back(a);
    const auto all = rc::test::raycast_scene(o, boxes, {}, true, 0.4f, el, 6.0f);
    const float s = params().sigma_base_m;
    std::normal_distribution<float> n(0.0f, s);
    CountableFrame f;
    for (auto p : rc::test::select_near(all, box, 0.0f)) { p += Eigen::Vector3f(n(rng), n(rng), n(rng)); f.points.push_back(p); }
    f.R.assign(f.points.size(), s * s);
    float zt = 0.0f; for (const auto& p : f.points) zt = std::max(zt, p.z());
    f.z_top_obs = zt;
    f.sig2_cam = {1e-4f, 1e-4f, 4e-4f, 4e-4f, 4e-4f, 4e-4f};
    f.sig2_L = f.sig2_cam;
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.sigma_pose = Eigen::Matrix3d::Identity() * 1e-6;
    f.robot_xy = robot;
    return f;
}

struct Out { float w, h, sd_w, sd_h; double min_weight; bool pending_after_caps; };

// Two updates capped at one GN step, then `free_updates` free ones, each run as the fitter's guard_one runs it.
static Out run(const rc::test::SceneBox& box, int free_updates, const char* tag)
{
    std::mt19937 rng(11);
    const CountableBeliefState seed{box.c.x(), box.c.y(), box.H, box.w, box.h, box.yaw};   // the birth cloud's box (a data seed)
    CountableBelief b(seed, params(1));
    Out o{};
    o.min_weight = 1.0;
    for (int k = 0; k < 2 + free_updates; ++k)
    {
        if (k == 2) { o.pending_after_caps = not b.first_update_done(); b.set_params(params()); }
        const CountableFrame f = frame_of(box, k % 2 == 0 ? kRobotL : kRobotR, rng);
        const CountableBelief pre = b;
        const bool first = pre.step_bound_exempt();
        b.update(f);
        const auto tw = rc::fe::weigh_frame(b, pre, f, first, kOutRate, kOutSpread, [&](const CountableFrame& t) { b = pre; b.update(t); });
        o.min_weight = std::min(o.min_weight, tw.w);
        if (V) std::printf("   [%s] k %d exempt %d conv %d it %d d2 %.3g w %.3f | w %.3f h %.3f H %.3f yaw %.3f sd_w %.3f sd_h %.3f first_done %d\n",
                           tag, k, int(first), int(b.last_gn_converged()), b.last_gn_iters(), tw.in.d2, tw.w, b.state().w, b.state().h,
                           b.state().H, b.state().yaw, std::sqrt(b.covariance()(3, 3)), std::sqrt(b.covariance()(4, 4)), int(b.first_update_done()));
    }
    o.w = b.state().w; o.h = b.state().h;
    o.sd_w = std::sqrt(b.covariance()(3, 3)); o.sd_h = std::sqrt(b.covariance()(4, 4));
    return o;
}

int main()
{
    // ── (1) the phantom sliver: two capped updates, then a free one ──
    {
        const rc::test::SceneBox sliver{Eigen::Vector2f(0.0f, 1.6f), 0.0f, 1.04f, 0.18f, 0.78f};
        const Out o = run(sliver, 1, "sliver");
        std::printf("(1) sliver after 3 updates: w %.3f (sd %.3f, data 1.04)  d %.3f (sd %.3f, data 0.18)  min frame weight %.3f  prior pending after caps %d\n",
                    o.w, o.sd_w, o.h, o.sd_h, o.min_weight, int(o.pending_after_caps));
        CHECK(o.pending_after_caps);                                 // the scenario: the capped updates left the class prior pending (N2)
        CHECK(std::abs(o.w - sliver.w) < 3.0f * o.sd_w);             // the width is the data's, not the class prior's 1.75
        CHECK(std::abs(o.h - sliver.h) < 3.0f * o.sd_h);             // the depth is the data's, not the class prior's 2.10
        CHECK(std::abs(o.w - sliver.w) < std::abs(o.w - 1.75f));     // nearer the data than the class mean (the bug: AT the class mean)
        CHECK(std::abs(o.h - sliver.h) < std::abs(o.h - 2.10f));
        CHECK(o.min_weight >= 0.5);                                  // the frame was not tempered away (Bayes decision at ½)
    }
    // ── (2) a real bed-sized cloud: the same sequence converges to the data ──
    {
        const rc::test::SceneBox bed{Eigen::Vector2f(0.0f, 2.4f), 0.0f, 1.75f, 2.10f, 0.65f};
        const Out o = run(bed, 4, "bed");
        std::printf("(2) bed after 6 updates: w %.3f (sd %.3f)  d %.3f (sd %.3f)  min frame weight %.3f\n", o.w, o.sd_w, o.h, o.sd_h, o.min_weight);
        CHECK(std::abs(o.w - bed.w) < 3.0f * o.sd_w);
        CHECK(std::abs(o.h - bed.h) < 3.0f * o.sd_h);
        CHECK(o.min_weight >= 0.5);
    }
    std::printf("%s (%d failures)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
