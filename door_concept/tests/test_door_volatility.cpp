// test_door_volatility — DU1 (owner request 2026-12-08): the door's aperture belief [s, w, h, d] carries NO constant process
// noise. Q is a per-DOF log-volatility ω (Q = e^ω per predict period) inferred around the door's PERMANENCE hyperprior
// (door.concept.toml [prior.permanence]) by the same spike-and-slab model the countable classes run
// (common/ai_belief/volatility.h; CONCEPT_AGENT_LIFECYCLE.md §4.1, MODEL_HISTORY.md §3).
//
// Synthetic, truth ≠ prior (the true doorway is 0.06 m along and 0.04 m off the seed, its leaf 0.07 m behind the wall line):
//   (a) UNOBSERVED, a door KEEPS the precision it earned: after 30 unseen minutes its σ depends on how long it was tracked
//       (a door tracked 200 frames ends tighter than one tracked 5), not on a common ceiling, and neither lost more than 1 %.
//       A constant Q (the old AI2ProcessStdM = 0.005 m per 0.1 s) takes both to the same √(Q·k) ≈ 0.67 m.
//   (b) OBSERVED, precision ACCUMULATES: σ_s after 400 frames is ≲ half of σ_s after 100 (1/√n), not the (q/i)^¼ floor a
//       constant Q pins it at (ratio ≈ 1). And a static door's inferred Q stays at or below the class q₀.
//   (c) A door that REALLY MOVES (truth jumps after 150 frames of tracking) is recovered through the inferred volatility:
//       (c1) re-hung 0.15 m along its wall and 0.10 m deeper: back within 2 σ on s and d within 30 frames (a lock — the
//       average of old and new frames — gets 17 % of the way); (c2) a 0.40 m slide, which the leaf's surface points only half
//       overlap: followed faster than a lock (> 50 % of the way in 80 frames, a lock 35 %) and d recovered. P(moved) and ω rise.
//       No threshold: the move is read from the Bayes factor of "moved since j" vs "stayed" over the recent window
//       (common/ai_belief/volatility.h).
//
// Red at f7ce955a (the constant Q): build with -DDU1_BASELINE (the old fields, set as DoorFit::make_belief_params set them).
#include <cmath>
#include <cstdio>
#include <print>
#include <random>
#include <vector>

#include "../src/door_belief.h"

namespace
{
int g_fail = 0, g_checks = 0;
void check(bool ok, const char* what)
{
    ++g_checks;
    if (not ok) { ++g_fail; std::println("  FAIL: {}", what); }
}
constexpr float kT = 0.20f, kSigmaB = 0.10f;

// The agent's belief parameters (DoorFit::make_belief_params with the live config).
rc::DoorBeliefParams agent_params()
{
    rc::DoorBeliefParams p;
    p.wall_O = {0.0f, 0.0f};
    p.wall_u = {1.0f, 0.0f};
    p.sigma_base_m = 0.03f; p.clutter_frac = 0.10f; p.clutter_scale_m = 0.12f;
    p.thickness = 0.05f;
    p.prior_s_std = 0.60f; p.prior_w_std = 0.06f; p.prior_h_std = 0.08f;
    p.tpl_w = 0.90f; p.tpl_h = 2.05f;
    p.common_mode_s_std = 0.03f;
    p.common_mode_wh_std = 0.02f;
    p.gn_iters = 4;
    p.recess_prior_m = 0.0f;
    p.recess_prior_std = std::sqrt(kT * kT / 12.0f + kSigmaB * kSigmaB);
#ifdef DU1_BASELINE
    p.process_std_s = 0.005f; p.process_std_w = 0.0005f; p.process_std_h = 0.0005f;   // AI2ProcessStdM / AI2ProcessStdSize
#endif
    return p;
}

// Both faces of a shut leaf on the aperture [s, s+w] at depth d beyond the wall line, 0..h tall.
std::vector<Eigen::Vector3f> leaf_points(const rc::DoorBeliefParams& p, float s, float w, float h, float d, int n, std::mt19937& rng)
{
    rc::door::Aperture a;
    a.wall_O = p.wall_O; a.wall_u = p.wall_u; a.s = s; a.w = w; a.h = h; a.thickness = p.thickness; a.depth = -d;
    rc::door::LeafState ls = p.leaf;
    ls.phi = 0.0f;
    const rc::door::LeafPose L = rc::door::leaf_pose(a, ls);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    std::normal_distribution<float> N(0.f, 0.006f);
    std::vector<Eigen::Vector3f> pts;
    pts.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        pts.push_back(rc::door::leaf_point(L, (U(rng) - 0.5f) * w, (i % 2 == 0 ? 1.f : -1.f) * L.half_t + N(rng), U(rng) * h));
    return pts;
}
rc::DoorFrame frame_of(const std::vector<Eigen::Vector3f>& pts)
{
    rc::DoorFrame f;
    f.points = pts;
    f.R.assign(pts.size(), 0.03f * 0.03f);
    f.chain_cov_s = 0.02f * 0.02f;
    f.chain_cov_n = 0.02f * 0.02f;
    return f;
}
float sd(const rc::DoorBelief& b, int i) { return std::sqrt(std::max(0.f, b.covariance_full()(i, i))); }

// truth: s 2.06, w 0.92, h 2.05, d +0.07; seed at s 2.00, w 0.90, h 2.05, d 0 (the prior mean)
constexpr float S_T = 2.06f, W_T = 0.92f, H_T = 2.05f, D_T = 0.07f;
rc::DoorBelief tracked(int frames, std::mt19937& rng)
{
    const auto p = agent_params();
    rc::DoorBelief b({2.00f, 0.90f, 2.05f, 0.0f}, p);
    b.set_hinge_prob(1.0f);
    for (int k = 0; k < frames; ++k)
        b.update(frame_of(leaf_points(p, S_T, W_T, H_T, D_T, 1500, rng)));
    return b;
}
}  // namespace

int main()
{
    std::mt19937 rng(41);

    // ── (a) unobserved: the precision earned is kept, and it depends on the history ───────────────────────────────────────
    std::println("(a) 30 unseen minutes after 5 vs 200 tracked frames");
    {
        auto shortb = tracked(5, rng), longb = tracked(200, rng);
        const float before_s[2] = {sd(shortb, 0), sd(longb, 0)}, before_d[2] = {sd(shortb, 3), sd(longb, 3)};
        const float before_w[2] = {sd(shortb, 1), sd(longb, 1)};
        shortb.inflate_for_age(1800.0f, 0.1f);
        longb.inflate_for_age(1800.0f, 0.1f);
        std::println("    short: σ_s {:.4f} → {:.4f}  σ_w {:.4f} → {:.4f}  σ_d {:.4f} → {:.4f}", before_s[0], sd(shortb, 0),
                     before_w[0], sd(shortb, 1), before_d[0], sd(shortb, 3));
        std::println("    long : σ_s {:.4f} → {:.4f}  σ_w {:.4f} → {:.4f}  σ_d {:.4f} → {:.4f}", before_s[1], sd(longb, 0),
                     before_w[1], sd(longb, 1), before_d[1], sd(longb, 3));
        check(sd(longb, 0) < sd(shortb, 0), "(a) σ_s after 30 unseen minutes does not depend on the history");
        check(sd(longb, 3) < sd(shortb, 3), "(a) σ_d after 30 unseen minutes does not depend on the history");
        for (int i : {0, 1})
        {
            const auto& b = i == 0 ? shortb : longb;
            check(sd(b, 0) < 1.01f * before_s[i], "(a) σ_s lost more than 1 % of its earned precision in 30 unseen minutes");
            check(sd(b, 1) < 1.01f * before_w[i], "(a) σ_w lost more than 1 % of its earned precision in 30 unseen minutes");
            check(sd(b, 3) < 1.01f * before_d[i], "(a) σ_d lost more than 1 % of its earned precision in 30 unseen minutes");
        }
    }

    // ── (b) observed: precision accumulates ───────────────────────────────────────────────────────────────────────────────
    std::println("(b) σ after 100 vs 400 observed frames (1/√n predicts a ratio of 0.5)");
    {
        const auto p = agent_params();
        rc::DoorBelief b({2.00f, 0.90f, 2.05f, 0.0f}, p);
        b.set_hinge_prob(1.0f);
        float s100 = 0.f, d100 = 0.f;
        for (int k = 1; k <= 400; ++k)
        {
            b.update(frame_of(leaf_points(p, S_T, W_T, H_T, D_T, 1500, rng)));
            if (k == 100) { s100 = sd(b, 0); d100 = sd(b, 3); }
        }
        std::println("    σ_s {:.5f} → {:.5f} (ratio {:.3f})   σ_d {:.5f} → {:.5f} (ratio {:.3f})", s100, sd(b, 0), sd(b, 0) / s100,
                     d100, sd(b, 3), sd(b, 3) / d100);
        check(sd(b, 0) / s100 < 0.6f, "(b) σ_s stopped accumulating (a floor)");
        check(sd(b, 3) / d100 < 0.6f, "(b) σ_d stopped accumulating (a floor)");
        check(std::abs(b.state().s - S_T) < 2.f * sd(b, 0) + 0.01f, "(b) s not at the truth");
#ifndef DU1_BASELINE
        const auto q = b.process_noise_step(), q0 = b.process_noise_prior();
        std::println("    static door: Q/q₀ = s {:.3g}  w {:.3g}  h {:.3g}  d {:.3g}", q(0) / q0(0), q(1) / q0(1), q(2) / q0(2), q(3) / q0(3));
        for (int i = 0; i < 4; ++i) check(q(i) <= 1.0001f * q0(i), "(b) a static door's inferred Q rose above the class q₀");
#endif
    }

    // ── (c) a real move is recovered through the inferred volatility ──────────────────────────────────────────────────────
    // "Recovered" against what a lock would do: with no move in the model the belief is the average of the 150 old frames and
    // the n new ones, n/(150 + n) of the way — 17 % after 30 frames, 35 % after 80.
    const auto move = [&](float ds, float dd, int frames, int& back_s, int& back_d, float& frac_s)
    {
        const auto p = agent_params();
        auto b = tracked(150, rng);
#ifndef DU1_BASELINE
        const auto om0 = b.log_volatility();
#endif
        const float s0 = b.state().s, S2 = S_T + ds, D2 = D_T + dd;
        back_s = back_d = -1;
        for (int k = 1; k <= frames; ++k)
        {
            b.update(frame_of(leaf_points(p, S2, W_T, H_T, D2, 1500, rng)));
            const float zs = std::abs(b.state().s - S2) / sd(b, 0), zd = std::abs(b.state().d - D2) / sd(b, 3);
            if (back_s < 0 and zs < 2.f) back_s = k;
            if (back_d < 0 and zd < 2.f) back_d = k;
            if (k % 10 == 0 or k == frames)
            {
#ifndef DU1_BASELINE
                std::println("    frame {:2d}: s {:.3f}±{:.3f} d {:+.3f}±{:.3f}  P(moved) {:.3g}  ω_s {:.2f} ω_d {:.2f}", k, b.state().s,
                             sd(b, 0), b.state().d, sd(b, 3), b.last_jump_p(), b.log_volatility()(0), b.log_volatility()(3));
#else
                std::println("    frame {:2d}: s {:.3f}±{:.3f} d {:+.3f}±{:.3f}", k, b.state().s, sd(b, 0), b.state().d, sd(b, 3));
#endif
            }
        }
        frac_s = (b.state().s - s0) / (S2 - s0);
#ifndef DU1_BASELINE
        check(b.log_volatility()(0) > om0(0) and b.log_volatility()(3) > om0(3), "(c) ω did not rise on the move");
#endif
        return std::abs(b.state().s - S2) / sd(b, 0) < 2.f and std::abs(b.state().d - D2) / sd(b, 3) < 2.f;
    };
    std::println("(c1) the doorway is re-hung 0.15 m along its wall and 0.10 m deeper, after 150 tracked frames");
    {
        int bs = -1, bd = -1; float fs = 0.f;
        const bool on = move(0.15f, 0.10f, 30, bs, bd, fs);
        std::println("    back within 2 σ: s at frame {}, d at frame {} (−1 = not in 30)", bs, bd);
        check(bs > 0 and bd > 0, "(c1) the moved door is not back within 2 σ of the new truth in 30 frames");
        check(on, "(c1) the belief does not stay within 2 σ of the new truth");
    }
    std::println("(c2) a 0.40 m slide (half the leaf; the surface points only partly overlap the believed leaf)");
    {
        int bs = -1, bd = -1; float fs = 0.f;
        move(0.40f, 0.10f, 80, bs, bd, fs);
        std::println("    s moved {:.0f} % of the way in 80 frames (a lock: 35 %); d back within 2 σ at frame {}", 100.f * fs, bd);
        check(fs > 0.5f, "(c2) the slide is followed no faster than a locked average");
        check(bd > 0, "(c2) the leaf depth is not recovered in 80 frames");
    }

    std::println("{} / {} checks passed", g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
