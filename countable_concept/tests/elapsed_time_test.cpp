// elapsed_time_test — ET1: every per-step quantity of the object engine runs on elapsed time, not on a cycle count.
//
// The same physical scene observed at 5, 10 and 20 Hz (the same total time; frames sampled accordingly) must give:
//   (a) PROCESS NOISE: the same predicted covariance after the same elapsed time, whatever the step count (Q is a diffusion,
//       Σ += q̇·dt), on the persistent engine and on the legacy path — to float roundoff;
//   (b) POSTERIOR: the persistent belief parked in front of a static nightstand for 3 s. The camera points carry a common-mode
//       latent b_cam carried at ρ = 1 while parked, so repeated frames do NOT count as independent looks at the shared error;
//       only the per-point noise averages. The model therefore promises that 4× the frames shrink σ far LESS than independent
//       evidence would (σ ∝ 1/√N, a factor 2 between 5 and 20 Hz). Asserted: ln(σ_5/σ_20) < ½·ln 2 on every θ DOF (less than
//       half of the independent-evidence shrink, in log), and the means agree within σ_20. Printed: the measured ratios.
//   (c) VOLATILITY: the time-weighted running estimate (λ^k memory, weight k) of a static object after the same time at 5 and 20 Hz;
//       asserted to depend on the rate no more than BASE's per-update memory does (the test hook), both printed.
//   (d) EXISTENCE: a run of absence looks integrated with span = Δt/T₀ reaches the same log-odds after the same time at every rate
//       (N_eff telescopes over the run in nominal looks), and the removal debounce fires at the same TIME, within one frame interval.
//   (e) BIRTH: a tracker candidate accrues birth_evidence × span and is born at the same time (0.8 s = BirthFrames 8 × T₀ = 0.1 s)
//       within one frame interval, at every rate; a frame after a 2 s stall is worth one ordinary frame (EvidenceSpan's bound).
//   (f) NOMINAL RATE = BASE: with span 1 every existence weight is the integer form bit for bit; a frame with dt_s = T₀ predicts
//       exactly as a frame with no elapsed time (dt_s = −1, one nominal period).
// Synthetic only (no worlds/, no dumps). Run: ./elapsed_time_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "countable_elapsed.h"
#include "../../common/existence_belief/existence_belief.h"
#include "../../common/instance_tracker/instance_tracker.h"

using namespace rc;

static int g_fail = 0;
#define CHECK(c, ...) do { if (not (c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr float kT0 = 0.1f;                 // the nominal period (Model.AI2AgeNominalDtS)
static constexpr float tx = 0.30f, ty = -0.255f, tH = 0.62f, tw = 0.51f;
static const float kRates[3] = {5.0f, 10.0f, 20.0f};

static CountableBeliefParams params(bool persistent)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.wall_flush_prior = 0.90f;
    p.room_axis_std    = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;   // nightstand permanence prior
    p.persistent       = persistent;
    p.predict_period_s = kT0;
    p.layer_spread_m   = {0.025f, 0.025f, 0.0f, 0.04f, 0.05f, 0.0f};
    return p;
}

struct Lcg
{
    std::uint64_t s = 0x9E3779B97F4A7C15ull;
    float uniform(float a)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double u = double(s >> 11) * (1.0 / 9007199254740992.0);
        return float((2.0 * u - 1.0) * a);
    }
};

// Camera points on the front face (±4 mm), the staged wall and room axis, the latents parked (ρ = 1).
static CountableFrame camera_frame(Lcg& rng, float dt_s)
{
    const CountableBeliefParams p = params(true);
    CountableFrame f;
    f.dt_s = dt_s;
    const float x0 = tx - 0.5f * tw, y0 = ty - 0.5f * tw;
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 10; ++j)
        f.points.emplace_back(x0 + tw * (i + 0.5f) / 12.0f + rng.uniform(0.004f), y0 + rng.uniform(0.004f),
                              tH * (j + 0.5f) / 10.0f + rng.uniform(0.004f));
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = tH;
    f.wall.ok = true; f.wall.p = Eigen::Vector2f(0, 0); f.wall.n = Eigen::Vector2f(0, -1);
    f.wall.sigma_m = 0.02f; f.wall.length_m = 4.0f;
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {0.5f * pp, 0.5f * pp, ss, ss, ss, 0.5f * yy};
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.sigma_pose = Eigen::Matrix3d(Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal());
    f.robot_xy = Eigen::Vector2f(tx, ty - 0.5f * tw - 1.5f);
    return f;
}

static CountableBelief born(bool persistent)
{
    CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, params(persistent));
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    return b;
}

// (a) process noise over the same elapsed time, any step count
static void test_process_noise()
{
    for (const bool persistent : {true, false})
    {
        // A TEST-ONLY move rate (2000 / day, r ≈ 0.023 / s) so the diffusion is visible above the posterior in 2 s and stays under
        // the class-prior ceiling (the Σ ≤ Σ₀ clamp would otherwise hide it); the legacy path's AI2ProcessStd* as configured.
        CountableBeliefParams p = params(persistent);
        if (persistent) { p.move_rate_per_day = 2000.0f; p.volatility_infer = false; }
        else { p.volatility_infer = false; p.process_std_m = 0.005f; p.process_std_yaw = 0.01f; }
        Eigen::Matrix<float, 6, 1> var[3];
        for (int r = 0; r < 3; ++r)
        {
            CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, p);
            b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
            Lcg rng;
            for (int k = 0; k < 5; ++k) b.update(camera_frame(rng, -1.0f));   // a posterior well under the prior first
            const float dt = 1.0f / kRates[r];
            const int n = int(std::lround(2.0f * kRates[r]));          // 2 s
            for (int k = 0; k < n; ++k) b.predict(dt);
            var[r] = b.covariance().diagonal();
        }
        for (int r : {0, 2})
            for (int i = 0; i < 6; ++i)
            {
                const float rel = std::abs(var[r](i) - var[1](i)) / std::max(1e-30f, var[1](i));
                CHECK(rel < 1e-4f, "(a) %s DOF %d: predicted var after 2 s at %.0f Hz %.9g vs 10 Hz %.9g (rel %.2g)",
                      persistent ? "persistent" : "legacy", i, kRates[r], var[r](i), var[1](i), rel);
            }
        std::printf("(a) %-10s predict-only 2 s: var cx 5/10/20 Hz = %.6g / %.6g / %.6g, var yaw %.6g / %.6g / %.6g\n",
                    persistent ? "persistent" : "legacy", var[0](0), var[1](0), var[2](0), var[0](5), var[1](5), var[2](5));
    }
}

// (b) + (c): the parked posterior and the volatility after 3 s
// BASE's per-update volatility memory (the test hook), for the comparison (c) prints: ω after 3 s parked at each rate
static Eigen::Matrix<float, 6, 1> omega_per_update(float rate)
{
    Lcg rng;
    CountableBeliefParams p = params(true);
    p.volatility_per_update_for_test = true;
    CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, p);
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    const int n = int(std::lround(3.0f * rate));
    for (int k = 0; k < n; ++k) b.update(camera_frame(rng, k == 0 ? -1.0f : 1.0f / rate));
    return b.log_volatility();
}

static void test_posterior()
{
    Eigen::Matrix<float, 6, 1> mean[3], sd[3], omega[3];
    for (int r = 0; r < 3; ++r)
    {
        Lcg rng;
        CountableBelief b = born(true);
        const float dt = 1.0f / kRates[r];
        const int n = int(std::lround(3.0f * kRates[r]));
        for (int k = 0; k < n; ++k) b.update(camera_frame(rng, k == 0 ? -1.0f : dt));
        mean[r] = b.state().vec();
        sd[r] = b.covariance().diagonal().cwiseSqrt();
        omega[r] = b.log_volatility();
        std::printf("(b) %2.0f Hz (%2d frames): cx %.4f cy %.4f H %.4f w %.4f h %.4f yaw %+.4f | sd %.4f %.4f %.4f %.4f %.4f %.4f | "
                    "omega_cx %.3f omega_yaw %.3f\n", kRates[r], n, mean[r](0), mean[r](1), mean[r](2), mean[r](3), mean[r](4),
                    mean[r](5), sd[r](0), sd[r](1), sd[r](2), sd[r](3), sd[r](4), sd[r](5), omega[r](0), omega[r](5));
    }
    const double half_indep = 0.5 * std::log(2.0);   // independent evidence: σ_5/σ_20 = 2
    for (int i = 0; i < 6; ++i)
    {
        const double lr = std::log(double(sd[0](i)) / double(sd[2](i)));
        std::printf("(b) DOF %d: ln(sd_5/sd_20) = %+.4f (independent evidence: %.4f)\n", i, lr, std::log(2.0));
        CHECK(lr < half_indep, "(b) DOF %d: 4x frames shrank sd like independent evidence (ln ratio %.4f >= %.4f)", i, lr, half_indep);
        for (int r : {0, 1})
            CHECK(std::abs(mean[r](i) - mean[2](i)) < sd[2](i), "(b) DOF %d: mean at %.0f Hz %.5f vs 20 Hz %.5f (> sd %.5f)", i,
                  kRates[r], mean[r](i), mean[2](i), sd[2](i));
    }
    // (c) the volatility after the same time: compared in log Q (ω), against the spread the per-update statistic itself has —
    // the difference between consecutive rates must not exceed the difference between the slowest and the fastest's own runs
    // with the step count doubled (an independent-evidence count would move ω by ln of the step ratio, ln 4 ≈ 1.39).
    const Eigen::Matrix<float, 6, 1> w5 = omega_per_update(5.0f), w20 = omega_per_update(20.0f);
    for (int i : {0, 5})
    {
        const double d = std::abs(double(omega[0](i)) - double(omega[2](i)));
        const double d_base = std::abs(double(w5(i)) - double(w20(i)));
        std::printf("(c) omega DOF %d: 5 Hz %.4f, 10 Hz %.4f, 20 Hz %.4f (|5-20| %.4f); BASE's per-update memory: 5 Hz %.4f, 20 Hz %.4f "
                    "(|5-20| %.4f)\n", i, omega[0](i), omega[1](i), omega[2](i), d, w5(i), w20(i), d_base);
        CHECK(d <= d_base, "(c) omega DOF %d: the time-weighted memory depends on the rate MORE than the per-update one (%.4f > %.4f)",
              i, d, d_base);
    }
}

// (d) existence: the same looking time, the same log-odds and the same removal time
static void test_existence()
{
    for (const float rho : {0.0f, 0.477f})
    {
        float L_end[3], t_remove[3];
        for (int r = 0; r < 3; ++r)
        {
            rc::exist::ExistenceBelief b(4.0f, 4.0f);
            rc::exist::RemovalDebounce d;
            rc::exist::RemovalPolicy pol;
            pol.frame_correlation = rho;
            pol.remove_frames = 15.0f;
            rc::exist::arm(b, pol);
            rc::EvidenceSpan es;
            const float dt = 1.0f / kRates[r];
            t_remove[r] = -1.0f;
            float L_at_1s = 0.0f;
            for (int k = 0; k < int(std::lround(6.0f * kRates[r])); ++k)
            {
                const auto ms = std::uint64_t(1000000 + std::lround(1000.0 * k * dt));
                b.set_look_span(es.advance(ms, kT0));
                b.integrate(0.8f, -0.5f);                       // a resolving absence look
                if (std::abs((k + 1) * dt - 1.0f) < 1e-4f) L_at_1s = b.logodds();
                const auto v = rc::exist::decide_removal(b, d, pol, 0.8f, b.look_span());
                if (v.remove and t_remove[r] < 0.0f) t_remove[r] = (k + 1) * dt;
            }
            L_end[r] = L_at_1s;
        }
        std::printf("(d) rho %.3f: L after 1 s 5/10/20 Hz = %.5f / %.5f / %.5f; removal at %.2f / %.2f / %.2f s\n", rho, L_end[0],
                    L_end[1], L_end[2], t_remove[0], t_remove[1], t_remove[2]);
        for (int r : {0, 2})
        {
            // the first look of a run is one nominal look at any rate (no previous interval): at 5 Hz that is half a frame's
            // worth too little, at 20 Hz half too much — the only difference, bounded by one nominal look's increment
            CHECK(std::abs(L_end[r] - L_end[1]) <= 0.8f * 0.5f * 1.0f + 1e-4f, "(d) rho %.3f: L at %.0f Hz %.5f vs 10 Hz %.5f", rho,
                  kRates[r], L_end[r], L_end[1]);
            // removed at the same time within one 5 Hz interval — or not removed within 6 s at every rate (with ρ the run's
            // absence evidence saturates at 1/ρ_eff looks, a property of the correlation model, the same at every rate)
            const bool none = t_remove[0] < 0.0f and t_remove[1] < 0.0f and t_remove[2] < 0.0f;
            CHECK(none or (t_remove[r] > 0.0f and t_remove[1] > 0.0f and std::abs(t_remove[r] - t_remove[1]) <= 1.0f / kRates[0] + 1e-4f),
                  "(d) rho %.3f: removal at %.0f Hz %.3f s vs 10 Hz %.3f s", rho, kRates[r], t_remove[r], t_remove[1]);
        }
    }
    // (f) span 1: the integer form bit for bit
    for (const float rho : {0.0f, 0.477f})
    {
        rc::exist::ExistenceBelief a(0.0f, 4.0f), b(0.0f, 4.0f);
        a.set_frame_correlation(rho); b.set_frame_correlation(rho);
        b.set_look_span(1.0f);
        float La[12], Lb[12];
        for (int k = 0; k < 12; ++k)
        {
            const float lr = (k < 8) ? -0.6f : 0.4f;
            a.integrate(0.7f, lr); b.integrate(0.7f, lr);
            La[k] = a.logodds(); Lb[k] = b.logodds();
            CHECK(La[k] == Lb[k], "(f) span 1 differs from the default at look %d: %.9g vs %.9g", k, La[k], Lb[k]);
        }
        // and against the closed form of the old integer weights N_eff(k) − N_eff(k−1), ambiguity (1 − 0.7)
        float L = 0.0f; int run = 0, sign = 0;
        for (int k = 0; k < 12; ++k)
        {
            const float lr = (k < 8) ? -0.6f : 0.4f;
            const int s = lr > 0.0f ? 1 : -1;
            run = (s == sign) ? run + 1 : 1; sign = s;
            const float rr = rho * 0.3f;
            float w = 1.0f;
            if (not (rr <= 1e-4f or run <= 1))
            {
                const auto ne = [&](int n) { return n <= 0 ? 0.0f : static_cast<float>(n) / (1.0f + (n - 1) * rr); };
                w = std::max(0.0f, ne(run) - ne(run - 1));
            }
            L = std::clamp(L + 0.7f * lr * w, -4.0f, 4.0f);
            CHECK(L == La[k], "(f) rho %.3f look %d: %.9g vs the integer form %.9g", rho, k, La[k], L);
        }
    }
}

// (e) birth: the tracker candidate matures after the same looking time
static void test_birth()
{
    float t_birth[3];
    for (int r = 0; r < 3; ++r)
    {
        rc::InstanceTracker tr;
        rc::TrackerParams tp;
        tp.birth_frames = 8.0f;
        tp.death_frames = 1 << 30;
        tr.set_params(tp);
        rc::EvidenceSpan es;
        const float dt = 1.0f / kRates[r];
        t_birth[r] = -1.0f;
        for (int k = 0; k < int(std::lround(3.0f * kRates[r])) and t_birth[r] < 0.0f; ++k)
        {
            const auto ms = std::uint64_t(5000000 + std::lround(1000.0 * k * dt));
            rc::DetectionView dv;
            dv.xy = Eigen::Vector2f(1.0f, 2.0f);
            dv.slice_index = 0;
            dv.birth_evidence = es.advance(ms, kT0);
            const auto res = tr.update({}, {dv});
            if (not res.births.empty()) t_birth[r] = k * dt;   // seconds since the first look
        }
    }
    std::printf("(e) birth after %.2f / %.2f / %.2f s at 5/10/20 Hz (BirthFrames 8 x T0 = 0.8 s, less the first look's nominal span)\n",
                t_birth[0], t_birth[1], t_birth[2]);
    for (int r : {0, 2})
        CHECK(t_birth[r] >= 0.0f and std::abs(t_birth[r] - t_birth[1]) <= 1.0f / kRates[0] + 1e-4f,
              "(e) birth at %.0f Hz %.3f s vs 10 Hz %.3f s", kRates[r], t_birth[r], t_birth[1]);
    // a stall: 10 Hz, then 2 s of nothing, then a frame — worth one ordinary frame, not 20
    rc::EvidenceSpan es;
    es.advance(1000, kT0); es.advance(1100, kT0); es.advance(1200, kT0);
    const float after_stall = es.advance(3200, kT0);
    std::printf("(e) a frame after a 2 s stall is worth %.3f nominal looks\n", after_stall);
    CHECK(std::abs(after_stall - 1.0f) < 1e-5f, "(e) stall frame worth %.4f looks (want 1)", after_stall);
}

// (f) a frame whose elapsed time is exactly T₀ predicts exactly like one with no elapsed time (one nominal period)
static void test_nominal_is_base()
{
    for (const bool persistent : {true, false})
    {
        Lcg r1, r2;
        CountableBelief a = born(persistent), b = born(persistent);
        for (int k = 0; k < 6; ++k)
        {
            a.update(camera_frame(r1, -1.0f));
            b.update(camera_frame(r2, k == 0 ? -1.0f : kT0));
        }
        const bool same = a.state().vec() == b.state().vec() and a.covariance() == b.covariance();
        CHECK(same, "(f) %s: dt_s = T0 differs from the nominal step", persistent ? "persistent" : "legacy");
        std::printf("(f) %-10s dt_s = T0 vs unknown (one nominal period): %s\n", persistent ? "persistent" : "legacy",
                    same ? "bit-identical" : "DIFFERENT");
    }
}

int main()
{
    test_process_noise();
    test_nominal_is_base();
    test_existence();
    test_birth();
    test_posterior();
    std::printf("elapsed_time_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
