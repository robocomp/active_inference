// elapsed_time_test — ET1: every per-step quantity of the object engine runs on CAPTURE time, not on a cycle count.
//
// Fix round 1 (owner rulings 12-05): one clock (capture time, sim time under Webots at any real-time factor); a look is worth its
// share of N_eff under the mask detector's MEASURED frame correlation (AR(1), T_c = −Δt_m / ln ρ; common/capture_clock); the
// first look counts by the same model. Cases:
//   (a) PROCESS NOISE: the same predicted covariance after the same capture time at 5/10/20 Hz, persistent and legacy paths.
//   (b) POSTERIOR: a parked static nightstand for 3 s at 5/10/20 Hz. The tolerance, stated (review M2): the model splits a frame's
//       information into the common-mode latent b_cam (carried at ρ = 1 while parked: repeated frames add NOTHING to it) and the
//       per-point noise (independent per frame: it DOES count frames — the posterior's per-point part is NOT yet on elapsed time,
//       an open model inconsistency recorded in the ET1 report). The two hypotheses predict ln(σ₅/σ₂₀) = 0 (all saturated) and
//       ln 2 (all independent); the check is which one the model is nearer, ln(σ₅/σ₂₀) < ½ ln 2 — a decision between the two
//       hypotheses, not a fitted bound. The means agree within σ₂₀.
//   (c) VOLATILITY: ω after the same time at 5 and 20 Hz. The rate-free memory predicts Δω = 0, a per-update memory ln 4 (the step
//       ratio); the check is the same decision, |Δω| < ½ ln 4.
//   (d) EXISTENCE / (e) BIRTH: the worker's own per-tick plumbing (countable_elapsed.h: AgentClocks, LookSpan) at 5/10/20 Hz,
//       ±20 % jitter, alternating 50/150 ms, a 2 s stall and a real-time factor of 0.5: birth (one threshold) and removal (two in
//       sequence: L's boundary, then the debounce) happen at the same CAPTURE time as the steady 10 Hz stream within one capture
//       interval of the stream under test per threshold (an event can only fall on a frame), and exactly the same at
//       RTF 0.5; the cooldown (200 nominal periods) expires at 20 capture-seconds at both RTFs. The look after a stall is worth
//       more than an ordinary frame and less than one independent look.
//   (g) STALE AGING (review M5): BeliefClock + SceneClock with 10 Hz frames, 50 ms latency, 20 Hz ticks, 20 Hz LiDAR stamps and a
//       1 s mask stall, at RTF 1 and 0.5: the predicted + aged capture time equals the elapsed capture time (nothing counted twice
//       or lost), and a persistent belief aged through the same sequence has the covariance of one predict over the total.
//   (f) NOMINAL RATE = BASE: span 1 is the integer existence form bit for bit; dt_s = T₀ predicts as one nominal period.
// Synthetic only (no worlds/, no dumps). Run: ./elapsed_time_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "countable_elapsed.h"
#include "../../common/capture_clock/capture_clock.h"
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

// (b) + (c): the parked posterior and the volatility after 3 s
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
        std::printf("(b) %2.0f Hz (%2d frames): cx %.4f cy %.4f H %.4f w %.4f h %.4f yaw %+.4f | sd %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    kRates[r], n, mean[r](0), mean[r](1), mean[r](2), mean[r](3), mean[r](4), mean[r](5), sd[r](0), sd[r](1),
                    sd[r](2), sd[r](3), sd[r](4), sd[r](5));
    }
    const double half_indep = 0.5 * std::log(2.0);
    for (int i = 0; i < 6; ++i)
    {
        const double lr = std::log(double(sd[0](i)) / double(sd[2](i)));
        std::printf("(b) DOF %d: ln(sd_5/sd_20) = %+.4f (saturated 0, independent %.4f)\n", i, lr, std::log(2.0));
        CHECK(lr < half_indep, "(b) DOF %d: nearer the independent-evidence hypothesis (ln ratio %.4f >= %.4f)", i, lr, half_indep);
        for (int r : {0, 1})
            CHECK(std::abs(mean[r](i) - mean[2](i)) < sd[2](i), "(b) DOF %d: mean at %.0f Hz %.5f vs 20 Hz %.5f (> sd %.5f)", i,
                  kRates[r], mean[r](i), mean[2](i), sd[2](i));
    }
    for (int i : {0, 5})
    {
        const double d = std::abs(double(omega[0](i)) - double(omega[2](i)));
        std::printf("(c) omega DOF %d: 5 Hz %.4f, 10 Hz %.4f, 20 Hz %.4f (|5-20| %.4f; rate-free 0, per-update ln 4 = %.4f)\n",
                    i, omega[0](i), omega[1](i), omega[2](i), d, std::log(4.0));
        CHECK(d < 0.5 * std::log(4.0), "(c) omega DOF %d nearer the per-update hypothesis (%.4f)", i, d);
    }
}

// ── (d) (e): the worker's per-tick plumbing on a capture schedule ─────────────────────────────────────────────────────────────
static const capture::LookCorrelation kChair = capture::LookCorrelation::from_lag(0.7106f, 0.159f);   // the measured chair ρ

struct Outcome { double t_birth = -1, t_remove = -1, t_cooldown = -1; float max_interval = 0; double looks_3s = 0; };

// Captures at `cap` (capture seconds, increasing). The agent ticks at 40 Hz of WALL time (faster than every stream); capture time = wall · rtf; a frame is in
// the packet once its capture time has passed (no latency here: (g) has it). Per tick, as the worker: the scene clock observes the
// packet's stamp; a NEW packet advances the mask look (birth evidence, existence evaluation); the tick span counts the cooldown.
static Outcome simulate(const std::vector<double>& cap, double rtf, const capture::LookCorrelation& corr)
{
    Outcome o;
    for (std::size_t i = 1; i < cap.size(); ++i) o.max_interval = std::max(o.max_interval, float(cap[i] - cap[i - 1]));
    AgentClocks clocks;
    LookSpan eval_look;
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tr.set_params(tp);
    rc::exist::ExistenceBelief ex(4.0f, 4.0f);
    rc::exist::RemovalDebounce deb;
    rc::exist::RemovalPolicy pol; pol.remove_frames = 15.0f;
    rc::exist::arm(ex, pol);
    float cooldown = 200.0f;
    double looks = 0;
    std::uint64_t last_pkt = 0;
    const std::uint64_t base_ms = 1'000'000;
    std::size_t next = 0;
    std::optional<std::uint64_t> pkt;
    for (int tick = 0; tick < 400000; ++tick)
    {
        const double now = tick * 0.025 * rtf;   // capture seconds
        while (next < cap.size() and cap[next] <= now + 1e-9) pkt = base_ms + std::uint64_t(std::llround(cap[next++] * 1000.0));
        if (pkt) clocks.scene.observe(*pkt);
        const bool fresh = pkt and *pkt != last_pkt;
        clocks.tick(kT0);
        if (cooldown > 0.0f) { cooldown = std::max(0.0f, cooldown - clocks.tick_span); if (cooldown == 0.0f and o.t_cooldown < 0) o.t_cooldown = (clocks.scene.now_ms - base_ms) * 1e-3; }
        if (pkt)
        {
            const float span = fresh ? clocks.mask_look.advance(*pkt, corr, kT0) : 0.0f;
            const double t = (*pkt - base_ms) * 1e-3;
            if (fresh and t <= 3.0 + 1e-9) looks += span;
            if (o.t_birth < 0)
            {
                rc::DetectionView dv; dv.xy = Eigen::Vector2f(1.0f, 2.0f); dv.slice_index = 0; dv.birth_evidence = span;
                if (not tr.update({}, {dv}).births.empty()) o.t_birth = t;
            }
            if (fresh and o.t_remove < 0)
            {
                const float es = eval_look.advance(*pkt, corr, kT0);
                ex.set_look_span(es);
                ex.integrate(0.8f, -0.5f);
                if (rc::exist::decide_removal(ex, deb, pol, 0.8f, es).remove) o.t_remove = t;
            }
            last_pkt = *pkt;
        }
        if (o.t_birth >= 0 and o.t_remove >= 0 and o.t_cooldown >= 0 and next >= cap.size()) break;
        if (next >= cap.size() and now > cap.back() + 30.0) break;
    }
    o.looks_3s = looks;
    return o;
}

static std::vector<double> steady(double hz, double T) { std::vector<double> c; for (int k = 0; k * (1.0 / hz) <= T + 1e-9; ++k) c.push_back(k / hz); return c; }

static void test_streams()
{
    const double T = 40.0;
    const Outcome ref = simulate(steady(10.0, T), 1.0, kChair);
    struct Case { const char* name; std::vector<double> cap; double rtf; };
    std::vector<Case> cases;
    cases.push_back({"5 Hz", steady(5.0, T), 1.0});
    cases.push_back({"20 Hz", steady(20.0, T), 1.0});
    {   // ±20 % uniform jitter around 10 Hz
        Lcg rng; std::vector<double> c{0.0};
        while (c.back() < T) c.push_back(c.back() + 0.1 * (1.0 + double(rng.uniform(0.2f))));
        cases.push_back({"10 Hz +-20% jitter", c, 1.0});
    }
    {   // alternating 50 / 150 ms
        std::vector<double> c{0.0}; bool a = true;
        while (c.back() < T) { c.push_back(c.back() + (a ? 0.05 : 0.15)); a = not a; }
        cases.push_back({"alternating 50/150 ms", c, 1.0});
    }
    cases.push_back({"10 Hz at RTF 0.5", steady(10.0, T), 0.5});
    std::printf("(d/e) chair T_c = %.3f s (rho 0.7106 at 159 ms, in-sample); t0 = tanh(T0/2Tc) = %.4f\n", kChair.tc_s,
                std::tanh(kT0 / (2.0f * kChair.tc_s)));
    std::printf("(d/e) %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f\n", "steady 10 Hz", ref.t_birth,
                ref.t_remove, ref.t_cooldown, ref.looks_3s);
    for (const auto& c : cases)
    {
        const Outcome o = simulate(c.cap, c.rtf, kChair);
        std::printf("(d/e) %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f (%+.2f%%)\n", c.name, o.t_birth,
                    o.t_remove, o.t_cooldown, o.looks_3s, 100.0 * (o.looks_3s / ref.looks_3s - 1.0));
        const double tol = std::max(o.max_interval, 0.1f) + 1e-6;   // one capture interval of the stream under test
        CHECK(o.t_birth >= 0 and std::abs(o.t_birth - ref.t_birth) <= tol, "(e) %s: birth at %.3f s vs %.3f s", c.name, o.t_birth, ref.t_birth);
        // removal is TWO thresholds in sequence (L crosses the boundary, then the debounce fills), each reached only on a frame of the
        // stream: up to one capture interval each
        CHECK(o.t_remove >= 0 and std::abs(o.t_remove - ref.t_remove) <= 2.0 * tol, "(d) %s: removal at %.3f s vs %.3f s", c.name, o.t_remove, ref.t_remove);
        CHECK(std::abs(o.t_cooldown - 20.0) <= tol, "(cooldown) %s: expired at %.3f capture-s (want 20)", c.name, o.t_cooldown);
        if (c.rtf != 1.0)
            CHECK(o.t_birth == ref.t_birth and o.t_remove == ref.t_remove, "(RTF) %s: birth/removal in capture time differ from RTF 1", c.name);
    }
    // the stall: 10 Hz, 2 s of nothing, then a frame — more than an ordinary frame, less than one independent look
    LookSpan ls;
    ls.advance(1'000'000, kChair, kT0); ls.advance(1'000'100, kChair, kT0);
    const float ordinary = ls.advance(1'000'200, kChair, kT0);
    const float after = ls.advance(1'002'200, kChair, kT0);
    const float one_independent = 1.0f / std::tanh(kT0 / (2.0f * kChair.tc_s));
    std::printf("(e) stall: an ordinary frame %.3f nominal looks, the frame after a 2 s stall %.3f, one independent look %.3f\n", ordinary,
                after, one_independent);
    CHECK(std::abs(ordinary - 1.0f) < 1e-6f, "(e) a frame at T0 is worth %.6f nominal looks (want 1)", ordinary);
    CHECK(after > ordinary and after < one_independent, "(e) stall frame worth %.3f (want in (1, %.3f))", after, one_independent);
    // and a stalled stream's birth/removal still lands within the stall of the steady stream (the stall is the interval)
    std::vector<double> c = steady(10.0, 0.3);
    for (const double t : steady(10.0, T)) if (t >= 2.3) c.push_back(t);
    const Outcome o = simulate(c, 1.0, kChair);
    std::printf("(d/e) %-24s birth %.3f s  removal %.3f s\n", "2 s stall at 0.3 s", o.t_birth, o.t_remove);
    CHECK(o.t_birth >= 0 and o.t_birth <= ref.t_birth + 2.0 + 1e-6, "(e) stall: birth at %.3f s", o.t_birth);
}

// (g) stale aging plumbing: BeliefClock + SceneClock, frames late by 50 ms, ticks at 20 Hz, LiDAR stamps at 20 Hz, a 1 s mask stall
static void test_stale_plumbing()
{
    for (const double rtf : {1.0, 0.5})
    {
        BeliefClock bc;
        capture::SceneClock scene;
        CountableBeliefParams p = params(true); p.move_rate_per_day = 2000.0f; p.volatility_infer = false;   // visible diffusion
        CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, p);
        b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
        Lcg rng;
        for (int k = 0; k < 5; ++k) b.update(camera_frame(rng, -1.0f));
        CountableBelief ref = b;
        const std::uint64_t base = 2'000'000;
        double predicted = 0.0, aged = 0.0, first = -1.0;
        std::uint64_t last_mask = 0;
        bool negative = false;
        for (int tick = 0; tick < int(4.0 / (0.05 * rtf)); ++tick)
        {
            const double now = tick * 0.05 * rtf;                                     // capture seconds
            scene.observe(base + std::uint64_t(std::llround(std::floor(now / 0.05) * 50.0)));   // LiDAR at 20 Hz
            // the newest mask captured ≥ 50 ms ago, 10 Hz, none captured in [1.5, 2.5)
            double cap = std::floor((now - 0.05) / 0.1) * 0.1;
            while (cap >= 1.5 - 1e-9 and cap < 2.5 - 1e-9) cap -= 0.1;
            const std::uint64_t mask = cap >= 0.0 ? base + std::uint64_t(std::llround(cap * 1000.0)) : 0;
            if (mask) scene.observe(mask);
            if (mask and mask != last_mask)
            {   // fresh path
                const float dt = bc.on_capture(mask);
                if (first < 0.0) first = cap;
                if (dt < -0.5f) {}                       // the first: one nominal period (not part of the elapsed sum)
                else { predicted += dt; negative = negative or dt < 0.0f; if (dt > 0.0f) b.predict(dt); }
                last_mask = mask;
            }
            else
            {   // stale path
                const float dt = bc.on_stale(scene);
                if (dt > 0.0f) { aged += dt; b.inflate_for_age(dt, kT0); }
                negative = negative or (dt < 0.0f and bc.ms != 0);
            }
        }
        const double elapsed = (bc.ms - base) * 1e-3 - first;
        std::printf("(g) RTF %.1f: predicted %.3f s + aged %.3f s = %.3f s; the belief clock covered %.3f s of capture time\n", rtf,
                    predicted, aged, predicted + aged, elapsed);
        CHECK(not negative, "(g) RTF %.1f: a negative interval", rtf);
        CHECK(std::abs(predicted + aged - elapsed) < 1e-3, "(g) RTF %.1f: predicted+aged %.4f vs elapsed %.4f", rtf, predicted + aged, elapsed);
        CHECK(bc.ms <= scene.now_ms, "(g) RTF %.1f: the belief clock ran ahead of the scene", rtf);
        ref.predict(float(elapsed));
        const float rel = std::abs(b.covariance()(0, 0) - ref.covariance()(0, 0)) / ref.covariance()(0, 0);
        std::printf("(g) RTF %.1f: var cx aged through the sequence %.6g vs one predict over the total %.6g (rel %.2g)\n", rtf,
                    b.covariance()(0, 0), ref.covariance()(0, 0), rel);
        CHECK(rel < 1e-4f, "(g) RTF %.1f: the aged covariance differs from one predict over the total (rel %.3g)", rtf, rel);
    }
}

// (f) a frame whose elapsed time is exactly T₀ predicts exactly like one with no elapsed time (one nominal period), and span 1
// is the integer existence form bit for bit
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
    for (const float rho : {0.0f, 0.477f})
    {
        rc::exist::ExistenceBelief a(0.0f, 4.0f), b(0.0f, 4.0f);
        a.set_frame_correlation(rho); b.set_frame_correlation(rho);
        b.set_look_span(1.0f);
        float L = 0.0f; int run = 0, sign = 0;
        for (int k = 0; k < 12; ++k)
        {
            const float lr = (k < 8) ? -0.6f : 0.4f;
            a.integrate(0.7f, lr); b.integrate(0.7f, lr);
            CHECK(a.logodds() == b.logodds(), "(f) span 1 differs from the default at look %d", k);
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
            CHECK(L == a.logodds(), "(f) rho %.3f look %d: %.9g vs the integer form %.9g", rho, k, a.logodds(), L);
        }
    }
    // the look span at Δt = T₀ is exactly 1 for every T_c, and T_c → 0 counts frames
    for (const float tc : {0.05f, 0.5f, 2.0f})
    {
        capture::LookCorrelation c; c.tc_s = tc;
        CHECK(c.nominal_span(kT0, kT0) == 1.0f, "(f) T_c %.2f: span at T0 = %.9g", tc, c.nominal_span(kT0, kT0));
    }
}

int main()
{
    test_process_noise();
    test_nominal_is_base();
    test_streams();
    test_stale_plumbing();
    test_posterior();
    std::printf("elapsed_time_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
