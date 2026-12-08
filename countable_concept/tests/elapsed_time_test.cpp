// elapsed_time_test — ET1: every per-step quantity of the object engine runs on SCENE time, not on a cycle count.
//
// Rulings 12-05 (fix rounds 1-2): one clock — scene time, the producer's WALL capture stamps mapped through its sim rate
// (common/capture_clock: SceneTime); a look is worth the N_eff it raises under the mask detector's MEASURED within-cell ACF
// (LookAcf/LookHistory; the ACF is not exponential, so no tanh); one history per object per channel. Cases:
//   (a) PROCESS NOISE: the same predicted covariance after the same scene time at 5/10/20 Hz, persistent and legacy paths.
//   (b) POSTERIOR: a parked static nightstand for 3 s at 5/10/20 Hz, each frame's camera likelihood tempered by its nominal-look
//       span (FX1); |ln(σ₅/σ₂₀)| ≤ ½|ln(U₂₀/U₅)|, the share of the information the measured ACF assigns differently to the two
//       rates; the means agree within σ₂₀.
//   (c) VOLATILITY: |Δω| between 5 and 20 Hz < ½ ln 4 (rate-free 0 vs a per-update memory's ln 4).
//   (d/e) EXISTENCE / BIRTH through the worker's own clocks and the shared tracker (per-candidate looks), on the chair's OWN measured
//       (unshrunk) ACF — a mechanism fixture since fix round 4, see chair_raw_acf — at 5/10/20 Hz, ±20 % jitter, alternating
//       50/150 ms, a 2 s stall, and RTF 0.5 (producer wall stamps, (wall, sim) twist samples): at the SAME mean rate (jitter,
//       alternation) birth within one capture interval and removal within two of steady 10 Hz; identical in scene time at RTF 0.5;
//       the cooldown expires at 20 scene-s. Steady 5/20 Hz against 10 Hz is the ACF's property: pinned per class in (k) (FX1).
//   (j) SPARSE LOOKS: chair looks 1 s apart are not born on the second look (round 1's AR(1) did); the look they are born on printed.
//   (h) PER-CHANNEL (N1): mask (150 ms latency) and LiDAR (20 ms) interleaved in arrival order: the mask channel's evidence equals
//       the mask-only run; StreamClock tells a repeat from an out-of-order stamp.
//   (g) STALE AGING: BeliefClock + SceneTime, 50 ms latency, 20 Hz ticks, a 1 s stall, RTF 1 and 0.5: predicted + aged = elapsed
//       scene time; (i) the mask dead with the LiDAR down: odometry stamps alone keep scene time, and Σ, moving.
//   (k) EVERY CLASS: birth/removal at 5/10/20 Hz on each class's ACF (bins shrunk to the pool by their EFFECTIVE pairs), PINNED, and the pooled one, printed — the
//       flat ACFs' rate dependence is the measurement's answer, reported; and why the weighted accumulations stay in nominal looks.
//   (l) EPOCHS (C-a): frames before the first twist sample, a twist arriving late, a simulator restart mid-run: nothing freezes,
//       nothing jumps (the largest single interval is one frame).
//   (b2) LIDAR-ONLY POSTERIOR (FX2): the parked case on LiDAR-only sweeps, the beam tempered by the LiDAR's own ACF; the same bound.
//   (n) FIT WEIGHTS (FX2): an out-of-order capture keeps its own span. (o) DETECTION AGE (FX2): nominal periods on the scene clock.
//   (m) DETECTION_ALIVE (FX1): false DetectionAliveMaxFrames × T₀ of scene time after the last detection, at RTF 1 and 0.5.
//   (f) NOMINAL RATE = BASE: span 1 is the integer existence form bit for bit; dt_s = T₀ predicts as one nominal period; at steady
//       T₀ every look is one nominal look under the measured ACF.
// Synthetic, plus the in-sample ACF table (common/concept_manifest/mask_acf_by_time.csv). No worlds/. Run: ./elapsed_time_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <charconv>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <cstdlib>
#include <optional>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "countable_elapsed.h"
#include "../../common/capture_clock/capture_clock.h"
#include "../../common/capture_clock/mask_detection_table.h"
#include "../../common/existence_belief/existence_belief.h"
#include "../../common/instance_tracker/instance_tracker.h"
#include "beam_fixture.h"   // FX2: the LiDAR-only parked case (the beam belief tests' Helios sweep)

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

// A class's MEASURED within-cell ACF (common/concept_manifest/mask_acf_by_time.csv, in-sample, thin bins shrunk to the pool), as the
// agent loads it. An unknown class name gives the POOLED ACF.
static const capture::LookAcf& acf_of(const std::string& cls)
{
    static std::map<std::string, capture::LookAcf> cache;
    if (const auto it = cache.find(cls); it != cache.end()) return it->second;
    std::string why;
    const auto la = capture::load_look_acf(ACF_CSV, cls, kT0, &why);
    if (not la) { std::printf("FATAL: %s\n", why.c_str()); std::exit(2); }
    std::printf("%s ACF: %s\n", cls.c_str(), la->note.c_str());
    return cache.emplace(cls, la->acf).first->second;
}

// (b) + (c): the parked posterior and the volatility after 3 s
static void test_posterior()
{
    Eigen::Matrix<float, 6, 1> mean[3], sd[3], omega[3];
    double U[3] = {0, 0, 0};   // FX1: the nominal looks the camera history reached over the window
    // FX1: each frame's camera likelihood tempered by its nominal-look span under the class's measured ACF, as the fitter does
    // (CountableFrame::look_weight = the instance's camera LookHistory span)
    const capture::LookAcf& acf = acf_of("nightstand");
    for (int r = 0; r < 3; ++r)
    {
        Lcg rng;
        CountableBelief b = born(true);
        const float dt = 1.0f / kRates[r];
        const int n = int(std::lround(3.0f * kRates[r]));
        capture::SceneTime st; st.set_hardware();
        capture::LookHistory h;
        for (int k = 0; k < n; ++k)
        {
            CountableFrame f = camera_frame(rng, k == 0 ? -1.0f : dt);
            f.look_weight = h.add(1'000'000 + std::uint64_t(std::lround(1000.0 * k / kRates[r])), st, acf);
            b.update(f);
        }
        U[r] = h.u;
        mean[r] = b.state().vec();
        sd[r] = b.covariance().diagonal().cwiseSqrt();
        omega[r] = b.log_volatility();
        std::printf("(b) %2.0f Hz (%2d frames): cx %.4f cy %.4f H %.4f w %.4f h %.4f yaw %+.4f | sd %.4f %.4f %.4f %.4f %.4f %.4f\n",
                    kRates[r], n, mean[r](0), mean[r](1), mean[r](2), mean[r](3), mean[r](4), mean[r](5), sd[r](0), sd[r](1),
                    sd[r](2), sd[r](3), sd[r](4), sd[r](5));
    }
    const double half_indep = 0.5 * std::log(2.0);
    // FX1: the tolerance the model implies. Tempered, the camera's information over the window is Σ span = U (the nominal looks the
    // history reached) times one nominal look's; the shared parts (the latents, the class anchors) do not depend on the rate. So a
    // DOF's σ can differ between 5 and 20 Hz by at most the white part's share, ½·|ln(U₂₀/U₅)|, the whole of it only for a DOF the
    // white residual alone decides. (Before FX1 the per-point likelihood counted frames: w 0.1330, h 0.1277.)
    const double tol_u = 0.5 * std::abs(std::log(U[2] / U[0]));
    std::printf("(b) nominal looks over the window: 5 Hz %.3f, 10 Hz %.3f, 20 Hz %.3f -> tolerance 1/2|ln(U20/U5)| = %.4f\n", U[0], U[1],
                U[2], tol_u);
    for (int i = 0; i < 6; ++i)
    {
        const double lr = std::log(double(sd[0](i)) / double(sd[2](i)));
        std::printf("(b) DOF %d: ln(sd_5/sd_20) = %+.4f (rate-free 0, every frame independent %.4f)\n", i, lr, std::log(2.0));
        CHECK(lr < half_indep, "(b) DOF %d: nearer the independent-evidence hypothesis (ln ratio %.4f >= %.4f)", i, lr, half_indep);
        CHECK(std::abs(lr) <= tol_u, "(b) DOF %d: |ln(sd_5/sd_20)| = %.4f beyond the tempered model's %.4f", i, std::abs(lr), tol_u);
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
static const capture::LookAcf& chair_acf() { return acf_of("chair"); }
// The chair's OWN measured bins, NOT shrunk (fix round 4): the (d/e) MECHANISM fixture. With each bin's precision taken as its
// effective pairs (pairs / block length, re-review 3 I-b) the deployed chair ACF shrinks to near the pool, whose flat early bins make
// 5 Hz count fewer looks than 10 Hz — a property of the ACF, reported per class in (k), not of the clocks. (d/e) tests the clocks
// (jitter, alternation, stall, RTF) and needs an ACF that DECAYS over the rates compared, which the chair's own measurement does.
static const capture::LookAcf& chair_raw_acf()
{
    static const capture::LookAcf acf = []
    {
        std::ifstream f(ACF_CSV);
        std::vector<double> centre, value, pairs;
        std::string line;
        while (std::getline(f, line))
        {
            if (not line.starts_with("chair,acf,")) continue;
            std::vector<std::string> c; std::size_t p = 0;
            for (;;) { const auto q = line.find(',', p); c.push_back(line.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; }
            long lo = 0, hi = 0; double n = 0, v = 0, blk = 1;
            const auto num = [](const std::string& s, auto& out) { return std::from_chars(s.data(), s.data() + s.size(), out).ec == std::errc{}; };
            if (c.size() < 7 or not num(c[2], lo) or not num(c[3], hi) or not num(c[5], n) or c[6].empty() or not num(c[6], v)) continue;
            if (c.size() >= 8 and not c[7].empty()) num(c[7], blk);
            centre.push_back(0.5e-3 * double(lo + hi)); value.push_back(v); pairs.push_back(n / std::max(blk, 1.0));
        }
        if (centre.empty()) { std::printf("FATAL: no chair rows in %s\n", ACF_CSV); std::exit(2); }
        return capture::LookAcf::from_bins(centre, value, pairs, kT0);
    }();
    return acf;
}

struct Outcome { double t_birth = -1, t_remove = -1, t_cooldown = -1; float max_interval = 0; double looks_3s = 0; };

// Frames captured at SCENE times `cap` (s). The producer stamps them with its WALL clock: wall = scene / rtf (a simulator running at
// rtf of real time) and ships (wall, sim) twist samples at 20 Hz of wall time from `twist_from_s` of wall time on (before that: no
// sample — the startup race). `restart_at_s` (wall s, < 0 = none): the simulator is reset there, sim time restarts from 0. The agent
// ticks at 40 Hz of WALL time and keeps only RAW stamps (SceneTime). Per tick, as the worker: the newest frame captured is the
// packet; a NEW packet is a look — the tracker's candidate weighs it on its own history (TrackerParams::look_acf/scene,
// DetectionView::wall_ms), the existence mask channel on the instance's; the tick span counts the cooldown. Times are SCENE seconds
// from the first frame (after a restart: from the restart).
static Outcome simulate(const std::vector<double>& cap, double rtf, const capture::LookAcf& acf, double twist_from_s = 0.0,
                        double restart_at_s = -1.0)
{
    Outcome o;
    for (std::size_t i = 1; i < cap.size(); ++i) o.max_interval = std::max(o.max_interval, float(cap[i] - cap[i - 1]));
    AgentClocks clocks;
    capture::LookHistory ex_looks;
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tp.look_acf = &acf; tp.scene = &clocks.scene; tr.set_params(tp);
    rc::exist::ExistenceBelief ex(4.0f, 4.0f);
    rc::exist::RemovalDebounce deb;
    rc::exist::RemovalPolicy pol; pol.remove_frames = 15.0f;
    rc::exist::arm(ex, pol);
    float cooldown = 200.0f;
    double looks = 0, cooldown_scene = 0;
    std::uint64_t last_pkt = 0;
    const double wall0 = 1'700'000'000.0;    // producer wall epoch (s)
    const double sim0  = 1'000.0;            // its sim clock at wall0 (s)
    const auto wall_ms = [&](double scene_s) { return std::uint64_t(std::llround((wall0 + scene_s / rtf) * 1000.0)); };
    std::size_t next = 0;
    std::optional<std::uint64_t> pkt;
    for (int tick = 0; tick < 400000; ++tick)
    {
        const double wall_now = tick * 0.025;                 // wall seconds since wall0
        const double scene_now = wall_now * rtf;
        const bool after_restart = restart_at_s >= 0.0 and wall_now >= restart_at_s;
        const double sim_now = after_restart ? (wall_now - restart_at_s) * rtf + 0.001 : sim0 + scene_now;
        if (tick % 2 == 0 and wall_now >= twist_from_s)       // 20 Hz twist samples: (wall, sim)
            clocks.scene.observe_twist(std::int64_t(std::llround((wall0 + wall_now) * 1000.0)), std::int64_t(std::llround(sim_now * 1000.0)));
        while (next < cap.size() and cap[next] <= scene_now + 1e-9) pkt = wall_ms(cap[next++]);
        if (pkt) clocks.scene.observe_wall(*pkt);
        const bool fresh = pkt and *pkt != last_pkt;
        clocks.tick(kT0);
        cooldown_scene += clocks.tick_span * kT0;
        if (cooldown > 0.0f)
        {
            cooldown = std::max(0.0f, cooldown - clocks.tick_span);
            if (cooldown == 0.0f and o.t_cooldown < 0) o.t_cooldown = cooldown_scene;
        }
        if (pkt)
        {
            const double t = double(*pkt) * 1e-3 - wall0;   // wall seconds of the frame
            const double t_scene = t * rtf;
            if (o.t_birth < 0)
            {
                rc::DetectionView dv; dv.xy = Eigen::Vector2f(1.0f, 2.0f); dv.slice_index = 0;
                dv.birth_evidence = fresh ? 1.0f : 0.0f; dv.wall_ms = fresh ? *pkt : 0;
                if (not tr.update({}, {dv}).births.empty()) o.t_birth = t_scene;
            }
            if (fresh)
            {
                const float es = ex_looks.add(*pkt, clocks.scene, acf);
                if (t_scene <= 3.0 + 1e-6) looks += es;
                if (o.t_remove < 0)
                {
                    ex.set_look_span(es);
                    ex.integrate(0.8f, -0.5f);
                    if (rc::exist::decide_removal(ex, deb, pol, 0.8f, es).remove) o.t_remove = t_scene;
                }
            }
            last_pkt = *pkt;
        }
        if (o.t_birth >= 0 and o.t_remove >= 0 and o.t_cooldown >= 0 and next >= cap.size()) break;
        if (next >= cap.size() and scene_now > cap.back() + 30.0) break;
    }
    o.looks_3s = looks;
    return o;
}

static std::vector<double> steady(double hz, double T) { std::vector<double> c; for (int k = 0; k * (1.0 / hz) <= T + 1e-9; ++k) c.push_back(k / hz); return c; }

static void test_streams()
{
    const capture::LookAcf& acf = chair_raw_acf();   // the mechanism fixture (see chair_raw_acf); the deployed per-class ACFs: (k)
    const double T = 40.0;
    const Outcome ref = simulate(steady(10.0, T), 1.0, acf);
    struct Case { const char* name; std::vector<double> cap; double rtf; };
    std::vector<Case> cases;
    cases.push_back({"5 Hz", steady(5.0, T), 1.0});
    cases.push_back({"20 Hz", steady(20.0, T), 1.0});
    {   Lcg rng; std::vector<double> c{0.0};
        while (c.back() < T) c.push_back(c.back() + 0.1 * (1.0 + double(rng.uniform(0.2f))));
        cases.push_back({"10 Hz +-20% jitter", c, 1.0}); }
    {   std::vector<double> c{0.0}; bool a = true;
        while (c.back() < T) { c.push_back(c.back() + (a ? 0.05 : 0.15)); a = not a; }
        cases.push_back({"alternating 50/150 ms", c, 1.0}); }
    cases.push_back({"10 Hz at RTF 0.5", steady(10.0, T), 0.5});
    std::printf("(d/e) chair %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f\n", "steady 10 Hz", ref.t_birth,
                ref.t_remove, ref.t_cooldown, ref.looks_3s);
    for (const auto& c : cases)
    {
        const Outcome o = simulate(c.cap, c.rtf, acf);
        std::printf("(d/e) chair %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f (%+.2f%%)\n", c.name,
                    o.t_birth, o.t_remove, o.t_cooldown, o.looks_3s, 100.0 * (o.looks_3s / ref.looks_3s - 1.0));
        const double tol = std::max(o.max_interval, 0.1f) + 1e-3;   // one capture interval of the stream under test (+ ms stamps)
        // FX1 (re-review 4, c): a steady 5 or 20 Hz stream against 10 Hz compares two RATES, and what that gives is the ACF's property,
        // not the clocks' — pinned per deployed class in (k). Here only the clock mechanism is compared: jitter and alternation
        // around 10 Hz (the same mean rate) and RTF 0.5 (the same scene schedule); the steady-rate cases keep the cooldown check.
        const bool same_rate = std::string_view(c.name).find("10 Hz") != std::string_view::npos or std::string_view(c.name).find("50/150") != std::string_view::npos;
        if (same_rate)
        {
            CHECK(o.t_birth >= 0 and std::abs(o.t_birth - ref.t_birth) <= tol, "(e) %s: birth at %.3f s vs %.3f s", c.name, o.t_birth, ref.t_birth);
            // removal is TWO thresholds in sequence (L crosses the boundary, then the debounce fills), each reached only on a frame
            CHECK(o.t_remove >= 0 and std::abs(o.t_remove - ref.t_remove) <= 2.0 * tol, "(d) %s: removal at %.3f s vs %.3f s", c.name, o.t_remove, ref.t_remove);
        }
        else CHECK(o.t_birth >= 0 and o.t_remove >= 0, "(d/e) %s: no birth or no removal", c.name);
        CHECK(std::abs(o.t_cooldown - 20.0) <= tol, "(cooldown) %s: expired at %.3f scene-s (want 20)", c.name, o.t_cooldown);
        if (c.rtf != 1.0)
            CHECK(std::abs(o.t_birth - ref.t_birth) < 2e-3 and std::abs(o.t_remove - ref.t_remove) < 2e-3,
                  "(RTF) %s: birth/removal in scene time differ from RTF 1", c.name);
    }
    // the stall: 10 Hz, 2 s of nothing, then a frame — what the measured ACF makes of it
    capture::SceneTime st; st.set_hardware();
    capture::LookHistory h;
    h.add(1'000'000, st, acf); h.add(1'000'100, st, acf);
    const float ordinary = h.add(1'000'200, st, acf);
    const float after = h.add(1'002'200, st, acf);
    std::printf("(e) stall: an ordinary frame %.3f nominal looks; the frame after a 2 s stall %.3f (N_eff %.3f after 4 looks)\n", ordinary,
                after, h.n_eff());
    CHECK(std::abs(ordinary - 1.0f) < 1e-4f, "(e) a frame at T0 is worth %.6f nominal looks (want 1)", ordinary);
    CHECK(after > ordinary, "(e) the frame after a stall worth %.3f (want > an ordinary frame)", after);
    std::vector<double> c = steady(10.0, 0.3);
    for (const double t : steady(10.0, T)) if (t >= 2.3) c.push_back(t);
    const Outcome o = simulate(c, 1.0, acf);
    std::printf("(d/e) chair %-24s birth %.3f s  removal %.3f s\n", "2 s stall at 0.3 s", o.t_birth, o.t_remove);
    CHECK(o.t_birth >= 0, "(e) stall: no birth");
}

// (k) EVERY CLASS (review I-a): birth (BirthFrames 8) and removal (RemoveFrames 15) times at 5 / 10 / 20 Hz on each class's measured
// ACF, the N_eff* of the counts, and hood under the POOLED ACF. Printed — what each measured ACF implies; asserted only that every
// class births and removes at every rate (the flat ACFs' rate dependence is the measurement's answer, reported, not hidden).
static void test_all_classes()
{
    const double T = 40.0;
    for (const std::string cls : {"chair", "nightstand", "refrigerator", "table", "hood", "bed", "toilet", "(pooled)"})
    {
        const capture::LookAcf& acf = acf_of(cls);
        Outcome o[3];
        for (int r = 0; r < 3; ++r) o[r] = simulate(steady(kRates[r], T), 1.0, acf);
        std::printf("(k) %-12s r(0.05)=%.3f r(0.1)=%.3f r(0.2)=%.3f r_inf=%.3f%s | N_eff*(8)=%.3f N_eff*(15)=%.3f sup=%.3f | birth %.2f/%.2f/%.2f s"
                    "  removal %.2f/%.2f/%.2f s  (5/10/20 Hz)\n", cls.c_str(), acf(0.05), acf(0.1), acf(0.2), acf.r_inf, acf.pooled ? " POOLED" : "",
                    acf.n_nom(8), acf.n_nom(15), acf.r_inf > 0 ? 1.0 / acf.r_inf : 0.0, o[0].t_birth, o[1].t_birth, o[2].t_birth,
                    o[0].t_remove, o[1].t_remove, o[2].t_remove);
        for (int r = 0; r < 3; ++r)
            CHECK(o[r].t_birth >= 0 and o[r].t_remove >= 0, "(k) %s at %.0f Hz: no birth (%.2f) or no removal (%.2f)", cls.c_str(), kRates[r],
                  o[r].t_birth, o[r].t_remove);
        // FX1 (re-review 4, c): the DEPLOYED rate behaviour, PINNED — recorded values (FX1, the three CSVs with class-level block
        // lengths). Times fall on the capture grid (≥ 50 ms apart at 20 Hz), so 1 ms tolerance is the stamps' resolution, not a
        // margin: any change of an ACF, a count or the look weighting that moves a birth or a removal by one frame shows here.
        struct Pin { const char* cls; double birth[3], remove[3]; };
        static constexpr Pin kPins[] = {
            {"chair",        {1.00, 0.70, 0.75}, {3.20, 3.20, 3.30}},
            {"nightstand",   {1.00, 0.70, 0.75}, {3.40, 3.20, 3.30}},
            {"refrigerator", {1.00, 0.70, 0.75}, {3.40, 3.20, 3.30}},
            {"table",        {1.00, 0.70, 0.75}, {3.80, 3.20, 3.30}},
            {"hood",         {1.00, 0.70, 0.75}, {3.80, 3.20, 3.30}},
            {"bed",          {1.00, 0.70, 0.75}, {3.40, 3.20, 3.30}},
            {"toilet",       {1.00, 0.70, 0.75}, {3.40, 3.20, 3.30}},
            {"(pooled)",     {1.00, 0.70, 0.75}, {3.40, 3.20, 3.30}}};
        for (const auto& pin : kPins)
            if (cls == pin.cls)
                for (int r = 0; r < 3; ++r)
                    CHECK(std::abs(o[r].t_birth - pin.birth[r]) < 1e-3 and std::abs(o[r].t_remove - pin.remove[r]) < 1e-3,
                          "(k) PINNED %s at %.0f Hz: birth %.3f (recorded %.2f), removal %.3f (recorded %.2f)", pin.cls, kRates[r],
                          o[r].t_birth, pin.birth[r], o[r].t_remove, pin.remove[r]);
    }
    // the weighted form (fix round 3): at birth quality 0.8, Σ w·d_eff against N_eff*(8) vs Σ w·span against 8, on the table ACF
    const capture::LookAcf& tab = acf_of("table");
    capture::SceneTime st; st.set_hardware();
    capture::LookHistory h;
    double eff = 0, nom = 0; int k_eff = -1, k_nom = -1;
    for (int k = 0; k < 400; ++k)
    {
        h.add(1'000'000 + std::uint64_t(k) * 100, st, tab);
        eff += 0.8 * h.d_eff; nom += 0.8 * h.span;
        if (k_eff < 0 and eff >= tab.n_nom(8)) k_eff = k + 1;
        if (k_nom < 0 and nom >= 8.0) k_nom = k + 1;
    }
    std::printf("(k) table, quality 0.8 at 10 Hz: nominal-look form births on frame %d; the independent-look form on frame %d "
                "(sum %.3f vs N_eff* %.3f, sup %.3f)\n", k_nom, k_eff, eff, tab.n_nom(8), 1.0 / tab.r_inf);
}

// (j) sparse looks: chair looks 1 s apart — does a candidate get born, and on which look? What the ACF implies.
static void test_sparse_birth()
{
    const capture::LookAcf& acf = chair_acf();
    capture::SceneTime st; st.set_hardware();
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tp.look_acf = &acf; tp.scene = &st; tr.set_params(tp);
    int born_on = -1;
    double neff_at = 0.0;
    capture::LookHistory mirror;
    for (int k = 0; k < 20 and born_on < 0; ++k)
    {
        rc::DetectionView dv; dv.xy = Eigen::Vector2f(1.0f, 2.0f); dv.slice_index = 0; dv.birth_evidence = 1.0f;
        dv.wall_ms = 5'000'000 + std::uint64_t(k) * 1000;
        st.observe_wall(dv.wall_ms);
        mirror.add(dv.wall_ms, st, acf);
        if (not tr.update({}, {dv}).births.empty()) { born_on = k + 1; neff_at = mirror.n_eff(); }
    }
    std::printf("(j) chair looks 1 s apart: BirthFrames 8 at T0 = N_eff %.3f; born on look %d (N_eff %.3f). AR(1) (round 1) gave look 2.\n",
                acf.n_nom(8.0), born_on, neff_at);
    CHECK(born_on > 2, "(j) two chair looks 1 s apart still birth (look %d) — the measured ACF says they are not enough", born_on);
}

// (h) N1: per-channel clocks. Mask at 10 Hz with 150 ms latency, LiDAR at 10 Hz with 20 ms latency: evaluations in ARRIVAL order. Each
// channel's own history must count every one of its looks (the mask total equals the mask-only run); one shared clock fed both
// channels' stamps would drop the mask looks that arrive after a newer sweep.
static void test_per_channel()
{
    const capture::LookAcf& acf = chair_acf();
    capture::SceneTime st; st.set_hardware();
    struct Ev { double arrive; double cap; int ch; };
    std::vector<Ev> evs;
    for (int k = 0; k < 50; ++k) { evs.push_back({k * 0.1 + 0.150, k * 0.1, 0}); evs.push_back({k * 0.1 + 0.05 + 0.020, k * 0.1 + 0.05, 1}); }
    std::ranges::sort(evs, {}, &Ev::arrive);
    const auto ms = [](double t) { return std::uint64_t(std::llround(1'000'000.0 + t * 1000.0)); };
    capture::LookHistory mask_h, lidar_h, mask_only;
    capture::StreamClock shared;   // the round-1 defect: one clock for both channels
    double mask_sum = 0, mask_only_sum = 0;
    long dropped_shared = 0;
    for (const auto& e : evs)
    {
        if (e.ch == 0) { mask_sum += mask_h.add(ms(e.cap), st, acf); if (shared.advance(ms(e.cap), st) == 0.0f) ++dropped_shared; }
        else           { lidar_h.add(ms(e.cap), st, acf); shared.advance(ms(e.cap), st); }
    }
    for (int k = 0; k < 50; ++k) mask_only_sum += mask_only.add(ms(k * 0.1), st, acf);
    std::printf("(h) per-channel: mask looks %.4f vs mask-only run %.4f; a shared clock would have zeroed %ld of 50 mask looks "
                "(out-of-order %ld)\n", mask_sum, mask_only_sum, dropped_shared, shared.n_out_of_order);
    CHECK(std::abs(mask_sum - mask_only_sum) < 1e-6, "(h) per-channel mask evidence %.6f differs from the mask-only run %.6f", mask_sum, mask_only_sum);
    capture::StreamClock sc;
    sc.advance(1000, st); sc.advance(1100, st); sc.advance(1100, st); sc.advance(1050, st);
    CHECK(sc.n_repeat == 1 and sc.n_out_of_order == 1 and sc.last_out_of_order, "(h) StreamClock: repeat %ld, out-of-order %ld", sc.n_repeat, sc.n_out_of_order);
}

// (l) C-a, the epoch: frames BEFORE the first twist sample (the startup race), a twist that arrives LATE, and a simulator RESTART
// mid-run (sim time back to 0). Nothing may freeze (the cooldown still expires; birth and removal still happen) and nothing may age
// by an epoch jump (the stale belief's aging is bounded by the scene time that actually passed).
static void test_epochs()
{
    const capture::LookAcf& acf = chair_acf();
    const double T = 40.0;
    const Outcome ref = simulate(steady(10.0, T), 1.0, acf);
    const Outcome late = simulate(steady(10.0, T), 1.0, acf, /*twist_from_s*/ 1.0);
    const Outcome rst  = simulate(steady(10.0, T), 1.0, acf, 0.0, /*restart_at_s*/ 0.45);
    std::printf("(l) twist from 0 s: birth %.3f removal %.3f cooldown %.3f | twist from 1.0 s: birth %.3f removal %.3f cooldown %.3f | "
                "sim restart at 0.45 s: birth %.3f removal %.3f cooldown %.3f\n", ref.t_birth, ref.t_remove, ref.t_cooldown, late.t_birth,
                late.t_remove, late.t_cooldown, rst.t_birth, rst.t_remove, rst.t_cooldown);
    // before the twist nothing is known: the looks start at 1.0 s, so every time shifts by the 1.0 s that could not be counted
    CHECK(late.t_birth > 0 and std::abs(late.t_birth - (ref.t_birth + 1.0)) <= 0.101, "(l) late twist: birth %.3f (want %.3f)", late.t_birth, ref.t_birth + 1.0);
    CHECK(late.t_cooldown > 0 and std::abs(late.t_cooldown - 20.0) <= 0.101, "(l) late twist: cooldown %.3f scene-s (want 20)", late.t_cooldown);
    // a restart at 0.45 s: the CLOCKS start again in the new epoch (the look histories reset — the first look after it counts one, as a
    // first look does), nothing freezes and nothing jumps; the evidence already accrued (the candidate's streak, L) is belief state,
    // not a clock, and is kept — so birth and removal land where the uninterrupted run puts them, within a frame
    CHECK(rst.t_birth > 0 and rst.t_remove > 0 and std::abs(rst.t_cooldown - 20.0) <= 0.101, "(l) restart: birth %.3f removal %.3f cooldown %.3f",
          rst.t_birth, rst.t_remove, rst.t_cooldown);
    CHECK(std::abs(rst.t_birth - ref.t_birth) <= 0.101 and std::abs(rst.t_remove - ref.t_remove) <= 0.201,
          "(l) restart: birth %.3f removal %.3f (want %.3f / %.3f within a frame)", rst.t_birth, rst.t_remove, ref.t_birth, ref.t_remove);

    // the belief clock across the same events: frames from wall 0 with no twist yet, the twist at 1.0 s, a restart at 2.0 s
    capture::SceneTime st;
    BeliefClock bc;
    double aged = 0.0, pred = 0.0; float worst = 0.0f;
    const double wall0 = 1'700'000'000.0;
    for (int tick = 0; tick < 160; ++tick)   // 4 s of 40 Hz ticks
    {
        const double w = tick * 0.025;
        if (tick % 2 == 0 and w >= 1.0)
        {
            const double sim = w < 2.0 ? 500.0 + w : (w - 2.0) + 0.001;
            st.observe_twist(std::int64_t(std::llround((wall0 + w) * 1000.0)), std::int64_t(std::llround(sim * 1000.0)));
        }
        const std::uint64_t wall = std::uint64_t(std::llround((wall0 + w) * 1000.0));
        st.observe_wall(wall);
        if (tick % 4 == 0) { const float dt = bc.on_capture(wall, st); if (dt > 0.0f) pred += dt; worst = std::max(worst, dt); }
        else               { const float dt = bc.on_stale(st);        if (dt > 0.0f) aged += dt; worst = std::max(worst, dt); }
    }
    std::printf("(l) belief clock, frames from 0 s, twist from 1.0 s, restart at 2.0 s: predicted %.3f s + aged %.3f s (largest single "
                "interval %.3f s) over 4 s of wall time\n", pred, aged, worst);
    CHECK(worst <= 0.1 + 1e-3, "(l) an interval of %.3f s — an epoch jump leaked (want <= one frame)", worst);
    CHECK(pred + aged > 2.8 and pred + aged <= 3.0 + 1e-3, "(l) predicted+aged %.3f s (want the 3 s after the twist, minus the restart)", pred + aged);
}

// (g) stale aging plumbing: BeliefClock + SceneTime (raw stamps, intervals through the current mapping), frames late by 50 ms, ticks at
// 20 Hz, LiDAR stamps at 20 Hz, a 1 s mask stall, at RTF 1 and 0.5; (i) the same with the LiDAR DOWN and the mask dead: odometry stamps
// alone keep scene time, and Σ, moving.
static void test_stale_plumbing()
{
    for (const bool lidar_down : {false, true})
    for (const double rtf : {1.0, 0.5})
    {
        BeliefClock bc;
        capture::SceneTime scene;
        CountableBeliefParams p = params(true); p.move_rate_per_day = 2000.0f; p.volatility_infer = false;   // visible diffusion
        CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, p);
        b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
        Lcg rng;
        for (int k = 0; k < 5; ++k) b.update(camera_frame(rng, -1.0f));
        CountableBelief ref = b;
        const double wall0 = 1'700'000'000.0, sim0 = 2'000.0;
        const auto wall_ms = [&](double scene_s) { return std::uint64_t(std::llround((wall0 + scene_s / rtf) * 1000.0)); };
        double predicted = 0.0, aged = 0.0;
        std::uint64_t last_mask = 0, first_wall = 0;
        bool negative = false;
        for (int tick = 0; tick < int(4.0 / (0.05 * rtf)); ++tick)
        {
            const double now = tick * 0.05 * rtf;   // scene seconds
            scene.observe_twist(std::int64_t(std::llround((wall0 + now / rtf) * 1000.0)), std::int64_t(std::llround((sim0 + now) * 1000.0)));
            scene.observe_wall(wall_ms(now));        // the odometry stamp, every tick
            if (not lidar_down) scene.observe_wall(wall_ms(std::floor(now / 0.05) * 0.05));   // LiDAR at 20 Hz
            double cap = std::floor((now - 0.05) / 0.1) * 0.1;
            while (cap >= 1.5 - 1e-9 and (lidar_down or cap < 2.5 - 1e-9)) cap -= 0.1;
            const std::uint64_t mask = cap >= 0.0 ? wall_ms(cap) : 0;
            if (mask) scene.observe_wall(mask);
            if (mask and mask != last_mask)
            {
                const float dt = bc.on_capture(mask, scene);
                if (first_wall == 0) first_wall = mask;
                if (dt >= 0.0f) { predicted += dt; if (dt > 0.0f) b.predict(dt); }
                last_mask = mask;
            }
            else
            {
                const float dt = bc.on_stale(scene);
                if (dt > 0.0f) { aged += dt; b.inflate_for_age(dt, kT0); }
                negative = negative or (dt < 0.0f and bc.wall != 0);
            }
        }
        const double elapsed = scene.interval_s(first_wall, bc.wall);
        std::printf("(%s) RTF %.1f%s: predicted %.3f s + aged %.3f s = %.3f s; the belief clock covered %.3f s of scene time\n",
                    lidar_down ? "i" : "g", rtf, lidar_down ? " (LiDAR down, mask dead after 1.5 s, odometry only)" : "", predicted, aged,
                    predicted + aged, elapsed);
        CHECK(not negative, "(g) RTF %.1f: a negative interval", rtf);
        CHECK(std::abs(predicted + aged - elapsed) < 2e-3, "(g) RTF %.1f: predicted+aged %.4f vs elapsed %.4f", rtf, predicted + aged, elapsed);
        CHECK(bc.wall <= scene.now_wall, "(g) RTF %.1f: the belief clock ran ahead of the scene", rtf);
        CHECK(elapsed > 3.8, "(%s) RTF %.1f: scene time stopped (covered %.3f s of 4)", lidar_down ? "i" : "g", rtf, elapsed);
        ref.predict(float(elapsed));
        const float rel = std::abs(b.covariance()(0, 0) - ref.covariance()(0, 0)) / ref.covariance()(0, 0);
        CHECK(rel < 1e-4f, "(g) RTF %.1f: the aged covariance differs from one predict over the total (rel %.3g)", rtf, rel);
        if (lidar_down) CHECK(aged > 2.0, "(i) RTF %.1f: with the mask dead and the LiDAR down Σ aged only %.3f s", rtf, aged);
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
    // at the nominal rate every look is one nominal look (u = k), for the measured ACF
    capture::LookHistory h;
    capture::SceneTime st; st.set_hardware();
    double worst = 0.0;
    for (int k = 0; k < 200; ++k) worst = std::max(worst, std::abs(double(h.add(1'000'000 + std::uint64_t(k) * 100, st, chair_acf())) - 1.0));
    std::printf("(f) the measured chair ACF at steady T0: every look worth 1 nominal look to %.2g\n", worst);
    CHECK(worst < 1e-4, "(f) a nominal-rate look worth 1 +- %.3g nominal looks", worst);
}

// (b2) LIDAR-ONLY POSTERIOR (FX2, FX1 review M2): the same parked nightstand, established by one camera frame, then 3 s of LiDAR-only
// Helios sweeps (the beam belief tests' front sweep, hand labels) at 5/10/20 Hz, each sweep's beam likelihood tempered by its span
// under the LiDAR channel's OWN measured ACF (nightstand row of lidar_acf_by_time.csv). Tolerance from the model, as (b): the beam's
// information over the window is U_L nominal sweeps × one sweep's, the latents and anchors rate-free, so |ln(σ₅/σ₂₀)| ≤
// ½|ln(U_L,20/U_L,5)|. Printed beside it: the same run untempered (every sweep weight 1), the defect M2 named.
static void test_lidar_posterior()
{
    std::string why;
    const auto la = capture::load_look_acf(LIDAR_ACF_CSV, "nightstand", kT0, &why);
    if (not la or la->acf.pooled) { std::printf("FATAL: no own nightstand LiDAR ACF (%s)\n", why.c_str()); std::exit(2); }
    const capture::LookAcf& acf = la->acf;
    CountableBeliefParams p = params(true);
    p.beam = rc::test::test_beam_config();
    const rc::test::SceneBox box{Eigen::Vector2f(tx, ty), 0.0f, tw, tw, tH};
    const float wy = ty + 0.5f * tw + 1.0f;
    const std::vector<rc::test::SceneWall> walls{{Eigen::Vector2f(-4.0f, wy), Eigen::Vector2f(4.0f, wy), 2.5f}};
    const Eigen::Vector3f helios(tx, ty - 0.5f * tw - 1.5f, 1.1075f);
    const std::vector<rc::test::SceneBox> boxes{box};
    const auto rays = rc::test::helios_beam(helios, boxes, walls, box, 0.10f, rc::test::hand_labels({box}), 1.0);
    double lr_t[6], lr_u[6], U[3];
    for (const bool tempered : {true, false})
    {
        Eigen::Matrix<float, 6, 1> sdv[3];
        for (int r = 0; r < 3; ++r)
        {
            Lcg rng;
            CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw + 0.02f, tw - 0.01f, 0.03f}, p);
            b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
            b.update(camera_frame(rng, -1.0f));                     // established by one camera frame
            const float dt = 1.0f / kRates[r];
            const int n = int(std::lround(3.0f * kRates[r]));
            capture::SceneTime st; st.set_hardware();
            capture::LookHistory h;
            for (int k = 0; k < n; ++k)
            {
                CountableFrame f = camera_frame(rng, dt);
                f.points.clear(); f.R.clear(); f.z_top_obs = -1.0f;
                f.beam = rays; f.lidar_only = true;
                f.robot_xy = Eigen::Vector2f(helios.x(), helios.y());
                const float w = h.add(2'000'000 + std::uint64_t(std::lround(1000.0 * (k + 1) / kRates[r])), st, acf);
                f.lidar_look_weight = tempered ? w : 1.0f;
                b.update(f);
            }
            if (tempered) U[r] = h.u;
            sdv[r] = b.covariance().diagonal().cwiseSqrt();
        }
        for (int i = 0; i < 6; ++i) (tempered ? lr_t : lr_u)[i] = std::log(double(sdv[0](i)) / double(sdv[2](i)));
    }
    const double tol = 0.5 * std::abs(std::log(U[2] / U[0]));
    std::printf("(b2) LiDAR-only: nominal sweeps over the window 5/10/20 Hz %.3f / %.3f / %.3f -> tolerance %.4f\n", U[0], U[1], U[2], tol);
    for (int i = 0; i < 6; ++i)
    {
        std::printf("(b2) DOF %d: ln(sd_5/sd_20) tempered %+.4f, untempered %+.4f\n", i, lr_t[i], lr_u[i]);
        CHECK(std::abs(lr_t[i]) <= tol, "(b2) DOF %d: |ln(sd_5/sd_20)| = %.4f beyond the tempered model's %.4f", i, std::abs(lr_t[i]), tol);
    }
    // the test can fail: untempered, the sweeps counted as fresh exceed the bound on some DOF
    CHECK(*std::max_element(lr_u, lr_u + 6) > tol, "(b2) the untempered run is inside the bound too: the test does not discriminate");
}

// (n) FIT WEIGHTS PER CAPTURE (FX2, FX1 review M4): rc::FitLook gives each capture the span add() returned for IT — an out-of-order
// capture its own, not 1; the same capture again (a second slice, the beam staged twice) the same span; not countable: 1.
static void test_fit_look()
{
    const capture::LookAcf& acf = acf_of("nightstand");
    capture::SceneTime st; st.set_hardware();
    capture::LookHistory h, ref;
    rc::FitLook fl;
    for (const std::uint64_t t : {1'000'000ull, 1'000'100ull, 1'000'200ull}) fl.weigh(h, t, st, acf);
    const float w_oo = fl.weigh(h, 1'000'150ull, st, acf);      // out of order: older than the newest
    for (const std::uint64_t t : {1'000'000ull, 1'000'100ull, 1'000'200ull}) ref.add(t, st, acf);
    const float want = ref.add(1'000'150ull, st, acf);
    std::printf("(n) out-of-order capture: weight %.4f (its own span %.4f; FX1 gave 1)\n", w_oo, want);
    CHECK(w_oo == want and w_oo != 1.0f, "(n) out-of-order capture weighed %.4f, its span is %.4f", w_oo, want);
    CHECK(fl.of(1'000'150ull, st) == want and fl.weigh(h, 1'000'150ull, st, acf) == want, "(n) the same capture again changed its weight");
    capture::SceneTime unknown;
    CHECK(fl.weigh(h, 1'000'300ull, unknown, acf) == 1.0f, "(n) unknown scene time did not weigh 1 (BASE)");
}

// (o) DETECTION AGE (FX2, FX1 review M3): frames_since_detection in NOMINAL periods on the scene clock — 0 only on a detection tick,
// ⌈since/T₀⌉ after, the same in scene seconds at RTF 1 and 0.5; none/other epoch: the "never" value.
static void test_detection_age()
{
    for (const double rtf : {1.0, 0.5})
    {
        capture::SceneTime st;
        const std::uint64_t W0 = 1'700'000'000'000ull;
        st.observe_twist(std::int64_t(W0), 0); st.observe_twist(std::int64_t(W0 + 50), std::int64_t(std::llround(50 * rtf)));
        const std::uint64_t det = W0 + 100;
        st.observe_wall(det);
        rc::DetectionAge a = rc::detection_age_at(st, det, st.epoch, true, kT0, {});
        CHECK(a.periods == 0 and a.since_s == 0.0f, "(o) RTF %.1f: a detection tick is not age 0", rtf);
        a = rc::detection_age_at(st, det, st.epoch, false, kT0, a);
        CHECK(a.periods == 1, "(o) RTF %.1f: a tick with no new detection reads %d periods (want >= 1)", rtf, a.periods);
        const std::uint64_t later = det + std::uint64_t(std::llround(1000.0 / rtf));   // 1 scene-s later
        st.observe_twist(std::int64_t(later), std::int64_t(std::llround(double(later - W0) * rtf))); st.observe_wall(later);
        a = rc::detection_age_at(st, det, st.epoch, false, kT0, a);
        std::printf("(o) RTF %.1f: 1 scene-s after a detection: %.3f s, %d nominal periods\n", rtf, a.since_s, a.periods);
        CHECK(std::abs(a.since_s - 1.0f) < 2e-3f and a.periods == 10, "(o) RTF %.1f: age %.4f s / %d periods (want 1 s / 10)", rtf,
              a.since_s, a.periods);
        CHECK(rc::detection_age_at(st, 0, st.epoch, false, kT0, a).periods == 100000, "(o) no detection is not 'never'");
        CHECK(rc::detection_age_at(st, det, st.epoch + 1, false, kT0, a).periods == 100000, "(o) another epoch's detection counted");
    }
}

// (m) DETECTION_ALIVE (FX1): a function of the SCENE time since the last fresh detection, evaluated every tick — not a latch. A
// detection at scene 0, then nothing: alive while < DetectionAliveMaxFrames × T₀ (40 × 0.1 = 4 s), false after, within one agent
// tick (25 ms of wall = 25·RTF ms of scene), at RTF 1 and 0.5; a fresh detection re-arms it; a simulator restart clears it.
static void test_detection_alive()
{
    const double horizon = 40.0 * double(kT0);
    for (const double rtf : {1.0, 0.5})
    {
        capture::SceneTime st;
        const std::uint64_t W0 = 1'700'000'000'000ull;
        const auto twist = [&](std::uint64_t wall) { st.observe_twist(std::int64_t(wall), std::int64_t(std::llround(double(wall - W0) * rtf))); };
        twist(W0); twist(W0 + 50);
        const std::uint64_t det_wall = W0 + 100;   // the mask capture (raw wall stamp) of the detection, scene 0.05·rtf… s
        const std::uint32_t det_epoch = st.epoch;
        bool alive = false, was_true = false;
        double t_false = -1.0;
        for (std::uint64_t wall = det_wall; wall < det_wall + std::uint64_t(3.0 * horizon / rtf * 1000.0); wall += 25)
        {
            if ((wall - W0) % 50 == 0) twist(wall);
            st.observe_wall(wall);
            alive = rc::detection_alive_at(st, det_wall, det_epoch, horizon, alive);
            if (alive) was_true = true;
            if (not alive and t_false < 0.0) t_false = st.since(det_wall);
        }
        std::printf("(m) RTF %.1f: detection_alive true from the detection, false at %.3f scene-s after it (horizon %.1f s)\n", rtf,
                    t_false, horizon);
        CHECK(was_true, "(m) RTF %.1f: never alive after a detection", rtf);
        CHECK(t_false >= horizon and t_false <= horizon + 0.025 * rtf + 1e-6, "(m) RTF %.1f: alive cleared at %.4f scene-s (want %.1f + one tick)",
              rtf, t_false, horizon);
        CHECK(not alive, "(m) RTF %.1f: alive latched", rtf);
        // a fresh detection re-arms it
        const std::uint64_t det2 = det_wall + std::uint64_t(3.0 * horizon / rtf * 1000.0);
        st.observe_wall(det2);
        CHECK(rc::detection_alive_at(st, det2, st.epoch, horizon, alive), "(m) RTF %.1f: a fresh detection did not re-arm", rtf);
        // a simulator restart (sim time steps back): the old detection belongs to the previous epoch
        st.observe_twist(std::int64_t(det2 + 50), 0); st.observe_twist(std::int64_t(det2 + 100), std::int64_t(50 * rtf));
        st.observe_wall(det2 + 100);
        CHECK(not rc::detection_alive_at(st, det2, det_epoch, horizon, true), "(m) RTF %.1f: alive across a restart", rtf);
    }
    // unknown scene time: held, not guessed
    capture::SceneTime unknown;
    CHECK(rc::detection_alive_at(unknown, 123, 0, horizon, true) and not rc::detection_alive_at(unknown, 123, 0, horizon, false),
          "(m) unknown scene time did not hold the previous value");
}

int main()
{
    test_detection_alive();
    test_detection_age();
    test_fit_look();
    test_lidar_posterior();
    test_process_noise();
    test_nominal_is_base();
    test_streams();
    test_all_classes();
    test_epochs();
    test_sparse_birth();
    test_per_channel();
    test_stale_plumbing();
    test_posterior();
    std::printf("elapsed_time_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
