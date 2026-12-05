// elapsed_time_test — ET1: every per-step quantity of the object engine runs on SCENE time, not on a cycle count.
//
// Rulings 12-05 (fix rounds 1-2): one clock — scene time, the producer's WALL capture stamps mapped through its sim rate
// (common/capture_clock: SceneTime); a look is worth the N_eff it raises under the mask detector's MEASURED within-cell ACF
// (LookAcf/LookHistory; the ACF is not exponential, so no tanh); one history per object per channel. Cases:
//   (a) PROCESS NOISE: the same predicted covariance after the same scene time at 5/10/20 Hz, persistent and legacy paths.
//   (b) POSTERIOR: a parked static nightstand for 3 s at 5/10/20 Hz; ln(σ₅/σ₂₀) < ½ ln 2 (the decision between "repeats add nothing"
//       and "every frame independent"); the means agree within σ₂₀. The w/h ratios are PINNED at their recorded values: the
//       per-point likelihood still counts frames — an open inconsistency on the owner list.
//   (c) VOLATILITY: |Δω| between 5 and 20 Hz < ½ ln 4 (rate-free 0 vs a per-update memory's ln 4).
//   (d/e) EXISTENCE / BIRTH through the worker's own clocks and the shared tracker (per-candidate looks), on the chair's measured
//       ACF, at 5/10/20 Hz, ±20 % jitter, alternating 50/150 ms, a 2 s stall, and RTF 0.5 (producer wall stamps, (wall, sim) twist
//       samples): birth within one capture interval and removal within two (two thresholds) of steady 10 Hz; identical in scene
//       time at RTF 0.5; the cooldown expires at 20 scene-s.
//   (j) SPARSE LOOKS: chair looks 1 s apart are not born on the second look (round 1's AR(1) did); the look they are born on printed.
//   (h) PER-CHANNEL (N1): mask (150 ms latency) and LiDAR (20 ms) interleaved in arrival order: the mask channel's evidence equals
//       the mask-only run; StreamClock tells a repeat from an out-of-order stamp.
//   (g) STALE AGING: BeliefClock + SceneTime, 50 ms latency, 20 Hz ticks, a 1 s stall, RTF 1 and 0.5: predicted + aged = elapsed
//       scene time; (i) the mask dead with the LiDAR down: odometry stamps alone keep scene time, and Σ, moving.
//   (f) NOMINAL RATE = BASE: span 1 is the integer existence form bit for bit; dt_s = T₀ predicts as one nominal period; at steady
//       T₀ every look is one nominal look under the measured ACF.
// Synthetic, plus the in-sample ACF table (common/concept_manifest/mask_acf_by_time.csv). No worlds/. Run: ./elapsed_time_test
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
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
        // ⚠ OPEN INCONSISTENCY, pinned (owner list; ET1 fix round 2 (d)): the per-point likelihood still counts frames, so w and h
        // shrink with the frame rate. Recorded values, exact to the print; a change in EITHER direction must show here.
        if (i == 3) CHECK(std::abs(lr - 0.1330) < 5e-4, "(b) PINNED w: ln(sd_5/sd_20) moved to %.4f (recorded 0.1330)", lr);
        if (i == 4) CHECK(std::abs(lr - 0.1277) < 5e-4, "(b) PINNED h: ln(sd_5/sd_20) moved to %.4f (recorded 0.1277)", lr);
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
// The chair's MEASURED within-cell ACF (common/concept_manifest/mask_acf_by_time.csv, in-sample), as the agent loads it.
static const capture::LookAcf& chair_acf()
{
    static const capture::LookAcf a = []
    {
        std::string why;
        const auto la = capture::load_look_acf(ACF_CSV, "chair", kT0, &why);
        if (not la) { std::printf("FATAL: %s\n", why.c_str()); std::exit(2); }
        std::printf("chair ACF: %s\n", la->note.c_str());
        return la->acf;
    }();
    return a;
}

struct Outcome { double t_birth = -1, t_remove = -1, t_cooldown = -1; float max_interval = 0; double looks_3s = 0; };

// Frames captured at SCENE times `cap` (s). The producer stamps them with its WALL clock: wall = scene / rtf (a simulator running at
// rtf of real time), and ships (wall, sim) twist samples at 20 Hz of wall time, which the agent's SceneTime maps back. The agent ticks
// at 40 Hz of WALL time. Per tick, as the worker: the newest frame captured is the packet; a NEW packet is a look — the tracker's
// candidate weighs it by its own N_eff (TrackerParams::look_acf, DetectionView::scene_ms), the existence mask channel by the
// instance's own history; the tick span counts the cooldown. Times are reported in SCENE seconds.
static Outcome simulate(const std::vector<double>& cap, double rtf, const capture::LookAcf& acf)
{
    Outcome o;
    for (std::size_t i = 1; i < cap.size(); ++i) o.max_interval = std::max(o.max_interval, float(cap[i] - cap[i - 1]));
    AgentClocks clocks;
    capture::LookHistory ex_looks;
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tp.look_acf = &acf; tr.set_params(tp);
    rc::exist::ExistenceBelief ex(4.0f, 4.0f);
    rc::exist::RemovalDebounce deb;
    rc::exist::RemovalPolicy pol; pol.remove_frames = 15.0f;
    rc::exist::arm(ex, pol);
    float cooldown = 200.0f;
    double looks = 0;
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
        if (tick % 2 == 0)                                    // 20 Hz twist samples: (wall, sim)
            clocks.scene.rate.observe(std::int64_t(std::llround((wall0 + wall_now) * 1000.0)), std::int64_t(std::llround((sim0 + scene_now) * 1000.0)));
        while (next < cap.size() and cap[next] <= scene_now + 1e-9) pkt = wall_ms(cap[next++]);
        if (pkt) clocks.scene.observe_wall(*pkt);
        const bool fresh = pkt and *pkt != last_pkt;
        clocks.tick(kT0);
        const auto scene_t = [&](std::uint64_t w) { return (double(clocks.scene.map(w)) * 1e-3) - sim0; };
        if (cooldown > 0.0f)
        {
            cooldown = std::max(0.0f, cooldown - clocks.tick_span);
            if (cooldown == 0.0f and o.t_cooldown < 0) o.t_cooldown = double(clocks.scene.clock.now_ms) * 1e-3 - sim0;
        }
        if (pkt)
        {
            const double t = scene_t(*pkt);
            const std::uint64_t smap = fresh ? clocks.scene.map(*pkt) : 0;
            if (o.t_birth < 0)
            {
                rc::DetectionView dv; dv.xy = Eigen::Vector2f(1.0f, 2.0f); dv.slice_index = 0;
                dv.birth_evidence = fresh ? 1.0f : 0.0f; dv.scene_ms = smap;
                if (not tr.update({}, {dv}).births.empty()) o.t_birth = t;
            }
            if (fresh)
            {
                const float es = ex_looks.add(double(smap) * 1e-3, acf);
                if (t <= 3.0 + 1e-6) looks += es;
                if (o.t_remove < 0)
                {
                    ex.set_look_span(es);
                    ex.integrate(0.8f, -0.5f);
                    if (rc::exist::decide_removal(ex, deb, pol, 0.8f, es).remove) o.t_remove = t;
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
    const capture::LookAcf& acf = chair_acf();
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
    std::printf("(d/e) %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f\n", "steady 10 Hz", ref.t_birth,
                ref.t_remove, ref.t_cooldown, ref.looks_3s);
    for (const auto& c : cases)
    {
        const Outcome o = simulate(c.cap, c.rtf, acf);
        std::printf("(d/e) %-24s birth %.3f s  removal %.3f s  cooldown %.3f s  nominal looks in 3 s %.3f (%+.2f%%)\n", c.name, o.t_birth,
                    o.t_remove, o.t_cooldown, o.looks_3s, 100.0 * (o.looks_3s / ref.looks_3s - 1.0));
        const double tol = std::max(o.max_interval, 0.1f) + 1e-3;   // one capture interval of the stream under test (+ ms stamps)
        CHECK(o.t_birth >= 0 and std::abs(o.t_birth - ref.t_birth) <= tol, "(e) %s: birth at %.3f s vs %.3f s", c.name, o.t_birth, ref.t_birth);
        // removal is TWO thresholds in sequence (L crosses the boundary, then the debounce fills), each reached only on a frame
        CHECK(o.t_remove >= 0 and std::abs(o.t_remove - ref.t_remove) <= 2.0 * tol, "(d) %s: removal at %.3f s vs %.3f s", c.name, o.t_remove, ref.t_remove);
        CHECK(std::abs(o.t_cooldown - 20.0) <= tol, "(cooldown) %s: expired at %.3f scene-s (want 20)", c.name, o.t_cooldown);
        if (c.rtf != 1.0)
            CHECK(std::abs(o.t_birth - ref.t_birth) < 2e-3 and std::abs(o.t_remove - ref.t_remove) < 2e-3,
                  "(RTF) %s: birth/removal in scene time differ from RTF 1", c.name);
    }
    // the stall: 10 Hz, 2 s of nothing, then a frame — what the measured ACF makes of it
    capture::LookHistory h;
    h.add(0.0, acf); h.add(0.1, acf);
    const float ordinary = h.add(0.2, acf);
    const float after = h.add(2.2, acf);
    std::printf("(e) stall: an ordinary frame %.3f nominal looks; the frame after a 2 s stall %.3f (N_eff %.3f after 4 looks)\n", ordinary,
                after, h.n_eff());
    CHECK(std::abs(ordinary - 1.0f) < 1e-4f, "(e) a frame at T0 is worth %.6f nominal looks (want 1)", ordinary);
    CHECK(after > ordinary, "(e) the frame after a stall worth %.3f (want > an ordinary frame)", after);
    std::vector<double> c = steady(10.0, 0.3);
    for (const double t : steady(10.0, T)) if (t >= 2.3) c.push_back(t);
    const Outcome o = simulate(c, 1.0, acf);
    std::printf("(d/e) %-24s birth %.3f s  removal %.3f s\n", "2 s stall at 0.3 s", o.t_birth, o.t_remove);
    CHECK(o.t_birth >= 0, "(e) stall: no birth");
}

// (j) sparse looks: two (three, …) chair looks 1 s apart — does a candidate get born, and on which look? What the ACF implies.
static void test_sparse_birth()
{
    const capture::LookAcf& acf = chair_acf();
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tp.look_acf = &acf; tr.set_params(tp);
    int born_on = -1;
    double neff_at = 0.0;
    capture::LookHistory mirror;
    for (int k = 0; k < 20 and born_on < 0; ++k)
    {
        rc::DetectionView dv; dv.xy = Eigen::Vector2f(1.0f, 2.0f); dv.slice_index = 0; dv.birth_evidence = 1.0f;
        dv.scene_ms = 5'000'000 + std::uint64_t(k) * 1000;
        mirror.add(double(dv.scene_ms) * 1e-3, acf);
        if (not tr.update({}, {dv}).births.empty()) { born_on = k + 1; neff_at = mirror.n_eff(); }
    }
    const double need = acf.n_nom(8.0);
    std::printf("(j) chair looks 1 s apart: BirthFrames 8 at T0 = N_eff %.3f; born on look %d (N_eff %.3f). AR(1) (round 1) gave look 2.\n",
                need, born_on, neff_at);
    CHECK(born_on > 2, "(j) two chair looks 1 s apart still birth (look %d) — the measured ACF says they are not enough", born_on);
}

// (h) N1: per-channel clocks. Mask at 10 Hz with 150 ms latency, LiDAR at 10 Hz with 20 ms latency: evaluations in ARRIVAL order. Each
// channel's own history must count every one of its looks (the mask total equals the mask-only run); one shared clock fed both
// channels' stamps would drop the mask looks that arrive after a newer sweep.
static void test_per_channel()
{
    const capture::LookAcf& acf = chair_acf();
    struct Ev { double arrive; double cap; int ch; };
    std::vector<Ev> evs;
    for (int k = 0; k < 50; ++k) { evs.push_back({k * 0.1 + 0.150, k * 0.1, 0}); evs.push_back({k * 0.1 + 0.05 + 0.020, k * 0.1 + 0.05, 1}); }
    std::ranges::sort(evs, {}, &Ev::arrive);
    capture::LookHistory mask_h, lidar_h, mask_only;
    capture::StreamClock shared;   // the round-1 defect: one clock for both channels
    double mask_sum = 0, mask_only_sum = 0;
    long dropped_shared = 0;
    for (const auto& e : evs)
    {
        if (e.ch == 0)
        {
            mask_sum += mask_h.add(e.cap, acf);
            const float dt = shared.advance(std::uint64_t(std::llround(e.cap * 1000.0)) + 1);
            if (dt == 0.0f) ++dropped_shared;
        }
        else
        {
            lidar_h.add(e.cap, acf);
            shared.advance(std::uint64_t(std::llround(e.cap * 1000.0)) + 1);
        }
    }
    for (int k = 0; k < 50; ++k) mask_only_sum += mask_only.add(k * 0.1, acf);
    std::printf("(h) per-channel: mask looks %.4f vs mask-only run %.4f; a shared clock would have zeroed %ld of 50 mask looks "
                "(out-of-order %ld)\n", mask_sum, mask_only_sum, dropped_shared, shared.n_out_of_order);
    CHECK(std::abs(mask_sum - mask_only_sum) < 1e-6, "(h) per-channel mask evidence %.6f differs from the mask-only run %.6f", mask_sum, mask_only_sum);
    // StreamClock tells a repeat from an out-of-order stamp
    capture::StreamClock sc;
    sc.advance(1000); sc.advance(1100); sc.advance(1100); sc.advance(1050);
    CHECK(sc.n_repeat == 1 and sc.n_out_of_order == 1 and sc.last_out_of_order, "(h) StreamClock: repeat %ld, out-of-order %ld", sc.n_repeat, sc.n_out_of_order);
}

// (g) stale aging plumbing: BeliefClock + SceneTime, producer WALL stamps mapped to scene time, frames late by 50 ms, ticks at 20 Hz,
// LiDAR stamps at 20 Hz, a 1 s mask stall, at RTF 1 and 0.5; (i) the same with the LiDAR DOWN and the mask dead: odometry stamps alone
// advance scene time, and Σ still ages.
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
        std::uint64_t last_mask = 0, first_scene = 0;
        bool negative = false;
        for (int tick = 0; tick < int(4.0 / (0.05 * rtf)); ++tick)
        {
            const double now = tick * 0.05 * rtf;   // scene seconds
            scene.rate.observe(std::int64_t(std::llround((wall0 + now / rtf) * 1000.0)), std::int64_t(std::llround((sim0 + now) * 1000.0)));
            scene.observe_wall(wall_ms(now));        // the odometry stamp, every tick
            if (not lidar_down) scene.observe_wall(wall_ms(std::floor(now / 0.05) * 0.05));   // LiDAR at 20 Hz
            // the newest mask captured ≥ 50 ms ago, 10 Hz; none in [1.5, 2.5) — and with the LiDAR down, none after 1.5 s at all
            double cap = std::floor((now - 0.05) / 0.1) * 0.1;
            while (cap >= 1.5 - 1e-9 and (lidar_down or cap < 2.5 - 1e-9)) cap -= 0.1;
            const std::uint64_t mask = cap >= 0.0 ? wall_ms(cap) : 0;
            if (mask) scene.observe_wall(mask);
            if (mask and mask != last_mask)
            {
                const std::uint64_t ms = scene.map(mask);
                const float dt = bc.on_capture(ms);
                if (first_scene == 0) first_scene = ms;
                if (dt >= 0.0f) { predicted += dt; if (dt > 0.0f) b.predict(dt); }
                last_mask = mask;
            }
            else
            {
                const float dt = bc.on_stale(scene.clock);
                if (dt > 0.0f) { aged += dt; b.inflate_for_age(dt, kT0); }
                negative = negative or (dt < 0.0f and bc.ms != 0);
            }
        }
        const double elapsed = double(bc.ms - first_scene) * 1e-3;
        std::printf("(%s) RTF %.1f%s: predicted %.3f s + aged %.3f s = %.3f s; the belief clock covered %.3f s of scene time\n",
                    lidar_down ? "i" : "g", rtf, lidar_down ? " (LiDAR down, mask dead after 1.5 s, odometry only)" : "", predicted, aged,
                    predicted + aged, elapsed);
        CHECK(not negative, "(g) RTF %.1f: a negative interval", rtf);
        CHECK(std::abs(predicted + aged - elapsed) < 2e-3, "(g) RTF %.1f: predicted+aged %.4f vs elapsed %.4f", rtf, predicted + aged, elapsed);
        CHECK(bc.ms <= scene.clock.now_ms, "(g) RTF %.1f: the belief clock ran ahead of the scene", rtf);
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
    double worst = 0.0;
    for (int k = 0; k < 200; ++k) worst = std::max(worst, std::abs(double(h.add(k * double(kT0), chair_acf())) - 1.0));
    std::printf("(f) the measured chair ACF at steady T0: every look worth 1 nominal look to %.2g\n", worst);
    CHECK(worst < 1e-4, "(f) a nominal-rate look worth 1 +- %.3g nominal looks", worst);
}

int main()
{
    test_process_noise();
    test_nominal_is_base();
    test_streams();
    test_sparse_birth();
    test_per_channel();
    test_stale_plumbing();
    test_posterior();
    std::printf("elapsed_time_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
