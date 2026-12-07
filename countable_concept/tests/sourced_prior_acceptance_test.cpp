// sourced_prior_acceptance_test — PR1c synthetic acceptance: the chair and toilet priors are the SOURCED ones
// (docs/superpowers/results/2026-12-05-chair-part-dims.md; 2026-12-05-manufacturer-sizes.md), and the truth is NOT the prior mean.
//
// Truth: chairs / toilets whose dimensions are DRAWN FROM THE SOURCED SPREAD (not the prior mean); a fixed seed, 40 normal draws per
// class, then the 16 corners at +-2 sigma of (w, h, H, seat_top/H) and, for the chair, both seat-slab modes (cushion 0.059, bare wood 0.025).
// The scene is the truth's parts (seat, backrest, four legs / bowl, tank) seen from ALL SIDES (an ideal orbit, no occlusion between
// parts: the question here is the prior, not the view). The belief starts at the prior mean, offset 3 cm, and takes 20 updates.
//
// Pass criteria, STATED BEFORE THE FIRST RUN (not fitted to a measured value):
//   (1) per-DOF NEES over the 40 normal draws: the mean of z^2 = (est - truth)^2 / Sigma_ii for DOF in (w, h, H) is a mean of 40 chi^2_1,
//       so it must lie below its one-sided 97.5 % bound chi^2_{40,0.975}/40 = 59.34/40 = 1.48 (OVERCONFIDENCE fails; underconfidence
//       is reported, it is not a failure);
//   (2) the 16 corners and the two slab modes: every |est - truth| <= 3 sigma_ii (the stated sigma covers the +-2 sigma tails);
//   (3) every estimate and Sigma_ii finite and > 0.
// "IN-SAMPLE" does not apply: nothing here is a graded or base-world object.
// Run: LANG=es_ES.UTF-8 ./sourced_prior_acceptance_test
#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_config.h"
#include <genericworker.h>
#include "beam_fixture.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct Box { float cx, cy, z0, z1, hw, hd; };   // axis-aligned (yaw 0) part: centre, z range, half width (x), half depth (y)

static CountableBeliefParams params(const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (cls + "_concept"));
    ConfigLoader cl; cl.load(rel);
    const rc::CountableConfig c = rc::load_countable_config(cl);
    CountableBeliefParams p;
    p.sigma_base_m = c.ai2_sigma_base_m;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_footprint_std = c.ai2_prior_footprint_std;
    p.prior_depth_m = c.ai2_prior_depth_m; p.prior_depth_std = c.ai2_prior_depth_std;
    p.prior_height_m = c.ai2_prior_height_m; p.prior_height_std = c.ai2_prior_height_std;
    p.plaus_height_min = c.plaus_height_min; p.plaus_height_soft = c.plaus_height_soft;
    p.wall_flush_prior = 0.0f;   // free standing: no wall in this scene
    p.room_axis_std = c.ai2_room_axis_std_deg * 0.017453293f;
    p.volatility_infer = c.ai2_volatility_infer;
    p.move_rate_per_day = c.move_rate_per_day; p.move_scale_m = c.move_scale_m; p.move_scale_rad = c.move_scale_rad;
    p.vertical_extent_m = c.vertical_extent_m;
    p.shape_parts = c.shape_parts; p.solid_parts = c.solid_parts; p.shape_proportions = c.shape_proportions;
    p.layer_spread_m = c.layer_spread_m;
    p.persistent = c.lidar_measures_on_gated;
    p.beam = rc::test::test_beam_config();
    return p;
}

static bool inside(const std::vector<Box>& bs, const Eigen::Vector3f& p, float tol)
{
    for (const auto& b : bs)
        if (std::abs(p.x() - b.cx) < b.hw - tol and std::abs(p.y() - b.cy) < b.hd - tol and p.z() > b.z0 + tol and p.z() < b.z1 - tol) return true;
    return false;
}

// every outer face of every part, 3 cm grid, minus the points buried in another part
static CountableFrame view(const std::vector<Box>& bs, float zTop, const CountableBeliefParams& p)
{
    CountableFrame f;
    const float g = 0.03f;
    const auto add = [&](float x, float y, float z) { const Eigen::Vector3f q(x, y, z); if (not inside(bs, q, 1e-3f)) f.points.push_back(q); };
    for (const auto& b : bs)
    {
        const int nx = std::max(2, int(2 * b.hw / g)), ny = std::max(2, int(2 * b.hd / g)), nz = std::max(2, int((b.z1 - b.z0) / g));
        for (int i = 0; i < nx; ++i) for (int k = 0; k < nz; ++k)
            for (const float sy : {-1.0f, 1.0f}) add(b.cx - b.hw + 2 * b.hw * (i + 0.5f) / nx, b.cy + sy * (b.hd + 2e-3f), b.z0 + (b.z1 - b.z0) * (k + 0.5f) / nz);
        for (int j = 0; j < ny; ++j) for (int k = 0; k < nz; ++k)
            for (const float sx : {-1.0f, 1.0f}) add(b.cx + sx * (b.hw + 2e-3f), b.cy - b.hd + 2 * b.hd * (j + 0.5f) / ny, b.z0 + (b.z1 - b.z0) * (k + 0.5f) / nz);
        for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j)
            add(b.cx - b.hw + 2 * b.hw * (i + 0.5f) / nx, b.cy - b.hd + 2 * b.hd * (j + 0.5f) / ny, b.z1 + 2e-3f);
    }
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = zTop;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = Eigen::Vector2f(0.0f, -3.0f);
    return f;
}

struct Truth { float w, h, H, q, slab; };     // chair: overall w, h, H, seat_top/H, slab thickness
struct Fit { float err[3], sd[3]; };

// chair truth: seat slab (depth h - backrest gap), backrest (gap = h - seat depth 0.427, FIXED at its sourced mean), four legs 0.04 square
static std::vector<Box> chair_boxes(const Truth& t, float cx, float cy)
{
    const float seat_top = t.q * t.H, under = seat_top - t.slab, gap = 0.053f, leg = 0.04f;
    std::vector<Box> v;
    v.push_back({cx, cy - 0.5f * gap, under, seat_top, 0.5f * t.w, 0.5f * (t.h - gap)});
    v.push_back({cx, cy + 0.5f * t.h - 0.5f * gap, seat_top, t.H, 0.5f * t.w, 0.5f * gap});
    for (const float sx : {-1.0f, 1.0f}) for (const float sy : {-1.0f, 1.0f})
        v.push_back({cx + sx * (0.5f * t.w - 0.5f * leg), cy + sy * (0.5f * t.h - 0.5f * leg), 0.0f, under, 0.5f * leg, 0.5f * leg});
    return v;
}
// toilet truth: bowl (w_bowl x full depth, up to rim + seat) and tank (full width, depth tank_d, back anchored, above the bowl top)
struct TTruth { float w, h, H, bowl_w, tank_d, bowl_top; };
static std::vector<Box> toilet_boxes(const TTruth& t, float cx, float cy)
{
    std::vector<Box> v;
    v.push_back({cx, cy, 0.0f, t.bowl_top, 0.5f * t.bowl_w, 0.5f * t.h});
    v.push_back({cx, cy + 0.5f * t.h - 0.5f * t.tank_d, t.bowl_top, t.H, 0.5f * t.w, 0.5f * t.tank_d});
    return v;
}

static Fit run(const CountableBeliefParams& p, const std::vector<Box>& bs, float cx, float cy, float H, float w, float h)
{
    CountableBelief b(CountableBeliefState{cx + 0.03f, cy - 0.02f, p.prior_height_m, p.prior_footprint_m, p.prior_depth_m > 0.0f ? p.prior_depth_m : p.prior_footprint_m, 0.0f}, p);
    b.set_room_interior(Eigen::Vector2f(cx, cy + 3.0f));
    const CountableFrame f = view(bs, H, p);
    for (int k = 0; k < 20; ++k) b.update(f);
    const auto& s = b.state(); const auto& S = b.covariance();
    Fit r{};
    r.err[0] = s.w - w; r.sd[0] = std::sqrt(std::max(0.0f, S(3, 3)));
    r.err[1] = s.h - h; r.sd[1] = std::sqrt(std::max(0.0f, S(4, 4)));
    r.err[2] = s.H - H; r.sd[2] = std::sqrt(std::max(0.0f, S(2, 2)));
    for (int d = 0; d < 3; ++d) CHECK(std::isfinite(r.err[d]) and std::isfinite(r.sd[d]) and r.sd[d] > 0.0f);
    return r;
}

static void report(const char* name, const std::vector<Fit>& normals, const std::vector<Fit>& tails, int firstTailIsCorner)
{
    static const char* dof[3] = {"w", "h", "H"};
    const double bound = 59.34 / 40.0;
    for (int d = 0; d < 3; ++d)
    {
        double nees = 0.0, cover2 = 0.0;
        for (const auto& r : normals) { const double z = r.err[d] / r.sd[d]; nees += z * z; cover2 += std::abs(z) <= 2.0; }
        nees /= normals.size();
        double worst = 0.0; for (const auto& r : tails) worst = std::max(worst, std::abs(double(r.err[d] / r.sd[d])));
        std::printf("%-7s %s: mean NEES %.3f (bound %.2f), |z|<=2 in %.0f %% of %zu; worst tail/slab |z| %.2f; median sd %.4f\n", name, dof[d],
                    nees, bound, 100.0 * cover2 / normals.size(), normals.size(), worst, normals[normals.size() / 2].sd[d]);
        CHECK(nees <= bound);
        CHECK(worst <= 3.0);
    }
    (void)firstTailIsCorner;
}

int main()
{
    std::setlocale(LC_ALL, "");
    std::mt19937 rng(20261206);
    std::normal_distribution<float> N(0.0f, 1.0f);
    const auto clampz = [](float z) { return std::clamp(z, -2.0f, 2.0f); };   // draws live inside the +-2 sigma of the sources

    {   // ── chair ──
        const auto p = params("chair", "etc/countable.toml");
        std::vector<Fit> normals, tails;
        const auto go = [&](const Truth& t) { return run(p, chair_boxes(t, 0.4f, -0.3f), 0.4f, -0.3f, t.H, t.w, t.h); };
        for (int i = 0; i < 40; ++i)
        {
            Truth t{0.486f + 0.067f * clampz(N(rng)), 0.480f + 0.028f * clampz(N(rng)), 0.80f + 0.06f * clampz(N(rng)), 0.59f + 0.04f * clampz(N(rng)),
                    (N(rng) > 0.0f ? 0.059f : 0.025f)};
            normals.push_back(go(t));
        }
        for (int m = 0; m < 16; ++m)
        {
            const auto s = [&](int bit) { return (m >> bit) & 1 ? 2.0f : -2.0f; };
            tails.push_back(go(Truth{0.486f + 0.067f * s(0), 0.480f + 0.028f * s(1), 0.80f + 0.06f * s(2), 0.59f + 0.04f * s(3), 0.059f}));
        }
        for (const float slab : {0.059f, 0.025f}) tails.push_back(go(Truth{0.486f, 0.480f, 0.80f, 0.59f, slab}));   // both slab modes at the mean
        report("chair", normals, tails, 16);
    }
    {   // ── the MC1 known failure below_seat_adopts, its equivalent on this branch (MC1's own test is on feat/mc1-mode-compare, not here):
        //    a LEGS-ONLY view of a chair (only the parts below the seat underside; the top the camera sees is the seat underside).
        //    Criterion stated before the run: the estimated H and seat top (q*H) lie within 3 sigma of the truth.
        //    REPORTED, NOT ASSERTED: it is the known failure (MC1 r5: legs-only fits a different, lower chair), so it is expected to
        //    fail until the engine can say "the top is not seen" (an occlusion/visibility term), which is not a prior.
        const auto p = params("chair", "etc/countable.toml");
        int ok_H = 0, ok_seat = 0, n = 0;
        std::mt19937 r2(7);
        for (int i = 0; i < 12; ++i)
        {
            const Truth t{0.486f + 0.067f * clampz(N(r2)), 0.480f + 0.028f * clampz(N(r2)), 0.80f + 0.06f * clampz(N(r2)), 0.59f + 0.04f * clampz(N(r2)), 0.059f};
            auto bs = chair_boxes(t, 0.4f, -0.3f);
            std::vector<Box> legs(bs.begin() + 2, bs.end());
            const float under = t.q * t.H - t.slab;
            CountableBelief b(CountableBeliefState{0.43f, -0.32f, p.prior_height_m, p.prior_footprint_m, p.prior_depth_m, 0.0f}, p);
            b.set_room_interior(Eigen::Vector2f(0.4f, 2.7f));
            const CountableFrame f = view(legs, under, p);
            for (int k = 0; k < 20; ++k) b.update(f);
            const auto& s = b.state(); const auto& S = b.covariance();
            const float seat = float(b.proportion_value(0)) * s.H, seat_sd = float(b.proportion_std(0)) * s.H;
            ++n; ok_H += std::abs(s.H - t.H) <= 3.0f * std::sqrt(S(2, 2)); ok_seat += std::abs(seat - t.q * t.H) <= 3.0f * std::max(seat_sd, 1e-6f);
            std::printf("legs-only %2d: H %.3f (truth %.3f, sd %.3f)  seat top %.3f (truth %.3f, sd %.3f)\n", i, s.H, t.H, std::sqrt(S(2, 2)), seat, t.q * t.H, seat_sd);
        }
        std::printf("legs-only (known failure equivalent): H within 3 sigma in %d/%d, seat top within 3 sigma in %d/%d\n", ok_H, n, ok_seat, n);
    }
    {   // ── toilet ──
        const auto p = params("toilet", "etc/config.toml");
        std::vector<Fit> normals, tails;
        const auto go = [&](const TTruth& t) { return run(p, toilet_boxes(t, 0.4f, -0.3f), 0.4f, -0.3f, t.H, t.w, t.h); };
        const auto draw = [&](float zw, float zh, float zH, float zb, float zt) {
            const float H = 0.778f + 0.031f * zH;
            return TTruth{0.494f + 0.035f * zw, 0.738f + 0.0125f * zh, H, 0.361f + 0.008f * zb, 0.201f + 0.011f * zt, 0.443f + 0.010f * zb};
        };
        for (int i = 0; i < 40; ++i) normals.push_back(go(draw(clampz(N(rng)), clampz(N(rng)), clampz(N(rng)), clampz(N(rng)), clampz(N(rng)))));
        for (int m = 0; m < 16; ++m)
        {
            const auto s = [&](int bit) { return (m >> bit) & 1 ? 2.0f : -2.0f; };
            tails.push_back(go(draw(s(0), s(1), s(2), s(3), 0.0f)));
        }
        report("toilet", normals, tails, 16);
    }
    std::printf(bad ? "sourced_prior_acceptance_test FAILED (%d)\n" : "sourced_prior_acceptance_test OK\n", bad);
    return bad ? 1 : 0;
}
