// tb1_table_test — TB1: the table on the shared countable engine (owner 12-08 "Move table into engine"), on SYNTHETIC tables whose
// truth is not the prior's mean, through the table's OWN loaded configuration (table_concept/etc/countable.toml + the manifest,
// rc::load_countable_config) and the persistent belief, as the agent builds it. It exists because K2c live (task-K2c-live-diagnosis.md)
// gave TABLE_1 (1.80 x 0.80) d² 263: the short side never seen, h pinned at 1.45 by the square size prior and the depth-unobserved
// boost (σ_h ~7 mm), a central panel latched by the corner legs.
//
// Scenes (camera points only, no LiDAR rays; a real camera's grazing view of the top is emulated by keeping top-surface points only
// within REACH of the near edge, and the faces whose outward normal points at the camera):
//   (a) DINING 1.80 x 0.80, H 0.75, seen from its LONG side only (camera 1.9 m out); the base is four corner legs AND a full-length
//       central panel 0.15 m behind the centre line (as TABLE_1's mesh) — its front face is a vertical plane under the top;
//   (b) ROUND, diameter 0.95, H 0.74, on a central pedestal; seen from one side. Truth for the box = its bounding square 0.95 x 0.95
//       (yaw is not scored: a round top has none);
//   (c) DESK 1.20 x 0.60, H 0.74, back edge 5 mm off a room wall (staged as the frame's wall), on two side panels; seen from the front.
// Scored per scene, against the truth mapped onto the estimate's c2v sheet ((w, h, yaw) or (h, w, yaw + π/2), yaw modulo π):
//   d² = eᵀ Σ⁻¹ e over the scored DOFs (6, or 5 for the round table) — the NEES of one trial. PASS: d² ≤ χ²(0.999) of its dof
//   (22.46 for 6, 20.52 for 5): a calibrated Gaussian exceeds it once in a thousand. One trial per scene, so this can catch a gross
//   miscalibration (K2c's 263) and cannot establish calibration — said so, not claimed.
//   (a) also: the UNSEEN extent is not pinned — its posterior σ ≥ 0.05 m (the K2c pin was 0.007–0.026 m; the class's own spread of a
//   dining short side is 0.117 m, so a value below 0.05 would be information no sensor gave). Bounds stated before the first run.
// Run: LANG=es_ES.UTF-8 ./tb1_table_test
#include <array>
#include <clocale>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <numbers>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_config.h"
#include <genericworker.h>
#include "beam_fixture.h"

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
constexpr float kPi = std::numbers::pi_v<float>;

static rc::CountableConfig table_config()
{
    const auto cwd = std::filesystem::current_path();
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "table_concept");
    ConfigLoader cl;
    cl.load("etc/countable.toml");
    const rc::CountableConfig c = rc::load_countable_config(cl);
    std::filesystem::current_path(cwd);
    return c;
}

// CountableFitter::run_inference's mapping (as table_symmetry_test), plus the TB1 size mixture where this build has one
static rc::CountableBeliefParams table_params(const rc::CountableConfig& c)
{
    rc::CountableBeliefParams p;
    p.sigma_base_m = c.ai2_sigma_base_m;
    p.range_noise_lat_per_m = c.ai2_range_noise_lat_per_m;
    p.clutter_frac = c.ai2_clutter_frac; p.clutter_scale_m = c.ai2_clutter_scale_m;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_footprint_std = c.ai2_prior_footprint_std;
    p.prior_depth_m = c.ai2_prior_depth_m; p.prior_depth_std = c.ai2_prior_depth_std;
    p.prior_height_m = c.ai2_prior_height_m; p.prior_height_std = c.ai2_prior_height_std;
    p.depth_unobs_precision = c.ai2_depth_unobs_precision; p.depth_obs_band_m = c.ai2_depth_obs_band_m;
    p.top_no_float_precision = c.ai2_top_no_float_precision; p.top_no_float_margin_m = c.ai2_top_no_float_margin_m;
    p.plaus_height_min = c.plaus_height_min; p.plaus_height_soft = c.plaus_height_soft;
    p.plaus_height_prior_gain = c.plaus_height_prior_gain;
    p.wall_flush_prior = c.ai2_wall_flush_prior;
    p.wall_precision = c.ai2_wall_precision;
    p.wall_reach_m = c.ai2_wall_reach_m; p.wall_no_cross_precision = c.ai2_wall_no_cross_precision;
    p.wall_explain_frac = c.ai2_wall_explain_frac; p.wall_explain_sigma_m = c.ai2_wall_explain_sigma_m;
    p.symmetric = c.shape_symmetric;
    p.room_axis_std = c.ai2_room_axis_std_deg * 0.017453293f;
    p.volatility_infer = c.ai2_volatility_infer;
    p.move_rate_per_day = c.move_rate_per_day; p.move_scale_m = c.move_scale_m; p.move_scale_rad = c.move_scale_rad;
    p.wall_standoff_m = c.wall_standoff_m; p.wall_standoff_std_m = c.wall_standoff_std_m;
    p.vertical_extent_m = c.vertical_extent_m;
    p.shape_parts = c.shape_parts; p.solid_parts = c.solid_parts; p.shape_proportions = c.shape_proportions;
    p.layer_spread_m = c.layer_spread_m;
    p.wall_explain_frac = 0.0f;   // no room polygon in these scenes (the fitter's rule)
    if (c.ai2_age_nominal_dt_s > 0.0f) p.predict_period_s = c.ai2_age_nominal_dt_s;
    p.volatility_lr = c.ai2_volatility_lr; p.volatility_sigma = c.ai2_volatility_sigma;
    p.pixel_sigma_over_f = c.pixel_sigma_over_f; p.depth_sigma0_m = c.depth_sigma0_m; p.depth_sigma_range_coef = c.depth_sigma_range_coef;
    p.model_sigma_m = c.model_sigma_m; p.footprint_residual = c.footprint_residual;
    p.depth_bias_std = c.depth_bias_std; p.depth_scale_std = c.depth_scale_std;
    p.common_mode_pos_std = c.ai2_common_mode_pos_std; p.common_mode_size_std = c.ai2_common_mode_size_std;
    p.common_mode_yaw_std = c.ai2_common_mode_yaw_std;
    p.gn_iters = c.ai2_gn_iters;
    p.coverage_precision = c.coverage_precision; p.coverage_robust_c_m = c.coverage_robust_c_m;
    p.free_space_precision = c.free_space_precision; p.footprint_moment_precision = c.footprint_moment_precision;
    p.persistent = c.lidar_measures_on_gated;
    p.beam = rc::test::test_beam_config();
    [](auto& pp, const auto& cc) { if constexpr (requires { pp.size_mixture = cc.size_mixture; }) pp.size_mixture = cc.size_mixture; }(p, c);
    return p;
}

// An axis-aligned (world) box, and the points on its faces that face the camera (2 cm grid)
struct Box { float x0, x1, y0, y1, z0, z1; };
static void faces(const Box& b, const Eigen::Vector3f& cam, std::vector<Eigen::Vector3f>& out, float top_reach_y = 1e9f)
{
    constexpr float g = 0.02f;
    const auto n_of = [](float a, float b) { return std::max(2, int(std::ceil((b - a) / g))); };
    const int nx = n_of(b.x0, b.x1), ny = n_of(b.y0, b.y1), nz = n_of(b.z0, b.z1);
    const auto at = [](float a, float b, int i, int n) { return a + (b - a) * (float(i) + 0.5f) / float(n); };
    if (cam.y() < b.y0) for (int i = 0; i < nx; ++i) for (int k = 0; k < nz; ++k) out.emplace_back(at(b.x0, b.x1, i, nx), b.y0, at(b.z0, b.z1, k, nz));
    if (cam.y() > b.y1) for (int i = 0; i < nx; ++i) for (int k = 0; k < nz; ++k) out.emplace_back(at(b.x0, b.x1, i, nx), b.y1, at(b.z0, b.z1, k, nz));
    if (cam.x() < b.x0) for (int j = 0; j < ny; ++j) for (int k = 0; k < nz; ++k) out.emplace_back(b.x0, at(b.y0, b.y1, j, ny), at(b.z0, b.z1, k, nz));
    if (cam.x() > b.x1) for (int j = 0; j < ny; ++j) for (int k = 0; k < nz; ++k) out.emplace_back(b.x1, at(b.y0, b.y1, j, ny), at(b.z0, b.z1, k, nz));
    if (cam.z() > b.z1)
        for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j)
        {
            const float y = at(b.y0, b.y1, j, ny);
            if (y <= top_reach_y) out.emplace_back(at(b.x0, b.x1, i, nx), y, b.z1);
        }
}

static rc::CountableFrame frame_of(std::vector<Eigen::Vector3f> pts, const rc::CountableBeliefParams& p, const Eigen::Vector3f& cam)
{
    rc::CountableFrame f;
    f.points = std::move(pts);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    float top = 0.0f; for (const auto& q : f.points) top = std::max(top, q.z());
    f.z_top_obs = top;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = cam.head<2>();
    return f;
}

// The persistent birth's cold-start seed (CountableFitter: cloud moment centre, p95 top, ext_major, the depth prior below the band)
static rc::CountableBeliefState seed_of(const rc::CountableFrame& f, const rc::CountableConfig& c)
{
    std::vector<float> zs; for (const auto& q : f.points) zs.push_back(q.z());
    std::ranges::sort(zs);
    rc::CountableBeliefState s0{0, 0, zs[std::size_t(0.95f * float(zs.size() - 1))], c.ai2_prior_footprint_m, c.ai2_prior_footprint_m, 0.0f};
    const float z_hi = s0.H + 3.0f * c.ai2_sigma_base_m, z_lo = 3.0f * c.ai2_sigma_base_m;
    const auto mom = rc::CountableBelief::footprint_moment(f.points, z_lo, z_hi);
    CHECK(mom.ok);
    s0.cx = mom.cx; s0.cy = mom.cy;
    s0.w = std::max(0.10f, mom.ext_major);
    s0.h = mom.ext_minor > c.ai2_depth_obs_band_m ? mom.ext_minor : (c.ai2_prior_depth_m > 0.0f ? c.ai2_prior_depth_m : c.ai2_prior_footprint_m);
    const float sum = mom.ext_major + mom.ext_minor;
    if (sum > 1e-4f and (mom.ext_major - mom.ext_minor) / sum > 0.10f) s0.yaw = mom.phi;
    return s0;
}

struct Truth { float cx, cy, H, w, h, yaw; };
struct Score { double d2 = 0; std::array<double, 6> z{}; std::array<double, 6> sd{}; float unseen_sd = 0; bool swapped = false; };

// d² against the truth on the estimate's c2v sheet (the nearer of (w, h, yaw) and (h, w, yaw + π/2), yaw mod π); `dof` = 6, or 5
// without yaw. unseen_sd = the posterior σ of the extent ACROSS the camera's line of sight's normal (the truth's h on its sheet).
static Score score(const rc::CountableBelief& b, const Truth& t, int dof)
{
    const auto& s = b.state();
    const Eigen::Matrix<double, 6, 6> S = b.covariance().cast<double>();
    Score best; best.d2 = 1e300;
    for (const bool sw : {false, true})
    {
        const double tw = sw ? t.h : t.w, th = sw ? t.w : t.h, tyaw = t.yaw + (sw ? 0.5 * M_PI : 0.0);
        Eigen::Matrix<double, 6, 1> e;
        e << s.cx - t.cx, s.cy - t.cy, s.H - t.H, s.w - tw, s.h - th, std::remainder(double(s.yaw) - tyaw, M_PI);
        const int n = dof;
        const Eigen::MatrixXd Sn = S.topLeftCorner(n, n);
        const Eigen::VectorXd en = e.head(n);
        const double d2 = en.dot(Sn.ldlt().solve(en));
        if (d2 < best.d2)
        {
            best.d2 = d2; best.swapped = sw;
            for (int i = 0; i < 6; ++i) { best.sd[std::size_t(i)] = std::sqrt(std::max(0.0, S(i, i))); best.z[std::size_t(i)] = e(i) / best.sd[std::size_t(i)]; }
            best.unseen_sd = float(best.sd[sw ? 3 : 4]);
        }
    }
    return best;
}

static void report(const char* name, const rc::CountableBelief& b, const Truth& t, const Score& r, int dof)
{
    const auto& s = b.state();
    std::printf("%s: est (cx %.3f cy %.3f H %.3f w %.3f h %.3f yaw %.3f)  truth (%.3f %.3f %.3f %.3f %.3f %.3f)%s\n", name, s.cx, s.cy, s.H,
                s.w, s.h, s.yaw, t.cx, t.cy, t.H, t.w, t.h, t.yaw, r.swapped ? "  [swap sheet]" : "");
    std::printf("   sd  (%.3f %.3f %.3f %.3f %.3f %.3f)  z (%+.2f %+.2f %+.2f %+.2f %+.2f %+.2f)  NEES d² %.2f over %d dof%s\n", r.sd[0],
                r.sd[1], r.sd[2], r.sd[3], r.sd[4], r.sd[5], r.z[0], r.z[1], r.z[2], r.z[3], r.z[4], r.z[5], r.d2, dof,
                dof == 5 ? " (yaw not scored)" : "");
}

static rc::CountableBelief run(const std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& cam, const rc::CountableConfig& c,
                               const rc::CountableBeliefParams& p, const std::function<void(rc::CountableFrame&)>& stage = {})
{
    rc::CountableFrame f = frame_of(pts, p, cam);
    if (stage) stage(f);
    rc::CountableBelief b(seed_of(f, c), p);
    const bool tr = std::getenv("TB1_TRACE") != nullptr;   // TB1_TRACE=1: the seed, the first updates and the responsibilities
    if (tr) { const auto& s = b.state(); std::printf("  seed  cx %.3f cy %.3f H %.3f w %.3f h %.3f yaw %.3f  npts %zu\n", s.cx, s.cy, s.H, s.w, s.h, s.yaw, f.points.size()); }
    for (int k = 0; k < 30; ++k)
    {
        b.update(f);
        if (tr and (k < 3 or k == 29)) { const auto& s = b.state(); std::printf("  upd %d cx %.3f cy %.3f H %.3f w %.3f h %.3f yaw %.3f sd_w %.3f q %.3f sd_q %.3f\n", k, s.cx, s.cy, s.H, s.w, s.h, s.yaw, std::sqrt(b.covariance()(3,3)), b.proportion_value(0), b.proportion_std(0)); }
    }
#if __has_include("size_mixture_math.h")   // TB1's header; absent at the base the test was first run red on
    if (tr and not p.size_mixture.empty())
    {
        const auto& s = b.state();
        const auto cc = rc::manifest::size_mixture_correction(p.size_mixture, {s.H, s.w, s.h}, {p.prior_height_m, p.prior_footprint_m, p.depth_mean()},
                                                              {p.prior_height_std, p.prior_footprint_std, p.depth_std()});
        std::printf("  r:"); for (double x : cc.r) std::printf(" %.3f", x); std::printf("\n");
    }
#endif
    return b;
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    // --known-failure round: assert only (b), and print "still failing as recorded" while it fails (ctest's PASS_REGULAR_EXPRESSION)
    const bool kf_round = argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "round";
    const rc::CountableConfig c = table_config();
    const rc::CountableBeliefParams p = table_params(c);
    CHECK(p.persistent and p.symmetric);
    constexpr double kChi6 = 22.458, kChi5 = 20.515;   // χ² 0.999 quantiles, 6 and 5 dof

    // (a) dining 1.80 x 0.80 from the long side: centre (0.40, −0.30), w along x
    {
        const Truth t{0.40f, -0.30f, 0.75f, 1.80f, 0.80f, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.40f - 1.90f, 1.20f);
        const float x0 = t.cx - 0.9f, x1 = t.cx + 0.9f, y0 = t.cy - 0.4f, y1 = t.cy + 0.4f, tu = t.H - 0.03f;
        std::vector<Eigen::Vector3f> pts;
        faces({x0, x1, y0, y1, tu, t.H}, cam, pts, y0 + 0.30f);                       // the top: front edge + the near 0.30 m of its surface
        for (const float sx : {-1.0f, 1.0f})                                         // the FRONT corner legs (the back ones hide behind)
        { const float lx = t.cx + sx * 0.82f; faces({lx - 0.03f, lx + 0.03f, y0 + 0.05f, y0 + 0.11f, 0.0f, tu}, cam, pts, -1e9f); }
        faces({x0 + 0.04f, x1 - 0.04f, t.cy + 0.13f, t.cy + 0.17f, 0.02f, 0.60f}, cam, pts, -1e9f);   // the central panel's front face
        const rc::CountableBelief b = run(pts, cam, c, p);
        const Score r = score(b, t, 6);
        report("(a) dining 1.80x0.80, long side only", b, t, r, 6);
        std::printf("   the unseen extent's sd %.3f (not pinned: >= 0.05)\n", r.unseen_sd);
        CHECK(r.d2 <= kChi6);
        CHECK(r.unseen_sd >= 0.05f);
    }
    // (b) round, diameter 0.95, on a pedestal
    {
        const Truth t{0.40f, -0.30f, 0.74f, 0.95f, 0.95f, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.475f - 1.90f, 1.20f);
        const float R = 0.475f, tu = t.H - 0.03f;
        std::vector<Eigen::Vector3f> pts;
        for (int i = 0; i < 90; ++i)
        {
            const float a = -kPi + 2.0f * kPi * (float(i) + 0.5f) / 90.0f;
            const Eigen::Vector2f n(std::cos(a), std::sin(a));
            if (n.y() >= 0.0f) continue;                                             // the rim faces the camera (−y half)
            for (int k = 0; k < 2; ++k) pts.emplace_back(t.cx + R * n.x(), t.cy + R * n.y(), tu + 0.03f * (float(k) + 0.5f) / 2.0f);
        }
        for (float x = t.cx - R; x <= t.cx + R; x += 0.02f)
            for (float y = t.cy - R; y <= t.cy - R + 0.30f; y += 0.02f)               // the near 0.30 m of the disc
                if ((x - t.cx) * (x - t.cx) + (y - t.cy) * (y - t.cy) <= R * R) pts.emplace_back(x, y, t.H);
        for (int i = 0; i < 12; ++i) for (int k = 0; k < 30; ++k)                     // the pedestal, radius 0.08, its front half
        {
            const float a = -kPi + kPi * (float(i) + 0.5f) / 12.0f;
            pts.emplace_back(t.cx + 0.08f * std::cos(a), t.cy + 0.08f * std::sin(a), 0.02f + (tu - 0.02f) * (float(k) + 0.5f) / 30.0f);
        }
        const rc::CountableBelief b = run(pts, cam, c, p);
        const Score r = score(b, t, 5);
        report("(b) round 0.95", b, t, r, 5);
        // KNOWN FAILURE (task-TB1-report.md): the countable model has no round top (the manifest's shape_variants round/square are
        // the legacy agent's), so the half-rim seen inside a square box carries information on h that a round top does not have, and
        // at H 0.73 the size mixture's height picks the DESK type (0.70–0.75 m) over the dining ones; h then sits at a desk's short
        // side 0.60 ± 0.054 against 0.95. Asserted only under --known-failure round, so a fix shows up as that test failing.
        if (kf_round)
        {
            if (r.d2 > kChi5) { std::printf("tb1_table_test: (b) round still failing as recorded (d² %.1f > %.1f)\n", r.d2, kChi5); return 0; }
            std::printf("tb1_table_test: (b) round NOW PASSES (d² %.2f) — retire the known failure\n", r.d2);
            return 1;
        }
    }
    // (c) desk 1.20 x 0.60 against a wall (back edge 5 mm off it), on two side panels
    {
        const Truth t{0.40f, -0.30f, 0.74f, 1.20f, 0.60f, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.30f - 1.60f, 1.20f);
        const float x0 = t.cx - 0.6f, x1 = t.cx + 0.6f, y0 = t.cy - 0.3f, y1 = t.cy + 0.3f, tu = t.H - 0.03f;
        std::vector<Eigen::Vector3f> pts;
        faces({x0, x1, y0, y1, tu, t.H}, cam, pts, y0 + 0.30f);
        for (const float sx : {-1.0f, 1.0f})
        { const float lx = t.cx + sx * 0.57f; faces({lx - 0.02f, lx + 0.02f, y0 + 0.03f, y1 - 0.03f, 0.0f, tu}, cam, pts, -1e9f); }
        const float wall_y = y1 + 0.005f;
        const rc::CountableBelief b = run(pts, cam, c, p, [&](rc::CountableFrame& f) {
            f.wall.ok = true; f.wall.p = Eigen::Vector2f(t.cx, wall_y); f.wall.n = Eigen::Vector2f(0.0f, -1.0f);
            f.wall.sigma_m = 0.02f; f.wall.length_m = 3.0f; f.wall.room = 1; f.wall.edge = 0;
        });
        const Score r = score(b, t, 6);
        report("(c) desk 1.20x0.60 against a wall", b, t, r, 6);
        CHECK(r.d2 <= kChi6);
    }
    std::printf(bad ? "tb1_table_test FAILED (%d)\n" : "tb1_table_test OK\n", bad);
    return bad ? 1 : 0;
}
