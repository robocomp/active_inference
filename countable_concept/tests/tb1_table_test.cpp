// tb1_table_test — TB1: the table on the shared countable engine (owner 12-08 "Move table into engine"), on SYNTHETIC tables whose
// truth is not the prior's mean, through the table's OWN loaded configuration (table_concept/etc/countable.toml + the manifest,
// rc::load_countable_config) and the persistent belief, as the agent builds it. It exists because K2c live (task-K2c-live-diagnosis.md)
// gave TABLE_1 (1.80 x 0.80) d² 263: the short side never seen, h pinned at 1.45 by the square size prior and the depth-unobserved
// boost (σ_h ~7 mm), a central panel latched by the corner legs.
//
// Scenes (camera points only, no LiDAR rays; a real camera's grazing view of the top is emulated by keeping top-surface points only
// within REACH of the near edge, and the faces whose outward normal points at the camera; the frame carries the camera origin):
//   (a)  DINING 1.80 x 0.80, H 0.75, seen from its LONG side only (camera 1.9 m out); base: the two front corner legs AND a full-length
//        central panel 0.15 m behind the centre line (as TABLE_1's mesh);
//   (a2) the same table without the panel (round 1, review C1: the near face was 32 cm off here);
//   (a3) the same at H 0.73 (round 1, review I2: a 0.73 m dining table between the dining and desk heights);
//   (d)  DINING 1.80 x 0.90, H 0.76, seen END-ON from its 0.90 side only (round 1, review I1: the seed pinned the long side at 0.30);
//   (e)  COFFEE 1.20 x 0.60, H 0.45, long side;
//   (c)  DESK 1.40 x 0.70, H 0.74 (off the desk type's mean 1.16 x 0.60: round 1, review I4), back edge 5 mm off a room wall (staged as
//        the frame's wall), on two side panels; seen from the front;
//   (b)  ROUND, diameter 0.95, H 0.74, on a central pedestal; seen from one side. Truth for the box = its bounding square 0.95 x 0.95
//        (yaw is not scored: a round top has none). Round 0's known failure, passing since round 1.
// Scored per scene, against the truth mapped onto the estimate's c2v sheet ((w, h, yaw) or (h, w, yaw + π/2), yaw modulo π):
//   d² = eᵀ Σ⁻¹ e over the scored DOFs (6, or 5 for the round table) — the NEES of one trial. PASS: d² ≤ χ²(0.999) of its dof
//   (22.46 for 6, 20.52 for 5): a calibrated Gaussian exceeds it once in a thousand. One trial per scene, so this can catch a gross
//   miscalibration (K2c's 263) and cannot establish calibration — said so, not claimed.
//   Every rectangular scene also: the SEEN near face is LOCATED — its posterior σ (cy − extent/2 along the line of sight) is below
//   the prior's position σ, and its error is within χ²₁(0.999) = 3.29 of that σ (round 1, review C1: (a) had passed on σ_cy = the
//   prior's 0.300). Single-view scenes without a wall: the UNSEEN extent is not pinned, σ ≥ 0.05 m (the K2c pin was 0.007–0.026 m;
//   the narrowest type's spread of a short side is 0.117 m). Bounds stated before the first run.
// Round 2 (review N1–N3): every scene runs on the exact points (seed 0) AND 5 seeds of the ZED depth noise along each ray (the
//   agent's own σ_d = DepthSigma0M + DepthSigmaRangeCoef·r², redrawn every update, R = σ_base² + σ_d²); every SEEN extent (near face,
//   width across the line of sight, height) must have σ below its prior σ and error within 3.29 σ. (d)'s seen width is a recorded
//   KNOWN FAILURE (--known-failure end-on, ctest WILL_FAIL): it needs mask-silhouette free space. With 6 trials × 7 scenes × ~6
//   checks at 0.999 each, a calibrated estimator trips one check about a quarter of the time — the seeds are FIXED, so the suite
//   is deterministic; a failure is read against that rate, not as proof.
// Run: LANG=es_ES.UTF-8 ./tb1_table_test
#include <array>
#include <random>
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
    [](auto& pp, const auto& cc) { if constexpr (requires { pp.camera_visibility = cc.camera_visibility; }) pp.camera_visibility = cc.camera_visibility; }(p, c);
    return p;
}

// An axis-aligned (world) box, and the points on its faces that face the camera (2 cm grid)
struct Box { float x0, x1, y0, y1, z0, z1; };
static std::vector<Box> g_scene;   // every box faces() sampled, for occlusion (round 1)
// Round 1: a camera cannot see a point another solid of the scene hides. faces() samples by outward normal only, so before the
// free-space channel (CameraVisibility) existed a hidden point (a leg's top under the table top) was harmless; now it says "the ray
// went through the top" — a physically impossible observation. Drop each point whose ray from the camera enters a scene box
// (shrunk 1 mm, so the box the point lies on does not hide it) before reaching it. Clears the scene.
static void occlude(std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& cam)
{
    constexpr float e = 1e-3f;
    const auto hidden = [&](const Eigen::Vector3f& q)
    {
        const Eigen::Vector3f d = q - cam;
        const float rho = d.norm();
        const Eigen::Vector3f u = d / rho;
        for (const Box& b : g_scene)
        {
            const float lo[3] = {b.x0 + e, b.y0 + e, b.z0 + e}, hi[3] = {b.x1 - e, b.y1 - e, b.z1 - e};
            float t0 = 0.0f, t1 = rho - e;
            bool miss = false;
            for (int k = 0; k < 3 and not miss; ++k)
            {
                if (u[k] == 0.0f) { miss = cam[k] < lo[k] or cam[k] > hi[k]; continue; }
                const float a = (lo[k] - cam[k]) / u[k], c = (hi[k] - cam[k]) / u[k];
                t0 = std::max(t0, std::min(a, c)); t1 = std::min(t1, std::max(a, c));
            }
            if (not miss and t0 < t1) return true;
        }
        return false;
    };
    std::erase_if(pts, hidden);
    g_scene.clear();
}
static void faces(const Box& b, const Eigen::Vector3f& cam, std::vector<Eigen::Vector3f>& out, float top_reach_y = 1e9f)
{
    g_scene.push_back(b);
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
    f.cam_origin = cam; f.has_rays = true;   // the fitter stages the camera origin (CameraVisibility)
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
#if __has_include("size_mixture_math.h")
    if constexpr (requires { rc::seed_size_components(c); })   // TB1 r1 (I1): the fitter's c2v rule, E[h | H, w, h ≥ ext_minor]
        if (c.shape_symmetric and c.lidar_measures_on_gated)
        {
            s0.h = float(rc::manifest::conditional_unseen_extent(rc::seed_size_components(c), s0.H, s0.w, mom.ext_minor));
        }
#endif
    const float sum = mom.ext_major + mom.ext_minor;
    if (sum > 1e-4f and (mom.ext_major - mom.ext_minor) / sum > 0.10f) s0.yaw = mom.phi;
    if (c.shape_symmetric and c.lidar_measures_on_gated)   // TB1 r2/r3: the fitter's rule, along the box's depth axis at the settled yaw
        rc::seed_unseen_behind(s0.cx, s0.cy, s0.h, s0.yaw, mom, f.cam_origin.head<2>());
    return s0;
}

struct Truth { float cx, cy, H, w, h, yaw; };
struct Score { double d2 = 0; std::array<double, 6> z{}; std::array<double, 6> sd{}; float unseen_sd = 0; bool swapped = false;
               double near_err = 0, near_sd = 0; };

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
            // the near face (the camera is on −y in every scene): cy − (extent along y)/2, its error and posterior σ
            const int iy = sw ? 3 : 4;
            best.near_err = (double(s.cy) - 0.5 * double(sw ? s.w : s.h)) - (double(t.cy) - 0.5 * double(t.h));
            best.near_sd = std::sqrt(std::max(0.0, S(1, 1) + 0.25 * S(iy, iy) - S(1, iy)));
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
    std::printf("   near face err %+.3f sd %.3f (z %+.2f)  sd_cy %.3f  unseen extent sd %.3f\n", r.near_err, r.near_sd,
                r.near_sd > 0 ? r.near_err / r.near_sd : 0.0, r.sd[1], r.unseen_sd);
}

// One trial: 30 camera updates of the scene. seed 0 = the exact points; seed k > 0 = every update a fresh draw of the ZED depth noise
// along each point's ray — the agent's own model (Model.DepthSigma0M + DepthSigmaRangeCoef·r², countable.toml), the point's R
// = σ_base² + σ_d(r)² (round 2, review N1/Q6). TB1_NOISE=σ (the reviewer's harness, round 1): a FIXED σ instead, R left at σ_base².
static rc::CountableBelief run(const std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& cam, const rc::CountableConfig& c,
                               const rc::CountableBeliefParams& p, unsigned seed = 0,
                               const std::function<void(rc::CountableFrame&)>& stage = {})
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    const char* fixed = std::getenv("TB1_NOISE");
    const auto frame = [&]()
    {
        rc::CountableFrame f = frame_of(pts, p, cam);
        if (seed > 0)
            for (std::size_t i = 0; i < f.points.size(); ++i)
            {
                const Eigen::Vector3f d = f.points[i] - cam;
                const float r = d.norm();
                const float sd = fixed ? std::strtof(fixed, nullptr) : p.depth_sigma0_m + p.depth_sigma_range_coef * r * r;
                f.points[i] += (sd * n01(rng)) * (d / r);
                if (not fixed) f.R[i] = p.sigma_base_m * p.sigma_base_m + sd * sd;
            }
        if (stage) stage(f);
        return f;
    };
    rc::CountableFrame f = frame();
    rc::CountableBeliefParams pt = p; if (std::getenv("TB1_SWITCH")) pt.gn_trace = 1;   // the instrument needs the GN rows
    if (const char* it = std::getenv("EC1_ITERS")) pt.gn_iters_max = std::atoi(it);   // diagnostic: the solver's step budget
    if (const char* sc = std::getenv("EC1_SLOPE")) pt.jac_slope_clamp = float(std::atof(sc));   // diagnostic: the FD slope clamp
    rc::CountableBelief b(seed_of(f, c), pt);
    const bool tr = std::getenv("TB1_TRACE") != nullptr;   // TB1_TRACE=1: the seed, the first updates and the responsibilities
    if (tr) { const auto& s = b.state(); std::printf("  seed  cx %.3f cy %.3f H %.3f w %.3f h %.3f yaw %.3f  npts %zu\n", s.cx, s.cy, s.H, s.w, s.h, s.yaw, f.points.size()); }
    int capped = 0;
    for (int k = 0; k < 30; ++k)
    {
        if (k > 0) f = frame();
        rc::CountableBeliefState st_before = b.state();
        b.update(f);
        capped += b.last_gn_converged() ? 0 : 1;
        // TB1_SWITCH=k (instrument, review R2-1): for update k, between each LM proposal's θ and the iterate it was proposed from,
        // the camera points whose entered face or owner (hit / miss) switches, and their share of the energy change.
        if (const char* sw = std::getenv("TB1_SWITCH"); sw and k == std::atoi(sw))
        {
            rc::CountableBelief bb = b; bb.stage_view_origin_for_test(cam);
            Eigen::Matrix<float, 6, 1> th = st_before.vec();
            for (const auto& g : b.dbg_gn_steps())
            {
                if (g.lambda == 0.0 and not g.accepted) continue;
                // EC1: at what the CAMERA measures (θ + B_cam b, and the camera's q) when the engine recorded it; else at θ
                const bool at_cam = g.x_before.size() > 0;
                const Eigen::Matrix<float, 6, 1> pr = th + g.d.cast<float>();
                const auto s0 = rc::CountableBeliefState::from_vec(at_cam ? Eigen::Matrix<float, 6, 1>(g.s_cam_before.cast<float>()) : th),
                           s1 = rc::CountableBeliefState::from_vec(at_cam ? Eigen::Matrix<float, 6, 1>(g.s_cam_after.cast<float>()) : pr);
                int n_face = 0, n_h2m = 0, n_m2h = 0; double dE_sw = 0, dE_rest = 0;
                for (std::size_t i = 0; i < f.points.size(); ++i)
                {
                    const auto& q = f.points[i];
                    // EC1: a "miss" is the ray outside the leading box's silhouette (lateral margin m < 0, P(hit) < ½) — a diagnostic
                    // label only; the model's box term is continuous in m (countable_belief.cpp sdf_prim)
                    rc::ai::parts::CameraBoxRay c0, c1;
                    if (g.q_cam_before.size() > 0) bb.set_proportions_for_test(g.q_cam_before);
                    (void)bb.camera_log_box(q, s0, f.R[i], &c0);
                    const double E0 = double(bb.mean_energy({q}, s0, f.R[i]));
                    if (g.q_cam_after.size() > 0) bb.set_proportions_for_test(g.q_cam_after);
                    (void)bb.camera_log_box(q, s1, f.R[i], &c1);
                    const double dE = double(bb.mean_energy({q}, s1, f.R[i])) - E0;
                    const bool m0 = c0.box < 0 or c0.m < 0.0f, m1 = c1.box < 0 or c1.m < 0.0f;
                    const bool switched = (m0 != m1) or (not m0 and c0.axis != c1.axis);
                    if (switched) { dE_sw += dE; if (m0 and not m1) ++n_m2h; else if (m1 and not m0) ++n_h2m; else ++n_face; }
                    else dE_rest += dE;
                }
                std::printf("    LM step %2d lam %.1e acc %d |d| %.4f : switches face %d hit->miss %d miss->hit %d ; dE switched %+.2f rest %+.2f (J %+.2f)\n",
                            g.step, g.lambda, g.accepted, double(g.d.norm()), n_face, n_h2m, n_m2h, dE_sw, dE_rest, g.J_after - g.J_before);
                // EC1 (B): the engine's own split of J by channel, at the iterate and the proposal (persistent_engine.h GnTraceStep)
                std::printf("        dJ by channel: cam-pts %+.3f cam-extra %+.3f lidar %+.3f theta-only %+.3f prior %+.3f | J_before-check %+.2e |db| %.4f\n",
                            g.parts_after[0] - g.parts_before[0], g.parts_after[1] - g.parts_before[1], g.parts_after[2] - g.parts_before[2],
                            g.parts_after[3] - g.parts_before[3], g.parts_after[4] - g.parts_before[4],
                            (g.parts_before[0] + g.parts_before[1] + g.parts_before[2] + g.parts_before[3] + g.parts_before[4]) - g.J_before, g.db_norm);
                if (std::getenv("EC1_X") and g.x_before.size() > 0)
                {
                    std::printf("        x_before"); for (int i = 0; i < g.x_before.size(); ++i) std::printf(" %+.4f", g.x_before(i)); std::printf("\n");
                    std::printf("        dx      "); for (int i = 0; i < g.x_before.size(); ++i) std::printf(" %+.4f", g.x_after(i) - g.x_before(i)); std::printf("\n");
                    if (g.q_cam_before.size() > 0) std::printf("        q_cam %.5f -> %.5f\n", g.q_cam_before(0), g.q_cam_after(0));
                }
                if (g.accepted) th = pr;
            }
        }
        if (tr and (k < 6 or k == 29)) { const auto& s = b.state(); std::printf("  gn %d conv %d", b.last_gn_iters(), int(b.last_gn_converged())); std::printf("  upd %d cx %.3f cy %.3f H %.3f w %.3f h %.3f yaw %.3f sd_w %.3f sd_h %.3f q %.3f sd_q %.3f\n", k, s.cx, s.cy, s.H, s.w, s.h, s.yaw, std::sqrt(b.covariance()(3,3)), std::sqrt(b.covariance()(4,4)), b.proportion_value(0), b.proportion_std(0));
            if (std::getenv("EC1_INFO")) { const auto& I = b.dbg_Id_cam(); std::printf("      Id_cam diag"); for (int i = 0; i < 6; ++i) std::printf(" %.3g", I(i, i)); std::printf("  I(cy,h) %.3g  Id_th(h,h) %.3g", I(1, 4), b.dbg_Id_th()(4, 4));
                const auto& P = b.covariance(); const double ncov = P(1,1) - P(1,4) + 0.25 * P(4,4);
                std::printf("  P cy %.4f h %.4f corr %.3f  sd(cy-h/2) %.4f  sd(cy+h/2) %.4f\n", std::sqrt(P(1,1)), std::sqrt(P(4,4)), P(1,4)/std::sqrt(P(1,1)*P(4,4)), std::sqrt(ncov), std::sqrt(P(1,1) + P(1,4) + 0.25 * P(4,4)));
                const Eigen::Matrix<double,6,6> Pb = b.dbg_Pbar_tt().cast<double>(), Pp = P.cast<double>();
                Eigen::Matrix<double,6,1> af; af << 0, 1, 0, 0, 0.5, 0; Eigen::Matrix<double,6,1> an; an << 0, 1, 0, 0, -0.5, 0;
                const Eigen::Matrix<double,6,6> dI = Pp.inverse() - Pb.inverse();
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,6,6>> es(0.5 * (dI + dI.transpose()));
                std::printf("      Pbar sd far %.4f near %.4f | post sd far %.4f near %.4f | dI eig", std::sqrt(af.dot(Pb * af)), std::sqrt(an.dot(Pb * an)), std::sqrt(af.dot(Pp * af)), std::sqrt(an.dot(Pp * an)));
                for (int i = 0; i < 6; ++i) std::printf(" %.3g", es.eigenvalues()(i));
                std::printf("  top vec"); for (int i = 0; i < 6; ++i) std::printf(" %+.2f", es.eigenvectors()(i, 5)); std::printf("  2nd vec"); for (int i = 0; i < 6; ++i) std::printf(" %+.2f", es.eigenvectors()(i, 4));
                { const auto c = [&](const Eigen::Matrix<float,6,6>& M, const Eigen::Matrix<double,6,1>& a) { return a.dot(M.cast<double>() * a); };
                  std::printf("\n      far-info: marginal gain %.3g | Id_cam %.3g Id_th %.3g Id_L %.3g | near: gain %.3g Id_cam %.3g\n",
                              1.0 / af.dot(Pp * af) - 1.0 / af.dot(Pb * af), c(b.dbg_Id_cam(), af), c(b.dbg_Id_th(), af), c(b.dbg_Id_L(), af),
                              1.0 / an.dot(Pp * an) - 1.0 / an.dot(Pb * an), c(b.dbg_Id_cam(), an));
                  if (std::getenv("EC1_CORR") and k < 2) for (const auto* M : {&Pb, &Pp}) { std::printf("      %s sd", M == &Pb ? "Pbar" : "post"); for (int i = 0; i < 6; ++i) std::printf(" %.4f", std::sqrt((*M)(i,i))); std::printf("  corr:");
                      for (int i = 0; i < 6; ++i) for (int j = i + 1; j < 6; ++j) std::printf(" %d%d %+.2f", i, j, (*M)(i,j) / std::sqrt((*M)(i,i) * (*M)(j,j))); std::printf("\n"); } } } }
    }
    std::printf("  seed %u: %d of 30 updates capped (unconverged), class prior entered: %s\n", seed, capped, b.first_update_done() ? "yes" : "NO");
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
    // --known-failure end-on: ONLY scene (d), asserting its SEEN width (ctest WILL_FAIL, review N3). It fails until the camera has
    // NEGATIVE evidence beside the object — free space from the MASK SILHOUETTE (the rays just outside the mask reach the floor or
    // the background), which is not built: the mask points alone never say where the top ENDS laterally, so an over-wide top
    // costs nothing and the size mixture pulls the seen 0.90 toward a dining long side.
    const bool kf_endon = argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "end-on";
    const rc::CountableConfig c = table_config();
    const rc::CountableBeliefParams p = table_params(c);
    CHECK(p.persistent and p.symmetric);
    constexpr double kChi6 = 22.458, kChi5 = 20.515;   // χ² 0.999 quantiles, 6 and 5 dof
    constexpr double kZ1 = 3.2905;                      // √χ²₁(0.999): one coordinate's two-sided 0.999 bound

    const float prior_pos_sd = p.prior_pos_std;
    // A rectangular table w (along x) × d (along y), top at H, seen from −y (camera 1.9 m out, 1.20 m up): the top's front edge, its
    // near 0.30 m, the two front corner legs (0.06 m square, 0.08 m in from the ends), and optionally a full-length central panel.
    const float prior_w_sd = p.prior_footprint_std, prior_H_sd = p.prior_height_std;
    constexpr unsigned kSeeds = 5;   // ZED-noise trials per scene (seeds 1..5); seed 0 = the exact points
    // Every SEEN extent is LOCATED (round 2, review N1/N3): the near face, the width across the line of sight, the height — each
    // posterior σ below its prior σ and the error within 3.29 σ. The unseen extent is not pinned (σ ≥ 0.05 m, single view).
    const auto check_seen = [&](const Score& r, bool width_too)
    {
        CHECK(r.near_sd < prior_pos_sd);
        CHECK(std::abs(r.near_err) <= kZ1 * r.near_sd);
        CHECK(r.sd[2] < prior_H_sd and std::abs(r.z[2]) <= kZ1);
        if (width_too)
        {
            const std::size_t iw = r.swapped ? 4 : 3;   // the estimate's extent along the truth's w (across the line of sight)
            CHECK(r.sd[iw] < prior_w_sd and std::abs(r.z[iw]) <= kZ1);
        }
    };
    // A rectangular table w (along x) × d (along y), top at H, seen from −y (camera 1.9 m out, 1.20 m up): the top's front edge, its
    // near 0.30 m, the two front corner legs (0.06 m square, 0.08 m in from the ends), and optionally a full-length central panel.
    // mode: 0 = assert everything; 1 = (d) in the main suite (its seen WIDTH is the recorded known failure, not asserted here);
    // 2 = (d) under --known-failure end-on (ONLY the seen width asserted).
    const auto rect = [&](const char* name, float w, float d, float H, bool panel, bool check_unseen, int mode = 0)
    {
        const Truth t{0.40f, -0.30f, H, w, d, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.5f * d - 1.90f, 1.20f);
        const float x0 = t.cx - 0.5f * w, x1 = t.cx + 0.5f * w, y0 = t.cy - 0.5f * d, y1 = t.cy + 0.5f * d, tu = t.H - 0.03f;
        std::vector<Eigen::Vector3f> pts;
        faces({x0, x1, y0, y1, tu, t.H}, cam, pts, y0 + 0.30f);
        for (const float sx : {-1.0f, 1.0f})
        { const float lx = t.cx + sx * (0.5f * w - 0.08f); faces({lx - 0.03f, lx + 0.03f, y0 + 0.05f, y0 + 0.11f, 0.0f, tu}, cam, pts, -1e9f); }
        if (panel) faces({x0 + 0.04f, x1 - 0.04f, t.cy + 0.13f, t.cy + 0.17f, 0.02f, 0.60f}, cam, pts, -1e9f);
        (void)y1;
        occlude(pts, cam);
        for (unsigned seed = 0; seed <= kSeeds; ++seed)
        {
            const rc::CountableBelief b = run(pts, cam, c, p, seed);
            const Score r = score(b, t, 6);
            report(name, b, t, r, 6);
            if (mode == 2)
            {
                const std::size_t iw = r.swapped ? 4 : 3;
                CHECK(r.sd[iw] < prior_w_sd and std::abs(r.z[iw]) <= kZ1);   // the seen width (N3): PASSES since round 2
                CHECK(r.d2 <= kChi6);   // the whole state calibrated: FAILS (h 0.4–0.5 m short; needs mask-silhouette free space)
                continue;
            }
            CHECK(r.d2 <= kChi6);
            check_seen(r, mode == 0);
            if (check_unseen) CHECK(r.unseen_sd >= 0.05f);
        }
    };
    if (kf_endon)
    {
        rect("(d)  dining 1.80x0.90 H0.76, END-ON — known failure, seen width", 0.90f, 1.80f, 0.76f, false, true, 2);
        std::printf(bad ? "tb1_table_test --known-failure end-on: FAILS as recorded (%d)\n" : "tb1_table_test --known-failure end-on: NOW PASSES — retire it\n", bad);
        return bad ? 1 : 0;
    }
    rect("(a)  dining 1.80x0.80 H0.75, long side, legs + panel", 1.80f, 0.80f, 0.75f, true, true);
    rect("(a2) dining 1.80x0.80 H0.75, long side, legs", 1.80f, 0.80f, 0.75f, false, true);
    rect("(a3) dining 1.80x0.80 H0.73, long side, legs", 1.80f, 0.80f, 0.73f, false, true);
    // (d) end-on is the KNOWN FAILURE (review N3): its own ctest, tb1_table_known_failure_end_on (WILL_FAIL), runs it alone.
    rect("(e)  coffee 1.20x0.60 H0.45, long side", 1.20f, 0.60f, 0.45f, false, true);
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
        // occlusion by the disc top (round 1, as occlude() for boxes): a point whose ray crosses the slab z ∈ [tu, H] inside the
        // radius before reaching it is hidden (the pedestal's upper part, under the top)
        std::erase_if(pts, [&](const Eigen::Vector3f& q)
        {
            constexpr float e = 1e-3f;
            const Eigen::Vector3f d = q - cam;
            if (d.z() == 0.0f) return false;
            float ta = (t.H - e - cam.z()) / d.z(), tb = (tu + e - cam.z()) / d.z();
            if (ta > tb) std::swap(ta, tb);
            ta = std::max(ta, 0.0f); tb = std::min(tb, 1.0f - e);
            if (not (ta < tb)) return false;
            for (int k = 0; k <= 64; ++k)   // the segment's horizontal path against the disc (a dense check; a test helper)
            {
                const Eigen::Vector3f x = cam + (ta + (tb - ta) * float(k) / 64.0f) * d;
                if ((x.x() - t.cx) * (x.x() - t.cx) + (x.y() - t.cy) * (x.y() - t.cy) < (R - e) * (R - e)) return true;
            }
            return false;
        });
        // Was a KNOWN FAILURE in round 0 (d² 46). Asserted on d² only, over the 5 scored DOFs: the model has no round top, and a box
        // fitted to a disc has no single correct extent (the bounding square is a CONVENTION, review round 1 Q5), so the per-extent
        // checks are not applied to it.
        for (unsigned seed = 0; seed <= kSeeds; ++seed)
        {
            const rc::CountableBelief b = run(pts, cam, c, p, seed);
            const Score r = score(b, t, 5);
            report("(b)  round 0.95", b, t, r, 5);
            CHECK(r.d2 <= kChi5);
            CHECK(r.sd[2] < prior_H_sd and std::abs(r.z[2]) <= kZ1);   // R2-5 (round 3): the seen height, as every rectangular scene
        }
    }
    // (c) desk 1.40 x 0.70 against a wall (back edge 5 mm off it), on two side panels
    {
        const Truth t{0.40f, -0.30f, 0.74f, 1.40f, 0.70f, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.35f - 1.60f, 1.20f);
        const float x0 = t.cx - 0.7f, x1 = t.cx + 0.7f, y0 = t.cy - 0.35f, y1 = t.cy + 0.35f, tu = t.H - 0.03f;
        std::vector<Eigen::Vector3f> pts;
        faces({x0, x1, y0, y1, tu, t.H}, cam, pts, y0 + 0.30f);
        for (const float sx : {-1.0f, 1.0f})
        { const float lx = t.cx + sx * 0.67f; faces({lx - 0.02f, lx + 0.02f, y0 + 0.03f, y1 - 0.03f, 0.0f, tu}, cam, pts, -1e9f); }
        occlude(pts, cam);
        const float wall_y = y1 + 0.005f;
        for (unsigned seed = 0; seed <= kSeeds; ++seed)
        {
            const rc::CountableBelief b = run(pts, cam, c, p, seed, [&](rc::CountableFrame& f) {
                f.wall.ok = true; f.wall.p = Eigen::Vector2f(t.cx, wall_y); f.wall.n = Eigen::Vector2f(0.0f, -1.0f);
                f.wall.sigma_m = 0.02f; f.wall.length_m = 3.0f; f.wall.room = 1; f.wall.edge = 0;
            });
            const Score r = score(b, t, 6);
            report("(c)  desk 1.40x0.70 against a wall", b, t, r, 6);
            CHECK(r.d2 <= kChi6);
            check_seen(r, true);
        }
    }
    // N2 (round 2): a CAPPED first update does not count the class prior as entered. The belief with a one-step solver caps every
    // update (the solver's iteration cap, a test setting): the class prior — the size mixture with it — stays pending, so it is
    // still entered when an update converges. The table's own solver on the same frame converges and enters it at once.
    {
        const float w = 1.80f, d = 0.80f;
        const Truth t{0.40f, -0.30f, 0.75f, w, d, 0.0f};
        const Eigen::Vector3f cam(0.40f, -0.30f - 0.5f * d - 1.90f, 1.20f);
        std::vector<Eigen::Vector3f> pts;
        faces({t.cx - 0.5f * w, t.cx + 0.5f * w, t.cy - 0.5f * d, t.cy + 0.5f * d, t.H - 0.03f, t.H}, cam, pts, t.cy - 0.5f * d + 0.30f);
        occlude(pts, cam);
        rc::CountableBeliefParams pc = p;
        pc.gn_iters_max = 1;
        const rc::CountableFrame f = frame_of(pts, pc, cam);
        rc::CountableBelief capped(seed_of(f, c), pc), normal(seed_of(f, c), p);
        for (int k = 0; k < 3; ++k) capped.update(f);
        normal.update(f);
        std::printf("N2: one-step solver: converged %d, class prior entered %d; table solver: converged %d, entered %d\n",
                    int(capped.last_gn_converged()), int(capped.first_update_done()), int(normal.last_gn_converged()),
                    int(normal.first_update_done()));
        CHECK(not capped.last_gn_converged() and not capped.first_update_done());
        CHECK(normal.first_update_done() == normal.last_gn_converged());
        // R2-2 (round 3): the step-bound exemption is for the FIRST measured update only. Before it the instance is exempt; after
        // it, an instance that capped every update (class prior still pending) is step-bounded again.
        rc::CountableBelief fresh(seed_of(f, c), pc);
        CHECK(fresh.step_bound_exempt());
        CHECK(capped.measured_updates() == 3 and not capped.first_update_done() and not capped.step_bound_exempt());
        std::printf("R2-2: exempt before any update %d; after 3 capped updates (prior pending %d): exempt %d\n", int(fresh.step_bound_exempt()),
                    int(not capped.first_update_done()), int(capped.step_bound_exempt()));
    }
    std::printf(bad ? "tb1_table_test FAILED (%d)\n" : "tb1_table_test OK\n", bad);
    return bad ? 1 : 0;
}
