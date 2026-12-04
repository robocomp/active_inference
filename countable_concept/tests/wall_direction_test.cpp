// wall_direction_test — WD1: the wall latent is 2-D (δ, φ), the staged wall's OFFSET and DIRECTION errors (persistent_engine.h,
// "the wall latent is 2-D"; countable_belief.h wall_line_prior). Synthetic Monte-Carlo: every error the model states is DRAWN from
// the prior the engine is told, so a consistent engine's normalised errors are χ² with the stated DOF. Nothing here is tuned to the
// S01–S12 replays (those are in-sample non-regression only, task-WD1-report.md).
//
// Scene (one wall, as the fitter stages it). The staged room is the rectangle [−2, 2] × [−3, 0]; the staged wall is its y = 0 edge
// (L = 4 m, inward normal n = (0, −1), t = (n_y, −n_x) = (−1, 0), reference point r = its midpoint (0, 0): both ends carry the same
// corner σ, so offset and direction are uncorrelated there). The TRUE wall is the staged edge turned by φ (counter-clockwise, about r)
// and moved by δ along n: its offset at along-coordinate s is δ + s·φ. A nightstand-like box (w 0.50 along the wall, depth 0.40,
// H 0.60; [prior.attachment] stand-off 0.03 ± 0.02, wall_flush_prior 1 so the flush weight is exactly 1 for a front-only view) stands
// with its back at gap g ~ N(0.03, 0.02²) from the TRUE wall and its width axis turned ε ~ N(0, σ_par²) from the TRUE wall's
// direction, σ_par = σ_m/L the parallel term's own scale (the alignment stand-in, see countable_belief.cpp accumulate_wall_prior).
// A camera 2 m in front sees its FRONT face only (6 × 5 points, isotropic noise σ_n = 0.05 m, R = σ_n²), ONE update (the first
// visit, what the registered test (a) grades). The yaw is then LOCKED to the wall (the data's yaw σ ≈ 0.064 rad against the wall
// prior's 0.005–0.022): the case the brief describes, and the one where the wall term decides the reported yaw. The model's other
// terms are switched off so that the drawn errors are the model's errors: no clutter or wall-explain component (their mixture is not
// Gaussian), no room-axis prior (the room axis comes from the same staged outline, so it carries the same direction error, a
// separate term), no camera / LiDAR common mode (sig2 = 0), no robot pose error.
// ⚠ FINDING (printed, not graded): the camera channel ALONE is not consistent in yaw on a data-heavy front view (σ_n 0.02 m, 3
// updates: data-only yaw NEES ≈ 1.5, from a ~0.01 rad yaw bias from the 2 cm seed offset and an rms error above the reported σ);
// with the wall it gives AFTER 1.08 / 1.35 (i / ii) there. That is the camera channel's, not the wall latent's, and is reported.
//
// What each case asserts (stated before the run, from the model; measured values printed):
//  (1) YAW CONSISTENCY. N = 200 seeds, φ ~ N(0, σ_φ²), δ ~ N(0, σ_off²) from the room's prior. Yaw NEES/DOF (1 DOF: e²/P_yy, the
//      engine's REPORTED yaw variance, φ marginalised) inside the two-sided 99 % χ² interval of an N-sample mean, for
//      (i) the stand-in corner σ 0.02 m (σ_φ = √2·0.02/4 = 0.0071 rad against the parallel scale 0.02/4 = 0.0050), and
//      (ii) σ_φ = √2·0.06/4 = 0.0212 rad, the corner σ at room_concept's publish bar (publish_corner_sigma) — σ_φ ≫ the 0.02-implied
//      parallel scale. BASE (sigma_dir_rad = 0, δ's σ = σ_m: the W = 1 engine, engine_golden_test --base) on the SAME draws is printed
//      and must fall ABOVE the interval in (ii) (it reports no direction error).
//  (2) COMMON MODE. Two boxes on the same wall at s = ±1.2 m, each its own belief (the latent is per instance), the SAME δ, φ per seed:
//      the sample correlation of their yaw errors equals the model's Cov(e₁, e₂)/√(V₁V₂), Cov = Σ₁,yw Σ₀,ww⁻¹ Σ₂,wy (Σ₀ the room's prior;
//      the shared-prior identity of two independent-data estimators), within the Fisher-z 99 % band 2.576/√(N − 3). BASE printed.
//  (3) CONTINUITY. One scene (5 updates), σ_dir ∈ {1e-2, 1e-3, 1e-4, 1e-5, 0} at σ_off = σ_m: |Δθ| and |ΔP_yy| against σ_dir = 0
//      fall at least ×10 per decade once below 1e-3 (the leading term is O(σ_dir²)) down to the solver's resolution (the GN stop rule
//      accepts θ within tol_sigma·σ, so two runs agree to ~1e-6, not to float epsilon), and the smallest is below 1e-5. σ_dir = 0 itself is BASE's
//      trajectory within 1e-9 relative (engine_golden_test --base, against the golden recorded at bafca781).
//  (4) CONTAINMENT UNDER A TURNED EDGE. A footprint corner INSIDE the staged edge but OUTSIDE the latent's mean line (φ̄ turns the edge
//      under it): the term is active (E > 0) with φ̄ and exactly 0 at φ̄ = 0; its gradient equals the finite difference of E(θ) (the
//      s-dependent variance's ∂λ term included, within float resolution); with φ̄ = v_φ = c = 0 the value equals the CW1 1-D form's.
//  (5) fix round 1 (review I1), fix round 2 (owner ruling 12-03 "any face parallel"): a box SIDE-ON to the staged wall (parallel term
//      ON), seen from the front: no quarter turn (AFTER and σ_dir = 0) and φ̂ within 3σ_φ, active. GN convergence on every update is
//      the known failure side_on_conv (review I7).
// Run: ./wall_direction_test
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_containment.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace
{
constexpr float kW = 0.50f, kD = 0.40f, kH = 0.60f, kL = 4.0f;
float kSigmaN = 0.05f;   // per-point noise std of the graded scene (set per scene in main)
int   kUpdates = 1;      // parked updates of the graded scene
bool  g_no_wall = false; // the data channel alone: no wall staged (diagnostic)
constexpr float kStandoff = 0.03f, kStandoffStd = 0.02f, kSigmaM = 0.02f;   // nightstand [prior.attachment]; the corner stand-in
const std::vector<Eigen::Vector2f> kRoom{{-2.0f, -3.0f}, {2.0f, -3.0f}, {2.0f, 0.0f}, {-2.0f, 0.0f}};
const Eigen::Vector2f kN(0.0f, -1.0f), kT(-1.0f, 0.0f), kRef(0.0f, 0.0f), kInterior(0.0f, -1.5f);

CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = kW; p.prior_depth_m = kD; p.prior_footprint_std = 0.05f;
    p.prior_height_m = kH; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.30f; p.plaus_height_soft = 0.08f;
    p.depth_unobs_precision = 0.0f;
    p.clutter_frac = 0.0f; p.wall_explain_frac = 0.0f;
    p.wall_flush_prior = 1.0f;
    p.wall_standoff_m = kStandoff; p.wall_standoff_std_m = kStandoffStd;
    p.persistent = true;
    return p;
}

// The staged wall as the fitter stages it (CountableFitter::nearest_wall, y = 0 edge), with the WD1 prior stated explicitly.
WallRef staged_wall(const Eigen::Vector2f& foot, float sigma_off, float sigma_dir)
{
    WallRef w;
    w.ok = true; w.p = foot; w.n = kN; w.sigma_m = kSigmaM; w.length_m = kL; w.room = 1; w.edge = 2;
    w.sigma_off_m = sigma_off; w.sigma_dir_rad = sigma_dir;
    w.along_m = (foot - kRef).dot(kT);
    return w;
}

struct Truth { float cx, cy, yaw; };
// The box in front of the TRUE wall at along-coordinate s (t = (−1, 0)): back at gap g, width axis turned φ + ε from the staged one.
Truth place_box(float s, float delta, float phi, float g, float eps)
{
    const Eigen::Vector2f t_true(std::cos(phi) * kT.x() - std::sin(phi) * kT.y(), std::sin(phi) * kT.x() + std::cos(phi) * kT.y());
    const Eigen::Vector2f n_true(std::cos(phi) * kN.x() - std::sin(phi) * kN.y(), std::sin(phi) * kN.x() + std::cos(phi) * kN.y());
    const Eigen::Vector2f wall_pt = kRef + s * kT + (delta + s * phi) * kN;   // the true wall at s (first order in φ, as the model)
    (void)t_true;
    const Eigen::Vector2f c = wall_pt + (g + 0.5f * kD) * n_true;
    return {c.x(), c.y(), phi + eps};                                        // yaw 0: width axis along x, back (+y) to the wall
}

std::vector<Eigen::Vector3f> front_points(const Truth& t, std::mt19937_64& rng)
{
    std::normal_distribution<float> nz(0.0f, kSigmaN);
    const Eigen::Vector2f c(t.cx, t.cy), ux(std::cos(t.yaw), std::sin(t.yaw)), uy(-std::sin(t.yaw), std::cos(t.yaw));
    std::vector<Eigen::Vector3f> pts;
    const Eigen::Vector2f fc = c - 0.5f * kD * uy;                           // the front face (local −y), toward the camera
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 5; ++j)
        {
            const Eigen::Vector2f q = fc + ux * (kW * ((i + 0.5f) / 6.0f - 0.5f));
            const float nx = nz(rng), ny = nz(rng), nzz = nz(rng);
            pts.emplace_back(q.x() + nx, q.y() + ny, kH * (j + 0.5f) / 5.0f + nzz);
        }
    return pts;
}

CountableFrame frame(const Truth& t, const CountableBelief& b, float sigma_off, float sigma_dir, std::mt19937_64& rng)
{
    CountableFrame f;
    f.points = front_points(t, rng);
    f.R.assign(f.points.size(), kSigmaN * kSigmaN);
    f.z_top_obs = kH;
    // the staged foot of the belief's back centre on the y = 0 edge (the fitter's nearest_wall)
    const Eigen::Vector2f bc = b.back_centre(b.state());
    f.wall = staged_wall(Eigen::Vector2f(std::clamp(bc.x(), -2.0f, 2.0f), 0.0f), sigma_off, sigma_dir);
    f.room_polygon = kRoom;
    if (g_no_wall) { f.wall.ok = false; f.room_polygon.clear(); }
    f.room_axis_ok = false;
    f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
    f.robot_xy = Eigen::Vector2f(t.cx, t.cy - 2.0f);
    f.camera_xy = f.robot_xy;
    return f;
}

struct Out
{
    float e_yaw = 0.0f, var_yaw = 0.0f;
    Eigen::VectorXd yw;                 // the joint P's yaw row on (δ, φ)
    CountableBeliefState s;
    float Pyy = 0.0f;
    bool conv = true;
};
constexpr int kJd = CountableBelief::N + CountableBelief::Engine::kWall;   // δ's index in the joint (φ at kJd + 1)
Out run(const Truth& t, float sigma_off, float sigma_dir, std::uint64_t seed, int n_updates = -1)
{
    if (n_updates < 0) n_updates = kUpdates;
    std::mt19937_64 rng(seed);
    // born near the staged wall's direction (a birth is aligned to the room, not to the truth), 2 cm off
    CountableBelief b(CountableBeliefState{t.cx + 0.02f, t.cy - 0.02f, kH, kW, kD, 0.0f}, params());
    b.set_room_interior(kInterior);
    Out o;
    for (int k = 0; k < n_updates; ++k)
    {
        b.update(frame(t, b, sigma_off, sigma_dir, rng));
        o.conv = o.conv and b.last_gn_converged();
    }
    o.s = b.state();
    o.e_yaw = float(std::remainder(double(o.s.yaw) - double(t.yaw), 2.0 * M_PI));
    o.var_yaw = b.covariance()(5, 5);
    o.Pyy = o.var_yaw;
    const Eigen::MatrixXd P = b.joint_covariance();
    o.yw = Eigen::Vector2d(P(5, kJd), P(5, kJd + 1));
    return o;
}

// The two-sided (1 − α) interval of the MEAN of N χ²₁ variables, by the Wilson–Hilferty cube approximation of χ²_N.
std::pair<double, double> chi2_mean_interval(int N, double z)
{
    const double a = 2.0 / (9.0 * N);
    return {std::pow(1.0 - a - z * std::sqrt(a), 3), std::pow(1.0 - a + z * std::sqrt(a), 3)};
}
constexpr double kZ99 = 2.5758;   // the standard normal's 0.995 quantile
}   // namespace


// (5) A box SIDE-ON to the staged wall: the right wall x = 2 (edge 1, (2, −3) → (2, 0), n = (−1, 0), L = 3), the box's width axis
// along n (yaw 0: ux·n = −1, the parallel residual at its maximum, review M5), its side 3 cm off the wall, seen from the front only
// (so the flush weight is the class π_flush = 1: the case of a chair or nightstand beside a wall). No wall error is drawn: the
// staged wall is the truth. sigma_dir = 0 is the W = 1 engine within roundoff (engine_golden_test --base). Fix round 1 (review I1)
// recorded both runs turning the body a quarter turn (M5); since the ruling of 12-03 the 90°-periodic parallel term holds it side-on.
// "turned a quarter" as a statement about the BOX (WD1 fix round 3): the fitted footprint's corners are closer to the truth's than to
// the truth physically turned by π/2 (w, h kept). A mode relabel (w ↔ h with yaw + π/2) is the same box and passes.
bool box_not_quartered(const CountableBeliefState& s, float cx, float cy, float w, float h, float yaw)
{
    const auto a = containment::corners(s.cx, s.cy, s.w, s.h, s.yaw);
    const auto t0 = containment::corners(cx, cy, w, h, yaw), t9 = containment::corners(cx, cy, w, h, yaw + 0.5f * float(M_PI));
    const auto d = [&](const std::array<containment::Corner, 4>& ref)
    {
        float sum = 0.0f;
        for (const auto& c : a) { float m = 1e30f; for (const auto& r : ref) m = std::min(m, (c.p - r.p).norm()); sum += m; }
        return sum;
    };
    return d(t0) < d(t9);
}
struct SideOn { int updates = 0, conv = 0; double max_phi_z = 0.0, max_yaw_err = 0.0; bool quartered = false; };
SideOn side_on(float sigma_off, float sigma_dir, std::uint64_t seed, int n_updates)
{
    const WallLinePrior lp = wall_line_prior(double(kSigmaM) * kSigmaM, double(kSigmaM) * kSigmaM, 3.0);
    const Truth t{2.0f - 0.03f - 0.5f * kW, -1.0f, 0.0f};
    std::mt19937_64 rng(seed);
    // born 2 cm and 2° off (a birth seed is never exact; at exactly yaw 0 the parallel residual's gradient is 0 and the GN stalls in
    // BASE and AFTER alike, CW1's (f) observation)
    CountableBelief b(CountableBeliefState{t.cx + 0.02f, t.cy - 0.02f, kH, kW, kD, 0.035f}, params());
    b.set_room_interior(kInterior);
    SideOn r;
    for (int k = 0; k < n_updates; ++k)
    {
        CountableFrame f;
        f.points = front_points(t, rng);
        f.R.assign(f.points.size(), kSigmaN * kSigmaN);
        f.z_top_obs = kH;
        WallRef w;
        w.ok = true; w.p = Eigen::Vector2f(2.0f, b.state().cy); w.n = Eigen::Vector2f(-1.0f, 0.0f); w.sigma_m = kSigmaM; w.length_m = 3.0f;
        w.room = 1; w.edge = 1; w.sigma_off_m = sigma_off; w.sigma_dir_rad = sigma_dir;
        w.along_m = (w.p - Eigen::Vector2f(2.0f, -1.5f)).dot(Eigen::Vector2f(w.n.y(), -w.n.x()));   // from the edge's midpoint
        f.wall = w;
        f.room_polygon = kRoom;
        f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
        f.robot_xy = Eigen::Vector2f(t.cx, t.cy - 2.0f);
        f.camera_xy = f.robot_xy;
        b.update(f);
        ++r.updates;
        r.conv += b.last_gn_converged();
        const double phi = b.latent_mean()(CountableBelief::Engine::kWall + 1);
        if (sigma_dir > 0.0f) r.max_phi_z = std::max(r.max_phi_z, std::abs(phi) / double(sigma_dir));
        r.max_yaw_err = std::max(r.max_yaw_err, std::abs(std::remainder(double(b.state().yaw) - t.yaw, M_PI)));
        r.quartered = r.quartered or not box_not_quartered(b.state(), t.cx, t.cy, kW, kD, t.yaw);
    }
    (void)lp;
    return r;
}

// --known-failure side_on_conv (review I7, parked; WD1 fix round 2): the ruling requires GN convergence on every update of the
// side-on case (5); it fails today because the attachment's stand-off acts through back_centre of a side-on body (I7): its energy's
// θ-gradient differs from the one the GN uses (measured at update 0 of run 300: ∂E/∂cx −420 analytic vs −318 finite difference, ∂/∂h
// 1.1 vs 5.6, ∂/∂yaw 174 vs 154 — the flush weight's state dependence, held fixed in G), so steps near the mode are rejected and
// the update caps. With the stand-off off, or the containment off, every update converges. The ctest entry passes only on the
// "still failing as recorded" line; any failure of cases (1)–(5) makes the program exit 1 before that line is accepted.
static bool g_known_failure_side_on_conv = false;
int main(int argc, char** argv)
{
    g_known_failure_side_on_conv = argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "side_on_conv";
    const WallLinePrior lp02 = wall_line_prior(double(kSigmaM) * kSigmaM, double(kSigmaM) * kSigmaM, kL);
    const float sigma_par = kSigmaM / kL;
    std::printf("wall_direction_test: stand-in corner sigma %.3f m, L %.1f m -> sigma_off %.4f m, sigma_dir %.5f rad; parallel scale %.5f rad\n",
                kSigmaM, kL, lp02.sigma_off, lp02.sigma_dir, sigma_par);
    CHECK(std::abs(lp02.s_star) < 1e-6f);                                    // equal ends: the midpoint decorrelates
    CHECK(std::abs(lp02.sigma_off - kSigmaM / std::sqrt(2.0f)) < 1e-6f);
    CHECK(std::abs(lp02.sigma_dir - std::sqrt(2.0f) * kSigmaM / kL) < 1e-7f);
    {   // unequal ends: Cov(offset(s*), φ) = ((b − a)/2 + s*(a + b)/L)/L = 0 and var offset(s*) = ab/(a + b)
        const double a = 1e-4, b2 = 9e-4;
        const WallLinePrior u = wall_line_prior(a, b2, kL);
        const double cov = ((b2 - a) / 2.0 + double(u.s_star) * (a + b2) / kL) / kL;
        CHECK(std::abs(cov) < 1e-6 * (a + b2) / kL);                        // float s* (1e-7 relative) against the scale (a + b)/L
        CHECK(std::abs(double(u.sigma_off) * u.sigma_off - a * b2 / (a + b2)) < 1e-10);
    }

    // ── (1) yaw consistency ─────────────────────────────────────────────────────────────────────────────────────────────────
    constexpr int kSeeds = 200;
    const auto [lo, hi] = chi2_mean_interval(kSeeds, kZ99);
    struct Cfg { const char* name; float sigma_off, sigma_dir; };
    const Cfg cfgs[2] = {Cfg{"(i) stand-in 0.02 m corners", lp02.sigma_off, lp02.sigma_dir},
                         Cfg{"(ii) 0.06 m corners (publish bar)", 0.06f / std::sqrt(2.0f), std::sqrt(2.0f) * 0.06f / kL}};
    struct Nees { double after = 0.0, base = 0.0, data_only = 0.0, rms = 0.0, sd_after = 0.0, sd_base = 0.0; int conv = 0; };
    const auto mc = [&](const Cfg& c) -> Nees
    {
        std::mt19937_64 draw(0xD1A5u);
        std::normal_distribution<float> N01(0.0f, 1.0f);
        Nees r;
        for (int i = 0; i < kSeeds; ++i)
        {
            const float delta = c.sigma_off * N01(draw), phi = c.sigma_dir * N01(draw);
            const float g = kStandoff + kStandoffStd * N01(draw), eps = sigma_par * N01(draw);
            const Truth t = place_box(-0.6f, delta, phi, g, eps);
            const std::uint64_t seed = 1000u + std::uint64_t(i);
            const Out a = run(t, c.sigma_off, c.sigma_dir, seed);
            const Out b = run(t, kSigmaM, 0.0f, seed);                       // BASE: δ only, σ = σ_m, no direction latent
            g_no_wall = true;
            const Out d = run(t, c.sigma_off, c.sigma_dir, seed);            // the data channel alone (no wall staged)
            g_no_wall = false;
            r.after += double(a.e_yaw) * a.e_yaw / a.var_yaw;
            r.base += double(b.e_yaw) * b.e_yaw / b.var_yaw;
            r.data_only += double(d.e_yaw) * d.e_yaw / d.var_yaw;
            r.rms += double(a.e_yaw) * a.e_yaw;
            r.sd_after += a.var_yaw; r.sd_base += b.var_yaw;
            r.conv += a.conv;
        }
        r.after /= kSeeds; r.base /= kSeeds; r.data_only /= kSeeds;
        r.rms = std::sqrt(r.rms / kSeeds); r.sd_after = std::sqrt(r.sd_after / kSeeds); r.sd_base = std::sqrt(r.sd_base / kSeeds);
        return r;
    };
    for (const Cfg& c : cfgs)
    {
        const Nees r = mc(c);
        std::printf(" (1) %s: sigma_phi %.5f rad, %d seeds; yaw NEES/DOF AFTER %.3f, BASE %.3f, 99%% interval [%.3f, %.3f]\n",
                    c.name, c.sigma_dir, kSeeds, r.after, r.base, lo, hi);
        std::printf("     rms yaw error %.5f rad; rms reported sigma_yaw AFTER %.5f, BASE %.5f; AFTER GN converged %d/%d; data alone (no wall) NEES %.3f\n",
                    r.rms, r.sd_after, r.sd_base, r.conv, kSeeds, r.data_only);
        CHECK(r.after >= lo and r.after <= hi);
        CHECK(r.base > hi);                                                  // BASE reports no direction error
        CHECK(r.conv == kSeeds);                                             // (review M3) every graded update reached its mode
    }
    {   // PRINTED, NOT GRADED: a data-heavy view (σ_n 0.02 m, 3 updates), where the camera channel's own yaw excess shows (finding)
        const float sn = kSigmaN; const int nu = kUpdates;
        kSigmaN = 0.02f; kUpdates = 3;
        for (const Cfg& c : cfgs)
        {
            const Nees r = mc(c);
            std::printf("     data-heavy %s: NEES AFTER %.3f, BASE %.3f, the data channel alone %.3f (printed)\n", c.name, r.after, r.base, r.data_only);
        }
        kSigmaN = sn; kUpdates = nu;
    }

    // ── (2) two objects on one wall: the common mode of their yaw errors ─────────────────────────────────────────────────────────
    {
        const float so = lp02.sigma_off * 3.0f, sd = lp02.sigma_dir * 3.0f;   // the (ii)-sized prior: a common mode worth measuring
        std::mt19937_64 draw(0xC0FFEEu);
        std::normal_distribution<float> N01(0.0f, 1.0f);
        std::vector<double> e1a, e2a, e1b, e2b;
        double rho_a = 0.0, rho_b = 0.0;
        const Eigen::Matrix2d S0inv = Eigen::Vector2d(1.0 / (double(so) * so), 1.0 / (double(sd) * sd)).asDiagonal();
        for (int i = 0; i < kSeeds; ++i)
        {
            const float delta = so * N01(draw), phi = sd * N01(draw);
            const Truth t1 = place_box(-1.2f, delta, phi, kStandoff + kStandoffStd * N01(draw), sigma_par * N01(draw));
            const Truth t2 = place_box(+1.2f, delta, phi, kStandoff + kStandoffStd * N01(draw), sigma_par * N01(draw));
            const Out a1 = run(t1, so, sd, 5000u + i), a2 = run(t2, so, sd, 9000u + i);
            const Out b1 = run(t1, kSigmaM, 0.0f, 5000u + i), b2 = run(t2, kSigmaM, 0.0f, 9000u + i);
            e1a.push_back(a1.e_yaw); e2a.push_back(a2.e_yaw); e1b.push_back(b1.e_yaw); e2b.push_back(b2.e_yaw);
            rho_a += a1.yw.dot(S0inv * a2.yw) / std::sqrt(double(a1.Pyy) * a2.Pyy);
            const double s0b = 1.0 / (double(kSigmaM) * kSigmaM);   // BASE's prior on δ alone
            rho_b += b1.yw(0) * s0b * b2.yw(0) / std::sqrt(double(b1.Pyy) * b2.Pyy);
        }
        rho_a /= kSeeds; rho_b /= kSeeds;
        const auto corr = [](const std::vector<double>& x, const std::vector<double>& y)
        {
            const double n = double(x.size());
            double mx = 0, my = 0;
            for (std::size_t i = 0; i < x.size(); ++i) { mx += x[i]; my += y[i]; }
            mx /= n; my /= n;
            double sxy = 0, sxx = 0, syy = 0;
            for (std::size_t i = 0; i < x.size(); ++i) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); syy += (y[i] - my) * (y[i] - my); }
            return sxy / std::sqrt(sxx * syy);
        };
        const double ra = corr(e1a, e2a), rb = corr(e1b, e2b);
        const double band = kZ99 / std::sqrt(double(kSeeds) - 3.0);
        std::printf(" (2) two boxes at s = -1.2 / +1.2 m, sigma_off %.4f sigma_phi %.5f: yaw-error correlation sample %.3f, model %.3f "
                    "(Fisher z %.3f, band %.3f); BASE sample %.3f, model %.3f (z %.3f)\n",
                    so, sd, ra, rho_a, std::abs(std::atanh(ra) - std::atanh(rho_a)), band, rb, rho_b, std::abs(std::atanh(rb) - std::atanh(rho_b)));
        CHECK(std::abs(std::atanh(ra) - std::atanh(rho_a)) <= band);
    }

    // ── (3) continuity in σ_dir ─────────────────────────────────────────────────────────────────────────────────────────────────
    {
        const Truth t = place_box(-0.6f, 0.004f, 0.006f, 0.035f, 0.001f);
        const Out ref = run(t, kSigmaM, 0.0f, 77u, 5);
        double prev = 1e30;
        std::printf(" (3) continuity at sigma_off = sigma_m = %.3f:", kSigmaM);
        bool monotone = true;
        double last = 0.0;
        for (const float sd : {1e-2f, 1e-3f, 1e-4f, 1e-5f})
        {
            const Out o = run(t, kSigmaM, sd, 77u, 5);
            const double dth = (o.s.vec() - ref.s.vec()).cwiseAbs().maxCoeff();
            const double dP = std::abs(double(o.Pyy) - ref.Pyy) / ref.Pyy;
            const double d = std::max(dth, dP);
            std::printf("  sigma_dir %.0e: |dtheta| %.2e |dPyy|/Pyy %.2e;", double(sd), dth, dP);
            if (prev < 1e-3 and not (d <= 0.1 * prev or d < 1e-6)) monotone = false;   // O(σ²) below the nonlinear range, to roundoff
            prev = d; last = d;
        }
        std::printf("\n");
        CHECK(monotone);
        CHECK(last < 1e-5);                                                  // σ_dir 1e-5 rad: float roundoff of the 6-DOF state
    }

    // ── (4) containment under a turned edge ─────────────────────────────────────────────────────────────────────────────────────
    {
        CountableBelief bel(CountableBeliefState{1.5f, -0.25f, kH, kW, kD, 0.0f}, params());
        CountableEngineModel mdl; mdl.b = &bel;
        CountableFrame fr;
        fr.room_polygon = kRoom;
        fr.wall = staged_wall(Eigen::Vector2f(1.5f, 0.0f), lp02.sigma_off, lp02.sigma_dir);
        // the box's back corners at y = −0.05 (5 cm inside the staged edge) and x = 1.25 / 1.75. A mean turn φ̄ = −0.04 rad moves the
        // true wall at s = (x − 0)·t = −x by −x·φ̄ along n = (0, −1), i.e. toward y < 0 by 0.05..0.07 m: both back corners end up past it.
        rc::ai::engine::WallOffset wo;
        wo.mean = 0.0; wo.var = double(lp02.sigma_off) * lp02.sigma_off;
        wo.phi_mean = -0.04; wo.phi_var = double(lp02.sigma_dir) * lp02.sigma_dir; wo.cov = 0.0;
        wo.ref = kRef.cast<double>();
        const CountableBeliefState st{1.5f, -0.25f, kH, kW, kD, 0.0f};
        const auto energy = [&](const CountableBeliefState& x, const rc::ai::engine::WallOffset& w)
        {
            CountableEngineModel::Mat6 I = CountableEngineModel::Mat6::Zero(); CountableEngineModel::Vec6 g = CountableEngineModel::Vec6::Zero();
            double E = 0.0;
            mdl.accumulate_containment(x, fr, w, I, g, &E);
            return E;
        };
        rc::ai::engine::WallOffset wo0 = wo; wo0.phi_mean = 0.0;
        const double E_turn = energy(st, wo), E_flat = energy(st, wo0);
        CountableEngineModel::Mat6 I = CountableEngineModel::Mat6::Zero(); CountableEngineModel::Vec6 g = CountableEngineModel::Vec6::Zero();
        mdl.accumulate_containment(st, fr, wo, I, g, nullptr);
        float worst = 0.0f, scale = 0.0f;
        for (int i = 0; i < 6; ++i)
        {
            auto vp = st.vec(), vm = st.vec();
            vp(i) += 1e-4f; vm(i) -= 1e-4f;
            const double fd = (energy(CountableBeliefState::from_vec(vp), wo) - energy(CountableBeliefState::from_vec(vm), wo)) / (double(vp(i)) - double(vm(i)));
            worst = std::max(worst, float(std::abs(fd + double(g(i)))));
            scale = std::max(scale, std::abs(g(i)));
        }
        // the 1-D limit: φ̄ = v_φ = c = 0 is CW1's form, E = ½ Σ min(0, d − δ̄)²/(σ_s² + v) on the y = 0 edge (here δ̄ = +0.08 along
        // n = (0, −1) moves the edge to y = −0.08, so the back corners at y = −0.05 are 3 cm past it)
        rc::ai::engine::WallOffset w1; w1.mean = 0.08; w1.var = wo.var; w1.ref = wo.ref;
        const double E1 = energy(st, w1);
        const double s2 = double(bel.params().model_sigma_m) * bel.params().model_sigma_m;
        const double E1_cw1 = 2.0 * 0.5 * (0.03 * 0.03) / (s2 + w1.var);
        std::printf(" (4) turned edge: E(phi_bar = -0.04) %.4g, E(phi_bar = 0) %.4g; |fd - (-bd)| worst %.3g of max |bd| %.3g; 1-D limit E %.6g vs CW1 %.6g\n",
                    E_turn, E_flat, worst, scale, E1, E1_cw1);
        CHECK(E_turn > 0.0);
        CHECK(E_flat == 0.0);
        CHECK(worst <= 1e-2f * scale);
        CHECK(std::abs(E1 - E1_cw1) <= 1e-4 * E1_cw1);
    }

    // ── (5) side-on to the staged wall, the parallel term ON (fix round 1, review I1; fix round 2, owner ruling 12-03) ─────────────
    {
        const WallLinePrior lp3 = wall_line_prior(double(kSigmaM) * kSigmaM, double(kSigmaM) * kSigmaM, 3.0);
        constexpr int kRuns = 20, kUpd = 5;
        const float sn = kSigmaN;
        kSigmaN = 0.02f;                                                      // the data hold the yaw (as in wall_identity_test's B)
        SideOn A, B;
        for (int i = 0; i < kRuns; ++i)
        {
            const SideOn a = side_on(lp3.sigma_off, lp3.sigma_dir, 300u + i, kUpd), bb = side_on(kSigmaM, 0.0f, 300u + i, kUpd);
            A.updates += a.updates; A.conv += a.conv; A.max_phi_z = std::max(A.max_phi_z, a.max_phi_z); A.max_yaw_err = std::max(A.max_yaw_err, a.max_yaw_err);
            B.updates += bb.updates; B.conv += bb.conv; B.max_yaw_err = std::max(B.max_yaw_err, bb.max_yaw_err);
            A.quartered = A.quartered or a.quartered; B.quartered = B.quartered or bb.quartered;
        }
        kSigmaN = sn;
        std::printf(" (5) side-on to the staged wall, parallel ON, %d runs x %d updates: GN converged AFTER %d/%d, sigma_dir = 0 %d/%d; "
                    "max |phi_hat|/sigma_phi %.2f; max |yaw err| (mod pi, labels) AFTER %.3f, sigma_dir = 0 %.3f rad; box quartered AFTER %d, sigma_dir = 0 %d\n",
                    kRuns, kUpd, A.conv, A.updates, B.conv, B.updates, A.max_phi_z, A.max_yaw_err, B.max_yaw_err, int(A.quartered), int(B.quartered));
        // Stated before the run (owner ruling 12-03): the side-on body is NOT turned a quarter turn (before the ruling both runs ended
        // π/2 away: M5) and φ̂ stays inside its prior's 3σ. Active.
        // Fix round 3: the BOX is not turned (the four-face mode prior may relabel which face is "back", w ↔ h: the same box; the
        // label is its decision, (6)); the yaw error column mod π is printed for the labels.
        CHECK(not A.quartered);
        CHECK(not B.quartered);
        CHECK(A.max_phi_z <= 3.0);
        // The ruling's third requirement, "GN converges on every update", is a KNOWN FAILURE (review I7, parked): see
        // known_failure_side_on_conv below. Recorded here as the count, so a change shows.
        if (g_known_failure_side_on_conv)
        {
            // "still failing as recorded" is printed ONLY when this is the sole failure: an unrelated failure in (1)–(5) (bad > 0) or a
            // fix each print another line, which the ctest PASS_REGULAR_EXPRESSION does not accept (re-review minors)
            const bool fails = A.conv < A.updates;
            if (bad) std::printf("known failure side_on_conv: %d OTHER checks failed above — not the recorded failure\n", bad);
            else if (fails) std::printf("known failure side_on_conv (review I7): still failing as recorded (AFTER %d/%d converged)\n", A.conv, A.updates);
            else std::printf("known failure side_on_conv: PASSES (AFTER %d/%d) — I7 fixed? make it an active assert\n", A.conv, A.updates);
            return (bad == 0 and fails) ? 0 : 1;
        }
    }

    // ── (6) WD1 fix round 3 (four-face wall mode prior): a wall-adjacent body seeded QUARTER-TURNED returns to back-on ─────────────
    //  The truth is back-on to the y = 0 wall, 3 cm off (yaw 0, a front-only view); the birth seed is a quarter turn off:
    //   (a) the same box relabelled (w ↔ h, yaw + π/2): the class size prior and the wall prior both favour turning back;
    //   (b) a SQUARE class (w̄ = h̄ = 0.5) seeded at yaw + π/2: only the wall prior decides (the nightstand_6 case in-sample).
    //  Asserted: after the first update the labels are back-on (|yaw − 0| ≤ 3σ_yaw, mod 2π) and the box is the truth's.
    {
        struct Case { const char* name; float w, h, seed_w, seed_h; };
        for (const Case c : {Case{"(6a) relabelled seed, class 0.50 x 0.40", kW, kD, kD, kW}, Case{"(6b) square class 0.50 x 0.50", 0.5f, 0.5f, 0.5f, 0.5f}})
        {
            CountableBeliefParams p = params();
            p.prior_footprint_m = c.w; p.prior_depth_m = c.h;
            const float cy = -(kStandoff + 0.5f * c.h);
            std::mt19937_64 rng(4242u);
            std::normal_distribution<float> nz(0.0f, 0.02f);
            CountableBelief b(CountableBeliefState{0.02f, cy - 0.02f, kH, c.seed_w, c.seed_h, 0.5f * float(M_PI) + 0.02f}, p);
            b.set_room_interior(kInterior);
            for (int k = 0; k < 3; ++k)
            {
                CountableFrame f;
                for (int i = 0; i < 6; ++i) for (int j = 0; j < 5; ++j)
                    f.points.emplace_back(c.w * ((i + 0.5f) / 6.0f - 0.5f) + nz(rng), cy - 0.5f * c.h + nz(rng), kH * (j + 0.5f) / 5.0f + nz(rng));
                f.R.assign(f.points.size(), 0.02f * 0.02f);
                f.z_top_obs = kH;
                f.wall = staged_wall(Eigen::Vector2f(std::clamp(b.state().cx, -2.0f, 2.0f), 0.0f), lp02.sigma_off, lp02.sigma_dir);
                f.room_polygon = kRoom;
                f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
                f.robot_xy = Eigen::Vector2f(0.0f, cy - 2.0f); f.camera_xy = f.robot_xy;
                b.update(f);
            }
            const auto st = b.state();
            const double e = std::remainder(double(st.yaw), 2.0 * M_PI), sd = std::sqrt(double(b.covariance()(5, 5)));
            std::printf(" %s: seeded yaw %.3f -> yaw %.4f (sd %.4f), w %.3f h %.3f\n", c.name, 0.5 * M_PI + 0.02, e, sd, st.w, st.h);
            CHECK(std::abs(e) <= 3.0 * sd);
            if (c.w != c.h) CHECK(box_not_quartered(st, 0.0f, cy, c.w, c.h, 0.0f));   // (undefined for a square truth: not run there)
        }
    }
    // ── (7) WD1 fix round 3: mid-room, the wall prior vanishes with f (continuity) ────────────────────────────────────────────────
    //  The four-face door prior's magnitude max_k |lp_k| for a square body seeded a quarter off, moved away from the wall: monotone
    //  down to below 1e-6 nats at 2 m (f = e^{−(gap/reach)²}); mid-room the seed's labels are then kept by the wall prior.
    {
        CountableBeliefParams p = params();
        p.prior_footprint_m = 0.5f; p.prior_depth_m = 0.5f;
        double prev = 1e30, last = 0.0;
        bool mono = true;
        std::printf(" (7) four-face prior magnitude off the wall:");
        for (const float gap : {0.03f, 0.15f, 0.3f, 0.6f, 1.0f, 2.0f})
        {
            CountableBelief b(CountableBeliefState{0.0f, -(gap + 0.25f), kH, 0.5f, 0.5f, 0.5f * float(M_PI)}, p);
            b.set_room_interior(kInterior);
            b.set_frame_wall_for_test(staged_wall(Eigen::Vector2f(0.0f, 0.0f), lp02.sigma_off, lp02.sigma_dir));
            const auto lp = b.door_clearance_logprior();
            const double m = std::max({std::abs(lp[0]), std::abs(lp[1]), std::abs(lp[2]), std::abs(lp[3])});
            std::printf(" %.2f m %.3g;", gap, m);
            mono = mono and m <= prev;
            prev = m; last = m;
        }
        std::printf("\n");
        CHECK(mono);
        CHECK(last < 1e-6);
    }

    std::printf(bad ? "wall_direction_test: %d FAILED\n" : "wall_direction_test: OK\n", bad);
    return bad ? 1 : 0;
}
