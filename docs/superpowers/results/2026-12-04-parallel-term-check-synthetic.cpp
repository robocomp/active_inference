// OC1 part B (synthetic): the scene of countable_concept/tests/wall_direction_test.cpp at HEAD f595d067, with the class room-axis prior
// staged and the parallel term switchable. Measurement only (not a ctest).
// Build: g++ -std=gnu++23 -O2 -I countable_concept/tests -I countable_concept/src -I common -I common/media_transport -I /usr/include/eigen3 \
//          THIS.cpp countable_concept/src/countable_belief.cpp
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
bool  g_parallel = true;  // OC1: the wall-parallel term on / off (wall_parallel_precision = 0)
bool  g_room_axis = true; // OC1: the class room-axis prior ([prior.alignment] room_axis, std 3 deg) staged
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
    p.room_axis_std = 3.0f * float(M_PI) / 180.0f;            // [prior.alignment] std_deg = 3.0 (nightstand/bed/toilet manifests)
    if (not g_parallel) p.wall_parallel_precision = 0.0f;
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
    f.room_axis_ok = g_room_axis; f.room_axis = 0.0f;          // the room axis from the staged outline (the y = 0 wall's direction)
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

// OC1 part B. Truth: the box's yaw relative to the TRUE wall is drawn from an alignment spread (the CLASS's 3 deg, or the parallel
// stand-in σ_m/L), the true wall from the WD1 stand-in prior (δ, φ), the gap from the stand-off prior; the model is HEAD's. Yaw NEES/DOF
// (1 DOF, e²/Σ_yy within-mode) over N seeds, the parallel term ON vs OFF (the room-axis prior then carries the class σ), against the 99 %
// χ² interval of an N-sample mean.
int main()
{
    const WallLinePrior lp = wall_line_prior(double(kSigmaM) * kSigmaM, double(kSigmaM) * kSigmaM, kL);
    constexpr int kSeeds = 200;
    const auto [lo, hi] = chi2_mean_interval(kSeeds, kZ99);
    const float s_class = 3.0f * float(M_PI) / 180.0f, s_par = kSigmaM / kL;
    struct Scene { const char* name; float sn; int nu; };
    struct Cfg { const char* name; bool par; float s_align; };
    std::printf("OC1 part B: %d seeds, 99%% interval [%.3f, %.3f]; sigma_phi %.5f rad, class alignment %.4f rad, parallel stand-in %.4f rad\n",
                kSeeds, lo, hi, lp.sigma_dir, s_class, s_par);
    for (const Scene sc : {Scene{"first sighting (sigma_n 0.05 m, 1 update)", 0.05f, 1}, Scene{"data-heavy (sigma_n 0.02 m, 3 updates)", 0.02f, 3}})
    {
        kSigmaN = sc.sn; kUpdates = sc.nu;
        for (const Cfg c : {Cfg{"term ON,  truth at the CLASS 3 deg", true, s_class}, Cfg{"term OFF, truth at the CLASS 3 deg", false, s_class},
                            Cfg{"term ON,  truth at the stand-in s_m/L", true, s_par}, Cfg{"term OFF, truth at the stand-in s_m/L", false, s_par}})
        {
            g_parallel = c.par;
            std::mt19937_64 draw(0xD1A5u);
            std::normal_distribution<float> N01(0.0f, 1.0f);
            double nees = 0.0, e2 = 0.0, v = 0.0, em = 0.0;
            int conv = 0;
            for (int i = 0; i < kSeeds; ++i)
            {
                const float delta = lp.sigma_off * N01(draw), phi = lp.sigma_dir * N01(draw);
                const float g = kStandoff + kStandoffStd * N01(draw), eps = c.s_align * N01(draw);
                const Truth t = place_box(-0.6f, delta, phi, g, eps);
                const Out a = run(t, lp.sigma_off, lp.sigma_dir, 1000u + std::uint64_t(i));
                nees += double(a.e_yaw) * a.e_yaw / a.var_yaw; e2 += double(a.e_yaw) * a.e_yaw; v += a.var_yaw; em += a.e_yaw; conv += a.conv;
            }
            std::printf("  %-42s | %-36s: yaw NEES/DOF %8.3f  rms err %.3f deg  rms reported sd %.3f deg  mean err %+.3f deg  conv %d/%d\n",
                        sc.name, c.name, nees / kSeeds, std::sqrt(e2 / kSeeds) * 180.0 / M_PI, std::sqrt(v / kSeeds) * 180.0 / M_PI,
                        em / kSeeds * 180.0 / M_PI, conv, kSeeds);
        }
    }
    return 0;
}
