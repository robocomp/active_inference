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
// with its back at gap g ~ N(0.03, 0.02²) from the TRUE wall and its width axis turned ε ~ N(0, σ_a²) from the room's axis, σ_a = 3°
// the CLASS alignment spread ([prior.alignment] std_deg of the nightstand / bed / toilet manifests, an uncited convention flagged
// there). WD3 (owner 2026-12-04): the wall-parallel yaw term is retired, so the model's yaw prior relative to the room is exactly
// that class prior (the room-axis term, ¼ sin 4Δ at σ_a, staged from the y = 0 wall's direction). ⚠ This scene draws the world FROM
// the model's own priors, so case (1) is a CONSISTENCY test (the engine is self-consistent when the world matches its prior), NOT
// calibration evidence for 3° or for removing the term (oc1-independent-check.md). Its reverse, (1r): a world aligned tighter than
// the prior (ε at the old parallel stand-in σ_m/L) must give NEES < 1 — under-confident — and is reported.
// A camera 2 m in front sees its FRONT face only (6 × 5 points, isotropic noise σ_n = 0.05 m, R = σ_n²), ONE update (the first
// visit, what the registered test (a) grades). The model's other terms are switched off so that the drawn errors are the model's
// errors: no clutter or wall-explain component (their mixture is not Gaussian), no camera / LiDAR common mode (sig2 = 0), no robot
// pose error.
// ⚠ FINDING (printed, not graded): the camera channel ALONE is not consistent in yaw on a data-heavy front view (σ_n 0.02 m, 3
// updates: data-only yaw NEES ≈ 1.5, from a ~0.01 rad yaw bias from the 2 cm seed offset and an rms error above the reported σ).
// That is the camera channel's, not the room prior's, and is reported (out of scope, WD3 brief).
//
// What each case asserts (stated before the run, from the model; measured values printed):
//  (1) YAW SELF-CONSISTENCY AT FIRST SIGHTING (WD3; OC1's synthetic moved into the suite as a CONSISTENCY test, not as evidence).
//      N = 200 seeds, the true alignment ε ~ N(0, σ_a²) at the class prior, φ ~ N(0, σ_φ²) and δ ~ N(0, σ_off²) from the room's prior.
//      Yaw NEES/DOF (1 DOF: e²/P_yy) inside the two-sided 99 % χ² interval of an N-sample mean, for (i) the stand-in corner σ 0.02 m
//      and (ii) the 0.06 m publish bar — both asserted: the room-axis prior marginalises the staged wall's φ (WD3 fix round 1,
//      review I2). σ_dir = 0 (the W = 1 latent) on the same draws is printed.
//  (1r) THE REVERSE: the same with ε at 0.29° (σ_m/L, a world aligned tighter than the 3° prior): yaw NEES/DOF < 1 (the model is
//      under-confident there; asserted < 1 and reported).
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
//  (5) a box SIDE-ON to the staged wall, seen from the front: the requirement (the BOX not turned a quarter, φ̂ within 3σ_φ, every
//      update converged) is the known failure side_on (review I7: the stand-off through a side-on back centre), its failing set and
//      convergence count pinned. Printed in the main run.
// Run: ./wall_direction_test
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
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
constexpr float kSigmaAlign = 3.0f * float(M_PI) / 180.0f;   // [prior.alignment] std_deg = 3.0 (nightstand manifest; uncited, flagged)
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
    p.room_axis_std = kSigmaAlign;                                // the class room-axis prior (WD3: the only yaw prior vs the room)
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
    f.room_axis_ok = true; f.room_axis = 0.0f;                     // the room axis from the staged outline (the y = 0 wall's direction)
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
// along n (yaw 0: ux·n = −1), its side 3 cm off the wall, seen from the front only
// (so the flush weight is the class π_flush = 1: the case of a chair or nightstand beside a wall). No wall error is drawn: the
// staged wall is the truth. sigma_dir = 0 is the W = 1 engine within roundoff (engine_golden_test --base). Fix round 1 (review I1)
// recorded both runs turning the body a quarter turn (M5); since WD3 there is no parallel term, and the BOX must not turn.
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
    // born 2 cm and 2° off (a birth seed is never exact; historically at exactly yaw 0 the parallel residual's gradient was 0 and the GN stalled in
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

// --known-failure gn_cap_axis_loss (WD3 re-review 1, Important; the "GN-cap axis loss", to be fixed TOGETHER WITH the GN-capping work
// on the post-12-02 owner list). The room-axis prior enters ONCE per instance (CountableBelief::axis_prior_added_), but the flag is
// set after the first admissible camera update WHETHER OR NOT that update converged. A capped update keeps P = P̄ (the engine discards
// the information it carried), so the axis never reaches P and, the flag being set, never re-enters: for the instance's life its yaw
// has no room-relative prior (WD3 removed the parallel term, so the axis is the only one). In-sample this is S08 nightstand_12
// (WD3 fix round 2: its first update caps; yaw e²/P 14.3 → 39.3). The N2 bookkeeping ("committed only when absorbed") covers the wall
// priors and not the axis; its obvious port was probed and flips nightstand_13 by 132° (the re-entry counts the axis pull on the mean
// twice), so it is NOT applied here.
// Scene: the side-on body of case (5) with the room axis staged (axis 0, 4-fold), whose FIRST update caps (I7's mismatch; a
// precondition, checked). Twin: a copy of the instance taken after that capped update with the flag cleared, so the axis re-enters on
// its next CONVERGED update (the scene caps intermittently, case (5)); both then see the same frames, 6 updates. Requirement (one
// named check, axis_in_P_after_cap): the instance holds the axis's yaw information, its P_yy equals the twin's within 1e-2 relative.
// Today the instance's is 73 % larger: σ_yaw 0.0441 vs 0.0336 rad, and 0.0336 = (0.0441⁻² + σ_axis⁻²)^(−1/2), the axis exactly.
// Preconditions (any failure ⇒ "FAILS DIFFERENTLY"): the recorded seed is the first to cap its first update; the flag reads set after
// it; the instance converges at least once and the twin absorbs the axis; the twin's P_yy is smaller by > 1e-2 (the axis informs).
#define GN_CAP_AXIS_RECORDED_SET "axis_in_P_after_cap"
#define GN_CAP_AXIS_RECORDED_SEED 300u   // the first capping seed (recorded: sigma_yaw 0.04411 instance vs 0.03357 twin = 1/sqrt(1/0.0441^2 + 1/sigma_axis^2))
static int gn_cap_axis_loss(bool known_failure)
{
    const Truth t{2.0f - 0.03f - 0.5f * kW, -1.0f, 0.0f};
    const auto mk = [&](const CountableBelief& b, std::mt19937_64& rng)
    {
        CountableFrame f;
        f.points = front_points(t, rng);
        f.R.assign(f.points.size(), kSigmaN * kSigmaN);
        f.z_top_obs = kH;
        WallRef w;
        w.ok = true; w.p = Eigen::Vector2f(2.0f, b.state().cy); w.n = Eigen::Vector2f(-1.0f, 0.0f); w.sigma_m = kSigmaM; w.length_m = 3.0f;
        w.room = 1; w.edge = 1;
        w.along_m = (w.p - Eigen::Vector2f(2.0f, -1.5f)).dot(Eigen::Vector2f(w.n.y(), -w.n.x()));
        f.wall = w;
        f.room_polygon = kRoom;
        f.room_axis_ok = true; f.room_axis = 0.0f;
        f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
        f.robot_xy = Eigen::Vector2f(t.cx, t.cy - 2.0f);
        f.camera_xy = f.robot_xy;
        return f;
    };
    // the first seed (from 300, as case (5)) whose first update caps; none in 64 ⇒ the precondition is lost
    for (std::uint64_t seed = 300; seed < 364; ++seed)
    {
        std::mt19937_64 rng(seed);
        // WF1: the scene's first update no longer caps by itself (I7 fixed: nothing pulls the side-on body's side), so the cap the
        // defect needs is FORCED — the first update runs with gn_iters_max = 2, the rest with the class's 25. The defect is the same: a
        // capped update sets the axis flag although P holds none of the axis (P̄ + ΔΔᵀ since WF1, still not the axis's information).
        CountableBeliefParams p_cap = params();
        p_cap.gn_iters_max = 2;
        CountableBelief b(CountableBeliefState{t.cx + 0.02f, t.cy - 0.02f, kH, kW, kD, 0.035f}, p_cap);
        b.set_room_interior(kInterior);
        b.update(mk(b, rng));
        b.set_params(params());
        if (b.last_gn_converged()) continue;
        const bool flag_after_cap = b.axis_prior_added();
        // the twin: the same instance with the flag cleared until one of its updates CONVERGES (then the axis is in its P, entered
        // once); both then see the same frames. 6 more updates (the scene caps intermittently, case (5): 72/100 converge).
        CountableBelief twin = b;
        twin.set_axis_prior_added(false);
        bool twin_absorbed = false;
        int conv_b = 0;
        for (int k = 0; k < 6; ++k)
        {
            std::mt19937_64 rng_t = rng;
            b.update(mk(b, rng));
            if (not twin_absorbed) twin.set_axis_prior_added(false);
            twin.update(mk(twin, rng_t));
            twin_absorbed = twin_absorbed or (twin.last_gn_converged() and twin.axis_prior_added());
            conv_b += b.last_gn_converged();
        }
        const double Pb = b.covariance()(5, 5), Pt = twin.covariance()(5, 5);
        const bool conv2 = twin_absorbed and conv_b > 0;
        std::printf("  gn_cap_axis_loss: seed %llu: first update CAPPED, axis flag after it %d; 6 more updates (instance %d converged, "
                    "twin absorbed the axis %d): sigma_yaw instance %.5f rad, twin %.5f rad (rel %.3e); yaw %.4f / %.4f\n",
                    (unsigned long long)seed, int(flag_after_cap), conv_b, int(twin_absorbed), std::sqrt(Pb), std::sqrt(Pt), (Pb - Pt) / Pt,
                    b.state().yaw, twin.state().yaw);
        std::set<std::string> failed;
        if (not (std::abs(Pb - Pt) <= 1e-2 * Pt)) { failed.insert("axis_in_P_after_cap"); std::printf("  check 'axis_in_P_after_cap' fails\n"); }
        const bool pre = flag_after_cap and conv2 and Pt < Pb * (1.0 - 1e-2) and seed == GN_CAP_AXIS_RECORDED_SEED;
        const std::set<std::string> recorded{GN_CAP_AXIS_RECORDED_SET};
        if (not known_failure) return 0;
        if (failed.empty()) std::printf("known failure gn_cap_axis_loss: PASSES — the axis survives a capped update; make it active\n");
        else if (not pre) std::printf("known failure gn_cap_axis_loss: FAILS DIFFERENTLY (a precondition no longer holds, or the capping seed moved) — investigate\n");
        else if (failed == recorded) std::printf("known failure gn_cap_axis_loss (GN-cap axis loss): still failing as recorded\n");
        return (pre and failed == recorded) ? 0 : 1;
    }
    std::printf("known failure gn_cap_axis_loss: FAILS DIFFERENTLY (no seed in 300..363 caps its first update) — investigate\n");
    return 1;
}

// --known-failure side_on (review I7, parked; WD3 — it replaces fix round 2's side_on_conv): the requirement of case (5) on a side-on
// body. It fails today because the attachment's stand-off acts through back_centre of a SIDE-ON body (I7): it turns the box a quarter
// (nothing resists it since WD3 removed the parallel term), and its energy's θ-gradient differs from the one the GN uses (measured
// before WD3 at update 0 of run 300: ∂E/∂cx −420 analytic vs −318 finite difference — the flush weight's state dependence, held
// fixed in G), so steps near the mode are rejected and updates cap. Measured (WD3, this scene): with the attachment off 99/100
// updates converge and the box is not turned; with the containment off 100/100 and not turned; with the mode prior off 52/100 and
// turned. So it is the stand-off on a side-on back centre (I7) acting against the containment. The ctest entry passes only on the exact "still failing as recorded" line: the same SET of failing named checks and the
// same convergence count (the scene is deterministic); a fix, a different set or count, a crash, or any failure of (1)–(5) fails it.
// WF1 (12-06): I7 is fixed (the back is the state's +Y face; the attachment factor weighs the gap on the staged segment): the box is
// not quartered and φ̂ stays inside 3σ, AFTER and W = 1. One of the 100 updates still caps (99/100) — the count measured here before
// WF1 with the attachment OFF (see case (5)), so it is not I7's; re-recorded: {all_converged}, 99.
#define SIDE_ON_RECORDED_SET "all_converged"
#define SIDE_ON_CONV_RECORDED 99
static bool g_known_failure_side_on = false;
int main(int argc, char** argv)
{
    g_known_failure_side_on = argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "side_on";
    if (argc > 2 and std::string(argv[1]) == "--known-failure" and std::string(argv[2]) == "gn_cap_axis_loss")
        return gn_cap_axis_loss(true);
    const WallLinePrior lp02 = wall_line_prior(double(kSigmaM) * kSigmaM, double(kSigmaM) * kSigmaM, kL);
    const float sigma_a = kSigmaAlign;
    std::printf("wall_direction_test: stand-in corner sigma %.3f m, L %.1f m -> sigma_off %.4f m, sigma_dir %.5f rad; class alignment %.5f rad\n",
                kSigmaM, kL, lp02.sigma_off, lp02.sigma_dir, sigma_a);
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
    float world_sa = sigma_a;   // the WORLD's alignment spread (the model always carries sigma_a); (1r) sets it tighter
    const auto mc = [&](const Cfg& c) -> Nees
    {
        std::mt19937_64 draw(0xD1A5u);
        std::normal_distribution<float> N01(0.0f, 1.0f);
        Nees r;
        for (int i = 0; i < kSeeds; ++i)
        {
            const float delta = c.sigma_off * N01(draw), phi = c.sigma_dir * N01(draw);
            const float g = kStandoff + kStandoffStd * N01(draw), eps = world_sa * N01(draw);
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
        // Both asserted. WD3 fix round 1 (review I2): the room-axis prior is evaluated through the wall direction latent (its axis is
        // the staged outline's, which carries φ), so its yaw variance is σ_a² + var φ; before that, (ii) read 1.31 (φ unmodelled).
        CHECK(r.after >= lo and r.after <= hi);
        CHECK(r.conv == kSeeds);                                             // (review M3) every graded update reached its mode
    }
    {   // (1r) the reverse: the world aligned TIGHTER than the prior (ε at σ_m/L = 0.29°, the retired parallel term's stand-in)
        world_sa = kSigmaM / kL;
        const Nees r = mc(cfgs[0]);
        world_sa = sigma_a;
        std::printf(" (1r) world alignment %.5f rad < the prior's %.5f: yaw NEES/DOF %.3f (under-confident: < 1 expected), rms err %.5f, rms sigma %.5f\n",
                    kSigmaM / kL, sigma_a, r.after, r.rms, r.sd_after);
        CHECK(r.after < 1.0);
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
            const Truth t1 = place_box(-1.2f, delta, phi, kStandoff + kStandoffStd * N01(draw), sigma_a * N01(draw));
            const Truth t2 = place_box(+1.2f, delta, phi, kStandoff + kStandoffStd * N01(draw), sigma_a * N01(draw));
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
            // O(σ²) below the nonlinear range, down to the solver's resolution. The floor is 1e-5 (the bound the header states), not
            // 1e-6 (review M5, justified): at σ_dir → 0 the measured remainder is θ ~1e-6 and |ΔP_yy|/P_yy 2.7e-6 — the GN stop rule
            // (θ accepted within tol_sigma·σ) and the float covariance mirror. Since WD3 fix round 1 σ_dir reaches yaw through the
            // room-axis prior again, so the per-decade fall is exercised on 1e-2 → 1e-3 → 1e-4 (measured ×96, ×14) before the floor.
            if (prev < 1e-3 and not (d <= 0.1 * prev or d < 1e-5)) monotone = false;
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

    // ── (5) side-on to the staged wall (fix round 1, review I1; WD3: no parallel term) ─────────────────────────────────────────────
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
        std::printf(" (5) side-on to the staged wall, %d runs x %d updates: GN converged AFTER %d/%d, sigma_dir = 0 %d/%d; "
                    "max |phi_hat|/sigma_phi %.2f; max |yaw err| (mod pi, labels) AFTER %.3f, sigma_dir = 0 %.3f rad; box quartered AFTER %d, sigma_dir = 0 %d\n",
                    kRuns, kUpd, A.conv, A.updates, B.conv, B.updates, A.max_phi_z, A.max_yaw_err, B.max_yaw_err, int(A.quartered), int(B.quartered));
        // The requirement (stated before the run): the BOX is not turned a quarter (the mode prior may relabel which face is "back",
        // w ↔ h, the same box), φ̂ stays inside its prior's 3σ, and every update converges. Since WD3 removed the parallel term none of
        // that holds: the attachment's stand-off, acting through back_centre of a SIDE-ON body (review I7, parked; the stand-off weight
        // stays f), now TURNS the box a quarter to put its back on the wall — nothing resists it any more — and its gradient/energy
        // mismatch caps the GN, against the containment. Measured: with the attachment off (wall_precision 0, no stand-off) the box
        // is not turned and 99/100 updates converge; with the containment off, 100/100 and not turned. So the requirement is the KNOWN FAILURE side_on (review I7), with its failing set and convergence count
        // pinned; the main run prints only.
        if (g_known_failure_side_on)
        {
            std::set<std::string> failed;
            const auto kcheck = [&](const char* n, bool c) { if (not c) { failed.insert(n); std::printf("  check '%s' fails\n", n); } };
            kcheck("after_not_quartered", not A.quartered);
            kcheck("w1_not_quartered", not B.quartered);
            kcheck("phi_within_3sigma", A.max_phi_z <= 3.0);
            kcheck("all_converged", A.conv == A.updates);
            const std::set<std::string> recorded{SIDE_ON_RECORDED_SET};
            constexpr int kRecordedConv = SIDE_ON_CONV_RECORDED;
            if (bad) std::printf("known failure side_on: %d OTHER checks failed above — not the recorded failure\n", bad);
            else if (failed.empty()) std::printf("known failure side_on: PASSES — I7 fixed? make it an active test\n");
            else if (failed == recorded and A.conv == kRecordedConv)
                std::printf("known failure side_on (review I7): still failing as recorded (%zu checks, AFTER %d/%d converged)\n", failed.size(), A.conv, A.updates);
            else std::printf("known failure side_on: FAILS DIFFERENTLY (AFTER %d/%d converged, recorded %d) — investigate\n", A.conv, A.updates, kRecordedConv);
            return (bad == 0 and failed == recorded and A.conv == kRecordedConv) ? 0 : 1;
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
