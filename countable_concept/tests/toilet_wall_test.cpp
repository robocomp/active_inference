// toilet_wall_test — the wall enters ONCE (plan rev 2 F1.4; engine1 diagnosis item 2). A toilet stands 17 cm off its wall (the
// Webots world's toilet: back 0.17 m in front of the wall), born with its back ON the wall (birth on priors), and the robot is
// parked: the same front-face view, 128 updates. engine1's toilet ended at σ 1.4 cm, pinned by a hinge re-entered every update.
//
// PREDICTION, stated before the run (pre-WF1: a linear-Gaussian count of what is entered once; scratch: the same 4 facts in numpy).
// ⚠ Fact 3 below is the pre-WF1 flush form; under the attachment factor the wall is a mixture, and the count is restated in main()
// (round 4). Unknowns (c, h) = the centre along the wall normal and the depth. Facts:
//   1. the camera's front face, c − h/2, through the persistent camera latents (ρ = 1 parked, σ_c = 0.0289 on c and on h):
//      saturates at var σ_c² + σ_c²/4 = 1.044e-3 whatever the number of frames;
//   2. the class depth prior, h ~ N(0.70, 0.10²) (once, the class prior at the class mean);
//   3. (pre-WF1) the wall, ONCE: back − δ ~ N(standoff 0.03, 0.02²), δ ~ N(0, σ_wall² = 0.02²) ⇒ var 8e-4 on c + h/2;
//   4. the class position prior on c, σ_pos 0.30 (once).
//   ⇒ (pre-WF1) σ_n = 0.0214 m, mean pulled toward the wall: c error +0.072 m, h 0.818.
// Asserted: σ_n after 128 parked updates within 15 % of the stated count (0.0214 m pre-WF1; 0.0584 m since WF1 round 2, see main()), and σ_n(128) ≥
// 0.99·σ_n(1): it does NOT shrink with the number of updates. Why 0.99 and not 1: the camera latents saturate on the FIRST
// frame already (120 points at σ_base² = 9e-4 give the front 7.5e-6, against its saturated latent variance 1.04e-3: < 1 %), so
// later frames can remove at most that share, < 0.4 % of σ — the bound leaves 2.5× room for it, and the hinge re-entered every
// update (what F1.4 removes) takes 16 % off by update 128 in the second case below. The error is printed, not asserted: it is the class/world
// mismatch test (a) will report. The depth_unobs footprint share is off here (it would pin h to the class mean through b_cam,
// another fact) so the count above is the whole model.
// Second case, the engine1 pin itself: the staged wall is 5 mm off so the data put the back 5 mm PAST it (the no-cross term
// active). Before F1.4 the fixed-precision hinge re-entered every update and σ_n fell with the update count (measured on the code
// before F1.4: 0.0184 → 0.0154 m); now there is no no-cross term at all (the stand-off prior, entered once, says "at or off
// the wall"; coordinator ruling 11-24). Asserted: σ_n(128) ≥ 0.99·σ_n(1) (no prediction of its value: it
// depends on where the first GN leaves the gap).
// Run: ./toilet_wall_test
#include <cmath>
#include <cstdio>
#include "countable_belief.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static constexpr float kW = 0.45f, kD = 0.70f, kH = 0.75f;      // the toilet's class footprint and height (= the truth here)
static constexpr float kOff = 0.17f;                             // the truth's back stands this far off the wall (y = 0)
static constexpr float kTruthCy = -(kOff + 0.5f * kD);           // the room is at y < 0; the wall normal into it is (0, −1)
static constexpr float kSigmaC = 0.0289f;                        // the camera latents' marginal (F1.6)

static CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = kW; p.prior_depth_m = kD; p.prior_footprint_std = 0.10f;
    p.prior_height_m = kH; p.prior_height_std = 0.15f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.wall_flush_prior = 1.0f;                                   // one face seen ⇒ the flush weight is π_flush: 1
    p.depth_unobs_precision = 0.0f;                              // see the header
    p.room_axis_std = 3.0f * 0.017453293f;
    p.volatility_infer = false;                                  // Q = the class q₀, 0 here (no [prior.permanence] set): the count above has no process noise
    p.persistent = true;
    // (generic lambdas so the same file also builds against the code before F1.4, for the before/after numbers)
    [](auto& q) { if constexpr (requires { q.wall_standoff_m; }) { q.wall_standoff_m = 0.03f; q.wall_standoff_std_m = 0.02f; } }(p);
    return p;
}

static CountableFrame front_frame(float truth_cy = kTruthCy)
{
    CountableFrame f;
    const float yf = truth_cy - 0.5f * kD;                       // the front face
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 10; ++j)
        f.points.emplace_back(-0.5f * kW + kW * (i + 0.5f) / 12.0f, yf, kH * (j + 0.5f) / 10.0f);
    f.R.assign(f.points.size(), params().sigma_base_m * params().sigma_base_m);
    f.z_top_obs = kH;
    f.wall.ok = true; f.wall.p = Eigen::Vector2f(0, 0); f.wall.n = Eigen::Vector2f(0, -1);
    f.wall.sigma_m = 0.02f; f.wall.length_m = 3.0f;
    [](auto& w) { if constexpr (requires { w.edge; }) { w.room = 1; w.edge = 0; } }(f.wall);
    // WF1 round 2: the outline the wall belongs to, staged with it as production does (edge 0 = the y = 0 wall, the room at y < 0);
    // without it the attachment factor sends no message
    f.room_polygon = {{1.5f, 0.0f}, {-1.5f, 0.0f}, {-1.5f, -3.0f}, {1.5f, -3.0f}};
    f.room_axis_ok = true; f.room_axis = 0.0f;
    const float c2 = kSigmaC * kSigmaC;
    f.sig2_cam = {c2, c2, c2, c2, c2, 0.03f * 0.03f};
    f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-8, 1e-8, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = Eigen::Vector2f(0.0f, -2.5f);
    return f;
}

struct Run { double s1, s10, s128, err; };
static Run parked(float truth_cy, const char* name)
{
    CountableBelief b(CountableBeliefState{0.0f, -0.5f * kD, kH, kW, kD, 0.0f}, params());   // born with its back ON the wall
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    const CountableFrame f = front_frame(truth_cy);
    Run r{};
    for (int k = 1; k <= 128; ++k)
    {
        b.update(f);
        const double sn = std::sqrt(double(b.covariance()(1, 1)));
        if (k == 1 or k == 10 or k == 32 or k == 128)
            std::printf("  %s update %3d: c %.4f (truth %.4f, error %+.4f m) h %.4f  sigma_n %.4f m\n", name, k, b.state().cy,
                        truth_cy, b.state().cy - truth_cy, b.state().h, sn);
        if (k == 1) r.s1 = sn;
        if (k == 10) r.s10 = sn;
        if (k == 128) { r.s128 = sn; r.err = b.state().cy - truth_cy; }
    }
    return r;
}

int main()
{
    std::printf("toilet_wall_test (F1.4)\n");
    // WF1 (round 2): the prediction under the wall-ATTACHMENT FACTOR, as round 2 stated it: facts 1, 2, 4 only ("the wall adds
    // nothing": r ~1e-10 at the DATA's gap, 17 cm off, 7σ from the stand-off): c = front + h/2, var 1.044e-3 + 0.10²/4 = 3.544e-3, with
    // the class position prior 0.30² ⇒ σ_n = 0.0584 m. KEPT AS THE ASSERTED VALUE (round 4: no bound moved), but it is not the model's
    // count. RESTATED (round 4, re-review 3 m4), from the model: the rest (facts 1, 2, 4 and δ ~ N(0, 0.02²)) puts the gap
    // g = c − h/2 − δ at N(0.159, 0.105²); times the factor π/P·N(g; 0.03, 0.02²) + (1 − πL/P)/A (π 1, L 3, P 12, A 9) the posterior
    // along g is BIMODAL — the attached mode g 0.035 (log density −0.17) and the rest's mode g 0.159 (−2.49) — and the birth-on-the-
    // wall GN stops at the attached one (error +0.072 m, round 2 as well). The report is the second moment about that mode, M₂^½
    // 0.0985 m against the rest's 0.105 (λ = 1/M₂ − 1/V_rest = +11.5 along g), which gives σ_n 0.0551 m, σ_h 0.0933, c −0.4482,
    // h 0.818 (scratch quadrature of the four stated facts; the engine: 0.0554 / 0.0937 / −0.4470 / 0.820). 0.0551 lies 5.7 % below
    // the asserted 0.0584, inside its 15 %.
    // (Before WF1: σ_n 0.0214 m and a +0.072 m pull — the flush weight 1 attached a toilet the data place 17 cm off its wall.)
    constexpr double kPredSigma = 0.0584, kPredErr = 0.0;
    const Run a = parked(kTruthCy, "17 cm off");
    std::printf("  predicted sigma_n %.4f m, error %+.3f m ; got sigma_n %.4f m (ratio to update 10: %.3f), error %+.4f m\n",
                kPredSigma, kPredErr, a.s128, a.s128 / a.s10, a.err);
    CHECK(std::abs(a.s128 - kPredSigma) <= 0.15 * kPredSigma);
    // Round 3 left this red (σ_n 0.0616 → 0.0547 by update ~10). Mechanism, identified by an instrumented run (round 4): round 3 took
    // the factor's rest variance from P̄ (V 0.093, ×8 the data-conditioned rest), so the report came out σ_h(1) 0.104 > the class
    // Σ₀,hh^½ 0.10; the V5 clamp Σ ≤ Σ₀ (predict_theta_on) then fired ONCE, at update 2's predict, rescaling h's row and column — it
    // cut h's cross-covariances with c, δ and the parked camera latents, so the same-view frames that follow re-measured what the
    // latents had saturated and σ contracted (σ_h 0.104 → 0.088 by update 12; no further clamp). With prior_depth_std 0.20 the clamp
    // cannot fire and σ_n stayed flat (0.0987 → 0.0986). Ledgered against V5. With the data-conditioned rest (round 4, N2) the report
    // is σ_h(1) 0.0937 < 0.10, the clamp does not fire, and σ_n is flat from update 1 (0.0554). The 0.99 argument above holds again;
    // it fails whenever an honest mixture report exceeds Σ₀ — that is V5's open item, not the wall's.
    CHECK(a.s128 >= 0.99 * a.s1);
    const Run p = parked(0.005f - 0.5f * kD, "5 mm past");
    std::printf("  5 mm past the staged wall: sigma_n %.4f (update 1) %.4f (10) %.4f (128), ratio 128/1 %.3f\n", p.s1, p.s10,
                p.s128, p.s128 / p.s1);
    CHECK(p.s128 >= 0.99 * p.s1);
    std::printf(bad ? "toilet_wall_test: %d FAILED\n" : "toilet_wall_test: OK\n", bad);
    return bad != 0;
}
