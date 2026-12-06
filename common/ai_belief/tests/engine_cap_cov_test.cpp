// engine_cap_cov_test — an update that ends without reaching a mode does not collapse Σ (F1 round 9 b).
// joint_cov's P is the inverse curvature of the energy at the point the GN reached; it is a posterior only at a mode. An update
// stopped at the iteration cap (here every proposed step is rejected, SolverConfig::reject_all_for_test, so the cap binds as on
// k2c_table's table_2, whose first update ran 25 steps unconverged and took σ_cx 0.30 → 0.033, σ_h 0.572 → 0.036) carries the
// PRIOR moment: the covariance it returns is the predicted P̄ (the engine's dbg_Pbar_tt mirror), to the float mirror's rounding.
// A converged update of the same state and frame does shrink it (the data are informative), so the check is not vacuous.
// Before the fix the capped update returned the Laplace Σ: σ_cx ~ 1 mm against a predicted 0.30 m.
// (2) Steps accepted, then the cap (one GN step per update), the mean moved: the moved x̂ is kept and (WF1, owner 12-06) Σ is the
// prior's second moment ABOUT x̂, P̄ + (x̂ − x̄)(x̂ − x̄)ᵀ (it was P̄ about a moved mean: bed_18, task-RC1-report A.3).
// Run: ./engine_cap_cov_test
#include <cmath>
#include <cstdio>
#include <limits>

#include "toy_model.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct CappedBox : toy::ToyBox
{
    rc::ai::engine::SolverConfig solver() const { rc::ai::engine::SolverConfig c; c.reject_all_for_test = true; return c; }
};
// steps accepted, then the cap: one GN step per update
struct OneStepBox : toy::ToyBox
{
    rc::ai::engine::SolverConfig solver() const { rc::ai::engine::SolverConfig c; c.iters_max = 1; return c; }
};
// the same, with the countable's four-face mode structure: yaw is one body modulo a quarter turn (WF1 round 1)
struct FewStepBox : toy::ToyBox
{
    rc::ai::engine::SolverConfig solver() const { rc::ai::engine::SolverConfig c; c.iters_max = 5; return c; }
};
struct FewStepModeBox : FewStepBox { static constexpr double kYawModePeriod = M_PI / 2.0; };
constexpr int N = toy::ToyBox::N;

static rc::ai::engine::FrameLatents<N> cam_latents()
{
    rc::ai::engine::FrameLatents<N> fl;
    fl.rho_cam.fill(1.0f); fl.sig2_cam.fill(1e-6f); fl.fresh_c.fill(1e-8f);
    fl.rho_chain = 1.0f;
    fl.sigma_pose = Eigen::Vector3d(1e-8, 1e-8, 1e-8).asDiagonal();
    fl.robot_xy = {0.2f, -0.1f};
    fl.camera_measured = true;
    return fl;
}

int main()
{
    std::printf("engine_cap_cov_test\n");
    const toy::ToyState truth{1.0f, 2.0f, 0.8f, 0.6f, 0.4f, 0.3f};
    const auto f0 = toy::make_frame(toy::surface_points(truth, 6), {});
    double sd_prior[2] = {0, 0}, sd_post[2] = {0, 0};
    bool conv[2] = {false, false};
    for (int capped = 0; capped < 2; ++capped)
    {
        toy::ToyBox base;
        base.s = toy::ToyState{1.25f, 2.0f, 0.8f, 0.6f, 0.4f, 0.3f};   // the seed 0.25 m off, under a wide prior
        base.prior_mean << 0.f, 0.f, 0.8f, 0.6f, 0.4f, 0.f;
        base.Sigma = base.prior_diag.asDiagonal();
        base.q_diag.setConstant(1e-10f);
        const auto run = [&](auto& m, auto& e)
        {
            e.update(m, f0, cam_latents());                            // the first update (class prior)
            e.set_first_update_done(true);
            m.s.cx = 1.25f;
            e.P_for_test().row(0).setZero(); e.P_for_test().col(0).setZero();
            e.P_for_test()(0, 0) = 0.30 * 0.30;                        // a wide predicted σ_cx, as table_2's first update
            m.set_covariance(e.Sigma_theta());
            e.update(m, f0, cam_latents());
            sd_prior[capped] = std::sqrt(double(e.dbg_Pbar_tt()(0, 0)));
            sd_post[capped] = std::sqrt(e.P()(0, 0));
            conv[capped] = e.last_gn_converged();
        };
        if (capped) { CappedBox m; static_cast<toy::ToyBox&>(m) = base; rc::ai::engine::PersistentEngine<CappedBox> e; run(m, e); }
        else        { toy::ToyBox m = base; rc::ai::engine::PersistentEngine<toy::ToyBox> e; run(m, e); }
    }
    std::printf("  converged update: sigma_cx %.4f -> %.4f (converged %d); capped update: %.4f -> %.4f (converged %d)\n",
                sd_prior[0], sd_post[0], int(conv[0]), sd_prior[1], sd_post[1], int(conv[1]));
    CHECK(conv[0] and not conv[1]);
    CHECK(sd_post[0] < 0.5 * sd_prior[0]);                             // the data are informative: a converged update shrinks Σ
    const double rel = 4.0 * std::numeric_limits<float>::epsilon();   // the predicted Σ is read back through the float mirror
    CHECK(std::abs(sd_post[1] - sd_prior[1]) <= rel * sd_prior[1]);
    {   // (2) steps accepted, then the cap (iters_max = 1), the mean moved: the moved x̂ is kept, Σ = P̄ + ΔΔᵀ (WF1)
        toy::ToyBox base;
        base.s = toy::ToyState{1.25f, 2.0f, 0.8f, 0.6f, 0.4f, 0.3f};
        base.prior_mean << 0.f, 0.f, 0.8f, 0.6f, 0.4f, 0.f;
        base.Sigma = base.prior_diag.asDiagonal();
        base.q_diag.setConstant(1e-10f);
        OneStepBox m; static_cast<toy::ToyBox&>(m) = base;
        rc::ai::engine::PersistentEngine<OneStepBox> e;
        e.update(m, f0, cam_latents());
        e.set_first_update_done(true);
        m.s.cx = 1.25f;
        e.P_for_test().row(0).setZero(); e.P_for_test().col(0).setZero();
        e.P_for_test()(0, 0) = 0.30 * 0.30;
        m.set_covariance(e.Sigma_theta());
        const auto b_before = e.latent_mean();
        e.update(m, f0, cam_latents());
        // WF1 round 2 (review I-E): the capped update keeps θ̂ but not the latents' move: b stays at b̄ (the predicted one, which with
        // no process noise between the two updates is the value before), so P (the prior's moment about the kept point) and the mean
        // are about the same point
        const double db = (e.latent_mean() - b_before).cwiseAbs().maxCoeff();
        std::printf("  capped: latents |b - b_bar| max %.3g\n", db);
        CHECK(db <= 1e-9);
        const double cx = double(m.state().cx), sd = std::sqrt(e.P()(0, 0)), sdp = std::sqrt(double(e.dbg_Pbar_tt()(0, 0)));
        std::printf("  one step then the cap: cx 1.2500 -> %.4f (gn %d, converged %d), sigma_cx %.4f -> %.4f\n", cx, e.last_gn_iters(),
                    int(e.last_gn_converged()), sdp, sd);
        CHECK(not e.last_gn_converged());
        CHECK(std::abs(cx - 1.25) > 0.0);                               // the GN's step is kept
        // WF1: Σ = P̄ + (x̂ − x̄)(x̂ − x̄)ᵀ, the prior's second moment about the point kept (θθ: x̄_cx = 1.25 here, b's step on top)
        const double want = std::sqrt(sdp * sdp + (cx - 1.25) * (cx - 1.25));
        std::printf("  capped: sigma_cx %.6f, want sqrt(P-bar + dcx^2) = %.6f (P-bar alone %.6f)\n", sd, want, sdp);
        CHECK(std::abs(sd - want) <= 1e-4 * want);
        // ... so the reported covariance covers the move it kept and the error left (truth cx = 1.0)
        CHECK((cx - 1.25) * (cx - 1.25) / (sd * sd) <= 1.0);
    }
    // (3) WF1 round 1 (review I3), DISCRIMINATING: the capped update of a first update whose seed was rendered far off (the live
    //     bed_18 case: the class prior centred on a wrong seed, P̄ σ 0.3 m about a seed 1.5 m from the truth), one GN step taken.
    //     The truth is the data's (the toy's surface points), not the prior's. Under P̄ (BASE's report) the error is many σ; under
    //     P̄ + ΔΔᵀ the error left lies along the move that was kept, and is covered. Asserted: BASE's NEES_cx > χ²₁ 99 % (6.63), ours ≤.
    struct CapR { double cx, sd, sdp, yaw, sdy, sdyp; bool conv; };
    const auto capped_from = [&](float seed_cx) -> CapR
    {
        using Box = OneStepBox;
        toy::ToyBox base;
        base.s = toy::ToyState{seed_cx, 2.0f, 0.8f, 0.6f, 0.4f, 0.3f};
        base.prior_mean << 0.f, 0.f, 0.8f, 0.6f, 0.4f, 0.f;
        base.Sigma = base.prior_diag.asDiagonal();
        base.q_diag.setConstant(1e-10f);
        Box m; static_cast<toy::ToyBox&>(m) = base;
        rc::ai::engine::PersistentEngine<Box> e;
        e.update(m, f0, cam_latents());
        e.set_first_update_done(true);
        m.s = base.s;
        e.P_for_test().topRows(6).setZero(); e.P_for_test().leftCols(6).setZero();
        for (int i = 0; i < 6; ++i) e.P_for_test()(i, i) = double(base.prior_diag(i));
        m.set_covariance(e.Sigma_theta());
        e.update(m, f0, cam_latents());
        return CapR{double(m.state().cx), std::sqrt(e.P()(0, 0)), std::sqrt(double(e.dbg_Pbar_tt()(0, 0))), double(m.state().yaw),
                 std::sqrt(e.P()(5, 5)), std::sqrt(double(e.dbg_Pbar_tt()(5, 5))), e.last_gn_converged()};
    };
    {
        const auto r = capped_from(2.5f);
        const double err = r.cx - 1.0, nees = err * err / (r.sd * r.sd), nees_base = err * err / (r.sdp * r.sdp);
        std::printf("  (3) seed 1.5 m off, capped after one step: cx 2.50 -> %.4f (conv %d); NEES_cx %.2f under P-bar + dd^T (sd %.3f), %.2f under "
                    "P-bar (BASE, sd %.3f); chi2_1 99%% 6.63\n", r.cx, int(r.conv), nees, r.sd, nees_base, r.sdp);
        CHECK(not r.conv);
        CHECK(nees_base > 6.63);
        CHECK(nees <= 6.63);
    }
    // (4) WF1 round 1 (review I3): over-inflation on the circle. A capped move's yaw component is taken modulo the model's mode period
    //     (persistent_engine.h): with the four-face period (π/2) the reported yaw variance grows by at most (π/4)² whatever the move;
    //     with no declared modes (2π) by the move itself. Same frame, same seed yaw 1.0 rad off the data, capped after 5 steps. The
    //     toy's capped moves stay inside a quarter turn (0.57 rad here), so this pins the bound and the agreement below it; the
    //     group rule itself (the quarter turn WITH the w ↔ h relabel, round 2) is tested on a non-square class in (5).
    {
        constexpr float kYawOff = 1.0f;
        struct YawR { double dyaw, sdy, sdyp; bool conv; };
        const auto yaw_run = [&](auto tag) -> YawR
        {
            using Box = decltype(tag);
            toy::ToyBox base;
            base.s = toy::ToyState{1.0f, 2.0f, 0.8f, 0.6f, 0.4f, 0.3f + kYawOff};
            base.prior_mean << 0.f, 0.f, 0.8f, 0.6f, 0.4f, 0.f;
            base.prior_diag(5) = 1.0f;                                         // a wide yaw prior: the step can be large
            base.Sigma = base.prior_diag.asDiagonal();
            base.q_diag.setConstant(1e-10f);
            Box m; static_cast<toy::ToyBox&>(m) = base;
            rc::ai::engine::PersistentEngine<Box> e;
            e.update(m, f0, cam_latents());
            return YawR{double(m.state().yaw) - double(base.s.yaw), std::sqrt(e.P()(5, 5)), std::sqrt(double(e.dbg_Pbar_tt()(5, 5))),
                     e.last_gn_converged()};
        };
        const auto a = yaw_run(FewStepBox{}), b = yaw_run(FewStepModeBox{});
        const double bound = std::sqrt(b.sdyp * b.sdyp + (M_PI / 4.0) * (M_PI / 4.0));
        std::printf("  (4) capped first update, yaw moved %.3f rad: sd_yaw %.3f with no modes (P-bar %.3f), %.3f with the four-face period "
                    "(bound sqrt(P-bar + (pi/4)^2) = %.3f)\n", a.dyaw, a.sdy, a.sdyp, b.sdy, bound);
        CHECK(not a.conv and not b.conv);
        CHECK(b.sdy <= bound + 1e-6);
        CHECK(std::abs(std::remainder(a.dyaw, M_PI / 2.0)) > M_PI / 4.0 - 1e-9 or std::abs(a.sdy - b.sdy) <= 1e-9);   // agree below a quarter
    }
    // (5) WF1 round 2 (review I-B): the kept move modulo the BODY's symmetry group (rc::ai::engine::kept_move), on a NON-square class
    //     (a bed-like 1.4 × 2.0 box, P̄ σ (0.3, 0.3, 0.1, 0.2, 0.2, 0.6)). The truth here is geometry: (a) a θ̂ that is the SAME box as θ̄
    //     quarter-turned and relabelled (w ↔ h, ψ + π/2 − 0.07): the move is the 0.07 rad, not a 0.6 m extent change — round 1's yaw-only
    //     modulo reported Δw = +0.6, Δh = −0.6; (b) a θ̂ physically turned by 1.5 rad WITHOUT the relabel (a different box): the element is
    //     the identity and the move is the full 1.5 rad; (c) a half turn alone (ψ + π − 0.1, ψ's own symmetry): the 0.1.
    {
        using V6 = Eigen::Matrix<double, 6, 1>;
        Eigen::Matrix<double, 6, 6> Pt = Eigen::Matrix<double, 6, 6>::Zero();
        const V6 sd = (V6() << 0.3, 0.3, 0.1, 0.2, 0.2, 0.6).finished();
        Pt.diagonal() = sd.cwiseProduct(sd);
        const std::array<int, 6> perm{0, 1, 2, 4, 3, 5};
        const V6 bar = (V6() << 0.0, 0.0, 0.5, 1.4, 2.0, 0.1).finished();
        const V6 hat_a = (V6() << 0.02, -0.01, 0.5, 2.0, 1.4, 0.1 + M_PI / 2.0 - 0.07).finished();
        const V6 hat_b = (V6() << 0.0, 0.0, 0.5, 1.4, 2.0, 0.1 + 1.5).finished();
        const V6 hat_c = (V6() << 0.0, 0.0, 0.5, 1.4, 2.0, 0.1 + M_PI - 0.1).finished();
        const auto a = rc::ai::engine::kept_move<6>(hat_a, bar, Pt, 5, M_PI / 2.0, &perm);
        const auto b = rc::ai::engine::kept_move<6>(hat_b, bar, Pt, 5, M_PI / 2.0, &perm);
        const auto c = rc::ai::engine::kept_move<6>(hat_c, bar, Pt, 5, M_PI / 2.0, &perm);
        // round 1's rule on (a): ψ alone modulo π/2, w and h as if no relabel
        const double r1_dw = hat_a(3) - bar(3), r1_dh = hat_a(4) - bar(4), r1_dyaw = std::remainder(hat_a(5) - bar(5), M_PI / 2.0);
        std::printf("  (5) symmetry group: (a) relabelled quarter turn -> k %d, relabel %d, d = (%.2f %.2f %.2f %.2f %.2f %.3f) [round 1: dw %.1f dh %.1f dyaw %.3f]; "
                    "(b) turned box -> k %d, dyaw %.3f; (c) half turn -> k %d, dyaw %.3f\n", a.k, int(a.relabel), a.d(0), a.d(1), a.d(2), a.d(3),
                    a.d(4), a.d(5), r1_dw, r1_dh, r1_dyaw, b.k, b.d(5), c.k, c.d(5));
        CHECK(a.k == 1 and a.relabel and std::abs(a.d(3)) < 1e-12 and std::abs(a.d(4)) < 1e-12 and std::abs(a.d(5) + 0.07) < 1e-9);
        CHECK(std::abs(r1_dw) > 0.5);                          // the defect round 1 had (the test bites)
        CHECK(b.k == 0 and std::abs(b.d(5) - 1.5) < 1e-9);
        CHECK(c.k == 2 and not c.relabel and std::abs(c.d(5) + 0.1) < 1e-9);
    }
    // (6) WF1 round 3 (re-review M3): no group element has a finite Mahalanobis distance (P̄ singular to NaN): the kept move is the
    //     identity's (θ̂ − θ̄, yaw wrapped), never d = 0 — round 2 returned d = 0 there, i.e. P̄ alone about a moved mean (round 0's defect).
    {
        using V6 = Eigen::Matrix<double, 6, 1>;
        Eigen::Matrix<double, 6, 6> Pt = Eigen::Matrix<double, 6, 6>::Constant(std::numeric_limits<double>::quiet_NaN());
        const std::array<int, 6> perm{0, 1, 2, 4, 3, 5};
        const V6 bar = (V6() << 0.0, 0.0, 0.5, 1.4, 2.0, 0.1).finished();
        const V6 hat = (V6() << 0.3, -0.2, 0.5, 1.4, 2.0, 0.1 + 2.0 * M_PI + 0.4).finished();
        const auto km = rc::ai::engine::kept_move<6>(hat, bar, Pt, 5, M_PI / 2.0, &perm);
        std::printf("  (6) singular P-bar: kept move k %d, d = (%.2f %.2f ... %.3f) (round 2: d = 0)\n", km.k, km.d(0), km.d(1), km.d(5));
        CHECK(km.k == 0 and not km.relabel and std::abs(km.d(0) - 0.3) < 1e-12 and std::abs(km.d(1) + 0.2) < 1e-12 and std::abs(km.d(5) - 0.4) < 1e-9);
        CHECK((km.img - bar).norm() == 0.0);
    }
    std::printf(bad ? "engine_cap_cov_test: %d FAILED\n" : "engine_cap_cov_test: OK\n", bad);
    return bad != 0;
}
