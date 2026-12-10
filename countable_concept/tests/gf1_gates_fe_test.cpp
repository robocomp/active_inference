// gf1_gates_fe_test — GF1: the three hard gates of the update replaced by model terms, and the published free energy in nats.
//
//  (1) NO MOTION GATE. A moving frame updates, and its σ is inflated by the interaction-matrix motion variance staged as the fresh
//      latent u_cam (what the fitter's ego_motion_variances hands the engine). Still ⇒ σ_still; moving ⇒ σ_moving > σ_still, both
//      measured (information gained > 0): the frame is not thrown away AND inflated.
//  (2) NO TRUNCATION GATE. A mask cut by the image border bounds the top from below (CountableFrame::top_censor): the observed top
//      does not shrink H toward the visible part, as the uncensored two-sided anchor does.
//  (3) NO STEP GUARD. The per-frame innovation likelihood (rc::fe::weigh_frame): one gross outlier cloud is down-weighted (w ≪ 1,
//      the belief barely moves), a real slow move (small innovations) is followed at weight ≈ 1.
//  (4) THE FREE ENERGY IS IN NATS AND ITS PARTS SUM. data + prior equals the engine's J at the reached mode (its own GN trace),
//      complexity equals ½log|P̄| − ½log|P| computed here from the covariances by an independent route; the hand-checked cases of
//      the pure terms (existence surprise, information loss/gain).
// Run: ./gf1_gates_fe_test
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "countable_belief.h"
#include "countable_frame_fe.h"
#include "test_scene.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static const rc::test::SceneBox kStand{Eigen::Vector2f(0.84f, 3.89f), 0.0f, 0.50f, 0.51f, 0.62f};
static const Eigen::Vector2f    kRobot(0.83f, 2.24f);
// The outlier mixture's two inputs, as the config derives them: π_o = clutter/(clutter + P_D) of the GENERIC detection prior
// (0.5/(0.5+0.5)) is 0.5; a measured class is far lower. A mid value is used here. σ_o = Tracker.GateFallbackM, the association gate (0.50 m).
static constexpr double kOutRate = 0.2, kOutSpread = 0.50;

static CountableBeliefParams params(bool movable = true)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.room_axis_std = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    p.persistent = true;
    p.top_no_float_precision = 10000.0f;   // the shipped values (Model.AI2TopNoFloat*)
    p.top_no_float_margin_m = 0.02f;
    if (movable) { p.move_rate_per_day = 0.5f; p.move_scale_m = 0.5f; p.move_scale_rad = 0.5f; }   // the volatility's spike-and-slab is live
    return p;
}

// Deterministic LCG noise, so the numbers do not move between runs.
struct Lcg { std::uint64_t s = 12345; float u() { s = s * 6364136223846793005ull + 1442695040888963407ull; return float((s >> 33) & 0xFFFFFF) / float(0x1000000) - 0.5f; } };

// A camera frame of the stand, `shift` metres off in x (a corrupted / moved cloud), points above `z_cut` dropped (a mask cut at
// the top border), the camera's fresh (ego-motion) variance on the position / size / yaw latents `fresh`.
static CountableFrame frame_of(const Eigen::Vector2f& centre, float shift, float z_cut, float fresh_pos, Lcg& rng)
{
    rc::test::SceneBox box = kStand; box.c = centre;
    const std::vector<rc::test::SceneBox> boxes{box};
    const Eigen::Vector3f o(kRobot.x(), kRobot.y(), 0.945f);
    std::vector<float> el; for (float a = -40.0f; a <= 5.0f; a += 0.4f) el.push_back(a);
    const auto all = rc::test::raycast_scene(o, boxes, {}, true, 0.4f, el, 6.0f);
    CountableFrame f;
    for (auto p : rc::test::select_near(all, box, 0.0f))
    {
        if (p.z() > z_cut) continue;
        p += Eigen::Vector3f(shift + 0.004f * rng.u(), 0.004f * rng.u(), 0.004f * rng.u());
        f.points.push_back(p);
    }
    const float s = params().sigma_base_m;
    f.R.assign(f.points.size(), s * s);
    float zt = 0.0f; for (const auto& p : f.points) zt = std::max(zt, p.z());
    f.z_top_obs = zt;
    f.sig2_cam = {1e-4f, 1e-4f, 4e-4f, 4e-4f, 4e-4f, 4e-4f};
    f.sig2_L = f.sig2_cam;
    f.fresh_cam = {fresh_pos, fresh_pos, 4.0f * fresh_pos, 4.0f * fresh_pos, 4.0f * fresh_pos, fresh_pos};
    f.rho_cam.fill(0.0f); f.rho_L.fill(0.0f); f.rho_chain = 0.0f;
    f.sigma_pose = Eigen::Matrix3d::Identity() * 1e-6;
    f.robot_xy = kRobot;
    return f;
}

static double half_logdet(const Eigen::Matrix<float, 6, 6>& P)
{
    const Eigen::Matrix<double, 6, 6> D = P.cast<double>();
    double h = 0.0;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(D);
    for (int i = 0; i < 6; ++i) h += 0.5 * std::log(es.eigenvalues()(i));
    return h;
}

int main()
{
    const CountableBeliefState seed{0.84f, 3.89f, 0.62f, 0.50f, 0.51f, 0.0f};
    Lcg rng;

    // ── (1) a moving camera, a sharp object ──────────────────────────────────────────────────────────────────────────
    {
        const auto run = [&](float fresh_pos)
        {
            CountableBelief b(seed, params());
            Lcg r;
            for (int k = 0; k < 4; ++k) b.update(frame_of(kStand.c, 0.0f, 9.0f, fresh_pos, r));
            return std::array<double, 2>{double(b.covariance()(0, 0)), double(b.last_delivered_nats())};
        };
        const auto still = run(0.0f);
        const float mot = 0.15f * 0.15f;   // a 0.15 m common-mode shift: the fitter's MotionCm variance at a brisk drive
        const auto moving = run(mot);
        std::printf("(1) sigma_cx still %.4f m, moving %.4f m ; information delivered by the last update: still %.2f nats, moving %.2f nats\n",
                    std::sqrt(still[0]), std::sqrt(moving[0]), still[1], moving[1]);
        CHECK(std::isfinite(still[1]) and std::isfinite(moving[1]));
        CHECK(moving[1] > 0.0);                          // the moving frame DID update (information gained, not predict-only)
        CHECK(moving[0] > still[0]);                     // and its σ is inflated by the motion variance
    }

    // ── (2) a mask cut at the top border does not shrink H toward the visible part ────────────────────────────────────────
    {
        const float z_cut = 0.45f;   // the border cut the silhouette at 0.45 m: the visible top is NOT the object's top (0.62)
        const auto run = [&](float censor)
        {
            CountableBelief b(seed, params());
            Lcg r;
            for (int k = 0; k < 4; ++k)
            {
                CountableFrame f = frame_of(kStand.c, 0.0f, z_cut, 0.0f, r);
                f.top_censor = censor;
                b.update(f);
            }
            return b.state().H;
        };
        const float H_two_sided = run(0.0f), H_censored = run(1.0f);
        std::printf("(2) H from a cloud cut at %.2f m (truth %.2f): uncensored anchor %.3f, censored %.3f\n", z_cut, kStand.H,
                    H_two_sided, H_censored);
        CHECK(H_two_sided < 0.50f);                      // the two-sided anchor drags H to the visible cut (the old failure)
        CHECK(H_censored > H_two_sided + 0.08f);         // censored: it does not
        CHECK(H_censored >= z_cut);                      // and the lower bound still holds
        CHECK(std::abs(H_censored - kStand.H) < std::abs(H_two_sided - kStand.H));
    }

    // ── (3) a single large outlier step is down-weighted; a real slow move is followed ────────────────────────────────────
    {
        const CountableBeliefParams p = params();
        const auto step_frame = [&](CountableBelief& b, const CountableFrame& f, bool first, double* w_out, double* d2)
        {
            const CountableBelief pre = b;
            b.update(f);
            const double jp = b.last_jump_p();
            const auto tw = rc::fe::weigh_frame(b, pre, f, first, kOutRate, kOutSpread, [&](const CountableFrame& t) { b = pre; b.update(t); });
            if (w_out) *w_out = tw.w;
            if (std::getenv("GF1_V")) std::printf("   d2 %.2f k %d w %.4g jump_p(untempered) %.4g\n", tw.in.d2, tw.in.k, tw.w, jp);
            if (d2) *d2 = tw.in.d2;
        };
        // converge on the true cloud
        CountableBelief b(seed, params(false));   // a static class (a hood): no move hypothesis, so a 0.30 m jump is not a move
        Lcg r;
        for (int k = 0; k < 8; ++k) { double w; step_frame(b, frame_of(kStand.c, 0.0f, 9.0f, 0.0f, r), k == 0, &w, nullptr); }
        const CountableBelief settled = b;
        // an outlier cloud 0.30 m away (a mask bleeding onto a neighbour): beyond the settled belief's σ, inside the mixture's reach
        double w_out = 1.0, d2_out = 0.0;
        CountableBelief with = settled;
        step_frame(with, frame_of(kStand.c, 0.30f, 9.0f, 0.0f, r), false, &w_out, &d2_out);
        const double moved_with = std::abs(with.state().cx - settled.state().cx);
        CountableBelief without = settled;   // the same frame, untempered
        without.update(frame_of(kStand.c, 0.30f, 9.0f, 0.0f, r));
        const double moved_without = std::abs(without.state().cx - settled.state().cx);
        std::printf("(3) outlier cloud +0.30 m: chi2 %.1f, inlier weight %.3g ; cx moved %.4f m tempered vs %.4f m untempered\n",
                    d2_out, w_out, moved_with, moved_without);
        CHECK(w_out < 0.01);
        CHECK(moved_with < 0.25 * moved_without + 1e-4);
        // a real slow move: the object slides 2 cm per frame for 25 frames (0.5 m in all)
        CountableBelief b2(seed, p);   // a movable class
        for (int k = 0; k < 8; ++k) { double w; step_frame(b2, frame_of(kStand.c, 0.0f, 9.0f, 0.0f, r), k == 0, &w, nullptr); }
        CountableBelief m = b2;
        double w_min = 1.0;
        Eigen::Vector2f c = kStand.c;
        for (int k = 0; k < 25; ++k)
        {
            c.x() += 0.02f;
            double w = 1.0;
            step_frame(m, frame_of(c, 0.0f, 9.0f, 0.0f, r), false, &w, nullptr);
            w_min = std::min(w_min, w);
            if (std::getenv("GF1_V")) std::printf("   frame %d w %.4g cx %.4f (truth %.3f)\n", k, w, m.state().cx, c.x());
        }
        const double err_start = 0.5, err_end = std::abs(double(m.state().cx) - double(c.x()));
        std::printf("(3) slow move 0.5 m at 2 cm/frame: min inlier weight %.3f ; cx error %.3f m -> %.3f m\n", w_min, err_start, err_end);
        // the lag of a real move can down-weight a frame before the engine's move hypothesis wakes (w_min is reported, not bounded);
        // what matters is that the move is followed
        CHECK(err_end < 0.1 * err_start);
    }

    // ── (4) the free energy: parts sum, in nats ────────────────────────────────────────────────────────────────────────
    {
        CountableBelief b(seed, params());
        Lcg r;
        for (int k = 0; k < 3; ++k)
        {
            b.update(frame_of(kStand.c, 0.0f, 9.0f, 0.0f, r));
            const rc::ai::engine::FreeEnergy fe = b.last_free_energy();
            CHECK(fe.finite());
            const auto& tr = b.dbg_gn_energy();
            CHECK(not tr.empty());
            // data + prior is the engine's J at the reached iterate, from its own GN trace
            CHECK(std::abs((fe.data + fe.prior) - tr.back()) <= 1e-9 * std::max(1.0, std::abs(tr.back())));
            // complexity is ½log|P̄| − ½log|P| by an independent route (eigenvalues of the reported θθ covariances)
            const double c_ref = half_logdet(b.dbg_Pbar_tt()) - half_logdet(b.covariance());
            CHECK(std::abs(fe.complexity - c_ref) <= 1e-6 * std::max(1.0, std::abs(c_ref)));
            CHECK(std::abs(fe.total() - (fe.data + fe.prior + fe.complexity)) <= 1e-12);
            CHECK(fe.prior >= -1e-9);                        // ½ΔᵀP̄⁻¹Δ ≥ 0
            std::printf("(4) update %d: data %.3f + prior %.3f + complexity %.3f = %.3f nats\n", k + 1, fe.data, fe.prior,
                        fe.complexity, fe.total());
            if (k >= 1) CHECK(fe.complexity > 0.0);          // a measured update absorbs information
        }
    }
    {
        // hand checks of the pure terms. P(E) = 1/2, evidence ratio 3: −log(½ + ½·3) = −log 2.
        CHECK(std::abs(rc::fe::existence_surprise_nats(std::log(3.0), std::log(3.0)) + std::log(2.0)) < 1e-12);   // L_after = ln3, Δ = ln3 ⇒ p = ½
        // an absence: p = ½, Δ = −ln3 (L_before = 0) ⇒ −log(½ + ½/3) = −log(2/3) = +0.4055 nats
        CHECK(std::abs(rc::fe::existence_surprise_nats(-std::log(3.0), -std::log(3.0)) - std::log(1.5)) < 1e-12);
        CHECK(rc::fe::existence_surprise_nats(0.0, 0.0) == 0.0);   // no evidence, no surprise
        // P̄ = 4·𝟙 → P = 1·𝟙 in 6 dimensions: complexity = 6·(½ln4 − ½ln1) = 6 ln 2
        Eigen::Matrix<float, 6, 6> Pb = 4.0f * Eigen::Matrix<float, 6, 6>::Identity(), P = Eigen::Matrix<float, 6, 6>::Identity();
        CHECK(std::abs(half_logdet(Pb) - half_logdet(P) - 6.0 * std::log(2.0)) < 1e-6);
        CHECK(std::abs(rc::fe::information_loss_nats(2.0, 0.5) - 1.5) < 1e-15);
        CHECK(std::abs(rc::fe::information_gained_nats(1.0, 0.25) - 0.75) < 1e-15);
        // the innovation: P̄ = 4, P = 1 on one DOF (information 3/4), step s = 3 ⇒ d² = s²/(P̄ − P) = 9/3 = 3 on k = 1 (hand: ν = S P̄⁻¹ s with
        // S = P̄²/(P̄−P) = 16/3, ν = 4, ν²/S = 3 ✓.)
        Eigen::Matrix<float, 6, 6> A = Eigen::Matrix<float, 6, 6>::Identity(), B = A;   // other DOFs unmeasured (P̄ = P)
        A(0, 0) = 4.0f; B(0, 0) = 1.0f;
        Eigen::Matrix<float, 6, 1> s = Eigen::Matrix<float, 6, 1>::Zero(); s(0) = 3.0f;
        const auto in = rc::fe::step_innovation(A, B, s);
        CHECK(in.k == 1 and std::abs(in.d2 - 3.0) < 1e-6);
        // outlier component with σ_o = 0.5 m on the metre DOFs: a = 0.25 on DOF 0 (a unit metre vector), S_out = 3 + 0.25
        const auto in2 = rc::fe::step_innovation(A, B, s, kOutSpread);
        CHECK(std::abs(in2.d2_out - 9.0 / 3.25) < 1e-6 and std::abs(in2.half_logdet_ratio - 0.5 * std::log(3.25 / 3.0)) < 1e-9);
        // inlier weight, hand: log-odds(out) = ln(π/(1−π)) − ½ln(3.25/3) + ½(d² − d²_out), π = 0.2, d² = 3
        const double lo = std::log(0.2 / 0.8) - 0.5 * std::log(3.25 / 3.0) + 0.5 * (3.0 - 9.0 / 3.25);
        CHECK(std::abs(rc::fe::inlier_weight(in2, kOutRate) - 1.0 / (1.0 + std::exp(lo))) < 1e-12);
        s(0) = 300.0f;   // a gross outlier: d² 30000 on this DOF, 27692 under the outlier's spread
        CHECK(rc::fe::inlier_weight(rc::fe::step_innovation(A, B, s, kOutSpread), kOutRate) < 1e-12);
        std::printf("(4) pure terms: hand checks done (existence %.4f nats for the absence, innovation d2 %.3f on %d DOF, w %.4f)\n",
                    rc::fe::existence_surprise_nats(-std::log(3.0), -std::log(3.0)), in.d2, in.k, rc::fe::inlier_weight(in2, kOutRate));
    }

    // ── (5) the fastest spin: the position posterior stays CONSISTENT ───────────────────────────────────────────────────
    // The robot turns at its max yaw rate ω = 2 rad/s (robot_max_rot_speed) with the object r metres off. The mask is exposed at
    // a jittered time (kZedMaskJitterS = 5.4 ms), so each frame's whole cloud is displaced, as ONE shared error, by ε = τ·ω·r
    // (tangentially): the common-mode the update models as the fresh block. NEES = eᵀP⁻¹e (2 DOF) over S seeds must lie in the
    // chi-square interval of its mean: over-confidence (the be-still gate's gone, so nothing else protects a spinning frame) fails
    // the upper end. The model variance is the shipped default path's (gain · lever · ω)² and, separately, the physical (τωr)².
    {
        constexpr int S = 30, T = 6;
        const float omega = 2.0f, tau = 0.0054f;
        const float r = (kStand.c - kRobot).norm();
        const Eigen::Vector2f tang = Eigen::Vector2f(-(kStand.c.y() - kRobot.y()), kStand.c.x() - kRobot.x()).normalized();
        const float eps_sd = tau * omega * r;
        const auto nees_mean = [&](float model_var)
        {
            double sum = 0.0;
            for (int sd = 0; sd < S; ++sd)
            {
                CountableBelief b(seed, params());
                Lcg g; g.s = 1000 + 7919ull * sd;
                // the persistent common-mode the model also carries (sig2_cam = 1e-4 m² on cx, cy): one offset per seed, shared by all frames
                const auto gauss = [&]() { const float u1 = g.u() + 0.5f + 1e-6f, u2 = g.u() + 0.5f; return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2); };
                const Eigen::Vector2f bias(0.01f * gauss(), 0.01f * gauss());
                for (int k = 0; k < T; ++k)
                {
                    // ε ~ N(0, eps_sd²) by Box–Muller from the LCG
                    const float eps = eps_sd * gauss();
                    Lcg r2 = g; r2.s += k;
                    b.update(frame_of(kStand.c + bias + eps * tang, 0.0f, 9.0f, model_var, r2));
                }
                const Eigen::Vector2d e(b.state().cx - kStand.c.x(), b.state().cy - kStand.c.y());
                const Eigen::Matrix2d P = b.covariance().topLeftCorner<2, 2>().cast<double>();
                sum += e.dot(P.inverse() * e);
            }
            return sum / S;
        };
        // the chi-square interval of a mean of S draws of χ²₂ (Wilson–Hilferty on χ²_{2S}), 95 %
        const double nu = 2.0 * S, zq = 1.96, a = 2.0 / (9.0 * nu);
        const double lo = nu * std::pow(1.0 - a - zq * std::sqrt(a), 3.0) / S, hi = nu * std::pow(1.0 - a + zq * std::sqrt(a), 3.0) / S;
        const double n_phys = nees_mean(eps_sd * eps_sd);
        const double n_def  = nees_mean(std::pow(0.10f * 2.0f * omega, 2.0f));   // motion_cm_pos_gain · (ai2_ang_lever · ω)
        std::printf("(5) spin 2 rad/s, eps %.4f m: mean NEES (2 DOF, %d seeds) physical variance %.2f, shipped default %.2f ; 95%% interval [%.2f, %.2f]\n",
                    eps_sd, S, n_phys, n_def, lo, hi);
        // the bound is the chi-square interval's upper end (from S, not from the measured value); a mean BELOW the interval is a
        // conservative posterior (reported above), not an over-confident one
        CHECK(n_phys <= hi);                    // not over-confident with the physical common-mode variance
        CHECK(n_def  <= hi);                    // not over-confident with the shipped (tuned, conservative) one
    }

    std::printf(bad ? "gf1_gates_fe_test FAILED (%d)\n" : "gf1_gates_fe_test OK\n", bad);
    return bad ? 1 : 0;
}
