// engine_wall_report_test — WF1 round 4 (re-review 3, N2): what the ENGINE combines when the wall-attachment factor enters, against
// the true posterior by quadrature, in the first-update regime.
//
// The model (a toy with a wall latent, W = 1). θ = (cx, cy, H, w, h, yaw); the room is y < 0, the staged wall the line y = 0 from
// x = −1.5 to 1.5 (inward normal n = (0, −1)) in a 3 × 3 m room (P = 12 m, A = 9 m²). The back face's centre is p = (cx, cy + h/2)
// (point support, mid-wall: S = 1 exactly), so the gap is g = −(cy + h/2) at the channel's coordinate θ + B_w b, i.e.
// g = −(cy + h/2 + δ), δ the wall latent (σ_wall 2 cm, born on this update).
//   · the class prior (the first update's P̄): cy ~ N(m_cy, 0.30²), h ~ N(0.5, σ_h²), the other components N(·, 0.3²);
//   · the data: the FRONT face cy − h/2 measured at z_f with σ_f = 1 cm (a θ-only Gaussian channel: linear, so the rest is exactly
//     Gaussian);
//   · the factor: π/P·N(g; s̄, σ_s²) + (1 − πL/P)/A (wall_attachment.h).
// The true posterior along g is exactly N(g; G, V_true)·(a(g) + b), with G and V_true the rest's (prior ⊕ data ⊕ δ) mean and
// variance of g — computed here in double from the stated model, independently of the engine; every direction orthogonal to g is
// Gaussian and unaffected. Its local maxima g* (grid + bisection of d log p/dg) and its second moment about each, M₂ (quadrature,
// 80001 nodes), are the truth. The truth is not the model's prior (G is set by the data, the rest is conditioned on them).
// The engine runs ONE first update (camera measured with no points, so only the θ-only data channel, the prior and the wall
// channel inform), seeded at the rest's mean and, separately, at the attached stand-off, and reports θ̂, δ̂ and P. Checked:
//   (a) its gap ĝ = −(ĉy + ĥ/2 + δ̂) lies within the stop rule's bound of a true maximum g*;
//   (b) its variance along g, c P cᵀ (c on (cy, h, δ)), equals M₂ about that maximum.
// TOLERANCE, derived (not fitted). The factor's report is exact at a stationary point for a Gaussian rest (wall_attachment.h; test
// (7) of wall_attachment_factor_test to 1e-11) and the rest is exactly Gaussian here, so the error is the engine's stop and float:
//   · mode offset. The engine stops when the undamped proposal is < tol_sigma·σ_k on every θ component (σ_k ≤ √P̄_kk); along g that
//     proposal is the Newton step with the EM majoriser's curvature H_maj = 1/V_true + r/σ_s², while the distance to g* is the step
//     with the exact one H_ex = −d²log p/dg²|g* ≤ H_maj. So |ĝ − g*| ≤ tol_sigma·Σ_k|c_k|√P̄_kk·H_maj/H_ex, plus the float state's
//     half-ulp on cy and h (θ is stored in float);
//   · its effect on M₂: ≤ max|∂M₂/∂ĝ| over that interval (the factor's own M₂ at the interval's ends and middle, central
//     differences) × the offset bound;
//   · the solver's last-step term: the engine adds the last ACCEPTED step's outer product on θθ (round 6). It is not the model's
//     posterior and it is known exactly (last_gn_step), so it is taken off before the comparison (its size is printed);
//   · float: the model's information reaches the engine as float (each entry rounded once, relative ε_f); the variance's relative
//     error is then ≤ κ·√n·ε_f (first order, n = 3 coupled coordinates, κ the condition number of the posterior information on
//     (cy, h, δ)), and the report's λ itself rounded to float adds |λ|·M₂·ε_f.
// The test's solver sets tol_sigma = 1e-3 (and iters_max 100) so the bound is tight; the stop rule is the engine's own.
// Bite: round 3's composition — λ computed with P̄'s V_r and added to the same data-conditioned joint, 1/(1/V_true + λ(V_P̄)) —
// fails the same tolerance (re-review 3's ×5 / ×3.6).
// Grid: σ_s 2/5 cm, π 0.5/0.05, σ_h 3/10/25 cm (V_P̄/V_true from ≈1.7 to ≈70: the birth regime ~10–25 inside), rest gap mean
// 0–40 cm, two seeds. Run: ./engine_wall_report_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "toy_model.h"
#include "ai_belief/wall_attachment.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace at = rc::ai::attach;
using rc::ai::engine::WallAnchor;

constexpr double kL = 3.0, kP = 12.0, kA = 9.0, kSigF = 0.01, kSigWall = 0.02, kSigCy = 0.30, kHbar = 0.5;
constexpr double kTolSigma = 1e-3;   // tight, and above the float model's gradient resolution: at 1e-4, 7 of 96 first updates never
                                     // met the stop rule (float noise in J) and capped. At the production 0.1 the check also holds (0.20 of
                                     // the derived tolerance, measured 12-06): it is the bound that scales, not the agreement.

struct WallFrame : toy::ToyFrame
{
    double z_front = 0.0;          // the front face's measurement (cy − h/2)
};

struct WallToy : toy::ToyBox
{
    using Frame = WallFrame;
    static constexpr int kWallLatents = 1;
    at::AttachmentPrior pr;
    Eigen::Matrix<double, N, 1> class_mean = Eigen::Matrix<double, N, 1>::Zero();
    mutable bool report = false, has_cov = false;
    mutable Eigen::Matrix<double, N, N> wall_cov = Eigen::Matrix<double, N, N>::Zero();

    rc::ai::engine::SolverConfig solver() const { rc::ai::engine::SolverConfig c; c.tol_sigma = kTolSigma; c.iters_max = 100; return c; }
    WallAnchor wall_anchor(const Frame&) const
    {
        WallAnchor a; a.ok = true; a.keyed = true; a.room = 1; a.edge = 0;
        a.p = {0.0, 0.0}; a.n = {0.0, -1.0}; a.sigma_m = kSigWall; a.length_m = kL;
        return a;
    }
    void set_report_curvature(bool on) const { report = on; if (not on) has_cov = false; }
    void set_wall_channel_cov(const Eigen::Matrix<double, N, N>& S) const { wall_cov = S; has_cov = true; }
    static Eigen::RowVectorXd gap_row() { Eigen::RowVectorXd c = Eigen::RowVectorXd::Zero(N); c(1) = -1.0; c(4) = -0.5; return c; }
    at::Message msg(const State& s) const
    {
        at::WallSegment w; w.a = {-0.5 * kL, 0.0}; w.b = {0.5 * kL, 0.0}; w.n = {0.0, -1.0}; w.offset_in_state = true;
        const at::RoomExtent room{kA, kP};
        at::ObjectBack ob;
        ob.p = {double(s.cx), double(s.cy) + 0.5 * double(s.h)};
        ob.J = Eigen::MatrixXd::Zero(2, N); ob.J(0, 0) = 1.0; ob.J(1, 1) = 1.0; ob.J(1, 4) = 0.5;
        if (report and has_cov) { const Eigen::RowVectorXd c = gap_row(); ob.var_gap_rest = (c * wall_cov * c.transpose())(0, 0); }
        return at::message(w, room, pr, ob);
    }
    void accumulate_wall_prior(const State& s, const Frame&, MatN& I, VecN& b, double* E) const
    {
        const at::Message m = msg(s);
        I.noalias() += (report ? m.hess_report : m.hess).cast<float>();
        b.noalias() += (-m.grad).cast<float>();
        if (E) *E += m.energy;
    }
    // the data: the front face cy − h/2 at z_front, σ_f (θ-only, linear)
    void accumulate_extra(const State& s, const Frame& f, MatN& I, VecN& b, double* E) const
    {
        VecN a = VecN::Zero(); a(1) = 1.0f; a(4) = -0.5f;
        const double r = f.z_front - (double(s.cy) - 0.5 * double(s.h));
        const float w = float(1.0 / (kSigF * kSigF));
        I.noalias() += w * (a * a.transpose());
        b.noalias() += (w * float(r)) * a;
        if (E) *E += 0.5 * r * r / (kSigF * kSigF);
    }
    Eigen::Matrix<double, N, 1> class_prior_mean(const State&, const Frame&) const { return class_mean; }
};
constexpr int N = WallToy::N;
using Engine = rc::ai::engine::PersistentEngine<WallToy>;

static rc::ai::engine::FrameLatents<N> latents()
{
    rc::ai::engine::FrameLatents<N> fl;
    fl.rho_cam.fill(1.0f); fl.sig2_cam.fill(1e-6f); fl.fresh_c.fill(1e-8f);
    fl.rho_chain = 1.0f;
    fl.sigma_pose = Eigen::Vector3d(1e-8, 1e-8, 1e-8).asDiagonal();
    fl.camera_measured = true;                                   // no points: the camera channel carries nothing
    return fl;
}

int main()
{
    std::printf("engine_wall_report_test\n");
    const double eps_f = double(std::numeric_limits<float>::epsilon());
    double worst_dlast = 0.0, worst_rel = 0.0, worst_rel_over_tol = 0.0, worst_old = 0.0, best_old = 1e300, k_min = 1e300, k_max = 0.0;
    int n_old_fail = 0, n_runs = 0, n_conv = 0, n_bimodal = 0, n_attached_mode = 0;
    for (const double ss : {0.02, 0.05})
        for (const double pi_c : {0.5, 0.05})
            for (const double sh : {0.03, 0.10, 0.25})
                for (const double G : {0.0, 0.1, 0.2, 0.4})
                {
                    const double sbar = 0.03;
                    // the data put the rest's gap mean at G: front z_f with cy + h/2 = z_f + h ⇒ g = −(z_f + h̄) = G
                    const double z_f = -(G + kHbar), m_cy = z_f + 0.5 * kHbar;
                    // ── the rest (prior ⊕ data ⊕ δ) on (cy, h, δ), in double, from the stated model ──
                    Eigen::Matrix3d Lam = Eigen::Matrix3d::Zero(); Eigen::Vector3d eta = Eigen::Vector3d::Zero();
                    Lam(0, 0) += 1.0 / (kSigCy * kSigCy); eta(0) += m_cy / (kSigCy * kSigCy);
                    Lam(1, 1) += 1.0 / (sh * sh);         eta(1) += kHbar / (sh * sh);
                    Lam(2, 2) += 1.0 / (kSigWall * kSigWall);
                    const Eigen::Vector3d af(1.0, -0.5, 0.0);
                    Lam += af * af.transpose() / (kSigF * kSigF); eta += af * z_f / (kSigF * kSigF);
                    const Eigen::Matrix3d Sr = Lam.inverse();
                    const Eigen::Vector3d mr = Sr * eta;
                    const Eigen::Vector3d c3(-1.0, -0.5, -1.0);
                    const double Vt = c3.dot(Sr * c3), Gm = c3.dot(mr);
                    // P̄'s variance of the channel coordinate (round 3's V_r): the class prior and δ, no data
                    const double Vp = kSigCy * kSigCy + 0.25 * sh * sh + kSigWall * kSigWall;
                    k_min = std::min(k_min, Vp / Vt); k_max = std::max(k_max, Vp / Vt);
                    // ── the truth along g ──
                    const double v = ss * ss, a_c = pi_c / kP, b_c = (1.0 - pi_c * kL / kP) / kA;
                    const auto aden = [&](double g) { return a_c * std::exp(-0.5 * (g - sbar) * (g - sbar) / v) / std::sqrt(2.0 * M_PI * v); };
                    const auto dlogp = [&](double g) { const double a = aden(g); return -(g - Gm) / Vt - (a / (a + b_c)) * (g - sbar) / v; };
                    const auto d2logp = [&](double g)
                    {
                        const double a = aden(g), r = a / (a + b_c), u = (g - sbar) / v;
                        return -1.0 / Vt - r / v + r * (1.0 - r) * u * u;
                    };
                    const double sr = std::sqrt(Vt);
                    const double lo = std::min(Gm - 12.0 * sr, sbar - 12.0 * ss), hi = std::max(Gm + 12.0 * sr, sbar + 12.0 * ss);
                    constexpr int kN = 80000;
                    const double hq = (hi - lo) / kN;
                    std::vector<double> lp(kN + 1);
                    double z = 0.0;
                    for (int i = 0; i <= kN; ++i)
                    {
                        const double g = lo + hq * i;
                        lp[std::size_t(i)] = std::exp(-0.5 * (g - Gm) * (g - Gm) / Vt) * (aden(g) + b_c);
                        z += lp[std::size_t(i)];
                    }
                    const double lpmax = *std::max_element(lp.begin(), lp.end());
                    std::vector<double> modes;
                    for (int i = 1; i < kN; ++i)
                    {
                        if (not (lp[std::size_t(i)] >= lp[std::size_t(i - 1)] and lp[std::size_t(i)] > lp[std::size_t(i + 1)])) continue;
                        if (lp[std::size_t(i)] < 1e-12 * lpmax) continue;
                        double a = lo + hq * (i - 1), b = lo + hq * (i + 1);
                        for (int it = 0; it < 200 and b - a > 1e-13; ++it) { const double cc = 0.5 * (a + b); (dlogp(cc) > 0.0 ? a : b) = cc; }
                        modes.push_back(0.5 * (a + b));
                    }
                    n_bimodal += modes.size() > 1;
                    const auto M2_about = [&](double gh)
                    {
                        double m2 = 0.0;
                        for (int i = 0; i <= kN; ++i) { const double g = lo + hq * i; m2 += lp[std::size_t(i)] * (g - gh) * (g - gh); }
                        return m2 / z;
                    };
                    // the factor's report (M₂ and λ) at evaluation point gh for a rest variance Vr, in double (S = 1 mid-wall)
                    const at::AttachmentPrior prc{pi_c, sbar, ss};
                    const auto M2_rep = [&](double gh, double Vr)
                    {
                        at::WallSegment w; w.a = {-0.5 * kL, 0.0}; w.b = {0.5 * kL, 0.0}; w.n = {0.0, -1.0};
                        at::ObjectBack ob; ob.p = {0.0, -gh}; ob.J = Eigen::MatrixXd::Identity(2, 2); ob.var_gap_rest = Vr;
                        const at::Message m = at::message(w, at::RoomExtent{kA, kP}, prc, ob);
                        return std::pair{m.var_post_gap, 1.0 / m.var_post_gap - 1.0 / Vr};
                    };
                    for (const int seed_kind : {0, 1})
                    {
                        const double g_seed = seed_kind == 0 ? Gm : sbar;
                        WallToy m;
                        m.pr = {pi_c, sbar, ss};
                        m.class_mean << 0.0, m_cy, 0.8, 0.4, kHbar, 0.0;
                        m.prior_mean << 0.f, 0.f, 0.8f, 0.4f, float(kHbar), 0.f;
                        m.prior_diag << float(kSigCy * kSigCy), float(kSigCy * kSigCy), 0.09f, 0.09f, float(sh * sh), 0.09f;
                        m.Sigma = m.prior_diag.asDiagonal();
                        // the seed: the front on the data, the gap at g_seed (h from the two)
                        const double h0 = std::max(0.05, -g_seed - z_f);   // cy + h/2 = −g, cy − h/2 = z_f
                        m.s = toy::ToyState{0.0f, float(z_f + 0.5 * h0), 0.8f, 0.4f, float(h0), 0.0f};
                        WallFrame f; f.z_front = z_f;
                        Engine e;
                        e.update(m, f, latents());
                        ++n_runs;
                        if (not e.last_gn_converged()) { std::printf("  not converged (gn %d): ss %.2f pi %.2f sh %.2f G %.1f seed %d\n", e.last_gn_iters(), ss, pi_c, sh, G, seed_kind); continue; }
                        ++n_conv;
                        CHECK(e.last_wall_entered());
                        const double dl = e.latent_mean()(Engine::kWall);
                        const double ghat = -(double(m.state().cy) + 0.5 * double(m.state().h) + dl);
                        Eigen::VectorXd cx = Eigen::VectorXd::Zero(N + Engine::K);
                        cx(1) = -1.0; cx(4) = -0.5; cx(N + Engine::kWall) = -1.0;
                        // the engine's reported P carries, on θθ, the solver's last ACCEPTED step's outer product (round 6; on a stop
                        // whose undamped proposal is not applied that is the previous damped step, not bounded by the stop rule): the
                        // model's posterior is P without it, and that term is exact, so it is taken off
                        const double cd = cx.head<N>().dot(e.last_gn_step());
                        const double Veng = cx.dot(e.P() * cx) - cd * cd;
                        worst_dlast = std::max(worst_dlast, cd * cd / std::max(1e-300, cx.dot(e.P() * cx)));
                        // the nearest true maximum
                        double gs = modes.front();
                        for (const double gm : modes) if (std::abs(gm - ghat) < std::abs(gs - ghat)) gs = gm;
                        n_attached_mode += std::abs(gs - sbar) < std::abs(gs - Gm);
                        const double M2t = M2_about(gs);
                        // ── the derived tolerance ──
                        const double a = aden(gs), r = a / (a + b_c);
                        const double H_maj = 1.0 / Vt + r / v, H_ex = -d2logp(gs);
                        const double sum_cs = kSigCy + 0.5 * sh + kSigWall;          // Σ|c_k|√P̄_kk on (cy, h, δ)
                        const double half_ulp = 0.5 * (std::nextafter(std::abs(float(m.state().cy)), 1e30f) - std::abs(float(m.state().cy)))
                                              + 0.25 * (std::nextafter(std::abs(float(m.state().h)), 1e30f) - std::abs(float(m.state().h)));
                        const double off = kTolSigma * sum_cs * H_maj / H_ex + half_ulp;
                        const double hd = 1e-6 * std::sqrt(M2t);
                        double dM2 = 0.0;
                        for (const double gq : {gs - off, gs, gs + off})
                            dM2 = std::max(dM2, std::abs(M2_rep(gq + hd, Vt).first - M2_rep(gq - hd, Vt).first) / (2.0 * hd));
                        const double lam = M2_rep(gs, Vt).second;
                        Eigen::Matrix3d Lpost = Lam + lam * c3 * c3.transpose();
                        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Lpost);
                        const double kappa = es.eigenvalues().cwiseAbs().maxCoeff() / es.eigenvalues().cwiseAbs().minCoeff();
                        const double tol = dM2 * off
                                         + (kappa * std::sqrt(3.0) + std::abs(lam) * M2t) * eps_f * M2t;
                        const double err = std::abs(Veng - M2t);
                        CHECK(std::abs(ghat - gs) <= off);
                        CHECK(err <= tol);
                        worst_rel = std::max(worst_rel, err / M2t);
                        worst_rel_over_tol = std::max(worst_rel_over_tol, err / tol);
                        if (std::abs(ghat - gs) > off or err > tol)
                            std::printf("  case ss %.2f pi %.2f sh %.2f G %.1f seed %d: ghat %.6f g* %.6f (off bound %.2e) V_eng %.6g M2 %.6g err %.2e tol %.2e\n",
                                        ss, pi_c, sh, G, seed_kind, ghat, gs, off, Veng, M2t, err, tol);
                        // round 3's composition at the same point: λ from P̄'s V_r, added to the data-conditioned joint
                        const double lam_old = M2_rep(gs, Vp).second;
                        const double Vold = 1.0 / (1.0 / Vt + lam_old);
                        worst_old = std::max(worst_old, M2t / Vold);
                        n_old_fail += std::abs(Vold - M2t) > tol;
                        best_old = std::min(best_old, M2t / Vold);
                    }
                }
    std::printf("  %d runs, %d converged, %d bimodal cases, %d runs at the attached mode; V_Pbar/V_rest %.1f .. %.1f\n", n_runs, n_conv,
                n_bimodal, n_attached_mode, k_min, k_max);
    std::printf("  the solver's last-step term (taken off): at most %.2e of the reported variance along the gap\n", worst_dlast);
    std::printf("  engine variance along the gap vs quadrature M2 about the mode: worst |rel err| %.2e, worst err/derived tol %.3f\n",
                worst_rel, worst_rel_over_tol);
    std::printf("  round 3's composition (V_r = P-bar's) at the same modes: NEES ratio M2_true/reported %.3f .. %.3f, outside the derived tolerance in %d of %d runs\n",
                best_old, worst_old, n_old_fail, n_conv);
    CHECK(n_conv == n_runs);
    CHECK(n_bimodal > 0);
    CHECK(n_attached_mode > 0);
    CHECK(n_old_fail > 0);             // bite: round 3's composition fails the same derived tolerance
    std::printf(bad ? "engine_wall_report_test: %d FAILED\n" : "engine_wall_report_test: OK\n", bad);
    return bad != 0;
}
