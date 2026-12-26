// engine_considered_dofs_test — DOFs the model only CONSIDERS (its considered_dofs() hook): the Schmidt-Kalman update. A considered
// DOF keeps its predicted mean and variance whatever the data say; every other DOF takes its optimal update, so its σ still contains
// the considered DOF's uncertainty through the cross covariance. (Pinning the DOF, i.e. zeroing its Jacobian, would treat its mean as
// exactly known: test (2) separates the two.)
//
//   (1) One face at x_f measured with variance R, w considered, prior cx ~ N(c0, Pc), w ~ N(w0, Pw). H = [1, −1/2] on (cx, w):
//       S = Pc + Pw/4 + R; cx = c0 + Pc/S·(x_f − c0 + w0/2); Var cx = Pc − Pc²/S; Cov(cx, w) = Pc·Pw/(2S); w, Pw unchanged.
//   (2) The σ of cx is far above √R (the pinned answer) and cx − w/2 is known to about √R.
//   (3) 200 repeats of the same face: w and its σ do not move; cx moves by < tol_sigma·σ and σ_cx never falls below the floor √(Pc − Pc²/(Pc + Pw/4)).
//   (4) The hook returning all false is bit-identical to a model without it.
//   (5) P stays symmetric positive semi-definite.
// Tolerance on a single σ: toy::sigma_tol_single() (the stop rule); on a mean: tol_sigma·σ. Run: ./engine_considered_dofs_test
#include <array>
#include <cmath>
#include <cstdio>

#include "toy_model.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace {

constexpr double kR = 0.01 * 0.01, kPc = 0.30 * 0.30, kPw = 0.35 * 0.35, kC0 = 0.0, kW0 = 1.95;
constexpr double kFace = -0.70;   // the measured −x face; the prior puts it at −0.975

// The LiDAR channel reads the −x face: r = cx − w/2 − x_f.
struct FaceToy : toy::ToyBox
{
    bool accumulate_lidar_override(const State& s, const Frame&, MatN* Id, VecN* bd, double* E) const
    {
        VecN J = VecN::Zero(); J(0) = 1.0f; J(3) = -0.5f;
        const double r = double(s.cx) - 0.5 * double(s.w) - kFace, lam = 1.0 / kR;
        if (Id) *Id += float(lam) * J * J.transpose();
        if (bd) *bd += float(-lam * r) * J;
        if (E)  *E += 0.5 * lam * r * r;
        return true;
    }
};
struct HeldToy : FaceToy
{
    bool on = true;
    std::array<bool, 6> considered_dofs() const { return {false, false, false, on, false, false}; }
};

template <class M> M make()
{
    M m;
    m.s = toy::ToyState{float(kC0), 0.f, 1.f, float(kW0), 1.f, 0.f};
    m.prior_mean << 0.f, 0.f, 1.f, float(kW0), 1.f, 0.f;
    m.prior_diag << float(kPc), 0.09f, 0.01f, float(kPw), 0.01f, 0.01f;
    m.Sigma = m.prior_diag.asDiagonal();
    return m;
}
rc::ai::engine::FrameLatents<6> latents()
{   // no shared error at all: the analytic case has only R
    rc::ai::engine::FrameLatents<6> fl;
    fl.sig2_cam.fill(0.0f); fl.sig2_L.fill(0.0f);
    fl.rho_cam.fill(1.0f); fl.rho_L.fill(1.0f); fl.rho_chain = 1.0f;
    fl.camera_measured = false; fl.lidar_measured = true;
    return fl;
}
bool psd(const Eigen::MatrixXd& P)
{
    const double asym = (P - P.transpose()).cwiseAbs().maxCoeff();
    const double lo = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(P).eigenvalues().minCoeff();
    return asym < 1e-9 and lo > -1e-9;
}

}  // namespace

int main()
{
    const double S = kPc + 0.25 * kPw + kR;
    const double cx = kC0 + kPc / S * (kFace - kC0 + 0.5 * kW0), var = kPc - kPc * kPc / S, cov = kPc * kPw / (2.0 * S);
    {
        HeldToy m = make<HeldToy>();
        rc::ai::engine::PersistentEngine<HeldToy> e;
        e.ensure_joint(m.covariance());
        e.update(m, {}, latents());
        const auto P = e.P();
        std::printf("(1) cx %.4f (%.4f)  sd %.4f (%.4f)  cov %.5f (%.5f)  w %.4f sd %.4f\n", m.s.cx, cx, std::sqrt(P(0, 0)), std::sqrt(var),
                    P(0, 3), cov, m.s.w, std::sqrt(P(3, 3)));
        CHECK(std::abs(m.s.cx - cx) <= 0.1 * std::sqrt(var));
        CHECK(std::abs(std::sqrt(P(0, 0)) / std::sqrt(var) - 1.0) <= toy::sigma_tol_single());
        CHECK(std::abs(P(0, 3) / cov - 1.0) <= 2.0 * toy::sigma_tol_single());
        CHECK(std::abs(m.s.w - kW0) < 1e-6);
        CHECK(std::abs(P(3, 3) / kPw - 1.0) < 1e-6);
        CHECK(std::abs(m.covariance()(3, 3) / kPw - 1.0) < 1e-5);   // the model's own Σ too
        CHECK(psd(P));
        const double face_sd = std::sqrt(P(0, 0) - P(0, 3) + 0.25 * P(3, 3));
        std::printf("(2) sd cx %.4f vs √R %.4f; sd of the face cx − w/2: %.4f\n", std::sqrt(P(0, 0)), std::sqrt(kR), face_sd);
        CHECK(std::sqrt(P(0, 0)) > 10.0 * std::sqrt(kR));
        const float cx1 = m.s.cx;
        for (int k = 0; k < 200; ++k) e.update(m, {}, latents());
        const auto P2 = e.P();
        const double floor_sd = std::sqrt(kPc - kPc * kPc / (kPc + 0.25 * kPw));
        std::printf("(3) after 200 repeats: cx %.4f sd %.4f (floor %.4f), w %.4f sd %.4f\n", m.s.cx, std::sqrt(P2(0, 0)), floor_sd, m.s.w, std::sqrt(P2(3, 3)));
        CHECK(std::abs(m.s.w - kW0) < 1e-6 and std::abs(P2(3, 3) / kPw - 1.0) < 1e-6);
        CHECK(std::abs(m.s.cx - cx1) <= 0.1 * std::sqrt(var));
        CHECK(psd(P2));
        CHECK(std::sqrt(P2(0, 0)) >= floor_sd * (1.0 - toy::sigma_tol_single()));
    }
    {
        FaceToy a = make<FaceToy>(); HeldToy b = make<HeldToy>(); b.on = false;
        rc::ai::engine::PersistentEngine<FaceToy> ea; rc::ai::engine::PersistentEngine<HeldToy> eb;
        ea.ensure_joint(a.covariance()); eb.ensure_joint(b.covariance());
        for (int k = 0; k < 5; ++k) { ea.update(a, {}, latents()); eb.update(b, {}, latents()); }
        CHECK(a.s.vec() == b.s.vec() and ea.P() == eb.P());
        CHECK(std::abs(a.s.w - kW0) > 0.05);   // the control: without the hook the face does move w
    }
    std::printf("engine_considered_dofs_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
