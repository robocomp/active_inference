// interpenetration_test — NI1: the penetration of two unions of upright boxes (countable_interpenetration.h) and, since ruling R12
// (NI1 v2), the PUBLISHED pose as the estimate projection of the data-only belief (rc::interp::project, CountableBelief::
// project_published). Every bound is exact geometry, a derived inequality, or the solver's own stated resolution.
// Run: ./interpenetration_test MANIFEST_DIR
//
// NI_RED_OLD: compiles the SAME tests against the pre-R12 code (the term inside the GN recursion, the published pose = the recursive
// mean, the neighbour's error profiled with its published std) — the red side of every behaviour test below. Not built by CMake.
#include <clocale>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include "countable_interpenetration.h"
#include "concept_manifest/shape_parts.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <Eigen/Eigenvalues>
#include <vector>
#include "countable_belief.h"
#include "countable_data_solid.h"   // NI1 v3 R16: the recursion's view of a neighbour
#ifndef NI_RED_V2
#include "countable_solid_write.h"   // NI1 v3 (R15): the agent's solid-write gate
#endif
#include <chrono>
#include "countable_belief_params.h"
#include "countable_config.h"
#include <genericworker.h>   // the test stub: the real ConfigLoader (manifest_stub/)
#include "beam_fixture.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using namespace rc::interp;
using Th = Eigen::Matrix<double, 6, 1>;
using M6 = Eigen::Matrix<double, 6, 6>;
namespace parts = rc::ai::parts;
namespace mf = rc::manifest;

static Th theta(double cx, double cy, double H, double w, double h, double yaw) { Th t; t << cx, cy, H, w, h, yaw; return t; }

// A one-box class (solid = "parts", one row filling the body band).
static std::vector<mf::ShapePart> one_box_rows() { return {{"box", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f}}; }
static parts::Table one_box(const std::vector<mf::ShapePart>& rows) { parts::Table T; T.parts = rows; T.solid_is_parts = true; return T; }

// ── The projection under test, and the old code's equivalent (NI_RED_OLD) ────────────────────────────────────────────────────────
// A neighbour as published: pose, std (the published one: NOT read by the projection — R12 holds the neighbour fixed), solid, base.
struct Nb { Th th; Th sd = Th::Zero(); parts::Table T; ZBase base = ZBase(0.0); };
#ifdef NI_RED_OLD
struct Projection { Th theta = Th::Zero(); double E = 0, E_ni = 0, p_hat = 0, p_pub = 0; int pen_pairs = 0, starts = 0; bool ok = true; };
namespace rc::interp::detail { inline constexpr double kLmTol = 1e-10; }   // the solver resolution the tolerances quote
#endif

static double max_pen(const Th& th, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs)
{
    double p = 0.0;
    for (const auto& nb : nbs)
        for (const auto& b : solid_of(nb.th, nb.T, nb.base.at(nb.th(2))))
            for (const auto& a : solid_of(th, own, z0.at(th(2)))) p = std::max(p, penetration(a, b));
    return p;
}
// Every pair's depth (the projection's residuals / σ_s).
static std::vector<double> all_p(const Th& th, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs)
{
    std::vector<double> out;
    for (const auto& nb : nbs)
        for (const auto& b : solid_of(nb.th, nb.T, nb.base.at(nb.th(2))))
            for (const auto& a : solid_of(th, own, z0.at(th(2)))) out.push_back(penetration(a, b));
    return out;
}
// F_o(θ) = ½|θ − θ̂|²_{P⁻¹} + Σ ½p²/σ_s², written here independently of the header's solver.
static double F_o(const Th& th, const Th& th_hat, const M6& P, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs, double sig)
{
    Th d = th - th_hat;
    d(5) = std::remainder(d(5), 2.0 * std::numbers::pi);
    double e = 0.5 * d.dot(P.ldlt().solve(d));
    for (const double p : all_p(th, own, z0, nbs)) e += 0.5 * p * p / (sig * sig);
    return e;
}

static Projection proj(const Th& th, const M6& P, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs, double sig)
{
#ifdef NI_RED_OLD
    // the old code published the recursive mean; its NI energy was the in-recursion profile term with the neighbour's published std
    Projection o;
    o.theta = th;
    for (const auto& nb : nbs) o.E += interpenetration_term(th, own, z0, nb.th, nb.sd, nb.T, nb.base, sig).E;
    o.E_ni = o.E;
    o.p_hat = o.p_pub = max_pen(th, own, z0, nbs);
    (void)P;
    return o;
#else
    std::vector<FixedNeighbour> f;
    for (const auto& nb : nbs) f.push_back(fixed_neighbour(nb.th, nb.T, nb.base));
    return project(th, P, own, z0, f, sig);
#endif
}

// The FD gradient of one pair's depth over θ's first k DOF (the depth is piecewise linear in the five non-yaw DOF: exact on a piece up
// to rounding).
static Th grad_p(const Th& th, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs, std::size_t pair, int k = 5)
{
    Th g = Th::Zero();
    for (int j = 0; j < k; ++j)
    {
        Th u = th, d = th; u(j) += 1e-6; d(j) -= 1e-6;
        g(j) = (all_p(u, own, z0, nbs)[pair] - all_p(d, own, z0, nbs)[pair]) / 2e-6;
    }
    return g;
}
static std::size_t argmax_pair(const Th& th, const parts::Table& own, ZBase z0, const std::vector<Nb>& nbs)
{
    const auto p = all_p(th, own, z0, nbs);
    return std::size_t(std::distance(p.begin(), std::ranges::max_element(p)));
}
// The FD-rounding tolerance of the solver in Mahalanobis units (σ): the stop length kLmTol, plus the Jacobian's central-difference
// rounding |δ∂p| ≤ 2ε·c/(2·kStep) (c the scene's coordinate scale: a depth at |x| ≈ c is rounded by ε·c) carried to the step
// through λ = p/σ_s² ≤ p̂/σ_s² and C^{½}, C the covariance of the five DOF the solver moves given the held yaw (R14):
// |δΔ|_{C⁻¹} ≤ √(5·λ_max(C))·|δ∂p|·p̂/σ_s² per residual. Conservative, derived; no measured number. (The float the graph stores
// is a separate term, q in test (d).)
static double solver_tol_M(const M6& P, double p_hat, double sig, int n_res, double c = 1.0)
{
    const Eigen::Matrix<double, 5, 5> C = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
    const double lmax = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(C).eigenvalues().maxCoeff();
    const double dgrad = std::numeric_limits<double>::epsilon() * std::max(1.0, c) / 1e-6;
    return detail::kLmTol + std::sqrt(5.0 * lmax) * dgrad * p_hat / (sig * sig) * double(n_res);
}
static double mahal(const Th& d, const M6& P) { return std::sqrt(d.dot(P.ldlt().solve(d))); }
#ifndef NI_RED_OLD
// ── NI1 v3 (R14–R15): the joint problem, solved here independently of the header's solver ─────────────────────────────────────────
// n objects, each (x̂, P, solid table, base); every pair of different objects tested (the scenes' classes are all distinct). The yaws
// are held at the data-only values (R14), so the unknowns are the 5n translation/size DOF with each prior the Gaussian of the five
// given the yaw at its mean: precision (P⁻¹)₅ₓ₅. F_joint = Σ_o ½|x_o − x̂_o|² + Σ_pairs ½p²/σ_s².
struct Obj { Th hat; M6 P; parts::Table T; ZBase base = ZBase(0.0); };
static void joint_pairs(const std::vector<Th>& x, const std::vector<Obj>& o, std::vector<double>& p)
{
    p.clear();
    for (std::size_t i = 0; i < o.size(); ++i)
        for (std::size_t j = i + 1; j < o.size(); ++j)
            for (const auto& a : solid_of(x[i], o[i].T, o[i].base.at(x[i](2))))
                for (const auto& b : solid_of(x[j], o[j].T, o[j].base.at(x[j](2)))) p.push_back(penetration(a, b));
}
static double joint_F(const std::vector<Th>& x, const std::vector<Obj>& o, double sig)
{
    double e = 0.0;
    for (std::size_t i = 0; i < o.size(); ++i)
    {
        Th d = x[i] - o[i].hat;
        d(5) = std::remainder(d(5), 2.0 * std::numbers::pi);
        e += 0.5 * d.dot(o[i].P.ldlt().solve(d));
    }
    std::vector<double> p;
    joint_pairs(x, o, p);
    for (const double v : p) e += 0.5 * v * v / (sig * sig);
    return e;
}
// Levenberg–Marquardt on the 5n DOF from x (central-difference Jacobian; the depth is piecewise linear in them), to the step resolution.
static double joint_lm(std::vector<Th>& x, const std::vector<Obj>& o, double sig)
{
    const int n = int(o.size()), D = 5 * n;
    Eigen::MatrixXd Pi = Eigen::MatrixXd::Zero(D, D);
    for (int i = 0; i < n; ++i) Pi.block(5 * i, 5 * i, 5, 5) = o[std::size_t(i)].P.inverse().topLeftCorner<5, 5>();
    double f = joint_F(x, o, sig), lam = 1e-3;
    std::vector<double> p0, pu, pd;
    for (int it = 0; it < 2000; ++it)
    {
        joint_pairs(x, o, p0);
        const auto m = Eigen::Index(p0.size());
        Eigen::MatrixXd J(m, D);
        for (int k = 0; k < D; ++k)
        {
            auto u = x, dn = x;
            u[std::size_t(k / 5)](k % 5) += 1e-6; dn[std::size_t(k / 5)](k % 5) -= 1e-6;
            joint_pairs(u, o, pu); joint_pairs(dn, o, pd);
            for (Eigen::Index r = 0; r < m; ++r) J(r, k) = (pu[std::size_t(r)] - pd[std::size_t(r)]) / 2e-6;
        }
        Eigen::VectorXd d(D), pv(m);
        for (int i = 0; i < n; ++i) d.segment(5 * i, 5) = (x[std::size_t(i)] - o[std::size_t(i)].hat).head<5>();
        for (Eigen::Index r = 0; r < m; ++r) pv(r) = p0[std::size_t(r)];
        const Eigen::MatrixXd A = Pi + J.transpose() * J / (sig * sig);
        const Eigen::VectorXd g = Pi * d + J.transpose() * pv / (sig * sig);
        bool acc = false;
        Eigen::VectorXd st;
        while (lam < 1e20)
        {
            Eigen::MatrixXd M = A;
            M.diagonal() += lam * A.diagonal();
            st = M.ldlt().solve(-g);
            auto xn = x;
            for (int k = 0; k < D; ++k) xn[std::size_t(k / 5)](k % 5) += st(k);
            const double fn = joint_F(xn, o, sig);
            if (std::isfinite(fn) and fn < f) { x = xn; f = fn; lam = std::max(1e-12, lam / 3.0); acc = true; break; }
            lam *= 2.0;
        }
        if (not acc or std::sqrt(st.dot(Pi * st)) < detail::kLmTol) break;
    }
    return f;
}
// One agent's block: the projection of its data-only belief against the others' published solids, held fixed (the header's project()).
static Th block_solve(std::size_t i, const std::vector<Th>& pub, const std::vector<Obj>& o, double sig)
{
    std::vector<FixedNeighbour> f;
    for (std::size_t j = 0; j < o.size(); ++j)
        if (j != i) f.push_back(fixed_neighbour(pub[j], o[j].T, o[j].base));
    return project(o[i].hat, o[i].P, o[i].T, o[i].base, f, sig).theta;
}
// The largest Mahalanobis length over the objects (each in its own conditional metric: the yaw is not a coordinate).
static double max_mahal5(const std::vector<Th>& a, const std::vector<Th>& b, const std::vector<Obj>& o)
{
    double m = 0.0;
    for (std::size_t i = 0; i < o.size(); ++i)
    {
        const Eigen::Matrix<double, 5, 1> d = (a[i] - b[i]).head<5>();
        m = std::max(m, std::sqrt(d.dot(Eigen::Matrix<double, 5, 5>(o[i].P.inverse().topLeftCorner<5, 5>()) * d)));
    }
    return m;
}
// The gate's resolution while the projection is active, as step_write_model sets it: R18 (1 − ρ)·3 mm from the projection's
// contraction bound; the red builds' headers carry R17's solver resolution (4232d623) or nothing (a1057c62: its gate took none).
template <class Pr> static float active_eps_of(const Pr& pr)
{
    if constexpr (requires { pr.rho_bound; }) return float(1.0 - pr.rho_bound) * 0.003f;
    else if constexpr (requires { pr.resolution_m; }) return float(pr.resolution_m);
    else return 0.0f;
}
// M4: ensure_instance's seed from the instance's own data solid (rc::seed_from_data_solid); false when the build has none (the red
// build at 5201471f), so the same test compiles there and fails.
template <class S, class D> static bool seed_from_ds(S& s, float& base, bool rests_on, const D& ds)
{
    if constexpr (requires { seed_from_data_solid(s, base, rests_on, ds); })   // unqualified: found by ADL on rc::CountableState
    {
        seed_from_data_solid(s, base, rests_on, ds);
        return true;
    }
    else return false;
}
// The joint MAP: the better of LM from the data-only means and from `x0` (the agents' fixed point).
static std::vector<Th> joint_map(const std::vector<Obj>& o, const std::vector<Th>& x0, double sig, double* F = nullptr)
{
    std::vector<Th> a, b = x0;
    for (const auto& ob : o) a.push_back(ob.hat);
    const double fa = joint_lm(a, o, sig), fb = joint_lm(b, o, sig);
    if (F) *F = std::min(fa, fb);
    return fa < fb ? a : b;
}
#endif

// ── NI1 task 3 → v2: the projection on the persistent belief (spec tests 1–5, persistent path) ──────────────────────────────────
// Each class's belief is built EXACTLY as the agent builds it: its own config through rc::load_countable_config (the class folder
// as cwd, under es_ES) and rc::countable_belief_params (UB1). The neighbour is a ForeignBox as CountableFitter::refresh_neighbours
// stages it: published pose, std, and its class's solid table (load_neighbour_solid). Every scene is a TRUE solid (solid_of at the
// truth θ): the camera points are its faces turned toward the camera on a 3 cm grid.
namespace ni3
{
namespace beam = rc::ai::beam;
using rc::CountableBelief;
using rc::CountableBeliefParams;
using rc::CountableBeliefState;
using rc::CountableFrame;

inline CountableBeliefParams class_params(const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (cls + "_concept"));
    ConfigLoader cl;
    cl.load(rel);
    const rc::CountableConfig c = rc::load_countable_config(cl);
    return rc::countable_belief_params(c, false, rc::test::test_beam_config());
}

inline Th theta_of(const CountableBeliefState& s) { return theta(s.cx, s.cy, s.H, s.w, s.h, s.yaw); }
inline M6 cov_of(const CountableBelief& b) { return b.covariance().cast<double>(); }

// Points on the faces of the true solid turned toward the camera at `cam` (3 cm grid), none buried in another part. Vertical faces,
// and the top face of the topmost part (what a camera above the object's top sees of its top).
inline std::vector<Eigen::Vector3f> visible_faces(const std::vector<PartBox>& S, const Eigen::Vector3d& cam)
{
    double ztop = 0.0;
    for (const auto& b : S) ztop = std::max(ztop, b.z1);
    const auto buried = [&](const Eigen::Vector3d& q, std::size_t self)
    {
        for (std::size_t k = 0; k < S.size(); ++k)
        {
            if (k == self) continue;
            const auto& b = S[k];
            const Eigen::Vector2d d = q.head<2>() - b.c;
            const double lx = std::cos(b.yaw) * d.x() + std::sin(b.yaw) * d.y(), ly = -std::sin(b.yaw) * d.x() + std::cos(b.yaw) * d.y();
            if (std::abs(lx) < b.hw - 1e-3 and std::abs(ly) < b.hh - 1e-3 and q.z() > b.z0 + 1e-3 and q.z() < b.z1 - 1e-3) return true;
        }
        return false;
    };
    std::vector<Eigen::Vector3f> out;
    constexpr double g = 0.03;
    for (std::size_t k = 0; k < S.size(); ++k)
    {
        const auto& b = S[k];
        const Eigen::Vector2d ux(std::cos(b.yaw), std::sin(b.yaw)), uy(-std::sin(b.yaw), std::cos(b.yaw));
        const struct { Eigen::Vector2d n, along; double off, half; } faces[4] = {
            {ux, uy, b.hw, b.hh}, {-ux, uy, b.hw, b.hh}, {uy, ux, b.hh, b.hw}, {-uy, ux, b.hh, b.hw}};
        const int nz = std::max(2, int((b.z1 - b.z0) / g));
        for (const auto& f : faces)
        {
            const Eigen::Vector2d fc = b.c + f.off * f.n;
            if (not (f.n.dot(cam.head<2>() - fc) > 0.0)) continue;
            const int na = std::max(2, int(2.0 * f.half / g));
            for (int i = 0; i < na; ++i)
                for (int j = 0; j < nz; ++j)
                {
                    const Eigen::Vector2d xy = fc + (f.n * 2e-3) + f.along * (2.0 * f.half * ((i + 0.5) / na - 0.5));
                    const Eigen::Vector3d q(xy.x(), xy.y(), b.z0 + (b.z1 - b.z0) * (j + 0.5) / nz);
                    if (not buried(q, k)) out.push_back(q.cast<float>());
                }
        }
        if (b.z1 == ztop and cam.z() > ztop)
        {
            const int nx = std::max(2, int(2.0 * b.hw / g)), ny = std::max(2, int(2.0 * b.hh / g));
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                {
                    const Eigen::Vector2d xy = b.c + ux * (2.0 * b.hw * ((i + 0.5) / nx - 0.5)) + uy * (2.0 * b.hh * ((j + 0.5) / ny - 0.5));
                    out.emplace_back(float(xy.x()), float(xy.y()), float(b.z1 + 2e-3));
                }
        }
    }
    return out;
}

// A parked persistent frame (the fixtures of chair_face_ranking_test / persistent_belief_test): the latents at the class floors,
// ρ = 1, the robot at the camera, no wall staged; `nb` the neighbours (the G3 foreign density reads them).
inline CountableFrame parked_frame(const CountableBeliefParams& p, std::vector<Eigen::Vector3f> pts, float z_top,
                                   const Eigen::Vector2f& cam, std::vector<beam::ForeignBox> nb)
{
    CountableFrame f;
    f.points = std::move(pts);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = z_top;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = cam;
    f.camera_xy = cam;
    f.foreign_boxes = std::move(nb);
    f.mask_error_rate = 0.05;
    return f;
}

// The belief with NonInterpenetration on or off (green: the params flag, read by project_published only; red: the old in-recursion
// term's test switch).
inline CountableBeliefParams with_ni(CountableBeliefParams p, bool on)
{
#ifndef NI_RED_OLD
    p.non_interpenetration = on;
#endif
    return p;
}
inline void ni_hook(CountableBelief& b, bool on)
{
#ifdef NI_RED_OLD
    b.set_interpenetration_for_test(on);
#else
    (void)b; (void)on;
#endif
    b.set_room_interior(Eigen::Vector2f(0.0f, 0.0f));
}
// What the agent publishes for this belief against these neighbours (red: the recursive mean, as the old code did).
inline Th published(const CountableBelief& b, const std::vector<beam::ForeignBox>& nbs)
{
#ifdef NI_RED_OLD
    (void)nbs;
    return theta_of(b.state());
#else
    return b.project_published(nbs, std::span<const std::uint64_t>{}).theta;
#endif
}

inline bool bit_identical(const CountableBelief& a, const CountableBelief& b)
{
    return a.state().vec() == b.state().vec() and a.covariance() == b.covariance() and a.joint_covariance() == b.joint_covariance();
}

// A neighbour as refresh_neighbours stages it, from a published θ and a belief's √diag(Σ).
inline beam::ForeignBox foreign(const Th& th, const CountableBelief& b, const std::string& cls, std::uint64_t id, const std::string& dir)
{
    beam::ForeignBox fb;
    const auto& sp = b.params().span();
    fb.c = {float(th(0)), float(th(1))}; fb.z0 = sp.z0(float(th(2))); fb.H = sp.height(float(th(2)));
    fb.w = float(th(3)); fb.h = float(th(4)); fb.yaw = float(th(5));
    for (int k = 0; k < 6; ++k) fb.std(k) = std::sqrt(b.covariance()(k, k));
    fb.cls = cls; fb.id = id;
    fb.solid = load_neighbour_solid(dir + "/" + cls + ".concept.toml");
    // NI1 F1/F2: the data-only size its data_solid carries (every countable node publishes one), as refresh_neighbours reads it
    fb.belief_size = {b.state().H, b.state().w, b.state().h};
    return fb;
}
inline Nb nb_of(const beam::ForeignBox& fb)
{
    return {theta(fb.c.x(), fb.c.y(), double(fb.z0) + fb.H, fb.w, fb.h, fb.yaw), fb.std.cast<double>(), table_of(fb), neighbour_base(fb)};
}

// The table: the real table class's solid (its top slab over [top_under·H, H]), 1.2 × 0.8 m, H 0.75, at the origin, yaw 0 — the
// near edge at y = +0.4. Published std 1 cm on every DOF (rad on yaw).
inline beam::ForeignBox table(const std::string& dir)
{
    beam::ForeignBox tb;
    tb.c = {0.0f, 0.0f}; tb.H = 0.75f; tb.w = 1.2f; tb.h = 0.8f; tb.yaw = 0.0f; tb.z0 = 0.0f; tb.cls = "table"; tb.id = 42;
    tb.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f);
    tb.solid = load_neighbour_solid(dir + "/table.concept.toml");
    return tb;
}
}  // namespace ni3

static void belief_cases(const std::string& dir)
{
    using namespace ni3;
    std::printf("── NI1 v2: the projection on the persistent belief ──\n");
    const CountableBeliefParams chair_p = class_params("chair", "etc/countable.toml");
    CHECK(chair_p.non_interpenetration and chair_p.concept_class == "chair" and chair_p.persistent and chair_p.solid_parts);
    const double sig_s = chair_p.model_sigma_m;
    const beam::ForeignBox tb = table(dir);
    CHECK(tb.solid.known and ni_pair("chair", tb, std::span<const std::uint64_t>{}, tb.id));
    const ZBase floor0(0.0);

    // The chair (its class mean: w = h 0.483, H 0.80, seat_top the class midpoint), yaw 0: its front (local −y) under the table, its
    // backrest (local y ∈ [0.384 h, 0.5 h]) on the far side of the table's near edge y = 0.4. Tucked: the backrest's table-side face
    // 5.5 mm outside the edge (cy = 0.22). The camera behind the chair (+y), 1.6 m out at 1.2 m height.
    const float tw = 0.483f, th = 0.483f, tH = 0.80f, tcy = 0.22f;
    const CountableBeliefState truth{0.0f, tcy, tH, tw, th, 0.0f};
    const Eigen::Vector3d cam(0.0, tcy + 1.6, 1.2);
    const Eigen::Vector2f cam2 = cam.head<2>().cast<float>();
    const auto chair_solid = solid_of(theta_of(truth), chair_p.parts_table(), 0.0);
    const auto clean = visible_faces(chair_solid, cam);
    {   // the scene's premise: the true chair and the table are apart (tucked, not touching)
        double p = 0.0;
        for (const auto& x : chair_solid)
            for (const auto& y : solid_of(theta(0, 0, 0.75, 1.2, 0.8, 0), table_of(tb), 0.0)) p = std::max(p, penetration(x, y));
        CHECK(p == 0.0);
    }
    // The contamination (Task 0: the chair's mask took in the table top): the table top's points over the chair's width, from the
    // backrest's front face 1 cm to 11 cm into the table (z = the top surface 0.75), as dense as the chair's own points.
    std::vector<Eigen::Vector3f> dirty = clean;
    for (int i = 0; i < 48; ++i)
        for (int j = 0; j < 10; ++j)
            dirty.emplace_back(-0.235f + 0.01f * i, 0.395f - 0.01f * j, 0.752f);

    constexpr int kUpdates = 20;
    const CountableBeliefState straddle{0.0f, 0.19f, tH, tw, th, 0.0f};   // R7: the live drift path, backrest 2.45 cm across the edge
    const auto run = [&](const CountableBeliefParams& p, const CountableBeliefState& seed, const CountableFrame& f, int n, bool on)
    {
        CountableBelief b(seed, with_ni(p, on));
        ni_hook(b, on);
        for (int k = 0; k < n; ++k) b.update(f);
        return b;
    };
    // (1) tucked_chair_unmoved: the clean cloud; the published pose IS the mean, bit for bit, and the belief is the flag-off one
    {
        const CountableFrame f = parked_frame(chair_p, clean, tH, cam2, {tb});
        const CountableBelief off = run(chair_p, truth, f, kUpdates, false), on = run(chair_p, truth, f, kUpdates, true);
        const Th pub = published(on, {tb});
        std::printf("  (1) tucked chair: cy %.4f p %.4g, published == mean %d, on == off %d\n", on.state().cy,
                    max_pen(theta_of(on.state()), on.parts_table(), floor0, {nb_of(tb)}), int(pub == theta_of(on.state())), int(bit_identical(on, off)));
        CHECK(max_pen(theta_of(on.state()), on.parts_table(), floor0, {nb_of(tb)}) == 0.0);
        CHECK(pub == theta_of(on.state()));
        CHECK(bit_identical(on, off));
    }
    // (2) straddle_published_legal (R7 on the PUBLISHED pose): the dirty cloud, the straddling start. The data-only fit keeps its
    //     backrest through the slab (p̂ > 0: nothing in the recursion stops it — R12's stated cost); the published pose is legal: at
    //     the minimiser of F_o, Σ½p²/σ_s² ≤ F_o(θ_pub) ≤ F_o(θ_L) = ½|θ_L − θ̂|²_{P⁻¹} for ANY legal θ_L (p = 0), so
    //     max p(θ_pub) ≤ σ_s·|θ_L − θ̂|_{P⁻¹} — taken at the nearest legal pose along +y (bisected to 1e-12 m). It moves out (+y).
    {
        const CountableFrame f = parked_frame(chair_p, dirty, tH, cam2, {tb});
        const CountableBelief on = run(chair_p, straddle, f, kUpdates, true);
        const Th mean = theta_of(on.state());
        const M6 P = cov_of(on);
        const Th pub = published(on, {tb});
        const std::vector<Nb> nbs{nb_of(tb)};
        const double p_hat = max_pen(mean, on.parts_table(), floor0, nbs), p_pub = max_pen(pub, on.parts_table(), floor0, nbs);
        double lo = 0.0, hi = 0.5;
        for (int it = 0; it < 200 and hi - lo > 1e-12; ++it)
        {
            const double mid = 0.5 * (lo + hi);
            Th t = mean; t(1) += mid;
            (max_pen(t, on.parts_table(), floor0, nbs) > 0.0 ? lo : hi) = mid;
        }
        Th legal = mean; legal(1) += hi;
        // NI1 F2: each pair's own σ_i² = σ_s² + the parts' outline error at the contact (the table top's), so max p ≤ max_i σ_i·|…|
        double sg2_max = 0.0;
        for (const auto& b : solid_of(nbs[0].th, nbs[0].T, nbs[0].base.at(nbs[0].th(2))))
            for (const auto& a : solid_of(mean, on.parts_table(), floor0.at(mean(2))))
                sg2_max = std::max(sg2_max, outline_var(a, b) + outline_var(b, a));
        const double bound = std::sqrt(sig_s * sig_s + sg2_max) * mahal(legal - mean, P);
        std::printf("  (2) straddle: data-only cy %.4f p̂ %.4f | published cy %.4f p %.5f ≤ σ_s|θ_L − θ̂|_P⁻¹ = %.5f\n", mean(1), p_hat, pub(1),
                    p_pub, bound);
        CHECK(p_hat > 0.0);
        CHECK(pub(1) > mean(1));
        CHECK(p_pub <= bound * (1.0 + 1e-9));
    }
    // (3) not_in_the_recursion (R12, R3): the dirty cloud from the straddling start, flag on and off — the belief (mean, Σ, the engine's
    //     joint P) bit for bit: nothing of NI1 enters the GN, P̄ or the move statistic. (Red: the old in-recursion term moved the mean.)
    {
        const CountableFrame f = parked_frame(chair_p, dirty, tH, cam2, {tb});
        const CountableBelief off = run(chair_p, straddle, f, kUpdates, false), on = run(chair_p, straddle, f, kUpdates, true);
        std::printf("  (3) recursion: on cy %.5f off cy %.5f, bit-identical %d\n", on.state().cy, off.state().cy, int(bit_identical(on, off)));
        CHECK(bit_identical(on, off));
    }
    // (5) unrelated_untouched: pairs the projection tests (ni_pair true) whose solids never meet — published == mean bit for bit
    {   // a nightstand beside a bed, 2 cm gap
        const CountableBeliefParams ns_p = class_params("nightstand", "etc/config.toml");
        beam::ForeignBox bed;
        bed.c = {0.0f, 0.0f}; bed.H = 0.65f; bed.w = 1.75f; bed.h = 2.1f; bed.yaw = 0.0f; bed.cls = "bed"; bed.id = 7;
        bed.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f);
        bed.solid = load_neighbour_solid(dir + "/bed.concept.toml");
        CHECK(bed.solid.known and ni_pair(ns_p.concept_class, bed, std::span<const std::uint64_t>{}, bed.id));
        const CountableBeliefState ns{0.875f + 0.02f + 0.255f, 0.6f, 0.62f, 0.51f, 0.51f, 0.0f};
        const Eigen::Vector3d ncam(ns.cx, ns.cy - 1.6f, 1.2);
        const auto pts = visible_faces(solid_of(theta_of(ns), ns_p.parts_table(), 0.0), ncam);
        const CountableFrame f = parked_frame(ns_p, pts, ns.H, ncam.head<2>().cast<float>(), {bed});
        const CountableBelief off = run(ns_p, ns, f, kUpdates, false), on = run(ns_p, ns, f, kUpdates, true);
        const Th pub = published(on, {bed});
        std::printf("  (5a) nightstand beside bed: published == mean %d, bit-identical %d\n", int(pub == theta_of(on.state())), int(bit_identical(on, off)));
        CHECK(pub == theta_of(on.state()));
        CHECK(bit_identical(on, off));
    }
    {   // a hood over a worktop: the hood's body hangs [H − 0.50, H] at H 2.05, the worktop's solid a box to 0.90 under it
        const CountableBeliefParams hd_p = class_params("hood", "etc/countable.toml");
        CHECK(hd_p.span().hangs());
        beam::ForeignBox wt;
        wt.c = {0.0f, 0.0f}; wt.H = 0.90f; wt.w = 1.2f; wt.h = 0.6f; wt.yaw = 0.0f; wt.cls = "worktop"; wt.id = 9;
        wt.std = Eigen::Matrix<float, 6, 1>::Constant(0.01f);
        wt.solid.known = true;   // a solid = "box" class: the whole fitted box
        CHECK(ni_pair(hd_p.concept_class, wt, std::span<const std::uint64_t>{}, wt.id));
        const CountableBeliefState hd{0.0f, 0.05f, 2.05f, 0.90f, 0.50f, 0.0f};
        const Eigen::Vector3d hcam(0.0, -1.6, 1.2);
        const auto pts = visible_faces(solid_of(theta_of(hd), hd_p.parts_table(), hd_p.span().z0(2.05)), hcam);
        const CountableFrame f = parked_frame(hd_p, pts, hd.H, hcam.head<2>().cast<float>(), {wt});
        const CountableBelief off = run(hd_p, hd, f, kUpdates, false), on = run(hd_p, hd, f, kUpdates, true);
        const Th pub = published(on, {wt});
        std::printf("  (5b) hood over worktop: published == mean %d, bit-identical %d\n", int(pub == theta_of(on.state())), int(bit_identical(on, off)));
        CHECK(pub == theta_of(on.state()));
        CHECK(bit_identical(on, off));
    }
    // (6) two_beliefs_share (R12; replaces the R11 mirror-push assertion). A countable chair and a countable table, each updated with
    // its OWN data only, each publishing the projection of its data-only belief against the OTHER's last published pose (one block
    // solve per cycle, as the agents run). The chair's data are DIRTY (the straddling chair's faces: they say "inside"); the table's
    // are clean (its true top seen from above, parked). Both data-only beliefs converge (asserted below), so the alternation is the
    // block-coordinate descent of the joint F on fixed data, whose fixed point splits the separation by the COVARIANCES:
    //     Δθ_t = −P_t n_t λ,  Δθ_c = −P_c n_c λ,  λ = p_pub/σ_s² = p̂ / (σ_s² + g_t + g_c),  g = nᵀPn,
    // n the active pair's depth gradient (computed here by central differences at the data-only states; the depth is linear on the
    // piece). R14: every yaw is held at its data-only value, so n and P are the other five and P their covariance conditional on the
    // yaw. Asserted at two horizons N and 3N:
    //   (a) the table's data-only belief is the flag-off one, bit for bit (G3 fed the data-only states in both runs, so the only
    //       difference could be NI1) — its data put it there and nothing else moves it;
    //   (b) the data-only states converged: one more cycle moves each by < the engine's GN stop rule, tol_sigma in σ;
    //   (c) the table's published displacement equals its covariance share above, within the a-posteriori bound of the contraction
    //       (ρ/(1−ρ))·|last change| (ρ = s_t s_c, s = g/(g + σ_s²)) plus the solver's resolution (solver_tol_M);
    //   (d) it does not grow from N to 3N (both equal their share; the shares agree to the data-only change).
    // The G3 foreign density reads the neighbour's PUBLISHED pose in the run that checks (c)–(d), as the agent does.
    {
        const CountableBeliefParams table_p = class_params("table", "etc/countable.toml");
        CHECK(table_p.non_interpenetration and table_p.concept_class == "table" and table_p.persistent);
        const CountableBeliefState ttruth{0.0f, 0.0f, 0.75f, 1.2f, 0.8f, 0.0f};
        // the table seen from a corner, parked: its +x and −y faces and its top; the SCENE (not the model's solid) is the top slab plus the
        // four corner legs under it (table_face_ranking_test's fractions: 0.048 of each extent, centres at ±0.441), whose faces pin the
        // footprint (a 3 cm slab alone leaves its extents to the size prior)
        const Eigen::Vector3d tcam(1.6, -1.6, 1.6);
        auto table_solid = solid_of(theta_of(ttruth), table_p.parts_table(), table_p.span().z0(double(ttruth.H)));
        {
            const double z_under = table_solid.front().z0;
            for (const double sx : {-1.0, 1.0})
                for (const double sy2 : {-1.0, 1.0})
                    table_solid.push_back(PartBox{{sx * 0.441 * ttruth.w, sy2 * 0.441 * ttruth.h}, 0.0, 0.024 * ttruth.w, 0.024 * ttruth.h,
                                                  0.0, z_under});
        }
        auto tf = parked_frame(table_p, visible_faces(table_solid, tcam), ttruth.H, tcam.head<2>().cast<float>(), {});
        tf.cam_origin = tcam.cast<float>(); tf.has_rays = true;
        const auto chair_pts = visible_faces(solid_of(theta_of(straddle), chair_p.parts_table(), 0.0), cam);
        struct Out
        {
            Th t_hat, c_hat, t_pub, c_pub, t_pub_prev, t_hat_prev, c_hat_prev;
            M6 Pt, Pc;
        };
        const auto alternate = [&](int n, bool g3_from_published, CountableBelief& chair, CountableBelief& tbl)
        {
            Out o;
            Th c_pub = theta_of(chair.state()), t_pub = theta_of(tbl.state());
            for (int k = 0; k < n; ++k)
            {
                o.t_pub_prev = t_pub; o.t_hat_prev = theta_of(tbl.state()); o.c_hat_prev = theta_of(chair.state());
                const beam::ForeignBox t_g3 = foreign(g3_from_published ? t_pub : theta_of(tbl.state()), tbl, "table", 42, dir);
                chair.update(parked_frame(chair_p, chair_pts, tH, cam2, {t_g3}));
                c_pub = published(chair, {foreign(t_pub, tbl, "table", 42, dir)});
                const beam::ForeignBox c_g3 = foreign(g3_from_published ? c_pub : theta_of(chair.state()), chair, "chair", 11, dir);
                CountableFrame f = tf;
                f.foreign_boxes = {c_g3};
                tbl.update(f);
                t_pub = published(tbl, {foreign(c_pub, chair, "chair", 11, dir)});
            }
            o.t_hat = theta_of(tbl.state()); o.c_hat = theta_of(chair.state()); o.t_pub = t_pub; o.c_pub = c_pub;
            o.Pt = cov_of(tbl); o.Pc = cov_of(chair);
            return o;
        };
        const int N = 2 * kUpdates;
        {   // (a)
            CountableBelief c_on(straddle, with_ni(chair_p, true)), t_on(ttruth, with_ni(table_p, true));
            CountableBelief c_off(straddle, with_ni(chair_p, false)), t_off(ttruth, with_ni(table_p, false));
            ni_hook(c_on, true); ni_hook(t_on, true); ni_hook(c_off, false); ni_hook(t_off, false);
            alternate(N, false, c_on, t_on);
            alternate(N, false, c_off, t_off);
            std::printf("  (6a) data-only table, NI on vs off: cy %+.6f vs %+.6f, bit-identical %d (chair %d)\n", t_on.state().cy,
                        t_off.state().cy, int(bit_identical(t_on, t_off)), int(bit_identical(c_on, c_off)));
            CHECK(bit_identical(t_on, t_off) and bit_identical(c_on, c_off));
        }
        // (6a′) R16: the neighbours' RECURSION fed as the agent feeds it — the G3 foreign density AND the exclusion claims (points another
        //     object explains are dropped before the update, explained_by_other) from the neighbour as refresh_neighbours / the claims
        //     pass read it: rc::recursion_view / rc::recursion_claim of its PUBLISHED solid with its data_solid (countable_data_solid.h).
        //     The poses on the graph are the published ones (NI on: the projections). Asserted: each data-only belief with NI on is the
        //     NI-off one, bit for bit — the projection never reaches a recursion. (Red, -DNI_RED_P1: no data_solid on the graph, as
        //     at the Phase 1 commit, so the recursion reads the projected solid and the beliefs differ — review B-I1.)
        {
            const auto claim_of = [](const beam::ForeignBox& fb)
            {
                rc::exclusion::Claim c;
                c.node = fb.cls; c.id = fb.id;
                c.fp = {fb.c.x(), fb.c.y(), fb.w, fb.h, fb.yaw};
                c.z0 = fb.z0; c.z1 = fb.z0 + fb.H;
                return c;
            };
            const auto ds_of = [](const CountableBelief& b) -> std::optional<rc::DataSolid>
            {
#ifdef NI_RED_P1
                (void)b;
                return std::nullopt;
#else
                const auto& s = b.state();
                const rc::CountableState cs{s.cx, s.cy, s.w, s.h, s.H, 0.0f, s.yaw, 0.0f};
                return rc::parse_data_solid(rc::pack_data_solid(cs, b.params().span()));
#endif
            };
            const auto unexplained = [](std::vector<Eigen::Vector3f> pts, const rc::exclusion::Claim& c)
            {
                const std::vector<rc::exclusion::Claim> cl{c};
                std::erase_if(pts, [&](const Eigen::Vector3f& p) { return rc::exclusion::explained_by_other(p.x(), p.y(), p.z(), cl); });
                return pts;
            };
            std::size_t dropped = 0;
            const auto run16 = [&](CountableBelief& chair, CountableBelief& tbl)
            {
                Th c_pub = theta_of(chair.state()), t_pub = theta_of(tbl.state());
                for (int k = 0; k < N; ++k)
                {
                    const beam::ForeignBox t_seen = foreign(t_pub, tbl, "table", 42, dir);
                    const auto cpts = unexplained(chair_pts, rc::recursion_claim(claim_of(t_seen), ds_of(tbl)));
                    dropped += chair_pts.size() - cpts.size();
                    chair.update(parked_frame(chair_p, cpts, tH, cam2, {rc::recursion_view(t_seen, ds_of(tbl))}));
                    c_pub = published(chair, {t_seen});
                    const beam::ForeignBox c_seen = foreign(c_pub, chair, "chair", 11, dir);
                    CountableFrame f = tf;
                    f.points = unexplained(tf.points, rc::recursion_claim(claim_of(c_seen), ds_of(chair)));
                    f.R.assign(f.points.size(), table_p.sigma_base_m * table_p.sigma_base_m);
                    f.foreign_boxes = {rc::recursion_view(c_seen, ds_of(chair))};
                    tbl.update(f);
                    t_pub = published(tbl, {c_seen});
                }
            };
            CountableBelief c_on(straddle, with_ni(chair_p, true)), t_on(ttruth, with_ni(table_p, true));
            CountableBelief c_off(straddle, with_ni(chair_p, false)), t_off(ttruth, with_ni(table_p, false));
            ni_hook(c_on, true); ni_hook(t_on, true); ni_hook(c_off, false); ni_hook(t_off, false);
            run16(c_on, t_on);
            const std::size_t dropped_on = dropped;
            dropped = 0;
            run16(c_off, t_off);
            std::printf("  (6a′) R16, G3 + claims from the graph: table cy on %+.6f off %+.6f, chair cy on %.6f off %.6f, points explained "
                        "away on %zu off %zu; bit-identical table %d chair %d\n", t_on.state().cy, t_off.state().cy, c_on.state().cy,
                        c_off.state().cy, dropped_on, dropped, int(bit_identical(t_on, t_off)), int(bit_identical(c_on, c_off)));
            CHECK(dropped_on > 0);   // the scene's premise: the claims channel is exercised
            CHECK(bit_identical(t_on, t_off) and bit_identical(c_on, c_off));
        }
        double dev_prev = 0.0, tol_prev = 0.0;
        Th want_prev = Th::Zero();
        for (const int n : {N, 3 * N})
        {
            CountableBelief chair(straddle, with_ni(chair_p, true)), tbl(ttruth, with_ni(table_p, true));
            ni_hook(chair, true); ni_hook(tbl, true);
            const Out o = alternate(n, true, chair, tbl);
            // (b) the data-only states converged
            const double gn_tol = table_p.gn_tol_sigma;
            const double mt = mahal(o.t_hat - o.t_hat_prev, o.Pt), mc = mahal(o.c_hat - o.c_hat_prev, o.Pc);
            // (c) the covariance share at the data-only states. R14: every yaw is held at its data-only value, a pinned coordinate: the
            //     prior is the CONDITIONAL Gaussian of the other five given the yaw (covariance P_{−y} − P_{·y}P_{y·}/P_yy) about the
            //     data-only mean itself (the yaw sits at ŷ, so the anchor does not shift), and the share is taken from there.
            CHECK(o.t_pub(5) == o.t_hat(5) and o.c_pub(5) == o.c_hat(5));
            constexpr int kt = 5, kc = 5;
            const auto cond = [](const M6& P)
            {
                M6 C = M6::Zero();
                C.topLeftCorner<5, 5>() = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
                return C;
            };
            const Th ta = o.t_hat, ca = o.c_hat;
            const M6 Ct = cond(o.Pt), Cc = cond(o.Pc);
            const std::vector<Nb> cnb{nb_of(foreign(ca, chair, "chair", 11, dir))}, tnb{nb_of(foreign(ta, tbl, "table", 42, dir))};
            const ZBase tz(table_p.span().z0(ta(2)));
            // NI1 F1: the table's own solid as its projection takes it (the top's P(disc) at its data-only size)
            auto tT = tbl.parts_table();
            tT.round_p = rc::manifest::round_share(table_p.size_mixture, {ta(2), ta(3), ta(4)});
            const std::size_t k_t = argmax_pair(ta, tT, tz, cnb), k_c = argmax_pair(ca, chair.parts_table(), floor0, tnb);
            const double p_hat = all_p(ta, tT, tz, cnb)[k_t];
            const Th nt = grad_p(ta, tT, tz, cnb, k_t, kt), nc = grad_p(ca, chair.parts_table(), floor0, tnb, k_c, kc);
            // NI1 F2: the pair's variance σ_s² + the top's outline error at the contact (the chair's parts carry none)
            double sg2_top = 0.0;
            {
                std::size_t i = 0;
                for (const auto& b : solid_of(cnb[0].th, cnb[0].T, cnb[0].base.at(cnb[0].th(2))))
                    for (const auto& a : solid_of(ta, tT, tz.at(ta(2))))
                        if (i++ == k_t) sg2_top = outline_var(a, b);
            }
            const double gt = nt.dot(Ct * nt), gc = nc.dot(Cc * nc), s2 = sig_s * sig_s + sg2_top;
            const Th want = -Ct * nt * (p_hat / (s2 + gt + gc));
            const Th disp = o.t_pub - ta;
            const auto mahal_k = [](const Th& d, const M6& P, int k)
            {
                const Eigen::VectorXd v = d.head(k);
                const Eigen::MatrixXd S = P.topLeftCorner(k, k);
                return std::sqrt(v.dot(S.ldlt().solve(v)));
            };
            const double rho = gt / (gt + s2) * gc / (gc + s2);
            // a contraction's a-posteriori bound, round k's map T_k (its data the step-k data-only states) and its fixed point x*_k:
            // |x_k − x*_k| ≤ ρ|x_{k−1} − x*_k| ≤ ρ(|x_k − x_{k−1}| + |x_k − x*_k|) ⇒ |x_k − x*_k| ≤ ρ/(1−ρ)·|x_k − x_{k−1}|, x the
            // table's published pose (it moves along C n, where the round contracts by ρ)
            const double post = rho / (1.0 - rho) * mahal_k(o.t_pub - o.t_pub_prev, Ct, kt);
            // the solver's resolution summed over the residuals it differentiates: every (table part, chair part) pair of the scene
            const int n_res = int(all_p(ta, tT, tz, cnb).size());
            const double tol = post + solver_tol_M(o.Pt, p_hat, std::sqrt(s2), n_res);
            const double err = mahal_k(disp - want, Ct, kt);
            std::printf("  (6) N=%3d: table data-only cy %+.5f, published cy %+.5f (Δ from anchor %+.5f, share %+.5f; err %.3g σ ≤ %.3g) | chair data-only cy "
                        "%.4f published %.4f | p̂ %.5f, g_t %.3g g_c %.3g, ρ %.3f, residuals %d | data-only step %.2g σ, %.2g σ (stop %.2g)\n",
                        n, o.t_hat(1), o.t_pub(1), disp(1), want(1), err, tol, o.c_hat(1), o.c_pub(1), p_hat, gt, gc, rho, n_res, mt, mc, gn_tol);
            if (std::getenv("NI_TRACE6"))
            {
                std::printf("      Pt sd"); for (int k = 0; k < 6; ++k) std::printf(" %.4g", std::sqrt(o.Pt(k, k)));
                std::printf("\n      Pc sd"); for (int k = 0; k < 6; ++k) std::printf(" %.4g", std::sqrt(o.Pc(k, k)));
                std::printf("\n      nt"); for (int k = 0; k < 6; ++k) std::printf(" %.4g", nt(k));
                std::printf("\n      nc"); for (int k = 0; k < 6; ++k) std::printf(" %.4g", nc(k));
                std::printf("\n      disp"); for (int k = 0; k < 6; ++k) std::printf(" %.5g", disp(k));
                std::printf("\n      want"); for (int k = 0; k < 6; ++k) std::printf(" %.5g", want(k));
                std::printf("\n      t_hat"); for (int k = 0; k < 6; ++k) std::printf(" %.5g", o.t_hat(k));
                std::printf("\n      c_hat"); for (int k = 0; k < 6; ++k) std::printf(" %.5g", o.c_hat(k));
                std::printf("\n      c_pub-c_hat"); for (int k = 0; k < 6; ++k) std::printf(" %.5g", o.c_pub(k) - o.c_hat(k));
                std::printf("\n      pairs at pub:"); for (const double x : all_p(o.t_pub, tbl.parts_table(), tz, {nb_of(foreign(o.c_pub, chair, "chair", 11, dir))})) std::printf(" %.4g", x);
                std::printf("\n      pairs at hat:"); for (const double x : all_p(o.t_hat, tbl.parts_table(), tz, cnb)) std::printf(" %.4g", x);
                std::printf("\n");
            }
            CHECK(p_hat > 0.0);
            CHECK(mt <= gn_tol and mc <= gn_tol);                       // (b)
            CHECK(err <= tol);                                          // (c)
            // (d) the published deviation from the data-only mean does not grow from N to 3N beyond what the shares themselves changed by
            const double dev = mahal(o.t_pub - o.t_hat, o.Pt);
            if (n == 3 * N) CHECK(dev <= dev_prev + mahal(want - want_prev, o.Pt) + tol + tol_prev);
            std::printf("      published deviation from the data-only mean %.4g σ\n", dev);
            dev_prev = dev; want_prev = want; tol_prev = tol;
        }
    }
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::string dir = argc > 1 ? argv[1] : "../../../common/concept_manifest";
    const auto chair_rows = mf::load_shape_parts(dir + "/chair.concept.toml");
    // the chair's seat_top proportion: seat top at 0.45 of a 0.85 chair
    const std::vector<double> q{0.45 / 0.85};
    parts::Table chair; chair.parts = chair_rows; chair.solid_is_parts = true; chair.q = q; chair.n_q = 1;
    const auto top_rows = std::vector<mf::ShapePart>{{"top", 0.f, 0.f, 1.f, 1.f, 0.70f / 0.73f, 1.f}};
    const parts::Table top = one_box(top_rows);   // top 1.2 x 0.8 at z [0.70, 0.73]: H 0.73, z0 0
    const Th top_th = theta(0, 0, 0.73, 1.2, 0.8, 0);
    const double sig = 0.02;
    const ZBase floor0(0.0);
    M6 P0 = M6::Zero();
    P0.diagonal() << 0.03 * 0.03, 0.03 * 0.03, 0.015 * 0.015, 0.03 * 0.03, 0.03 * 0.03, 0.05 * 0.05;
    const std::vector<Nb> top_nb{{top_th, Th::Constant(0.01), top, floor0}};

    // ── geometry (task 1, unchanged) ──
    // solid_of: the chair is six solid boxes with seat top 0.45 and back top 0.85
    {
        const auto S = solid_of(theta(0, 0, 0.85, 0.5, 0.465, 0), chair, 0.0);
        CHECK(S.size() == 6);
        double zmax = 0;
        for (const auto& b : S) zmax = std::max(zmax, b.z1);
        CHECK(std::abs(zmax - 0.85) < 1e-6);
        CHECK(S.size() == 6 and std::abs(S[0].z1 - 0.45) < 1e-6);
    }
    // a region row is not solid
    {
        auto rows = one_box_rows(); rows.push_back({"base", 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, -1, -1, 0.f, 0.f, true});
        CHECK(solid_of(theta(0, 0, 1, 1, 1, 0), one_box(rows), 0.0).size() == 1);
    }
    // contained_interval_depth (R5): the depth is the separating translation, not the intersection length
    {
        CHECK(std::abs(axis_depth(0.45, 0.85, 0.70, 0.73) - 0.15) < 1e-12);
        CHECK(std::abs(axis_depth(0.70, 0.73, 0.45, 0.85) - 0.15) < 1e-12);
        CHECK(axis_depth(0.0, 1.0, 1.0, 2.0) == 0.0 and axis_depth(0.0, 1.0, 1.5, 2.0) == 0.0);
        const PartBox a{{0, 0}, 0.0, 5.0, 5.0, 0.45, 0.85}, b{{0, 0}, 0.0, 5.0, 5.0, 0.70, 0.73};
        CHECK(std::abs(penetration(a, b) - 0.15) < 1e-12);
    }
    // rotated_pairs: symmetric in a<->b and continuous in yaw
    {
        const double yaws[] = {0.0, std::numbers::pi / 4, std::numbers::pi / 2};
        double jump = 0.0;
        for (double ya : yaws)
            for (double yb : yaws)
            {
                const PartBox a{{0.0, 0.0}, ya, 0.4, 0.25, 0.0, 1.0}, b{{0.3, 0.2}, yb, 0.35, 0.15, 0.2, 0.9};
                const double p = penetration(a, b);
                CHECK(p > 0.0);
                CHECK(std::abs(p - penetration(b, a)) < 1e-12);
                for (double e : {1e-6, 1e-9})
                {
                    PartBox a2 = a; a2.yaw += e;
                    PartBox b2 = b; b2.yaw -= e;
                    const double j = std::max(std::abs(penetration(a2, b) - p), std::abs(penetration(a, b2) - p));
                    CHECK(j < 4.0 * e);   // every axis overlap moves by at most (ra + rb + |d|)·e ≤ 4 m·e per rad
                    jump = std::max(jump, j);
                }
            }
        CHECK(jump < 4e-6);
        CHECK(penetration({{0, 0}, 0.3, 0.5, 0.5, 0, 1}, {{3, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
        CHECK(penetration({{0, 0}, 0.0, 0.5, 0.5, 0, 1}, {{1, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
    }
    // solid = "box" (no parts, or parts rows that are not the solid): one box over [z0, H]
    {
        auto rows = one_box_rows(); rows.push_back({"leg", 0.3f, 0.3f, 0.1f, 0.1f, 0.f, 0.5f});
        parts::Table T; T.parts = rows; T.solid_is_parts = false;
        const auto S = solid_of(theta(1, 2, 0.9, 0.6, 0.4, 0.3), T, 0.2);
        CHECK(S.size() == 1);
        CHECK(S.size() == 1 and S[0].c.isApprox(Eigen::Vector2d(1, 2), 1e-14) and S[0].yaw == 0.3);
        CHECK(S.size() == 1 and std::abs(S[0].hw - 0.3) < 1e-14 and std::abs(S[0].hh - 0.2) < 1e-14);
        CHECK(S.size() == 1 and S[0].z0 == 0.2 and S[0].z1 == 0.9);
    }
    // the back panel: an extra box over the ABSOLUTE height [0, panel_h_m] at local y = h/2 - t/2, whatever the body band
    {
        parts::Table T; T.solid_is_parts = false; T.panel_h_m = 1.0f; T.panel_t_m = 0.1f;
        const auto S = solid_of(theta(1, 2, 2.28, 0.6, 0.4, 0.3), T, 1.99);
        CHECK(S.size() == 2);
        if (S.size() == 2)
        {
            CHECK(S[0].z0 == 1.99 and S[0].z1 == 2.28);
            const Eigen::Vector2d want = Eigen::Vector2d(1, 2) + Eigen::Vector2d(-std::sin(0.3), std::cos(0.3)) * (0.5 * 0.4 - 0.5 * double(0.1f));
            CHECK(S[1].c.isApprox(want, 1e-12) and S[1].yaw == 0.3);
            CHECK(std::abs(S[1].hw - 0.3) < 1e-14 and std::abs(S[1].hh - 0.05) < 1e-7);
            CHECK(S[1].z0 == 0.0 and std::abs(S[1].z1 - 1.0) < 1e-7);
        }
    }

    // ── NI1 v2 (R12): the projection ──
    std::printf("── NI1 v2: the projection ──\n");
    // projection_apart_bit_exact: a tucked chair (backrest outside the top's footprint, seat under it) and a hood above a worktop —
    // no pair penetrates: θ_pub == θ̂ bit for bit and E == 0
    {
        const Th own = theta(0, 0.23, 0.85, 0.5, 0.465, 0);
        const Projection r = proj(own, P0, chair, floor0, top_nb, sig);
        CHECK(r.theta == own and r.E == 0.0 and r.pen_pairs == 0);
        const auto rows = one_box_rows();
        const parts::Table T = one_box(rows);
        const Th hood = theta(0, 0, 2.28, 0.6, 0.5, 0);
        const Projection h = proj(hood, P0, T, ZBase(1.99), {{theta(0, 0, 0.76, 0.6, 0.5, 0), Th::Constant(0.01), T, ZBase(0.02)}}, sig);
        CHECK(h.theta == hood and h.E == 0.0);
    }
    // projection_closed_form (legal + share, one active pair, linear piece): own box 1 × 1 × 1 at the origin, a fixed neighbour box at
    // y = 0.95 (own-y overlap p̂ = 0.05; x and z overlap 1). n = ∂p/∂θ = (0, 1, 0, 0, ½) on (cx, cy, H, w, h); the yaw is held (R14) and
    // P's yaw is uncorrelated, so the conditional prior is P's five. Stationarity of F_o on the piece: Δθ = −P n λ, λ = p_pub/σ_s², and
    // p_pub = p̂ + nᵀΔθ ⇒ p_pub = p̂ σ_s²/(σ_s² + g), g = nᵀPn — the legal depth the surface error permits — and Δθ = −P n p̂/(σ_s² + g).
    // P has correlations (the move is not along n alone).
    {
        const parts::Table B{};
        const Th own = theta(0, 0, 1, 1, 1, 0);
        const std::vector<Nb> nb{{theta(0, 0.95, 1, 1, 1, 0), Th::Constant(0.01), B, floor0}};
        Eigen::Matrix<double, 5, 5> A = Eigen::Matrix<double, 5, 5>::Identity();
        A(1, 0) = 0.3; A(4, 1) = 0.4; A(3, 2) = -0.2; A(4, 3) = 0.25; A(2, 1) = 0.1;
        M6 P = M6::Zero();
        P.topLeftCorner<5, 5>() = 0.03 * 0.03 * (A * A.transpose());
        P(5, 5) = 0.03 * 0.03;
        const double sgm = 0.01, p_hat = 0.05;
        const Th n = grad_p(own, B, floor0, nb, 0);
        CHECK(std::abs(max_pen(own, B, floor0, nb) - p_hat) < 1e-12);
        CHECK((n - theta(0, 1, 0, 0, 0.5, 0)).norm() < 1e-8);
        const double g = n.dot(P * n);
        const Th want = -P * n * (p_hat / (sgm * sgm + g));
        const Projection r = proj(own, P, B, floor0, nb, sgm);
        const double err = mahal(r.theta - own - want, P), tol = solver_tol_M(P, p_hat, sgm, 1);
        const double p_want = p_hat * sgm * sgm / (sgm * sgm + g);
        std::printf("  projection_closed_form: Δcy %.6g (want %.6g), Δh %.6g (want %.6g), yaw %.3g; err %.3g σ ≤ %.3g; p_pub %.6g (want %.6g)\n",
                    r.theta(1) - own(1), want(1), r.theta(4) - own(4), want(4), r.theta(5), err, tol, r.p_pub, p_want);
        CHECK(err <= tol);
        CHECK(std::abs(r.p_pub - p_want) <= (std::sqrt(g) + 1.0) * tol * std::sqrt(P.diagonal().maxCoeff()));
        CHECK(r.theta(5) == own(5));
    }
    // projection_global (brute force): the reviewer's scene (own = the table, its manifest solid; a fixed chair 0.3 rad off-axis swept
    // across the top, cy 0 … 0.40). E must not exceed the minimum of an independent brute force over the SAME problem (R14: the yaw
    // held at ŷaw): 400 LM descents from random starts (Gaussian about θ̂ with 3·P^{½}, the yaw at ŷaw) and a 2-D grid on (cx, cy) with
    // the other DOF at θ̂ — tolerance the solver's resolution only. And the published yaw IS ŷaw, bit for bit.
#ifndef NI_RED_OLD
    rc::ai::beam::ForeignBox cfb, tfb;
    cfb.solid = load_neighbour_solid(dir + "/chair.concept.toml");
    tfb.solid = load_neighbour_solid(dir + "/table.concept.toml");
    CHECK(cfb.solid.known and tfb.solid.known);
    const parts::Table chairT = table_of(cfb), tableT = table_of(tfb);
    const Th to = theta(0, 0, 0.75, 1.2, 0.8, 0.0);
    {
        std::mt19937 rng(12345);
        std::normal_distribution<double> N01;
        const Eigen::LLT<M6> L(P0);
        double worst = -1e300;
        int n_pen = 0;
        for (int i = 0; i <= 20; ++i)
        {
            const std::vector<Nb> nb{{theta(0.1, 0.02 * i, 0.80, 0.483, 0.483, 0.3), Th::Constant(0.05), chairT, floor0}};
            const Projection r = proj(to, P0, tableT, floor0, nb, sig);
            CHECK(std::abs(F_o(r.theta, to, P0, tableT, floor0, nb, sig) - r.E) <= 1e-9 * std::max(1.0, r.E));   // E is attained at θ_pub
            if (r.pen_pairs == 0) { CHECK(r.E == 0.0); continue; }
            ++n_pen;
            std::vector<FixedNeighbour> fx{fixed_neighbour(nb[0].th, chairT, floor0)};
            const detail::Projector pr(to, P0.inverse(), tableT, floor0, fx, sig);
            const double F0 = pr.F(to);
            double brute = F0;
            for (int s = 0; s < 400; ++s)
            {
                Th z;
                for (int k = 0; k < 6; ++k) z(k) = N01(rng);
                Th st = to + 3.0 * Th(M6(L.matrixL()) * z);
                st(5) = to(5);
                brute = std::min(brute, pr.lm(st, false).second);
            }
            for (int a = -60; a <= 60; ++a)
                for (int b = -60; b <= 60; ++b)
                {
                    Th st = to; st(0) += 0.005 * a; st(1) += 0.005 * b;
                    brute = std::min(brute, pr.F(st));
                }
            worst = std::max(worst, r.E - brute);
            CHECK(r.E <= brute + detail::kLmTol * std::max(1.0, brute));
            CHECK(r.theta(5) == to(5));
        }
        std::printf("  projection_global: %d penetrating sweeps, max(E − brute force) %.3g\n", n_pen, worst);
        CHECK(n_pen > 0);
    }
#endif
    // projection_continuity (issue 3): the reviewer's c.cpp/d.cpp scene — own = the table, a chair 0.3 rad off-axis swept in cy across
    // its SAT axis switches — with the neighbour's FIVE other std non-zero (0.05) and its yaw std 1. E(cy) must be Lipschitz with a
    // DERIVED per-step bound: F_o depends on the neighbour's cy only through the depths, and every SAT depth is 1-Lipschitz in a
    // translation, so at the minimiser θ_a of a neighbouring point a:
    //     E(b) − E(a) ≤ F_o(θ_a; b) − F_o(θ_a; a) ≤ Σ_i [(p_i + h)² − p_i²]/(2σ_s²) = h·Σ_i p_i(θ_a; a)/σ_s² + m·h²/(2σ_s²),
    // m = all pairs (a pair at p = 0 can open by at most h), and the same with a and b swapped. A jump is a finite step however small h
    // is; this bound is O(h). Three step sizes through the old jump at cy ≈ 0.1113 (d.cpp: 0.16–0.20 nats per 1e-5 step); the largest
    // |ΔE|/h must stay below the bound's slope at every h (it shrinks with the step).
    {
#ifdef NI_RED_OLD
        rc::ai::beam::ForeignBox cfb, tfb;
        cfb.solid = load_neighbour_solid(dir + "/chair.concept.toml");
        tfb.solid = load_neighbour_solid(dir + "/table.concept.toml");
        const parts::Table chairT = table_of(cfb), tableT = table_of(tfb);
        const Th to = theta(0, 0, 0.75, 1.2, 0.8, 0.0);
#endif
        Th sd; sd << 0.05, 0.05, 0.05, 0.05, 0.05, 1.0;
        const auto nb_at = [&](double cy) { return std::vector<Nb>{{theta(0.1, cy, 0.80, 0.483, 0.483, 0.3), sd, chairT, floor0}}; };
        const auto bound_from = [&](const Projection& r, double cy, double h)
        {
            const auto p = all_p(r.theta, tableT, floor0, nb_at(cy));
            double sp = 0.0;
            for (const double x : p) sp += x;
            return h * sp / (sig * sig) + double(p.size()) * h * h / (2.0 * sig * sig);
        };
        // one sweep: the largest |ΔE| per step, its location, and the largest ratio to the derived bound (asserted ≤ 1 at every step)
        struct Sweep { double max_dE = 0.0, at = 0.0, worst = 0.0; };
        const auto sweep = [&](double lo, double hi, double h)
        {
            Sweep o;
            Projection prev = proj(to, P0, tableT, floor0, nb_at(lo), sig);
            const int n = int(std::lround((hi - lo) / h));
            for (int i = 1; i <= n; ++i)
            {
                const double a = lo + h * (i - 1), b = lo + h * i;
                const Projection cur = proj(to, P0, tableT, floor0, nb_at(b), sig);
                const double up = bound_from(prev, a, h), dn = bound_from(cur, b, h);
                const double dE = cur.E - prev.E;
                o.worst = std::max(o.worst, dE > 0.0 ? dE / up : -dE / dn);
                if (std::abs(dE) > o.max_dE) { o.max_dE = std::abs(dE); o.at = a; }
                CHECK(dE <= up * (1.0 + 1e-9) + detail::kLmTol and -dE <= dn * (1.0 + 1e-9) + detail::kLmTol);
                prev = cur;
            }
            std::printf("  projection_continuity cy [%.5f, %.5f] step %.0e: max |ΔE| %.4g at cy %.5f (%.4g per m), max |ΔE| / derived bound %.3g\n", lo, hi,
                        h, o.max_dE, o.at, o.max_dE / h, o.worst);
            return o;
        };
        const Sweep coarse = sweep(0.0, 0.40, 1e-3);
        sweep(0.1110, 0.1115, 1e-5);   // the old in-recursion term's jump (d.cpp: 0.16–0.20 nats per 1e-5 step at cy 0.11128)
        // zoom on the steepest step of the coarse sweep: the largest |ΔE| per step must shrink with the step (Lipschitz, not a jump)
        const Sweep mid = sweep(coarse.at - 5e-4, coarse.at + 1.5e-3, 1e-4);
        const Sweep fine = sweep(mid.at - 5e-5, mid.at + 1.5e-4, 1e-5);
        CHECK(coarse.max_dE > 0.0 and mid.max_dE < coarse.max_dE and fine.max_dE < mid.max_dE);
#ifndef NI_RED_OLD
        {   // brute force at the steepest point (as projection_global)
            const std::vector<Nb> nb = nb_at(fine.at);
            const Projection r = proj(to, P0, tableT, floor0, nb, sig);
            std::vector<FixedNeighbour> fx{fixed_neighbour(nb[0].th, chairT, floor0)};
            const detail::Projector pr(to, P0.inverse(), tableT, floor0, fx, sig);
            std::mt19937 rng(777);
            std::normal_distribution<double> N01;
            const Eigen::LLT<M6> L(P0);
            double brute = pr.F(to);
            for (int s2 = 0; s2 < 400; ++s2)
            {
                Th z;
                for (int k = 0; k < 6; ++k) z(k) = N01(rng);
                Th st = to + 3.0 * Th(M6(L.matrixL()) * z);
                st(5) = to(5);   // R14: the yaw held at ŷaw
                brute = std::min(brute, pr.lm(st, false).second);
            }
            std::printf("  projection_continuity brute force at cy %.5f: E %.10g, brute %.10g\n", fine.at, r.E, brute);
            CHECK(r.E <= brute + detail::kLmTol * std::max(1.0, brute));
        }
#endif
    }
    // front_mode_not_softened (issue 2): an UNDECIDED-front neighbour publishes its marginal yaw std (the quarter-turn spread, ~1.9 rad)
    // while its within-mode σ is sharp. (a) Its published std does not enter this agent's solve (it is held fixed at its published pose;
    // its own agent yields its share with its own within-mode P): the projection against it is bit-identical to the one against the
    // same neighbour publishing 0.01 rad — the old in-recursion profile was 1000× softer at 1.9 (E 4.36 → 0.0035 at cy 0.25).
    // (b) The derivable answer, two boxes alternating as two agents do: A (1 × 1 × 1 at the origin, P_a) and B (at y = 0.95, its
    // WITHIN-mode P_b with a 0.01 rad yaw σ; it publishes 1.9). Each solves its block against the other's last published pose. The
    // fixed point is the joint minimiser: Δθ_a = −P_a n_a λ, Δθ_b = −P_b n_b λ, λ = p̂/(σ_s² + g_a + g_b) — B pushes like a decided
    // neighbour, by its within-mode covariance. The round contracts by ρ = s_a s_b (s = g/(g + σ_s²)); the error after the last round
    // is within the a-posteriori bound ρ/(1−ρ)·|last change| + the solver's resolution.
    {
#ifdef NI_RED_OLD
        rc::ai::beam::ForeignBox cfb, tfb;
        cfb.solid = load_neighbour_solid(dir + "/chair.concept.toml");
        tfb.solid = load_neighbour_solid(dir + "/table.concept.toml");
        const parts::Table chairT = table_of(cfb), tableT = table_of(tfb);
        const Th to = theta(0, 0, 0.75, 1.2, 0.8, 0.0);
#endif
        Th decided = Th::Constant(0.01), undecided = decided;
        undecided(5) = 1.9;
        const Th ch = theta(0.1, 0.25, 0.80, 0.483, 0.483, 0.3);
        const Projection r1 = proj(to, P0, tableT, floor0, {{ch, decided, chairT, floor0}}, sig);
        const Projection r2 = proj(to, P0, tableT, floor0, {{ch, undecided, chairT, floor0}}, sig);
        std::printf("  front_mode (a): E decided %.6g, undecided %.6g; θ_pub identical %d\n", r1.E, r2.E, int(r1.theta == r2.theta));
        CHECK(r1.E > 0.0 and r1.E == r2.E and r1.theta == r2.theta);

        const parts::Table B{};
        const Th a_hat = theta(0, 0, 1, 1, 1, 0), b_hat = theta(0, 0.95, 1, 1, 1, 0);
        M6 Pa = M6::Zero(), Pb = M6::Zero();
        Pa.diagonal() << 0.03 * 0.03, 0.03 * 0.03, 0.01 * 0.01, 0.03 * 0.03, 0.03 * 0.03, 0.02 * 0.02;
        Pb.diagonal() << 0.02 * 0.02, 0.02 * 0.02, 0.01 * 0.01, 0.02 * 0.02, 0.02 * 0.02, 0.01 * 0.01;
        const double sgm = 0.01, p_hat = 0.05;
        const Th na = theta(0, 1, 0, 0, 0.5, 0), nbb = theta(0, -1, 0, 0, 0.5, 0);
        CHECK((grad_p(a_hat, B, floor0, {{b_hat, undecided, B, floor0}}, 0) - na).norm() < 1e-8);
        CHECK((grad_p(b_hat, B, floor0, {{a_hat, decided, B, floor0}}, 0) - nbb).norm() < 1e-8);
        const double ga = na.dot(Pa * na), gb = nbb.dot(Pb * nbb), s2 = sgm * sgm;
        const double lam = p_hat / (s2 + ga + gb), rho = ga / (ga + s2) * gb / (gb + s2);
        Th a_pub = a_hat, b_pub = b_hat, a_prev = a_hat;
        const int rounds = int(std::ceil(std::log(detail::kLmTol / p_hat) / std::log(rho))) + 2;
        for (int k = 0; k < rounds; ++k)
        {
            a_prev = a_pub;
            a_pub = proj(a_hat, Pa, B, floor0, {{b_pub, undecided, B, floor0}}, sgm).theta;
            b_pub = proj(b_hat, Pb, B, floor0, {{a_pub, decided, B, floor0}}, sgm).theta;
        }
        const Th wa = -Pa * na * lam, wb = -Pb * nbb * lam;
        const double tol_a = rho / (1.0 - rho) * mahal(a_pub - a_prev, Pa) + solver_tol_M(Pa, p_hat, sgm, 1) * double(rounds);
        const double tol_b = rho / (1.0 - rho) * mahal(a_pub - a_prev, Pb) + solver_tol_M(Pb, p_hat, sgm, 1) * double(rounds);
        const double ea = mahal(a_pub - a_hat - wa, Pa), eb = mahal(b_pub - b_hat - wb, Pb);
        std::printf("  front_mode (b): %d rounds (ρ %.3f): A Δcy %.6g (want %.6g, err %.3g σ ≤ %.3g), B Δcy %.6g (want %.6g, err %.3g σ ≤ %.3g); "
                    "residual p %.3g (want %.3g)\n", rounds, rho, a_pub(1) - a_hat(1), wa(1), ea, tol_a, b_pub(1) - b_hat(1), wb(1), eb, tol_b,
                    max_pen(a_pub, B, floor0, {{b_pub, decided, B, floor0}}), s2 * lam);
        CHECK(ea <= tol_a and eb <= tol_b);
    }
    // hanging_H_column (final-review I2, on the projection): a HANGING own class translates with its top H (z ∈ [H − e, H], e the class
    // extent). A hood (its manifest solid, e = 0.50) with its underside 2 cm into a fixed box below (top 0.90), the footprint well inside,
    // so z is the active axis and ∂p/∂H = −1: raising H lifts the underside. Closed form (one pair, linear, P diagonal): ΔH =
    // P_HH p̂/(σ_s² + P_HH), the other DOF unmoved (∂p/∂them = 0), the yaw held (R14). With the underside held (the pre-I2 error)
    // ∂p/∂H would be 0 and H could not move.
    {
        rc::ai::beam::ForeignBox hb;
        hb.solid = load_neighbour_solid(dir + "/hood.concept.toml");
        CHECK(hb.solid.known and hb.solid.hangs);
        CHECK(not load_neighbour_solid(dir + "/table.concept.toml").hangs);
        const parts::Table hoodT = table_of(hb), boxT{};
        const ZBase hang = ZBase::hanging(0.50);
        const Th box = theta(0, 0, 0.90, 1.2, 0.6, 0), hood = theta(0, 0, 1.38, 0.9, 0.5, 0);
        const std::vector<Nb> nb{{box, Th::Constant(0.01), boxT, floor0}};
        const double p_hat = max_pen(hood, hoodT, hang, nb);
        const Projection r = proj(hood, P0, hoodT, hang, nb, sig);
        const double want = P0(2, 2) * p_hat / (sig * sig + P0(2, 2));
        Th wantv = hood; wantv(2) += want;
        const double err = mahal(r.theta - wantv, P0), tol = solver_tol_M(P0, p_hat, sig, 1);
        std::printf("  hanging_H_column: p̂ %.4f, ΔH %.6g (want %.6g), err %.3g σ ≤ %.3g\n", p_hat, r.theta(2) - hood(2), want, err, tol);
        CHECK(std::abs(p_hat - 0.02) < 1e-12);
        CHECK(err <= tol);
        // a hanging NEIGHBOUR: its solid sits on [H − e, H] (its RT origin is its underside, height_m = e): the box (top 0.90) under a hood
        // published at underside 0.88 penetrates it by 2 cm on z
        rc::ai::beam::ForeignBox hn = hb;
        hn.c = {0.0f, 0.0f}; hn.z0 = 0.88f; hn.H = 0.50f; hn.w = 0.9f; hn.h = 0.5f; hn.yaw = 0.0f;
        const auto S = solid_of(theta(0, 0, double(hn.z0) + double(hn.H), 0.9, 0.5, 0), hoodT, neighbour_base(hn).at(double(hn.z0) + double(hn.H)));
        double zlo = 1e9;
        for (const auto& b : S) zlo = std::min(zlo, b.z0);
        CHECK(std::abs(zlo - double(hn.z0)) < 1e-6);
        CHECK(std::abs(max_pen(box, boxT, floor0, {{theta(0, 0, double(hn.z0) + double(hn.H), 0.9, 0.5, 0), Th::Zero(), hoodT, neighbour_base(hn)}})
                       - (0.90 - double(hn.z0))) < 1e-6);
    }
    // straddle_published (R7 on the published pose): the backrest STRADDLES the top's edge y = 0.4 (its centre on the edge): the
    // projection moves the chair out across the edge (+y), and the published depth obeys the legality bound p ≤ σ_s|θ_L − θ̂|_{P⁻¹} at
    // the nearest legal pose along +y (see belief case (2)); centred under the top (z the smallest depth via the backrest top, 0.15 <
    // 0.2215 out through the far edge) the projection lowers H and does not move (cx, cy) (R7: the profile's correct answer).
    {
        const Th own = theta(0, 0.4 - 0.442 * 0.465, 0.85, 0.5, 0.465, 0);
        const Projection r = proj(own, P0, chair, floor0, top_nb, sig);
        double lo = 0.0, hi = 0.5;
        for (int it = 0; it < 200 and hi - lo > 1e-12; ++it)
        {
            const double mid = 0.5 * (lo + hi);
            Th t = own; t(1) += mid;
            (max_pen(t, chair, floor0, top_nb) > 0.0 ? lo : hi) = mid;
        }
        Th legal = own; legal(1) += hi;
        const double bound = sig * mahal(legal - own, P0);
        std::printf("  straddle_published: p̂ %.4f → p %.5f ≤ %.5f, Δcy %+.5f\n", r.p_hat, r.p_pub, bound, r.theta(1) - own(1));
        CHECK(r.theta(1) > own(1));
        CHECK(r.p_pub <= bound * (1.0 + 1e-9));
        // centred under the top: R7's "push on H only" was the in-recursion term's LOCAL gradient (the z depth, 0.15, is the smallest axis
        // at θ̂). The projection is the GLOBAL minimiser of F_o, and with this P (σ_H 1.5 cm, σ_xy 3 cm) clearing z costs (0.15/0.015)²
        // where a sideways move is cheaper — so only the legality bound is asserted, against BOTH single-coordinate legal poses (lower H
        // until the backrest clears the underside; move +y until it clears the near edge): p ≤ σ_s·min |θ_L − θ̂|_{P⁻¹}.
        const Th centred = theta(0, 0, 0.85, 0.5, 0.465, 0);
        const Projection c = proj(centred, P0, chair, floor0, top_nb, sig);
        const auto legal_along = [&](int k, double sgn)
        {
            double a = 0.0, b2 = 1.0;
            for (int it = 0; it < 200 and b2 - a > 1e-12; ++it)
            {
                const double mid = 0.5 * (a + b2);
                Th t = centred; t(k) += sgn * mid;
                (max_pen(t, chair, floor0, top_nb) > 0.0 ? a : b2) = mid;
            }
            Th t = centred; t(k) += sgn * b2;
            return sig * mahal(t - centred, P0);
        };
        const double cb = std::min(legal_along(2, -1.0), legal_along(1, +1.0));
        std::printf("  centred under the top: p̂ %.4f → p %.5f ≤ %.5f; ΔH %+.5f Δ(cx, cy) (%+.4f, %+.4f)\n", c.p_hat, c.p_pub, cb, c.theta(2) - centred(2),
                    c.theta(0) - centred(0), c.theta(1) - centred(1));
        CHECK(c.p_pub < c.p_hat and c.p_pub <= cb * (1.0 + 1e-9));
    }

    // ── NI1 v3 (rulings R14–R15 + the controller's ruling): yaw out, cascade escapes, reach, memo, atomic solid write ──
    std::printf("── NI1 v3 ──\n");
#ifndef NI_RED_OLD
    {
        rc::ai::beam::ForeignBox nfb;
        nfb.solid = load_neighbour_solid(dir + "/nightstand.concept.toml");
        CHECK(nfb.solid.known);
        const parts::Table nsT = table_of(nfb);
        const auto Pd = [](double sxy, double sH, double swh, double syaw)
        {
            M6 P = M6::Zero();
            P.diagonal() << sxy * sxy, sxy * sxy, sH * sH, swh * swh, swh * swh, syaw * syaw;
            return P;
        };
        const double s01 = 0.01;   // σ_s = Model.ModelSigmaM, every countable class
        // The agents' iteration has REACHED A FIXED POINT when one more round moves no object by more than its block solver's resolution
        // (solver_tol_M: the LM stop length plus the central-difference rounding, per pair). A limit cycle never does.
        const auto resolution = [&](const std::vector<Obj>& o, const std::vector<Th>& x)
        {
            // solver_tol_M's p̂ bounds the multiplier λ = p/σ_s² of a block solve: the largest depth the blocks start from — at the
            // data-only means (where every pair's depth is largest before anyone yields) and at the current iterate
            double r = 0.0;
            std::vector<Th> hats;
            for (const auto& ob : o) hats.push_back(ob.hat);
            std::vector<double> p, ph;
            joint_pairs(x, o, p);
            joint_pairs(hats, o, ph);
            double pm = 0.0;
            for (const double v : p) pm = std::max(pm, v);
            for (const double v : ph) pm = std::max(pm, v);
            double c = 1.0;   // the scene's coordinate scale
            for (const auto& xi : x) c = std::max(c, xi.head<5>().cwiseAbs().maxCoeff());
            for (const auto& ob : o) r = std::max(r, solver_tol_M(ob.P, pm, s01, int(p.size()), c));
            return r;
        };
        // The agents' schedules on fixed data-only beliefs: JACOBI (every agent solves against the others' poses of the previous round)
        // or GAUSS–SEIDEL in a given order. The iteration has REACHED A FIXED POINT when one more round moves no object by more than
        // its block solver's resolution (above); a limit cycle never does. Its distance to the fixed point is then bounded a posteriori
        // by the contraction, ρ/(1 − ρ)·|last step| (ρ the per-round ratio of the steps over the last rounds above resolution, the
        // largest of them), plus that resolution; the joint LM's own resolution is kLmTol.
        struct Run { std::vector<Th> x; int rounds = 0; bool converged = false; double tol = 0.0, rho = 0.0; };
        const auto iterate = [&](const std::vector<Obj>& o, const std::vector<std::size_t>& gs_order)
        {
            Run r;
            for (const auto& ob : o) r.x.push_back(ob.hat);
            std::vector<double> steps;
            for (; r.rounds < 5000 and not r.converged; ++r.rounds)
            {
                const auto prev = r.x;
                if (gs_order.empty())
                    for (std::size_t i = 0; i < o.size(); ++i) r.x[i] = block_solve(i, prev, o, s01);
                else
                    for (const std::size_t i : gs_order) r.x[i] = block_solve(i, r.x, o, s01);
                steps.push_back(max_mahal5(r.x, prev, o));
                r.converged = steps.back() <= resolution(o, r.x);
            }
            double rho = 0.0;
            for (std::size_t k = steps.size() >= 6 ? steps.size() - 6 : 1; k < steps.size(); ++k)
                if (steps[k - 1] > resolution(o, r.x)) rho = std::max(rho, steps[k] / steps[k - 1]);
            r.tol = (rho < 1.0 ? rho / (1.0 - rho) * steps.back() : std::numeric_limits<double>::infinity()) + resolution(o, r.x) + detail::kLmTol;
            r.rho = rho;
            return r;
        };
        const auto yaws_are_data = [](const std::vector<Obj>& o, const std::vector<Th>& x)
        {
            bool ok = true;
            for (std::size_t i = 0; i < o.size(); ++i) ok = ok and x[i](5) == o[i].hat(5);
            return ok;
        };
        // (a) SIMULTANEOUS (Jacobi) updates with different data yaws: the reviewers' p_jac2 (a chair over a table, its yaw 0.02/0.05/0.1
        //     off the table's) and p_jac3 (+ a nightstand) scenes. v2's relative-yaw kink made a period-2 limit cycle here. Asserted: a
        //     fixed point within the round cap, the published yaws the data-only ones bit for bit, and the fixed point IS the joint MAP
        //     of the translation/size problem (the independent joint LM over all 5n DOF, from the data-only means and from the fixed
        //     point): F's KKT rows are the blocks' stationarity, so a fixed point of the agents is a stationary point of F.
        const auto check_jacobi = [&](const std::vector<Obj>& o, const char* name)
        {
            const Run r = iterate(o, {});
            double Fj = 0.0;
            const auto J = joint_map(o, r.x, s01, &Fj);
            const double err = max_mahal5(r.x, J, o);
            std::printf("  (a) Jacobi %s: %d rounds, converged %d; F %.8f joint MAP %.8f; |x − x_MAP| %.3g σ ≤ %.3g; yaws = data %d\n", name,
                        r.rounds, int(r.converged), joint_F(r.x, o, s01), Fj, err, r.tol, int(yaws_are_data(o, r.x)));
            CHECK(r.converged);
            CHECK(yaws_are_data(o, r.x));
            CHECK(err <= r.tol);
        };
        for (const double dy : {0.02, 0.05, 0.1})
            check_jacobi({{theta(0, 0.15, 0.8, 0.483, 0.483, dy), Pd(0.03, 0.015, 0.03, 0.1), chairT},
                          {theta(0, 0, 0.75, 1.2, 0.8, 0), Pd(0.03, 0.015, 0.03, 0.1), tableT}},
                         dy == 0.02 ? "chair/table dy .02" : dy == 0.05 ? "chair/table dy .05" : "chair/table dy .10");
        check_jacobi({{theta(0, 0.45, 0.8, 0.483, 0.483, 0.1), Pd(0.04, 0.015, 0.03, 0.1), chairT},
                      {theta(0, 0, 0.75, 1.2, 0.8, 0), Pd(0.04, 0.015, 0.03, 0.1), tableT},
                      {theta(0.1, 0.75, 0.55, 0.45, 0.45, 0.0), Pd(0.04, 0.015, 0.03, 0.1), nsT}},
                     "chair/table/nightstand");
        // (b) ORDER INDEPENDENCE (p_kink2): Gauss–Seidel chair-first and table-first reach the same point, the joint MAP (v2: the two
        //     orders stalled on different relative-yaw kinks, 0.5 σ_yaw apart). Each run within its own bound of the MAP, so the two
        //     within the sum of the bounds.
        for (const double dy : {0.02, 0.05, 0.1})
            for (const double cy : {0.15, 0.2})
            {
                const std::vector<Obj> o{{theta(0, cy, 0.8, 0.483, 0.483, dy), Pd(0.03, 0.015, 0.03, 0.1), chairT},
                                         {theta(0, 0, 0.75, 1.2, 0.8, 0), Pd(0.03, 0.015, 0.03, 0.1), tableT}};
                const Run cf = iterate(o, {0, 1}), tf = iterate(o, {1, 0});
                const auto J = joint_map(o, cf.x, s01);
                const double d = max_mahal5(cf.x, tf.x, o), ec = max_mahal5(cf.x, J, o), et = max_mahal5(tf.x, J, o);
                std::printf("  (b) dy %.2f cy %.2f: chair-first vs table-first %.3g σ ≤ %.3g; to the joint MAP %.3g ≤ %.3g, %.3g ≤ %.3g; chair cy "
                            "%.6f / %.6f, table cy %.6f / %.6f\n", dy, cy, d, cf.tol + tf.tol, ec, cf.tol, et, tf.tol, cf.x[0](1), tf.x[0](1),
                            cf.x[1](1), tf.x[1](1));
                CHECK(cf.converged and tf.converged);
                CHECK(yaws_are_data(o, cf.x) and yaws_are_data(o, tf.x));
                CHECK(ec <= cf.tol and et <= tf.tol and d <= cf.tol + tf.tol);
            }
        // (c) an ASYNCHRONOUS schedule (p_async): two agents with different periods and ±10 ms jitter; each reads the graph at its cycle
        //     start and publishes 0.8 period later. v2 flipped the table's published yaw 30–66 times in 10 s. The run lasts long enough
        //     for the synchronous iteration to have converged: the same scene's Jacobi rounds, each mapped to two periods of the SLOWER
        //     agent (an agent's input is at most one of its neighbour's periods old, plus its own), then a 10 s window. Asserted over
        //     that window: the published poses do not move (every sample within the block resolution of the last), the yaws are the data's
        //     bit for bit, and the pose is the joint MAP (within the same scene's Jacobi bound, plus the resolution: an asynchronous
        //     iteration of the same contraction has the same fixed point).
        {
            const std::vector<Obj> o{{theta(0, 0.15, 0.8, 0.483, 0.483, 0.05), Pd(0.03, 0.015, 0.03, 0.1), chairT},
                                     {theta(0, 0, 0.75, 1.2, 0.8, 0), Pd(0.03, 0.015, 0.03, 0.1), tableT}};
            const Run ref = iterate(o, {});
            const auto J = joint_map(o, ref.x, s01);
            for (const auto [T0, T1] : {std::pair{100.0, 130.0}, std::pair{100.0, 333.0}})
            {
                std::mt19937 rng(3);
                std::uniform_real_distribution<double> jit(-10.0, 10.0);
                std::vector<Th> g{o[0].hat, o[1].hat};
                double next[2] = {0.0, 37.0};
                const double per[2] = {T0, T1};
                struct Ev { double at; std::size_t i; Th v; };
                std::vector<Ev> pend;
                std::vector<std::vector<Th>> tail;
                const double settle = 2.0 * double(ref.rounds) * std::max(T0, T1), end = settle + 10000.0;
                for (double now = 0.0; now < end; now += 1.0)
                {
                    for (auto it = pend.begin(); it != pend.end();)
                        if (it->at <= now) { g[it->i] = it->v; it = pend.erase(it); } else ++it;
                    for (std::size_t i = 0; i < 2; ++i)
                        if (now >= next[i]) { pend.push_back({now + 0.8 * per[i], i, block_solve(i, g, o, s01)}); next[i] += per[i] + jit(rng); }
                    if (now > settle and std::fmod(now, 50.0) == 0.0) tail.push_back(g);
                }
                double spread = 0.0;
                bool yaw_ok = true;
                for (const auto& x : tail) { spread = std::max(spread, max_mahal5(x, tail.back(), o)); yaw_ok = yaw_ok and yaws_are_data(o, x); }
                const double err = max_mahal5(tail.back(), J, o), res = resolution(o, tail.back());
                std::printf("  (c) async %.0f/%.0f ms ±10, %.0f s: last 10 s spread %.3g σ (resolution %.3g), yaws = data %d; |x − x_MAP| %.3g σ ≤ %.3g\n", T0, T1, end / 1000.0,
                            spread, res, int(yaw_ok), err, ref.tol + res);
                CHECK(spread <= res);
                CHECK(yaw_ok);
                CHECK(err <= ref.tol + res);
            }
        }
        // (e) CASCADE ESCAPE (review A-I1): an escape out of the neighbour penetrated at θ̂ lands in another that θ̂ does not touch; the
        //     escapes of THAT pair must be tried from the best point. The reviewers' p_global2 scenes (own 0.5 × 0.5 × 1 box, 3 fixed
        //     boxes), iteration 131 (their miss with the yaw free) and 112 (the one that misses with the yaw held, R14, and no cascade:
        //     E 2.499 against 2.073). Brute force on the SAME problem (yaw at ŷaw): 300 LM descents from Gaussian starts (2.5·P^{½})
        //     and LM from a 41 × 41 translation grid (5 cm). Asserted: E ≤ brute + the LM resolution, the yaw is ŷaw bit for bit.
        {
            const parts::Table B{};
            struct Scene { int it; double yaw, sxy, syaw; std::array<std::array<double, 5>, 3> nb; };
            const Scene scenes[] = {
                {131, 0.079843805834809503, 0.056742517482291324, 0.55959436719998656,
                 {{{-0.23911208492993288, -0.4403156491878058, 0.65104188470176938, 0.55424013350200707, -0.4366333964244361},
                   {-0.1451996946913531, 0.44747193333232532, 0.65074229546372053, 0.43293310602436014, -0.5905330309032879},
                   {0.39745097613822983, -0.41741272203854957, 0.44239313763621341, 0.31912843415082848, 0.93315772715714529}}}},
                {112, 0.12346765470485815, 0.20436197303683173, 0.41180374778065948,
                 {{{0.53447939020108004, 0.13474514592317452, 0.69315816732941582, 0.4728645021064582, 0.2410880045481506},
                   {-0.33987943778005558, 0.4865279989459167, 0.58590758517261599, 0.40723871741850054, -0.094407788736998788},
                   {-0.59303622647646714, -0.088997671459894762, 0.48482949341146203, 0.59343865020394038, 0.66268275882541761}}}}};
            for (const auto& sc : scenes)
            {
                const Th own = theta(0, 0, 1, 0.5, 0.5, sc.yaw);
                const M6 P = Pd(sc.sxy, 0.01, 0.01, sc.syaw);
                std::vector<FixedNeighbour> f;
                for (const auto& n : sc.nb) f.push_back(fixed_neighbour(theta(n[0], n[1], 1, n[2], n[3], n[4]), B, floor0));
                const Projection r = project(own, P, B, floor0, f, s01);
                const detail::Projector pr(own, P.inverse(), B, floor0, f, s01);
                std::mt19937 rng(std::uint32_t(sc.it));
                std::normal_distribution<double> N01;
                const M6 L = Eigen::LLT<M6>(P).matrixL();
                double brute = pr.F(own);
                for (int s = 0; s < 300; ++s)
                {
                    Th z;
                    for (int k = 0; k < 6; ++k) z(k) = N01(rng) * 2.5;
                    Th st = own + L * z;
                    st(5) = own(5);
                    brute = std::min(brute, pr.lm(st, false).second);
                }
                for (int a = -20; a <= 20; ++a)
                    for (int b = -20; b <= 20; ++b)
                    {
                        Th st = own; st(0) += 0.05 * a; st(1) += 0.05 * b;
                        brute = std::min(brute, pr.lm(st, false).second);
                    }
#ifdef NI_RED_V2
                const int rounds = 1;
#else
                const int rounds = r.rounds;
#endif
                std::printf("  (e) cascade, p_global2 it %d: %d pairs at θ̂, E %.6f brute %.6f (gap %.3g), %d escape rounds, %d LM runs, yaw = ŷaw %d\n", sc.it,
                            r.pen_pairs, r.E, brute, r.E - brute, rounds, r.starts, int(r.theta(5) == own(5)));
                CHECK(r.pen_pairs > 0);
                CHECK(r.E <= brute + detail::kLmTol * std::max(1.0, brute));
                CHECK(r.theta(5) == own(5));
            }
        }
        // (f) COST and the MEMO (p_cpu): a chair (0.483 × 0.483, yaw 0.3, σ_xy 5 cm, σ_yaw 0.2) against a table and a bed (+ a nightstand),
        //     four penetrating pairs. The time per solve is reported (no bound: it is a measurement, not a property). Asserted: the
        //     memo returns the stored answer, bit for bit and without a solve, on inputs that recur bit for bit, and solves again when
        //     one input moves by one ulp (exact, no threshold); a neighbour out of reach (10 m away) is left out of the solve and the
        //     answer is the one without it, bit for bit.
        {
            rc::ai::beam::ForeignBox bfb;
            bfb.solid = load_neighbour_solid(dir + "/bed.concept.toml");
            CHECK(bfb.solid.known);
            const parts::Table bedT = table_of(bfb);
            const Th own = theta(0.0, 0.45, 0.8, 0.483, 0.483, 0.3);
            const M6 P = Pd(0.05, 0.015, 0.03, 0.2);
            for (const int nn : {2, 3})
            {
                std::vector<FixedNeighbour> f{fixed_neighbour(theta(0, 0, 0.75, 1.2, 0.8, 0), tableT, floor0),
                                              fixed_neighbour(theta(0.0, 1.6, 0.6, 1.6, 2.0, 0.05), bedT, floor0)};
                if (nn == 3) f.push_back(fixed_neighbour(theta(0.55, 0.5, 0.55, 0.45, 0.45, 0.7), nsT, floor0));
                Projection r;
                const auto t0 = std::chrono::steady_clock::now();
                constexpr int kReps = 5;
                for (int i = 0; i < kReps; ++i) r = project(own, P, chairT, floor0, f, s01);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;
#ifdef NI_RED_V2
                std::printf("  (f) %d neighbours: %d pairs at θ̂, %d LM runs, %.2f ms per solve; NO MEMO in v2\n", nn, r.pen_pairs, r.starts, ms);
                CHECK(not "a05c8473 has no projection memo");
#else
                ProjectionMemo memo;
                const Projection m1 = project(own, P, chairT, floor0, f, s01, memo);
                const auto t1 = std::chrono::steady_clock::now();
                const Projection m2 = project(own, P, chairT, floor0, f, s01, memo);
                const double ms_hit = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                Th own2 = own;
                own2(0) = std::nextafter(own2(0), 1.0);
                const Projection m3 = project(own2, P, chairT, floor0, f, s01, memo);
                auto f_far = f;
                f_far.push_back(fixed_neighbour(theta(10.0, 0.0, 0.75, 1.2, 0.8, 0), tableT, floor0));
                const Projection rf = project(own, P, chairT, floor0, f_far, s01);
                std::printf("  (f) %d neighbours: %d pairs at θ̂, %d in reach, %d LM runs in %d rounds, %.2f ms per solve; memo: miss %d, hit %d (%.4f ms, "
                            "identical %d), 1-ulp change re-solved %d; far neighbour: in reach %d of %d, identical %d\n", nn, r.pen_pairs, r.reach_nbs,
                            r.starts, r.rounds, ms, int(not m1.memo_hit), int(m2.memo_hit), ms_hit, int(m2.theta == m1.theta and m2.E == m1.E),
                            int(not m3.memo_hit), rf.reach_nbs, int(f_far.size()), int(rf.theta == r.theta and rf.E == r.E));
                CHECK(r.pen_pairs > 0);
                CHECK(not m1.memo_hit and m1.theta == r.theta);
                CHECK(m2.memo_hit and m2.theta == m1.theta and m2.E == m1.E);
                CHECK(not m3.memo_hit);
                CHECK(rf.reach_nbs == r.reach_nbs and rf.theta == r.theta and rf.E == r.E);
#endif
            }
        }
        // (d) the ATOMIC SOLID WRITE (R15) and the ADJUSTING GATE (R18; reviews v3-P1 C1, v3.1 I1). Two agents, chair and table
        //     (the reviewer's p_gate2 / p_gate_async scenes: the chair's data 15 cm from the table's centre, σ_xy 1–10 cm) at LIVE
        //     room coordinates (cx, cy ≈ 2.7, 3.4 m: the float ulp is ~0.24–0.48 µm there), each cycle projecting against the OTHER's
        //     solid AS WRITTEN on the graph (floats: the RT translation + yaw and width/depth/height, what refresh_neighbours reads)
        //     and writing its own through the agent's gate (countable_solid_write.h, at the resolution step_write_model passes:
        //     (1 − ρ)·3 mm while the projection is active, ρ its Projection::rho_bound). Schedules: Gauss–Seidel chair-first and
        //     table-first, and the asynchronous one of (c) (periods 100/130 and 100/333 ms ±10 ms, phase offsets 0/37/63 ms). Each run
        //     lasts until the graph is QUIET: a full round (Gauss–Seidel) or two cycles of each agent (async) with no write. Asserted:
        //   (d1) the written solid is never MIXED: at every write it is, field for field, ONE published state of that agent;
        //   (d2) the graph goes QUIET, every written solid within what the gate may hold back (`held`) and the float of its agent's
        //        published state; for Gauss–Seidel within K rounds that write: a write round needs some agent's answer to move by
        //        more than the gate's e (in σ: e_σ = e/√λmax(C)), so |w − x*| > e_σ/(1 + ρ), and each write round contracts |w − x*|
        //        by ρ from e₀ = |x̂ − x*| ⇒ K = ⌈log(e_σ/((1 + ρ)e₀))/log ρ⌉ + 1;
        //   (d3) the WRITTEN fixed point is the joint MAP, in every schedule. A quiet graph w is held by the gate: |w − fl(T w)| ≤
        //        held, T the agents' map. With x* = T(x*) and T a contraction of ratio ρ (the same scene's Gauss–Seidel ρ, measured as
        //        (b) measures it), |w − x*| ≤ held + q + res + ρ|w − x*| ⇒ |w − x*| ≤ (held + q + res)/(1 − ρ), q the float rounding of
        //        the written coordinates (½ ulp each, in σ) and res the block solver's resolution; plus the joint LM's own kLmTol.
        //        R18 makes held/(1 − ρ) ≈ 3 mm: the normal-motion resolution. With a 3 mm gate (a1057c62) the agents froze 0.5 σ off
        //        the MAP, order- and schedule-dependent; with R17's solver-resolution gate (4232d623) the floats at room coordinates
        //        held a period-2 cycle that wrote for ever.
        //   (d4) θ̂ CHANGES EVERY UPDATE (live: 0 memo hits). From the quiet graph, every round each agent's θ̂ is redrawn — (i) a
        //        few ulps off (the data changing below any resolution), (ii) N(θ̂, P), at its own σ — and the writes over N rounds
        //        are bounded by the motion of the data: on a piece the block solve is the prox of a convex F_o, NONEXPANSIVE in θ̂ in
        //        the P-metric, and follows a neighbour's move by at most its share s ≤ ρ; so the published path length of both
        //        agents is ≤ κ·Σ|Δθ̂|/(1 − ρ) (κ = max √cond(C), the metric change; the yaw, which passes through, by its corner
        //        motion ½·diag·|Δyaw|), and each write consumes more than e of it: W ≤ κ·Σ|Δθ̂|/((1 − ρ)·e) + 2 (the gate's lag).
        //        And when the data stay within r of θ̂ with 2κr/(1 − ρ) < (1 − ρ)·3 mm, no two published states can differ by R18's
        //        resolution: W ≤ 2, the lag alone — (i) must then STOP (R17 rewrote every update). (ii) moves the data by σ every
        //        update: it is written at the rate the 3 mm normal-motion gate writes the same data (reported), within the path
        //        bound.
        {
            struct Graph { float cx, cy, w, h, H, yaw; };   // what a neighbour reads
            const auto as_theta = [](const Graph& g) { return theta(g.cx, g.cy, g.H, g.w, g.h, g.yaw); };
            const auto as_graph = [](const Th& t) { return Graph{float(t(0)), float(t(1)), float(t(3)), float(t(4)), float(t(2)), float(t(5))}; };
            const auto same = [](const Graph& a, const Graph& b) { return a.cx == b.cx and a.cy == b.cy and a.w == b.w and a.h == b.h and a.H == b.H and a.yaw == b.yaw; };
            // the float rounding of a written state, in σ: ½ ulp per coordinate, in the object's conditional metric
            const auto q_of = [](const Obj& ob, const Graph& g)
            {
                const auto half_ulp = [](float v) { return 0.5 * double(std::nextafter(std::abs(v), std::numeric_limits<float>::infinity()) - std::abs(v)); };
                Eigen::Matrix<double, 5, 1> d;
                d << half_ulp(g.cx), half_ulp(g.cy), half_ulp(g.H), half_ulp(g.w), half_ulp(g.h);
                const Eigen::Matrix<double, 5, 5> L = ob.P.inverse().topLeftCorner<5, 5>();
                return std::sqrt(Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(L).eigenvalues().maxCoeff()) * d.norm();
            };
#ifdef NI_RED_V2
            // a05c8473's two gates (countable_scene_graph.cpp): dims/mesh on 3 mm / 5 mrad; RT on the 5 cm corner band
            struct Gate { float pcx = std::numeric_limits<float>::max(), pcy = pcx, pw = pcx, ph = pcx, pH = pcx, pyaw = pcx;
                          float wcx = pcx, wcy = pcx, wyaw = pcx; };
            const auto write = [](Gate& G, Graph& out, const Graph& s, float)
            {
                const bool geom = std::abs(s.cx - G.pcx) > 0.003f or std::abs(s.cy - G.pcy) > 0.003f or std::abs(s.w - G.pw) > 0.003f or
                                  std::abs(s.h - G.ph) > 0.003f or std::abs(s.H - G.pH) > 0.003f or
                                  std::abs(float(std::remainder(s.yaw - G.pyaw, 2.0 * std::numbers::pi))) > 0.005f;
                if (geom) { G.pcx = s.cx; G.pcy = s.cy; G.pw = s.w; G.ph = s.h; G.pH = s.H; G.pyaw = s.yaw; out.w = s.w; out.h = s.h; out.H = s.H; }
                const float dyaw = std::remainder(s.yaw - G.wyaw, 2.0f * std::numbers::pi_v<float>);
                const bool rt = not std::isfinite(s.cx - G.wcx) or
                                std::hypot(s.cx - G.wcx, s.cy - G.wcy) + 0.5f * std::hypot(s.w, s.h) * std::abs(dyaw) >= 0.05f;
                if (rt) { G.wcx = s.cx; G.wcy = s.cy; G.wyaw = s.yaw; out.cx = s.cx; out.cy = s.cy; out.yaw = s.yaw; }
                return geom or rt;
            };
#else
            using Gate = rc::WrittenSolid;
            // the agent's gate, step_write_model's call; `eps` = the published state's resolution (R17: the projection's
            // resolution_m while it is active, else kSolidPosEps). The generic lambda lets the red build (a1057c62: no resolution
            // argument) compile the same test
            const auto write = [](auto& G, Graph& out, const Graph& s, auto eps)
            {
                const rc::CountableState cs{s.cx, s.cy, s.w, s.h, s.H, 0.0f, s.yaw, 0.0f};
                bool changed;
                if constexpr (requires { rc::solid_changed(cs, 0.0f, false, G, eps); })
                {
                    changed = rc::solid_changed(cs, 0.0f, false, G, eps);
                    if (changed) G = rc::written_solid_of(cs, 0.0f, eps);
                }
                else
                {
                    changed = rc::solid_changed(cs, 0.0f, false, G);
                    if (changed) G = rc::written_solid_of(cs, 0.0f);
                }
                if (changed) out = s;
                return changed;
            };
#endif
            // one agent's cycle on the graph `g` as read, from data-only mean `hat`: its projection, and the resolution
            // step_write_model gates it at
            const auto cycle_at = [&](std::size_t i, const std::vector<Graph>& g, const std::vector<Obj>& o, const Th& hat)
            {
                std::vector<FixedNeighbour> f;
                for (std::size_t j = 0; j < o.size(); ++j)
                    if (j != i) f.push_back(fixed_neighbour(as_theta(g[j]), o[j].T, o[j].base));
                const Projection pr = project(hat, o[i].P, o[i].T, o[i].base, f, s01);
                return std::pair{as_graph(pr.theta), pr.pen_pairs > 0 ? active_eps_of(pr) : 0.003f};
            };
            const auto cycle = [&](std::size_t i, const std::vector<Graph>& g, const std::vector<Obj>& o) { return cycle_at(i, g, o, o[i].hat); };
            const auto cond5 = [](const M6& P) -> Eigen::Matrix<double, 5, 5>
            { return P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5); };
            const auto lmax5 = [](const Eigen::Matrix<double, 5, 5>& M)
            { return Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(M).eigenvalues().maxCoeff(); };
            const auto lmin5 = [](const Eigen::Matrix<double, 5, 5>& M)
            { return Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(M).eigenvalues().minCoeff(); };
            const double ox = 2.73, oy = 3.41;   // a live room position
            constexpr int kRoundCap = 5000;   // as iterate(): a bound on the test's run, never reached by a converging iteration
            for (const double sx : {0.01, 0.03, 0.06, 0.10})
            {
                const std::vector<Obj> o{{theta(ox, oy + 0.15, 0.8, 0.483, 0.483, 0.0), Pd(sx, 0.015, 0.03, 0.05), chairT},
                                         {theta(ox, oy, 0.75, 1.2, 0.8, 0), Pd(sx, 0.015, 0.03, 0.05), tableT}};
                const Run ref = iterate(o, {0, 1}), ref2 = iterate(o, {1, 0});
                const double rho = std::max(ref.rho, ref2.rho);
                const auto J = joint_map(o, ref.x, s01);
                const auto judge = [&](const char* sched, const std::vector<Graph>& g, const std::vector<Graph>& pub, bool quiet, bool mixed,
                                       int writes, int write_rounds = -1)
                {
                    const std::vector<Th> w{as_theta(g[0]), as_theta(g[1])};
                    // q: the float rounding; held: what the gate may hold back — a change of at most e per extent and e of the
                    // footprint's corner motion (so ≤ e in each of cx/cy, w, h, H: 2e Euclidean), e the resolution of the state
                    // published at the quiet graph, carried to σ by √λmax(P⁻¹)₅ₓ₅
                    double q = 0.0, held = 0.0;
                    for (std::size_t i = 0; i < 2; ++i)
                    {
                        q = std::max(q, q_of(o[i], g[i]));
                        const Eigen::Matrix<double, 5, 5> L = o[i].P.inverse().topLeftCorner<5, 5>();
                        const double lL = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(L).eigenvalues().maxCoeff();
                        held = std::max(held, 2.0 * double(cycle(i, g, o).second) * std::sqrt(lL));
                    }
                    const double tol = rho < 1.0 ? (q + held + resolution(o, w)) / (1.0 - rho) + detail::kLmTol : std::numeric_limits<double>::infinity();
                    const double err = max_mahal5(w, J, o);
                    const double gap = max_mahal5(w, {as_theta(pub[0]), as_theta(pub[1])}, o);
                    const bool is_pub = gap <= held + q;
                    // (d2) the write rounds' bound K (Gauss–Seidel)
                    int K = -1;
                    if (write_rounds >= 0 and rho < 1.0)
                    {
                        double e_sig = std::numeric_limits<double>::infinity();
                        for (std::size_t i = 0; i < 2; ++i)
                            e_sig = std::min(e_sig, double(cycle(i, g, o).second) / std::sqrt(lmax5(cond5(o[i].P))));
                        const double e0 = max_mahal5({o[0].hat, o[1].hat}, J, o), arg = e_sig / ((1.0 + rho) * e0);
                        K = (arg >= 1.0 or rho <= 0.0 ? 0 : int(std::ceil(std::log(arg) / std::log(rho)))) + 1;
                    }
                    std::printf("  (d) σ_xy %.2f %s: %d writes in %d write rounds (≤ K %d), quiet %d, written − published %.2g σ ≤ %.2g, mixed %d; "
                                "written table cy %.5f chair cy %.5f | MAP table %.5f chair %.5f | |w − x_MAP| %.3g σ ≤ %.3g (ρ %.3f)\n", sx, sched,
                                writes, write_rounds, K, int(quiet), gap, held + q, int(mixed), g[1].cy, g[0].cy, J[1](1), J[0](1), err, tol, rho);
                    CHECK(not mixed);               // (d1)
                    CHECK(quiet and is_pub);        // (d2)
                    CHECK(write_rounds <= K);       // (d2), Gauss–Seidel (async: -1 ≤ -1)
                    CHECK(err <= tol);              // (d3)
                };
                // Gauss–Seidel, both orders
                for (const auto& order : {std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{1, 0}})
                {
                    std::vector<Gate> gate(2);
                    std::vector<Graph> g{as_graph(o[0].hat), as_graph(o[1].hat)}, pub = g;
                    std::vector<std::vector<Graph>> history(2);
                    bool mixed = false, quiet = false;
                    int writes = 0, write_rounds = 0;
                    for (std::size_t i = 0; i < 2; ++i) { write(gate[i], g[i], pub[i], 0.003f); history[i].push_back(pub[i]); }
                    for (int k = 0; k < kRoundCap and not quiet; ++k)
                    {
                        if (k > 0) write_rounds += 1;   // the previous round wrote (else the loop ended)
                        quiet = true;
                        for (const std::size_t i : order)
                        {
                            const auto [p, eps] = cycle(i, g, o);
                            pub[i] = p;
                            history[i].push_back(p);
                            if (write(gate[i], g[i], p, eps))
                            {
                                quiet = false;
                                ++writes;
                                mixed = mixed or std::ranges::none_of(history[i], [&](const Graph& h) { return same(h, g[i]); });
                            }
                        }
                    }
                    judge(order[0] == 0 ? "GS chair-first" : "GS table-first", g, pub, quiet, mixed, writes, write_rounds);
                    if (order[0] != 0 or not quiet) continue;
                    // (d4) θ̂ changing every update, from this quiet graph (see the header)
                    double kappa = 0.0;
                    for (const auto& ob : o) kappa = std::max(kappa, std::sqrt(lmax5(cond5(ob.P)) / lmin5(cond5(ob.P))));
                    for (const int mode : {0, 1})
                    {
                        constexpr int N = 300;
                        std::mt19937 rng(11);
                        std::normal_distribution<double> nd;
                        std::uniform_int_distribution<int> ulps(-4, 4);
                        auto gg = g, g3 = g;
                        auto gate2 = gate, gate3 = gate;
                        std::vector<Th> prev{o[0].hat, o[1].hat};
                        int W = 0, W3 = 0;
                        double path = 0.0, e_min = 0.003, r = 0.0;
                        for (int k = 0; k < N; ++k)
                            for (const std::size_t i : order)
                            {
                                Th h = o[i].hat;
                                if (mode == 0)
                                    for (int c = 0; c < 6; ++c)
                                    {
                                        const float f = float(h(c));
                                        h(c) += double(ulps(rng)) * double(std::nextafter(std::abs(f), std::numeric_limits<float>::infinity()) - std::abs(f));
                                    }
                                else
                                {
                                    Th z;
                                    for (int c = 0; c < 6; ++c) z(c) = nd(rng);
                                    h += Eigen::LLT<M6>(o[i].P).matrixL() * z;
                                }
                                const Th d = h - prev[i];
                                prev[i] = h;
                                {
                                    const Th D = h - o[i].hat;   // the data's displacement from the quiet graph's θ̂
                                    r = std::max(r, D.head<5>().norm() + 0.5 * std::hypot(h(3), h(4)) * std::abs(D(5)));
                                }
                                path += std::sqrt(lmax5(cond5(o[i].P)) / lmin5(cond5(o[i].P))) * d.head<5>().norm() +
                                        0.5 * std::hypot(h(3), h(4)) * std::abs(d(5));
                                const auto [p, eps] = cycle_at(i, gg, o, h);
                                e_min = std::min(e_min, double(eps));
                                if (write(gate2[i], gg[i], p, eps)) ++W;
                                const auto [p3, e3] = cycle_at(i, g3, o, h);   // the same data, the 3 mm normal-motion gate
                                (void)e3;
                                if (write(gate3[i], g3[i], p3, 0.003f)) ++W3;
                            }
                        // the data stay within r of the quiet graph's θ̂, so (nonexpansive, follows a neighbour by ≤ ρ) every published
                        // state stays within κr/(1 − ρ) of the quiet one: if two such states can never differ by R18's (1 − ρ)·3 mm
                        // (ρ the scene's measured contraction), the data's motion carries no information the gate should write, and
                        // only the gate's lag may — one write per agent
                        const bool still = 2.0 * kappa * r / (1.0 - rho) < (1.0 - rho) * 0.003;
                        const double B = still ? 2.0 : kappa * path / ((1.0 - rho) * e_min) + 2.0;
                        std::printf("  (d4) σ_xy %.2f θ̂ %s every update, %d rounds: %d writes (%.3f per agent-update) ≤ bound %.4g (%s; r %.3g m, path %.3g m, "
                                    "κ %.2f, e %.3g mm, ρ %.3f); the 3 mm gate on the same data: %d writes\n", sx, mode == 0 ? "±4 float ulps" : "~ N(θ̂, P)",
                                    N, W, double(W) / (2.0 * N), B, still ? "data inside the gate: lag only" : "path bound", r, path, kappa,
                                    1e3 * e_min, rho, W3);
                        CHECK(double(W) <= B);
                    }
                }
                // asynchronous (only the two middle σ: the reviewer's p_gate_async)
                if (sx != 0.03 and sx != 0.06) continue;
                for (const double off : {0.0, 37.0, 63.0})
                    for (const auto [T0, T1] : {std::pair{100.0, 130.0}, std::pair{100.0, 333.0}})
                    {
                        std::vector<Gate> gate(2);
                        std::vector<Graph> g{as_graph(o[0].hat), as_graph(o[1].hat)}, pub = g;
                        for (std::size_t i = 0; i < 2; ++i) write(gate[i], g[i], pub[i], 0.003f);
                        std::mt19937 rng(3);
                        std::uniform_real_distribution<double> jit(-10.0, 10.0);
                        double next[2] = {0.0, off}, last_write = 0.0;
                        const double per[2] = {T0, T1}, quiet_for = 2.0 * (std::max(T0, T1) + 10.0) + std::max(T0, T1);
                        struct Ev { double at; std::size_t i; Graph v; float eps; };
                        std::vector<Ev> pend;
                        bool mixed = false, quiet = false;
                        int writes = 0;
                        std::vector<std::vector<Graph>> history(2);
                        // as (c): the same scene's rounds, two periods of the slower agent each, then a 10 s window
                        const double settle = 2.0 * double(std::max(ref.rounds, ref2.rounds)) * std::max(T0, T1);
                        for (double now = 0.0; now < settle + 10000.0 and not quiet; now += 1.0)
                        {
                            for (auto it = pend.begin(); it != pend.end();)
                                if (it->at <= now)
                                {
                                    pub[it->i] = it->v;
                                    history[it->i].push_back(it->v);
                                    if (write(gate[it->i], g[it->i], it->v, it->eps))
                                    {
                                        ++writes;
                                        last_write = now;
                                        mixed = mixed or std::ranges::none_of(history[it->i], [&](const Graph& h) { return same(h, g[it->i]); });
                                    }
                                    it = pend.erase(it);
                                }
                                else ++it;
                            for (std::size_t i = 0; i < 2; ++i)
                                if (now >= next[i])
                                {
                                    const auto [p, eps] = cycle(i, g, o);
                                    pend.push_back({now + 0.8 * per[i], i, p, eps});
                                    next[i] += per[i] + jit(rng);
                                }
                            // quiet: every agent read the current graph and published into it without a write, twice
                            quiet = now - last_write > quiet_for;
                        }
                        char name[64];
                        std::snprintf(name, sizeof name, "async %.0f/%.0f ms +%.0f", T0, T1, off);
                        judge(name, g, pub, quiet, mixed, writes);
                    }
            }
#if not defined(NI_RED_V2) and not defined(NI_RED_P1)
            // M4 (final review v3.1): an instance re-created over its own node seeds from the DATA-ONLY solid it published, not from
            //     its RT (the NI projection). Floor-anchored, hanging (extent 0.30 m) and resting (base 0.70 m) spans: the seed is the
            //     data-only state — centre, yaw, footprint exactly, H = z + height to the float's rounding, a resting base = z.
            {
                rc::countable::VerticalSpan floor_span, hang_span, rest_span;
                hang_span.extent_m = 0.30f;
                rest_span.rests = true;
                rest_span.base_m = 0.70f;
                for (const auto* span : {&floor_span, &hang_span, &rest_span})
                {
                    rc::CountableState data{}, pub{};
                    data.cx = 2.713f; data.cy = 3.418f; data.yaw = 0.31f; data.w = 0.82f; data.h = 0.61f; data.countable_height = 1.12f;
                    pub = data;
                    pub.cy += 0.69f; pub.w -= 0.40f;   // a projected RT, as the live table's
                    rc::CountableState seed = pub;     // what the RT read leaves
                    float base = 0.0f;
                    const bool has = seed_from_ds(seed, base, span->rests_on(), rc::parse_data_solid(rc::pack_data_solid(data, *span)));
                    const bool ok = has and seed.cx == data.cx and seed.cy == data.cy and seed.yaw == data.yaw and seed.w == data.w and
                                    seed.h == data.h and std::abs(seed.countable_height - data.countable_height) <= 4.0f * std::numeric_limits<float>::epsilon() and
                                    (not span->rests_on() or base == span->z0(data.countable_height));
                    std::printf("  (d) M4 seed from own data_solid (%s): has %d, cy %.3f (data %.3f, RT %.3f), w %.3f, H %.6f (data %.6f), base %.3f\n",
                                span->hangs() ? "hanging" : span->rests_on() ? "resting" : "floor", int(has), double(seed.cy), double(data.cy),
                                double(pub.cy), double(seed.w), double(seed.countable_height), double(data.countable_height), double(base));
                    CHECK(ok);
                }
            }
#endif
            // I1: normal motion's yaw step is the corner-motion metric against 3 mm — a yaw change writes iff it moves the farthest
            //     footprint point (½·diag·|Δyaw|) more than 3 mm (rc::rtcov::rt_pose_moved's statement), not a 5 mrad step
#ifndef NI_RED_V2
            {
                Gate G{};
                Graph a{0.0f, 0.0f, 1.2f, 0.8f, 0.75f, 0.0f};
                write(G, a, a, 0.003f);
                const float half_diag = 0.5f * std::hypot(1.2f, 0.8f);
                Graph below = a, above = a, dummy = a;
                below.yaw = 0.9f * rc::kSolidPosEps / half_diag;   // 2.2 mrad: the corner moves 2.7 mm
                above.yaw = 1.1f * rc::kSolidPosEps / half_diag;   // 2.7 mrad: 3.3 mm (under 5 mrad: the old step kept it)
                Gate G2 = G;
                const bool wb = write(G, dummy, below, 0.003f), wa = write(G2, dummy, above, 0.003f);
                std::printf("  (d) I1 corner metric: yaw %.4f rad (corner %.4f m) writes %d, yaw %.4f rad (corner %.4f m) writes %d\n",
                            double(below.yaw), double(below.yaw * half_diag), int(wb), double(above.yaw), double(above.yaw * half_diag), int(wa));
                CHECK(not wb and wa);
            }
#endif
        }
    }
#endif

    // ── NI1 task 2: the neighbour's solid reaches the frame ──
    {
        namespace beam = rc::ai::beam;
        beam::ForeignBox tb;
        tb.c = {1.0f, 2.0f}; tb.H = 0.75f; tb.w = 1.2f; tb.h = 0.8f; tb.yaw = 0.3f; tb.cls = "table";
        tb.solid = load_neighbour_solid(dir + "/table.concept.toml");
        CHECK(tb.solid.known);
        const auto props = mf::load_shape_proportions(dir + "/table.concept.toml");
        CHECK(props.size() == 1);
        const double top_under = 0.5 * (double(props[0].lo) + double(props[0].hi));
        const auto bx = solid_of(theta(1.0, 2.0, 0.75, 1.2, 0.8, 0.3), table_of(tb), 0.0);
        CHECK(bx.size() == 1);
        if (bx.size() == 1)
        {
            CHECK(std::abs(bx[0].z0 - top_under * 0.75) < 1e-6 and std::abs(bx[0].z1 - 0.75) < 1e-12);
            CHECK(std::abs(bx[0].hw - 0.6) < 1e-12 and std::abs(bx[0].hh - 0.4) < 1e-12 and bx[0].yaw == 0.3);
        }
        CHECK(not load_neighbour_solid(dir + "/no_such_class.concept.toml").known);
        beam::ForeignBox ch = tb; ch.cls = "chair";
        const std::vector<std::uint64_t> sup{7, 9};
        CHECK(ni_pair("chair", tb, sup, 3));          // a table against a chair: a pair
        CHECK(not ni_pair("chair", ch, sup, 3));      // same class
        CHECK(not ni_pair("chair", tb, sup, 9));      // a support
        CHECK(ni_pair("chair", tb, std::span<const std::uint64_t>{}, 9));
        beam::ForeignBox unk = tb; unk.solid = {};
        CHECK(not ni_pair("chair", unk, sup, 3));     // an old dump / no manifest
    }

    belief_cases(std::filesystem::absolute(dir).string());   // absolute: the class loader changes the cwd

    std::printf(bad ? "FAILED: %d\n" : "interpenetration_test: all pass\n", bad);
    return bad ? 1 : 0;
}
