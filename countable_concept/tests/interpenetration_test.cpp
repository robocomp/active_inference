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
// rounding |δ∂p| ≤ 2ε·c/(2·kStep) (c the coordinate scale ~1 m) carried to the step through λ = p/σ_s² ≤ p̂/σ_s² and P^{½}:
// |δΔ|_{P⁻¹} ≤ √(n·λ_max(P))·|δ∂p|·p̂/σ_s² per residual. Conservative, derived; no measured number.
static double solver_tol_M(const M6& P, double p_hat, double sig, int n_res)
{
    const double lmax = Eigen::SelfAdjointEigenSolver<M6>(P).eigenvalues().maxCoeff();
    const double dgrad = std::numeric_limits<double>::epsilon() / 1e-6;
    return detail::kLmTol + std::sqrt(6.0 * lmax) * dgrad * p_hat / (sig * sig) * double(n_res);
}
static double mahal(const Th& d, const M6& P) { return std::sqrt(d.dot(P.ldlt().solve(d))); }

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
        const double bound = sig_s * mahal(legal - mean, P);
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
    // piece). An own yaw held on its convex kink (aligned boxes) is a pinned coordinate: then n and P are the other five and P their
    // covariance conditional on the yaw. Asserted at two horizons N and 3N:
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
            // (c) the covariance share at the data-only states. A yaw ON its convex kink (aligned with the other's published yaw, mod π/2)
            //     is a pinned coordinate: its prior is then the CONDITIONAL Gaussian of the other five given that yaw (mean shifted by
            //     P_{·y}/P_yy·(y − ŷ), covariance P_{−y} − P_{·y}P_{y·}/P_yy), and the share is taken from that anchor.
            const auto on_kink = [](double y, double y_nb) { return std::abs(std::remainder(y - y_nb, 0.5 * std::numbers::pi)) <= detail::kLmTol; };
            const bool t_pinned = on_kink(o.t_pub(5), o.c_pub(5)), c_pinned = on_kink(o.c_pub(5), o.t_pub(5));
            const int kt = t_pinned ? 5 : 6, kc = c_pinned ? 5 : 6;
            const auto cond = [](const M6& P, bool pinned)
            {
                if (not pinned) return P;
                M6 C = M6::Zero();
                C.topLeftCorner<5, 5>() = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
                return C;
            };
            const auto anchor = [](const Th& hat, const M6& P, bool pinned, double y)
            {
                Th a = hat;
                if (pinned) { a.head<5>() += P.block<5, 1>(0, 5) * ((y - hat(5)) / P(5, 5)); a(5) = y; }
                return a;
            };
            const Th ta = anchor(o.t_hat, o.Pt, t_pinned, o.t_pub(5)), ca = anchor(o.c_hat, o.Pc, c_pinned, o.c_pub(5));
            const M6 Ct = cond(o.Pt, t_pinned), Cc = cond(o.Pc, c_pinned);
            const std::vector<Nb> cnb{nb_of(foreign(ca, chair, "chair", 11, dir))}, tnb{nb_of(foreign(ta, tbl, "table", 42, dir))};
            const ZBase tz(table_p.span().z0(ta(2)));
            const std::size_t k_t = argmax_pair(ta, tbl.parts_table(), tz, cnb), k_c = argmax_pair(ca, chair.parts_table(), floor0, tnb);
            const double p_hat = all_p(ta, tbl.parts_table(), tz, cnb)[k_t];
            const Th nt = grad_p(ta, tbl.parts_table(), tz, cnb, k_t, kt), nc = grad_p(ca, chair.parts_table(), floor0, tnb, k_c, kc);
            const double gt = nt.dot(Ct * nt), gc = nc.dot(Cc * nc), s2 = sig_s * sig_s;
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
            const double post = rho / (1.0 - rho) * mahal_k(o.t_pub - o.t_pub_prev, t_pinned ? Ct : o.Pt, kt);
            const double tol = post + solver_tol_M(o.Pt, p_hat, sig_s, 64);
            const double err = mahal_k(disp - want, t_pinned ? Ct : o.Pt, kt);
            std::printf("  (6) N=%3d: table data-only cy %+.5f, published cy %+.5f (Δ from anchor %+.5f, share %+.5f; err %.3g σ ≤ %.3g) | chair data-only cy "
                        "%.4f published %.4f | p̂ %.5f, g_t %.3g g_c %.3g, ρ %.3f, pinned yaw t %d c %d | data-only step %.2g σ, %.2g σ (stop %.2g)\n",
                        n, o.t_hat(1), o.t_pub(1), disp(1), want(1), err, tol, o.c_hat(1), o.c_pub(1), p_hat, gt, gc, rho, int(t_pinned),
                        int(c_pinned), mt, mc, gn_tol);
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
    // y = 0.95 (own-y overlap p̂ = 0.05; x and z overlap 1). n = ∂p/∂θ = (0, 1, 0, 0, ½) on (cx, cy, H, w, h); the yaw sits on its convex
    // kink (aligned) with P's yaw uncorrelated, so it stays. Stationarity of F_o on the piece: Δθ = −P n λ, λ = p_pub/σ_s², and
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
    // across the top, cy 0 … 0.40). E must not exceed the minimum of an independent brute force: 400 LM descents from random starts
    // (Gaussian about θ̂ with 3·P^{½}, yaw uniform over the derived bracket |yaw − ŷaw| ≤ √(2F_o(θ̂)P_yy)) and a 2-D grid on (cx, cy)
    // with the other DOF at θ̂ — tolerance the solver's resolution only.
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
            const double F0 = pr.F(to), By = std::sqrt(2.0 * F0 * P0(5, 5));
            std::uniform_real_distribution<double> Uy(-By, By);
            double brute = F0;
            for (int s = 0; s < 400; ++s)
            {
                Th z;
                for (int k = 0; k < 6; ++k) z(k) = N01(rng);
                Th st = to + 3.0 * Th(M6(L.matrixL()) * z);
                st(5) = to(5) + Uy(rng);
                brute = std::min(brute, pr.lm(st, true).second);
            }
            for (int a = -60; a <= 60; ++a)
                for (int b = -60; b <= 60; ++b)
                {
                    Th st = to; st(0) += 0.005 * a; st(1) += 0.005 * b;
                    brute = std::min(brute, pr.F(st));
                }
            worst = std::max(worst, r.E - brute);
            CHECK(r.E <= brute + detail::kLmTol * std::max(1.0, brute));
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
            const double By = std::sqrt(2.0 * pr.F(to) * P0(5, 5));
            std::uniform_real_distribution<double> Uy(-By, By);
            double brute = pr.F(to);
            for (int s2 = 0; s2 < 400; ++s2)
            {
                Th z;
                for (int k = 0; k < 6; ++k) z(k) = N01(rng);
                Th st = to + 3.0 * Th(M6(L.matrixL()) * z);
                st(5) = to(5) + Uy(rng);
                brute = std::min(brute, pr.lm(st, true).second);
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
    // P_HH p̂/(σ_s² + P_HH), the other DOF unmoved (∂p/∂them = 0), the yaw on its kink. With the underside held (the pre-I2 error)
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
