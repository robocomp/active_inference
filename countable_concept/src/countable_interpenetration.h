// countable_interpenetration.h — objects do not interpenetrate (NI1): the penetration depth of two unions of upright boxes and the
// estimate projection of the published pose on it. Pure geometry, header-only. The support is the room containment CW1's (countable_containment.h) with a neighbour's
// solid in place of a wall; see docs/superpowers/specs/2026-12-11-object-non-interpenetration-design.md.
//
// THE MODEL (ruling R12, NI1 v2). The REAL solids do not intersect (a hard support). The recursive belief stays DATA-ONLY; the
// PUBLISHED pose is the estimate projection of the data-only state onto that support, solved as one block of the joint problem against
// the neighbours' published solids held fixed (project(), below, with the full argument). Nothing here enters the GN recursion.
//
// PENETRATION. For two upright boxes the separating-axis test reduces exactly to the z-interval overlap and the 2-D test on the two
// footprints' four face normals; p is the smallest overlap over those five axes, 0 when any axis separates or touches. It is the
// shortest translation that frees the pair, continuous in every pose parameter.
//
// SOLID. The model's solid of a class (parts_geometry.h): the non-region [[shape.part]] rows when solid = "parts", else the whole
// fitted box over the body band [z0, H]; ∪ the back panel. A support region (kind = "region") claims no solid.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numbers>
#include <utility>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include "../../common/ai_belief/foreign_box.h"
#include "../../common/ai_belief/parts_geometry.h"
#include "../../common/concept_manifest/back_panel.h"

namespace rc::interp
{

// An upright box in the room frame: centre, yaw about z, half extents along its local x/y, and the z interval.
struct PartBox
{
    Eigen::Vector2d c;
    double yaw, hw, hh, z0, z1;
};

// The SAT penetration DEPTH on one axis (R5): the translation that separates the two intervals, min(a1 − b0, b1 − a0) when they
// overlap, 0 otherwise. Not the intersection length: they differ when one interval contains the other.
inline double axis_depth(double a0, double a1, double b0, double b1)
{
    if (not (a1 > b0 and b1 > a0)) return 0.0;
    return std::min(a1 - b0, b1 - a0);
}

// The smallest depth over the 5 SAT axes (z and the 4 footprint face normals); 0 when any axis separates or touches.
inline double penetration(const PartBox& a, const PartBox& b)
{
    double p = axis_depth(a.z0, a.z1, b.z0, b.z1);
    if (not (p > 0.0)) return 0.0;
    const Eigen::Vector2d ax[2] = {{std::cos(a.yaw), std::sin(a.yaw)}, {-std::sin(a.yaw), std::cos(a.yaw)}};
    const Eigen::Vector2d bx[2] = {{std::cos(b.yaw), std::sin(b.yaw)}, {-std::sin(b.yaw), std::cos(b.yaw)}};
    const Eigen::Vector2d d = b.c - a.c;
    for (const Eigen::Vector2d* axes : {ax, bx})
        for (int k = 0; k < 2; ++k)
        {
            const Eigen::Vector2d& n = axes[k];
            const double ra = a.hw * std::abs(n.dot(ax[0])) + a.hh * std::abs(n.dot(ax[1]));
            const double rb = b.hw * std::abs(n.dot(bx[0])) + b.hh * std::abs(n.dot(bx[1]));
            const double o = ra + rb - std::abs(n.dot(d));
            if (not (o > 0.0)) return 0.0;
            p = std::min(p, o);
        }
    return p;
}

// The underside z0 of a body as a function of its top H (θ(2)), the countable VerticalSpan's z0(H) stated without its type (the term
// also needs it for a neighbour, which has only its published RT origin, height_m and class manifest). A body standing on a base (the
// floor, or a support top for rests_on) keeps z0 when H moves — its top stretches; a HANGING body (hood: z ∈ [H − e, H], e a class
// parameter) translates with its top. Final-review I2: every perturbation of H must re-evaluate z0, or a hanging body's H column
// stretches its top instead of moving it (∂p/∂H = 0 for a hood's underside in a box below). Implicit from a double: a fixed base,
// bit for bit the pre-I2 call.
struct ZBase
{
    double z0 = 0.0;       // the fixed underside (extent ≤ 0)
    double extent = -1.0;  // > 0: the body hangs with this vertical extent below its top
    ZBase(double fixed_z0 = 0.0) : z0(fixed_z0) {}
    static ZBase hanging(double e) { ZBase b; b.extent = e; return b; }
    double at(double H) const { return extent > 0.0 ? H - extent : z0; }
};

// The class's solid boxes at θ = (cx, cy, H, w, h, yaw) over the body band [z0, H], in the room frame.
inline std::vector<PartBox> solid_of(const Eigen::Matrix<double, 6, 1>& theta, const rc::ai::parts::Table& T, double z0)
{
    const double cx = theta(0), cy = theta(1), H = theta(2), w = theta(3), h = theta(4), yaw = theta(5);
    const double cs = std::cos(yaw), sn = std::sin(yaw), dz = H - z0;
    auto at = [&](double lx, double ly, double sw, double sh, double zl, double zh)
    {
        return PartBox{{cx + cs * lx - sn * ly, cy + sn * lx + cs * ly}, yaw, 0.5 * sw, 0.5 * sh, zl, zh};
    };
    std::vector<PartBox> out;
    out.reserve(std::size_t(T.n_model_boxes()));
    if (T.model_uses_parts())
    {
        for (const auto& S : T.parts)
            if (not S.region)
                out.push_back(at(double(S.x_f) * w, double(S.y_f) * h, double(S.w_f) * w, double(S.h_f) * h,
                                 z0 + double(T.z0_of(S)) * dz, z0 + double(T.z1_of(S)) * dz));
    }
    else out.push_back(at(0.0, 0.0, w, h, z0, H));
    if (T.has_panel())
    {
        const double t = std::min(double(T.panel_t_m), h);
        out.push_back(at(0.0, 0.5 * h - 0.5 * t, w, t, 0.0, double(T.panel_h_m)));
    }
    return out;
}

// ── The neighbour's solid reaches the frame (NI1 task 2) ──
// The parts table of a ForeignBox, as a view (valid while `nb` lives). Proportions q empty: a row reads its stored boundary.
inline rc::ai::parts::Table table_of(const rc::ai::beam::ForeignBox& nb)
{
    rc::ai::parts::Table T;
    T.parts = nb.solid.parts; T.solid_is_parts = nb.solid.solid_is_parts;
    T.panel_h_m = nb.solid.panel_h_m; T.panel_t_m = nb.solid.panel_t_m;
    return T;
}

// The neighbour's underside as a function of its top θ_nb(2) = z0 + H (final-review I2): a hanging neighbour (its RT origin the
// underside, height_m = its class extent) translates with its top, so an error in its top moves the whole body; any other keeps its
// published base z0 (the floor, or the support top it rests on) and its top error stretches it.
inline ZBase neighbour_base(const rc::ai::beam::ForeignBox& nb)
{
    return nb.solid.hangs ? ZBase::hanging(double(nb.H)) : ZBase(double(nb.z0));
}

// Whether a manifest declares [model.geometry] support = "hangs" (textual, as back_panel.h reads its block; Qt-free). A file that cannot
// be opened says false: load_neighbour_solid has already refused it.
inline bool load_hangs(const std::string& path)
{
    std::ifstream f(path);
    std::string line, block;
    while (std::getline(f, line))
    {
        const std::string_view l = rc::manifest::detail::trim(line);
        if (l.empty() or l.front() == '#') continue;
        if (l.front() == '[')
        {
            const auto e = l.find(']');
            block = std::string(rc::manifest::detail::trim(l.substr(1, e == std::string_view::npos ? std::string_view::npos : e - 1)));
            continue;
        }
        const auto eq = l.find('=');
        if (block != "model.geometry" or eq == std::string_view::npos or rc::manifest::detail::trim(l.substr(0, eq)) != "support") continue;
        const auto v = rc::manifest::detail::trim(l.substr(eq + 1));
        return v.starts_with("\"hangs\"");
    }
    return false;
}

// A class's solid table from its manifest; known = false when the manifest cannot be read (the caller logs it once per class).
inline rc::ai::beam::NeighbourSolid load_neighbour_solid(const std::string& manifest_path)
{
    rc::ai::beam::NeighbourSolid s;
    try
    {
        bool opened = false;
        const auto bp = rc::manifest::load_back_panel(manifest_path, &opened);
        if (not opened) return s;
        s.parts = rc::manifest::load_shape_parts(manifest_path);
        s.solid_is_parts = rc::manifest::load_solid_is_parts(manifest_path);
        if (bp) { s.panel_h_m = bp->height_m; s.panel_t_m = bp->thickness_m; }
        s.hangs = load_hangs(manifest_path);
        s.known = true;
    }
    catch (const std::exception&) { return rc::ai::beam::NeighbourSolid{}; }
    return s;
}

// Whether this object's solid is tested against that neighbour: not its own class (same-class clutter is the exclusion rule's), not one
// of its supports (it rests on them: contact is the support's, not a collision), and the neighbour's solid known.
// ⚠ M1 (final review), ONE-SIDED: the exemption is the supported object's only. A rests_on object skips its supporter (support_ids are
// ITS supports), but the supporter has no record of what rests on it and still tests the resting object, pushing its own top down
// out of the resting body's base. Latent while no live class is rests_on; the fix is a published support edge read here from the
// supporter's side (spec, open question 2).
inline bool ni_pair(const std::string& own_cls, const rc::ai::beam::ForeignBox& nb, std::span<const std::uint64_t> support_ids,
                    std::uint64_t nb_id)
{
    if (not nb.solid.known or nb.cls == own_cls) return false;
    return std::ranges::find(support_ids, nb_id) == support_ids.end();
}

// ── NI1 v2 (ruling R12): the PUBLISHED pose is the ESTIMATE PROJECTION of the data-only belief ─────────────────────────────────────
// The recursive belief (θ̂, P) is DATA-ONLY: nothing of this file enters the GN recursion, P̄ or the move statistic. What the agent
// publishes (the RT pose, width/depth/height, the mesh) is the constrained estimate (Simon & Chia, estimate projection) of the JOINT
// state of the objects in the room, recomputed from the data-only state on every publish and never fed back into the prior:
//     joint:  min_{θ_1..θ_n}  Σ_o ½|θ_o − θ̂_o|²_{P_o⁻¹}  +  Σ_{o<o'} Σ_pairs ½ p(θ_o, θ_o')² / σ_s²                    (F)
// p the SAT penetration depth of a pair of parts (below), σ_s = Model.ModelSigmaM (the surface error both solids' data carry; the
// same 0.010 m in every countable class). Each agent owns one block θ_o and solves ITS block against the others' PUBLISHED poses held
// fixed (project(), below):
//     θ_pub = argmin_θ  ½|θ − θ̂|²_{P⁻¹}  +  Σ_nb Σ_pairs ½ p(θ, θ_nb,pub)² / σ_s²                                       (F_o)
// — one block of a block-coordinate descent on F. Its stationarity is the o-th row of F's KKT system, P_o⁻¹(θ_o − θ̂_o) =
// −Σ (p/σ_s²) ∇_o p, with the SAME multiplier p/σ_s² seen from both sides of a pair, so the joint minimiser of F is a fixed point of
// the agents' alternating solves. Linearised on one active pair (gradients n_o, n_o', g_o = n_oᵀP_on_o): agent o moves a = s_o(p̂ −
// b) toward the clear side, s_o = g_o/(g_o + σ_s²), and the joint fixed point is a = g_o p̂ /(g_o + g_o' + σ_s²): THE SEPARATION
// SPLITS IN PROPORTION TO THE COVARIANCES (equal σ ⇒ equal shares; σ_s → 0 ⇒ g_o/(g_o + g_o')), whatever the per-update strength
// of either agent's data. The round contracts by s_o·s_o' < 1, so the alternation converges geometrically.
// Why the neighbour is held FIXED, not profiled as R12's draft wrote (min over δ ∈ R⁶ about θ_nb,pub with Σ_nb). The neighbour's
// published pose is ALREADY its own projection — it has yielded its share. Profiling it again around that pose lets it yield a
// second time: the alternation's fixed point is then a = s'_o(p̂ − b), s'_o = g_o/(g_o + g_o' + σ_s²), i.e. p̂/3 each at equal σ with
// p̂/3 still penetrating — the published poses never become legal and the split is not the covariance share. Profiling the
// neighbour is right only about its DATA-ONLY mean, which is not on the graph. Held fixed, the neighbour's covariance (and its
// front-mode marginal yaw std) does not enter this agent's solve at all: its share is decided by its OWN agent, with its own
// within-mode P. That removes the in-recursion term's three defects by construction: no ratchet (θ̂ is data-only, the projection is
// recomputed from it), no axis-switch jump (no first-order v term: F_o and its minimum are continuous in θ̂ and θ_nb), no softening
// by an undecided front (the marginal yaw std is never read).
// A neighbour whose agent does not project (a legacy agent, or NonInterpenetration off) never yields: this object then takes the
// whole separation, which is what its fixed published pose demands.
//
// THE GLOBAL MINIMUM of F_o. p² = max(0, min_k o_k)² = min_k (o_k)₊² over the SAT axes k and, inside each o_k, −|n·d| = min(±n·d):
// F_o is the minimum of smooth pieces, each a quadratic plus Σ(affine)₊² in (cx, cy, H, w, h) at fixed yaw. Its only CONVEX kinks are
// in the own yaw, where |cos Δ|, |sin Δ| of the SAT radii turn: Δ ≡ 0 (mod π/2), Δ the yaw relative to a neighbour (all its parts
// share its yaw). Every other kink is concave (a min), where no minimiser sits. So a global minimiser is (i) a stationary point of
// one smooth piece — reached by Levenberg–Marquardt from a start in its basin — or (ii) on a convex own-yaw kink, reached by LM with
// the yaw pinned there. The starts: θ̂; for every penetrating pair, the ten single-axis escapes (each of the 4 footprint normals and
// z, to either side: the translation, or the change of H, that clears that axis alone); and every convex kink inside the bracket
// |yaw − ŷaw| ≤ √(2 F_o(θ̂) P_yy) (outside it the prior alone exceeds F_o(θ̂): |θ − θ̂|²_{P⁻¹} ≥ (yaw − ŷaw)²/P_yy), each pinned and then
// polished free. This covers every basin an escape of one pair opens; it is not a proof for many interacting pairs — it is checked
// against a brute-force multistart (interpenetration_test: projection_global).
struct FixedNeighbour
{
    std::vector<PartBox> boxes;   // its solid at its published pose, held fixed
    double yaw = 0.0;             // its published yaw: the convex kinks of the own yaw sit at yaw + jπ/2
};
inline FixedNeighbour fixed_neighbour(const Eigen::Matrix<double, 6, 1>& theta_nb, const rc::ai::parts::Table& T, ZBase base)
{
    return {solid_of(theta_nb, T, base.at(theta_nb(2))), theta_nb(5)};
}

struct Projection
{
    Eigen::Matrix<double, 6, 1> theta = Eigen::Matrix<double, 6, 1>::Zero();   // θ_pub (== θ̂ bit for bit when no pair penetrates)
    double E = 0.0;       // min F_o: ½|θ_pub − θ̂|²_{P⁻¹} + E_ni
    double E_ni = 0.0;    // Σ ½p²/σ_s² at θ_pub
    double p_hat = 0.0;   // the largest pair penetration at θ̂
    double p_pub = 0.0;   // the largest at θ_pub
    int pen_pairs = 0;    // pairs penetrating at θ̂
    int starts = 0;       // LM runs
    bool ok = true;       // false: P not positive definite — θ̂ returned, nothing projected
};

namespace detail
{
inline constexpr double kStep = 1e-6;           // central-difference step (m or rad) of the depth: piecewise linear in (cx, cy, H, w, h),
                                                // a sinusoid in the yaw, so on a piece the difference is exact up to rounding
inline constexpr double kLmTol = 1e-10;         // LM stop: the accepted step's Mahalanobis length |Δ|_{P⁻¹} (in σ) — a solver resolution
inline constexpr int kLmIters = 200;            // LM iteration cap (a solver resolution, not a model constant)
inline constexpr double kLmLambdaMax = 1e20;    // LM: no descent left at the floating-point resolution of the step

class Projector
{
public:
    using V6 = Eigen::Matrix<double, 6, 1>;
    using M6 = Eigen::Matrix<double, 6, 6>;
    Projector(const V6& th_hat, const M6& Pinv, const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs,
              double sigma_s)
        : th_hat_(th_hat), Pinv_(Pinv), own_(own), own_z0_(own_z0), nbs_(nbs), s2_(sigma_s * sigma_s) {}

    // every (neighbour part, own part) pair's depth at θ, in a fixed order
    void pairs(const V6& th, std::vector<double>& p) const
    {
        const auto A = solid_of(th, own_, own_z0_.at(th(2)));
        p.clear();
        for (const auto& nb : nbs_)
            for (const auto& b : nb.boxes)
                for (const auto& a : A) p.push_back(penetration(a, b));
    }
    V6 diff(const V6& th) const
    {
        V6 d = th - th_hat_;
        d(5) = std::remainder(d(5), 2.0 * std::numbers::pi);
        return d;
    }
    // the model's support: positive extents and a non-empty body band (a candidate outside it has infinite energy, as SF1)
    bool in_support(const V6& th) const { return th(3) > 0.0 and th(4) > 0.0 and (own_z0_.extent > 0.0 or th(2) > own_z0_.z0); }
    double ni(const V6& th) const
    {
        std::vector<double> p;
        pairs(th, p);
        double e = 0.0;
        for (const double x : p) e += 0.5 * x * x / s2_;
        return e;
    }
    double F(const V6& th) const
    {
        if (not in_support(th)) return std::numeric_limits<double>::infinity();
        const V6 d = diff(th);
        return 0.5 * d.dot(Pinv_ * d) + ni(th);
    }
    // Levenberg–Marquardt on F_o = ½|r|², r = [P^{-½}(θ − θ̂); p_i/σ_s], Jacobian of p by central differences (p is piecewise linear in
    // (cx, cy, H, w, h) and a sinusoid in the yaw); Nielsen's λ rule; the yaw pinned when not yaw_free (a convex kink candidate).
    std::pair<V6, double> lm(V6 th, bool yaw_free) const
    {
        double f = F(th);
        if (not std::isfinite(f)) return {th, f};
        const int nf = yaw_free ? 6 : 5;
        double lam = 1e-3, nu = 2.0;
        std::vector<double> p0, pu, pd;
        for (int it = 0; it < kLmIters; ++it)
        {
            pairs(th, p0);
            const auto m = Eigen::Index(p0.size());
            Eigen::MatrixXd Jp = Eigen::MatrixXd::Zero(m, 6);
            Eigen::VectorXd pv(m);
            for (Eigen::Index i = 0; i < m; ++i) pv(i) = p0[std::size_t(i)];
            for (int k = 0; k < nf; ++k)
            {
                V6 up = th, dn = th;
                up(k) += kStep; dn(k) -= kStep;
                pairs(up, pu); pairs(dn, pd);
                for (Eigen::Index i = 0; i < m; ++i) Jp(i, k) = (pu[std::size_t(i)] - pd[std::size_t(i)]) / (2.0 * kStep);
            }
            const V6 d = diff(th);
            const M6 A = Pinv_ + Jp.transpose() * Jp / s2_;
            const V6 g = Pinv_ * d + Jp.transpose() * pv / s2_;
            const Eigen::MatrixXd Af = A.topLeftCorner(nf, nf);
            const Eigen::VectorXd gf = g.head(nf);
            Eigen::VectorXd step;
            bool accepted = false;
            for (;;)
            {
                Eigen::MatrixXd M = Af;
                M.diagonal() += lam * Af.diagonal();
                step = M.ldlt().solve(-gf);
                V6 thn = th;
                thn.head(nf) += step;
                const double fn = step.allFinite() ? F(thn) : std::numeric_limits<double>::infinity();
                if (std::isfinite(fn) and fn < f)
                {
                    const double pred = -(gf.dot(step) + 0.5 * step.dot(Af * step));
                    const double rho = pred > 0.0 ? (f - fn) / pred : 1.0;
                    lam *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                    nu = 2.0;
                    th = thn; f = fn; accepted = true;
                    break;
                }
                lam *= nu; nu *= 2.0;
                if (lam > kLmLambdaMax) break;
            }
            if (not accepted) break;
            if (std::sqrt(step.dot(Pinv_.topLeftCorner(nf, nf) * step)) < kLmTol) break;
        }
        return {th, f};
    }

private:
    V6 th_hat_;
    M6 Pinv_;
    const rc::ai::parts::Table& own_;
    ZBase own_z0_;
    std::span<const FixedNeighbour> nbs_;
    double s2_;
};
}  // namespace detail

// The published pose of this object: argmin F_o (see above) against its neighbours' solids held at their published poses. θ̂, P: the
// data-only belief's mean and (within-mode) covariance over (cx, cy, H, w, h, yaw). No pair penetrates at θ̂ ⇒ θ̂ returned bit for bit.
inline Projection project(const Eigen::Matrix<double, 6, 1>& theta_hat, const Eigen::Matrix<double, 6, 6>& P,
                          const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs, double sigma_s)
{
    using V6 = Eigen::Matrix<double, 6, 1>;
    using M6 = Eigen::Matrix<double, 6, 6>;
    Projection out;
    out.theta = theta_hat;
    if (nbs.empty() or not (sigma_s > 0.0)) return out;
    const auto A = solid_of(theta_hat, own, own_z0.at(theta_hat(2)));
    struct Pen { const PartBox* a; const PartBox* b; std::size_t nb; };
    std::vector<Pen> pen;
    for (std::size_t j = 0; j < nbs.size(); ++j)
        for (const auto& b : nbs[j].boxes)
            for (const auto& a : A)
                if (const double p = penetration(a, b); p > 0.0) { pen.push_back({&a, &b, j}); out.p_hat = std::max(out.p_hat, p); }
    out.pen_pairs = int(pen.size());
    out.p_pub = out.p_hat;
    if (pen.empty()) return out;                                          // apart or touching: θ̂, bit for bit
    const Eigen::LLT<M6> llt(P);
    if (llt.info() != Eigen::Success or not P.allFinite()) { out.ok = false; return out; }
    const M6 Pinv = llt.solve(M6::Identity());
    const detail::Projector pr(theta_hat, Pinv, own, own_z0, nbs, sigma_s);
    const double F0 = pr.F(theta_hat);
    V6 best = theta_hat;
    double fbest = F0;
    const auto keep = [&](const std::pair<V6, double>& r) { ++out.starts; if (r.second < fbest) { fbest = r.second; best = r.first; } };

    // the starts: θ̂ and every penetrating pair's ten single-axis escapes
    std::vector<V6> starts{theta_hat};
    for (const auto& q : pen)
    {
        const PartBox& a = *q.a; const PartBox& b = *q.b;
        const Eigen::Vector2d ax[2] = {{std::cos(a.yaw), std::sin(a.yaw)}, {-std::sin(a.yaw), std::cos(a.yaw)}};
        const Eigen::Vector2d bx[2] = {{std::cos(b.yaw), std::sin(b.yaw)}, {-std::sin(b.yaw), std::cos(b.yaw)}};
        const Eigen::Vector2d d = b.c - a.c;
        for (const Eigen::Vector2d& n : {ax[0], ax[1], bx[0], bx[1]})
        {
            const double s = n.dot(d);
            const double r = a.hw * std::abs(n.dot(ax[0])) + a.hh * std::abs(n.dot(ax[1])) + b.hw * std::abs(n.dot(bx[0])) +
                             b.hh * std::abs(n.dot(bx[1]));
            for (const double t : {s - r, s + r})                          // clear the axis with own on the near / the far side
            {
                V6 st = theta_hat;
                st(0) += t * n.x(); st(1) += t * n.y();
                starts.push_back(st);
            }
        }
        for (const double dH : {-(a.z1 - b.z0), b.z1 - a.z0})              // clear z: own top below its underside / own base above its top
        {
            V6 st = theta_hat;
            st(2) += dH;
            starts.push_back(st);
        }
    }
    for (const auto& st : starts) keep(pr.lm(st, true));
    // the convex kinks of the own yaw inside the derived bracket, pinned, then polished free
    // the bracket: outside it the prior alone exceeds F_o(θ̂); and F_o is 2π-periodic in the yaw (the prior reads the wrapped
    // difference), so one turn about ŷaw holds every distinct kink — the min with π is that periodicity, not a cut-off
    const double B = std::min(std::sqrt(2.0 * F0 * P(5, 5)), std::numbers::pi);
    std::vector<double> kinks;
    for (const auto& q : pen)
    {
        const double y0 = nbs[q.nb].yaw, quarter = 0.5 * std::numbers::pi;
        for (double y = y0 + std::ceil((theta_hat(5) - B - y0) / quarter) * quarter; y <= theta_hat(5) + B; y += quarter) kinks.push_back(y);
    }
    std::ranges::sort(kinks);
    const auto [ku, kend] = std::ranges::unique(kinks);
    kinks.erase(ku, kend);
    for (const double y : kinks)
    {
        V6 kb = theta_hat;
        double fk = std::numeric_limits<double>::infinity();
        for (auto st : starts)
        {
            st(5) = y;
            const auto r = pr.lm(st, false);
            ++out.starts;
            if (r.second < fk) { fk = r.second; kb = r.first; }
            if (r.second < fbest) { fbest = r.second; best = r.first; }
        }
        if (std::isfinite(fk)) keep(pr.lm(kb, true));
    }
    out.theta = best;
    out.E = fbest;
    out.E_ni = pr.ni(best);
    {
        std::vector<double> p;
        pr.pairs(best, p);
        out.p_pub = p.empty() ? 0.0 : std::ranges::max(p);
    }
    return out;
}

}  // namespace rc::interp
