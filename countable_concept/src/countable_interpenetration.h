// countable_interpenetration.h — objects do not interpenetrate (NI1): the penetration depth of two unions of upright boxes and the
// profile term on it. Pure geometry, header-only. It mirrors the room containment CW1 (countable_containment.h) with a neighbour's
// solid in place of a wall; see docs/superpowers/specs/2026-12-11-object-non-interpenetration-design.md.
//
// THE MODEL. The REAL solids do not intersect (a hard support). Two errors separate this object's fitted solid from it: its own
// surface error N(0, σ_s²) and the neighbour's belief N(θ̂_nb, Σ_nb), pushed through the geometry as v = Σ_k (∂p/∂θ_nb,k · std_k)².
// With p ≥ 0 the penetration depth of a pair of parts, the PROFILE (MAP) likelihood under the support, jointly over the real
// surfaces, is
//     E = Σ_pairs ½ p² / (σ_s² + v)        (0 while the solids are apart or touching: no threshold, nothing clamped)
// — the profile, not the marginal: its fixed-point set is exactly "no penetration", so tucked and touching objects are untouched,
// bit for bit. v is held fixed per evaluation (CW1 holds v); the curvature is Gauss–Newton: r = p/√(σ_s²+v), J = ∂p/∂θ_own/√(σ_s²+v),
// hess_gn = JᵀJ, grad = Jᵀr. Jacobians are central differences of the penetration itself (the min over the SAT axes is piecewise
// smooth; ∂p is taken where the pair penetrates, p > 0).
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
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include <Eigen/Core>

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

// R8 (NI1, coordinator ruling): E|X| for X ~ N(μ, s²), the folded-normal mean — s√(2/π)·exp(−μ²/2s²) + μ·erf(μ/(s√2)); |μ| exactly at s = 0.
inline double folded_abs(double mu, double s)
{
    if (not (s > 0.0)) return std::abs(mu);
    return s * std::sqrt(2.0 / M_PI) * std::exp(-0.5 * mu * mu / (s * s)) + mu * std::erf(mu / (s * std::numbers::sqrt2));
}

// The smallest depth over the 5 SAT axes (z and the 4 footprint face normals); 0 when any axis separates or touches.
// R8: the relative yaw is uncertain by the neighbour's (b's) PUBLISHED yaw std σ_yaw_b, so every |f| whose f depends on b's yaw — a
// projection of one box's axis onto the other's, and b's axis onto the centre offset — enters as its expectation under b's yaw error,
// linearised about the mean: E|X|, X ~ N(f, (∂f/∂yaw_b · σ_yaw_b)²) (folded_abs). This removes the V-kink of |sin Δ| at aligned
// orientations (Δ = 0 mod π/2), where the first-order push of b's error through p fails. σ_yaw_b = 0 is the exact |·|. The min over the
// axes stays only C⁰ (an axis switch).
inline double penetration(const PartBox& a, const PartBox& b, double sigma_yaw_b = 0.0)
{
    double p = axis_depth(a.z0, a.z1, b.z0, b.z1);
    if (not (p > 0.0)) return 0.0;
    const Eigen::Vector2d ax[2] = {{std::cos(a.yaw), std::sin(a.yaw)}, {-std::sin(a.yaw), std::cos(a.yaw)}};
    const Eigen::Vector2d bx[2] = {{std::cos(b.yaw), std::sin(b.yaw)}, {-std::sin(b.yaw), std::cos(b.yaw)}};
    const auto perp = [](const Eigen::Vector2d& u) { return Eigen::Vector2d(-u.y(), u.x()); };   // ∂u/∂yaw of a unit axis
    const Eigen::Vector2d d = b.c - a.c;
    for (int side = 0; side < 2; ++side)
        for (int k = 0; k < 2; ++k)
        {
            const bool n_is_b = side == 1;
            const Eigen::Vector2d& n = n_is_b ? bx[k] : ax[k];
            // |n·u| with its derivative in b's yaw: zero when n and u belong to the same box (their angle is fixed), else ±(n × u)
            const auto absb = [&](const Eigen::Vector2d& u, bool u_is_b)
            {
                if (n_is_b == u_is_b) return std::abs(n.dot(u));
                const Eigen::Vector2d& rot = n_is_b ? n : u;          // the b axis, the one b's yaw turns
                const Eigen::Vector2d& fix = n_is_b ? u : n;
                return folded_abs(n.dot(u), std::abs(perp(rot).dot(fix)) * sigma_yaw_b);
            };
            const double ra = a.hw * absb(ax[0], false) + a.hh * absb(ax[1], false);
            const double rb = b.hw * absb(bx[0], true) + b.hh * absb(bx[1], true);
            // |n·d|: d is fixed in b's yaw; n turns with it only when it is b's axis
            const double nd = n_is_b ? folded_abs(n.dot(d), std::abs(perp(n).dot(d)) * sigma_yaw_b) : std::abs(n.dot(d));
            const double o = ra + rb - nd;
            if (not (o > 0.0)) return 0.0;
            p = std::min(p, o);
        }
    return p;
}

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
        s.known = true;
    }
    catch (const std::exception&) { return rc::ai::beam::NeighbourSolid{}; }
    return s;
}

// Whether this object's solid is tested against that neighbour: not its own class (same-class clutter is the exclusion rule's), not one
// of its supports (it rests on them: contact is the support's, not a collision), and the neighbour's solid known.
inline bool ni_pair(const std::string& own_cls, const rc::ai::beam::ForeignBox& nb, std::span<const std::uint64_t> support_ids,
                    std::uint64_t nb_id)
{
    if (not nb.solid.known or nb.cls == own_cls) return false;
    return std::ranges::find(support_ids, nb_id) == support_ids.end();
}

struct Term
{
    double E = 0.0;
    Eigen::Matrix<double, 6, 1> grad = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 6> hess_gn = Eigen::Matrix<double, 6, 6>::Zero();
};

namespace detail
{
inline constexpr double kStep = 1e-6;   // central-difference step (m or rad); the penetration is piecewise linear in the pose
}

// The profile term of this object's solid against one neighbour's (see the header).
inline Term interpenetration_term(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, double own_z0,
                                  const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                                  const rc::ai::parts::Table& nb, double nb_z0, double sigma_s)
{
    using V6 = Eigen::Matrix<double, 6, 1>;
    Term out;
    const auto A = solid_of(theta_own, own, own_z0);
    const auto B = solid_of(theta_nb, nb, nb_z0);
    // the penetration of every pair at a perturbed θ_own / θ_nb, as one vector over the (i, j) pairs
    auto pair_p = [&](const V6& to, const V6& tn)
    {
        const auto a = solid_of(to, own, own_z0), b = solid_of(tn, nb, nb_z0);
        std::vector<double> p;
        p.reserve(a.size() * b.size());
        for (const auto& x : a) for (const auto& y : b) p.push_back(penetration(x, y, std_nb(5)));
        return p;
    };
    std::vector<double> p0;
    p0.reserve(A.size() * B.size());
    for (const auto& x : A) for (const auto& y : B) p0.push_back(penetration(x, y, std_nb(5)));
    if (std::ranges::none_of(p0, [](double p) { return p > 0.0; })) return out;

    // ∂p/∂θ_own and the neighbour-pushed variance v, per pair, by central differences of the penetration
    std::vector<V6> dp(p0.size(), V6::Zero());
    std::vector<double> dpn_std(p0.size(), 0.0);   // ∂p/∂θ_nb,k · std_k, accumulated into v below
    std::vector<double> v(p0.size(), 0.0);
    for (int k = 0; k < 6; ++k)
    {
        V6 up = theta_own, dn = theta_own;
        up(k) += detail::kStep; dn(k) -= detail::kStep;
        const auto pu = pair_p(up, theta_nb), pd = pair_p(dn, theta_nb);
        for (std::size_t i = 0; i < p0.size(); ++i) dp[i](k) = (pu[i] - pd[i]) / (2.0 * detail::kStep);
        if (std_nb(k) != 0.0)
        {
            V6 nu = theta_nb, nd = theta_nb;
            nu(k) += detail::kStep; nd(k) -= detail::kStep;
            const auto qu = pair_p(theta_own, nu), qd = pair_p(theta_own, nd);
            for (std::size_t i = 0; i < p0.size(); ++i)
            {
                const double g = (qu[i] - qd[i]) / (2.0 * detail::kStep) * std_nb(k);
                v[i] += g * g;
            }
        }
    }
    for (std::size_t i = 0; i < p0.size(); ++i)
    {
        if (not (p0[i] > 0.0)) continue;
        const double prec = 1.0 / (sigma_s * sigma_s + v[i]);
        out.E += 0.5 * p0[i] * p0[i] * prec;
        out.grad += p0[i] * prec * dp[i];
        out.hess_gn += prec * dp[i] * dp[i].transpose();
    }
    return out;
}

}  // namespace rc::interp
