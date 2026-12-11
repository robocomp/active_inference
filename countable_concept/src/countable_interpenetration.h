// countable_interpenetration.h — objects do not interpenetrate (NI1): the penetration depth of two unions of upright boxes and the
// profile term on it. Pure geometry, header-only. It mirrors the room containment CW1 (countable_containment.h) with a neighbour's
// solid in place of a wall; see docs/superpowers/specs/2026-12-11-object-non-interpenetration-design.md.
//
// THE MODEL. The REAL solids do not intersect (a hard support). Two errors separate this object's fitted solid from it: its own
// surface error N(0, σ_s²) and the neighbour's belief N(θ̂_nb, Σ_nb). Its (cx, cy, H, w, h) error is pushed through the geometry to
// first order, v₋ᵧ = Σ_{k<5} (∂p/∂θ_nb,k · std_k)²; its YAW error δ is PROFILED (R9), as CW1 profiles the wall's. With p ≥ 0 the
// penetration depth of a pair of parts, the PROFILE (MAP) likelihood under the support, jointly over the real surfaces, is
//     E = min_δ [ Σ_pairs ½ p(yaw_nb + δ)² / (σ_s² + v₋ᵧ) + ½ δ²/σ_y² ]   (0 while the solids are apart or touching at δ = 0)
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
    double delta = 0.0;   // R9: the profiled neighbour yaw error δ* (0 with no yaw std or no penetration at δ = 0)
};

namespace detail
{
inline constexpr double kStep = 1e-6;    // central-difference step (m or rad); the penetration is piecewise linear in the pose
inline constexpr double kProfileStep = 1e-5;   // central-difference step (rad) of the profiled E in the own yaw: E carries the inner
                                               // search's stopping error (≈ 1e-12 on the kink, where E is linear in δ*), which a step
                                               // h divides by h: 1e-6 at kStep, 1e-7 here; the truncation h²E‴/6 stays ≈ 1e-10.
inline constexpr int kGoldenIters = 100; // golden-section iterations on the derived bracket: a solver resolution (0.618^100 ≈ 1e-21), not a model constant
using V6 = Eigen::Matrix<double, 6, 1>;

// The penetration of every (own part, neighbour part) pair at θ_own = to, θ_nb = tn, as one vector over the pairs.
inline std::vector<double> pair_p(const V6& to, const rc::ai::parts::Table& own, double own_z0, const V6& tn,
                                  const rc::ai::parts::Table& nb, double nb_z0)
{
    const auto a = solid_of(to, own, own_z0), b = solid_of(tn, nb, nb_z0);
    std::vector<double> p;
    p.reserve(a.size() * b.size());
    for (const auto& x : a) for (const auto& y : b) p.push_back(penetration(x, y));
    return p;
}

// v₋ᵧ per pair (R9): the neighbour's published std pushed through p to first order over (cx, cy, H, w, h) — its YAW error is not in v,
// it is profiled exactly (profile_objective), never counted twice.
inline std::vector<double> pair_v_minus_yaw(const V6& to, const rc::ai::parts::Table& own, double own_z0, const V6& tn, const V6& std_nb,
                                            const rc::ai::parts::Table& nb, double nb_z0, std::size_t n)
{
    std::vector<double> v(n, 0.0);
    for (int k = 0; k < 5; ++k)
    {
        if (std_nb(k) == 0.0) continue;
        V6 nu = tn, nd = tn;
        nu(k) += kStep; nd(k) -= kStep;
        const auto qu = pair_p(to, own, own_z0, nu, nb, nb_z0), qd = pair_p(to, own, own_z0, nd, nb, nb_z0);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double g = (qu[i] - qd[i]) / (2.0 * kStep) * std_nb(k);
            v[i] += g * g;
        }
    }
    return v;
}
}  // namespace detail

// R9: the inner objective of the yaw profile at the neighbour's yaw shifted by δ:
//     J(δ) = Σ_pairs ½ p(θ_own; yaw_nb + δ)² / (σ_s² + v₋ᵧ) + ½ δ² / σ_y²       (σ_y = std_nb(5); the δ term absent at σ_y = 0)
inline double profile_objective(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, double own_z0,
                                const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                                const rc::ai::parts::Table& nb, double nb_z0, double sigma_s, double delta)
{
    const double sy = std_nb(5);
    double J = sy > 0.0 ? 0.5 * delta * delta / (sy * sy) : 0.0;
    detail::V6 tn = theta_nb;
    tn(5) += delta;
    const auto p = detail::pair_p(theta_own, own, own_z0, tn, nb, nb_z0);
    if (std::ranges::none_of(p, [](double x) { return x > 0.0; })) return J;
    const auto v = detail::pair_v_minus_yaw(theta_own, own, own_z0, tn, std_nb, nb, nb_z0, p.size());
    for (std::size_t i = 0; i < p.size(); ++i)
        if (p[i] > 0.0) J += 0.5 * p[i] * p[i] / (sigma_s * sigma_s + v[i]);
    return J;
}

// R9: the profile's value E(θ_own) = min_δ J(δ) and its minimiser δ*. J(0) = 0 (apart or touching at the published yaw) ⇒ (0, 0) exactly.
// The minimiser lies in |δ| ≤ σ_y √(2 J(0)) (outside it the quadratic alone exceeds J(0)): golden section on that derived bracket, with
// δ = 0 as a candidate. σ_y = 0 ⇒ δ* = 0, the exact form.
struct ProfileMin { double E = 0.0, delta = 0.0; };
inline ProfileMin profile_min(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, double own_z0,
                              const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                              const rc::ai::parts::Table& nb, double nb_z0, double sigma_s)
{
    const auto J = [&](double d) { return profile_objective(theta_own, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s, d); };
    ProfileMin out;
    const double J0 = J(0.0);
    if (not (J0 > 0.0)) return out;
    out.E = J0;
    const double sy = std_nb(5);
    if (sy > 0.0)
    {
        const double B = sy * std::sqrt(2.0 * J0);
        const double g = 0.5 * (std::sqrt(5.0) - 1.0);
        double lo = -B, hi = B, x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo), f1 = J(x1), f2 = J(x2);
        for (int it = 0; it < detail::kGoldenIters; ++it)
        {
            if (f1 <= f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - g * (hi - lo); f1 = J(x1); }
            else          { lo = x1; x1 = x2; f1 = f2; x2 = lo + g * (hi - lo); f2 = J(x2); }
        }
        const double xm = f1 <= f2 ? x1 : x2, fm = std::min(f1, f2);
        if (fm < out.E) { out.delta = xm; out.E = fm; }
    }
    return out;
}

// The profile term of this object's solid against one neighbour's (see the header). R9 (replaces R8): the neighbour's yaw error is
// PROFILED, as CW1 profiles the wall's error — E(θ) = min_δ J(δ) — not marginalised into p (a marginal pushes on the legal side). The
// exact |·| geometry is kept; the V-kink of |sin Δ| at aligned orientations is absorbed by the inner minimum (E is C¹ there for σ_y > 0).
// Aligned contact (no penetration at δ = 0) ⇒ J(0) = 0 ⇒ E = 0 and grad = 0 exactly.
// Gradient and Gauss–Newton curvature on (cx, cy, H, w, h) by the envelope theorem: those of the outer term with yaw_nb + δ* held fixed
// (v₋ᵧ fixed, as CW1 holds v) — J is differentiable in those at δ* (they do not move the relative yaw).
// THE YAW (task-3 review fix 1): the profile's minimiser δ* often lands ON the relative-yaw kink (the inner min aligns the two boxes),
// where J is not differentiable in the own yaw and the envelope theorem fails (a central difference straddles the symmetric V: ≈ 0
// while E has a real slope). So for σ_y > 0 the yaw component is taken from the C¹ profile E itself: grad₅ = the central difference
// of E in θ₅, the inner min RE-SOLVED at each side (kProfileStep). Not the joint direction (θ₅, δ) += (h, h) at the found δ* (inner
// stationarity): exact on the kink, but off it that slope carries ∂J/∂δ at δ*, which is not 0 to better than the golden search's
// stopping error (3e-6 relative, measured), whereas a re-solved minimum VALUE is insensitive to that error to second order.
// Its Gauss–Newton curvature is the profile's own as ONE residual r = √(2E):
// ∂r/∂θ₅ = grad₅/r, so hess₅₅ = grad₅² / (2E), and the yaw row/column couples to nothing else (block-diagonal, PSD). The same rule on
// and off the kink, so the curvature is continuous in θ. σ_y = 0 keeps the exact form (no profile, the envelope on every DOF).
inline Term interpenetration_term(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, double own_z0,
                                  const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                                  const rc::ai::parts::Table& nb, double nb_z0, double sigma_s)
{
    using V6 = detail::V6;
    Term out;
    const ProfileMin pm = profile_min(theta_own, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s);
    if (not (pm.E > 0.0)) return out;                                  // apart or touching at the published yaw: exactly nothing
    const double delta = pm.delta, Jd = pm.E;
    const double sy = std_nb(5);
    // the yaw component from the profile itself (see above): the central difference of E, the inner min re-solved at each side
    double g5 = 0.0;
    const auto put_yaw = [&]
    {
        if (not (sy > 0.0)) return;
        V6 up = theta_own, dn = theta_own;
        up(5) += detail::kProfileStep; dn(5) -= detail::kProfileStep;
        g5 = (profile_min(up, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s).E
              - profile_min(dn, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s).E) / (2.0 * detail::kProfileStep);
        out.grad(5) = g5;
        out.hess_gn.row(5).setZero(); out.hess_gn.col(5).setZero();
        out.hess_gn(5, 5) = g5 * g5 / (2.0 * Jd);
    };
    out.delta = delta;
    out.E = Jd;
    V6 tn = theta_nb;
    tn(5) += delta;
    const auto p0 = detail::pair_p(theta_own, own, own_z0, tn, nb, nb_z0);
    if (std::ranges::none_of(p0, [](double p) { return p > 0.0; })) { put_yaw(); return out; }   // E = ½δ*²/σ_y²: only through δ*(θ₅)
    const auto v = detail::pair_v_minus_yaw(theta_own, own, own_z0, tn, std_nb, nb, nb_z0, p0.size());
    std::vector<V6> dp(p0.size(), V6::Zero());
    for (int k = 0; k < 6; ++k)
    {
        V6 up = theta_own, dn = theta_own;
        up(k) += detail::kStep; dn(k) -= detail::kStep;
        const auto pu = detail::pair_p(up, own, own_z0, tn, nb, nb_z0), pd = detail::pair_p(dn, own, own_z0, tn, nb, nb_z0);
        for (std::size_t i = 0; i < p0.size(); ++i) dp[i](k) = (pu[i] - pd[i]) / (2.0 * detail::kStep);
    }
    for (std::size_t i = 0; i < p0.size(); ++i)
    {
        if (not (p0[i] > 0.0)) continue;
        const double prec = 1.0 / (sigma_s * sigma_s + v[i]);
        out.grad += p0[i] * prec * dp[i];
        out.hess_gn += prec * dp[i] * dp[i].transpose();
    }
    put_yaw();
    return out;
}

}  // namespace rc::interp
