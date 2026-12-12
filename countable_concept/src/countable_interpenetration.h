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
// bit for bit. The curvature is Gauss–Newton by VARIABLE PROJECTION: E = ½|r(θ)|² with the profiled residuals
// r = [p_i(yaw_nb + δ*(θ))₊/√(σ_s²+v₋ᵧ,i) …, δ*(θ)/σ_y]; grad = Jᵀr, hess_gn = JᵀJ over all six DOF. J on (cx, cy, H, w, h) by the
// envelope theorem (δ* and v₋ᵧ held, as CW1 holds v); on the own yaw by re-solving δ* (see interpenetration_term). Jacobians are
// central differences of the penetration itself (the min over the SAT axes is piecewise smooth; ∂p is taken where p > 0).
// The inner minimum over δ is GLOBAL: [−B, B] is cut at every closed-form kink of p in δ and each smooth piece searched (profile_min,
// final-review I1). A hanging class translates with its top: the underside is a function of H, re-evaluated at every perturbed H, for
// the own solid and a hanging neighbour's (ZBase, final-review I2).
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
#include <span>
#include <string>
#include <string_view>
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

struct Term
{
    double E = 0.0;
    Eigen::Matrix<double, 6, 1> grad = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Matrix<double, 6, 6> hess_gn = Eigen::Matrix<double, 6, 6>::Zero();
    double delta = 0.0;   // R9: the profiled neighbour yaw error δ* (0 with no yaw std or no penetration at δ = 0)
};

namespace detail
{
inline constexpr double kStep = 1e-6;    // central-difference step (m or rad); the penetration is piecewise smooth in the pose — linear in
                                         // (cx, cy, H, w, h) on a piece, a sinusoid in the yaws (yaw_breaks)
inline constexpr double kProfileStep = 1e-5;   // central-difference step (rad) of the profiled residuals in the own yaw (δ* re-solved
                                               // at each side): r carries the inner search's stopping error, which a step h divides
                                               // by h; rᵀJ₅ = dE/dθ₅ is insensitive to it to first order (stationarity in δ), so the
                                               // gradient matches an independent difference of E to < 1e-6 relative here, where kStep
                                               // left 1e-5 (measured); the truncation h²·r‴/6 stays ≈ 1e-10.
inline constexpr int kGoldenIters = 100; // golden-section iterations on the derived bracket: a solver resolution (0.618^100 ≈ 1e-21), not a model constant
using V6 = Eigen::Matrix<double, 6, 1>;

// The penetration of every (own part, neighbour part) pair at θ_own = to, θ_nb = tn, as one vector over the pairs.
inline std::vector<double> pair_p(const V6& to, const rc::ai::parts::Table& own, ZBase own_z0, const V6& tn,
                                  const rc::ai::parts::Table& nb, ZBase nb_z0)
{
    const auto a = solid_of(to, own, own_z0.at(to(2))), b = solid_of(tn, nb, nb_z0.at(tn(2)));
    std::vector<double> p;
    p.reserve(a.size() * b.size());
    for (const auto& x : a) for (const auto& y : b) p.push_back(penetration(x, y));
    return p;
}

// v₋ᵧ per pair (R9): the neighbour's published std pushed through p to first order over (cx, cy, H, w, h) — its YAW error is not in v,
// it is profiled exactly (profile_objective), never counted twice.
inline std::vector<double> pair_v_minus_yaw(const V6& to, const rc::ai::parts::Table& own, ZBase own_z0, const V6& tn, const V6& std_nb,
                                            const rc::ai::parts::Table& nb, ZBase nb_z0, std::size_t n)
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

// ── The kinks of J(δ) (final-review I1) ──
// A sinusoid of the relative yaw Δ: k + c·cos Δ + s·sin Δ.
struct Sinus
{
    double k = 0.0, c = 0.0, s = 0.0;
    double operator()(double D) const { return k + c * std::cos(D) + s * std::sin(D); }
    Sinus operator-(const Sinus& o) const { return {k - o.k, c - o.c, s - o.s}; }
};
// Its zeros mod 2π: Δ = atan2(s, c) ± acos(−k/√(c²+s²)); none when |k| > √(c²+s²) or c = s = 0.
inline void sinus_zeros(const Sinus& f, std::vector<double>& out)
{
    const double R = std::hypot(f.c, f.s);
    if (not (R > 0.0) or std::abs(f.k) > R) return;
    const double ph = std::atan2(f.s, f.c), a = std::acos(-f.k / R);
    out.push_back(ph + a);
    out.push_back(ph - a);
}
// Every image δ = Δ − Δ₀ + j·period strictly inside (lo, hi).
inline void images(double D, double D0, double lo, double hi, double period, std::vector<double>& out)
{
    const double d = D - D0;
    for (double x = d + std::ceil((lo - d) / period) * period; x < hi; x += period)
        if (x > lo) out.push_back(x);
}

// Every δ in (lo, hi) where some pair's depth p(θ_own; yaw_nb + δ) is not smooth, from the closed form of the SAT depth.
// Turning the neighbour by δ turns each of its parts about the NEIGHBOUR's centre (offset l in its frame, fixed); the own parts do not
// move. In the own part's frame (yaw y_a, centre c_a), with Δ = yaw_nb + δ − y_a the relative yaw and (u₀, w₀) = R(−y_a)(c_nb − c_a), the
// centre offset is d(Δ) = (u₀, w₀) + R(Δ)·l and the four footprint overlaps o = r_a + r_b − |n·d| are
//     own x-axis:  a.hw + b.hw|cos Δ| + b.hh|sin Δ| − |u₀ + l_x cos Δ − l_y sin Δ|
//     own y-axis:  a.hh + b.hw|sin Δ| + b.hh|cos Δ| − |w₀ + l_x sin Δ + l_y cos Δ|
//     nb  x-axis:  b.hw + a.hw|cos Δ| + a.hh|sin Δ| − |l_x + u₀ cos Δ + w₀ sin Δ|
//     nb  y-axis:  b.hh + a.hw|sin Δ| + a.hh|cos Δ| − |l_y + w₀ cos Δ − u₀ sin Δ|
// and the z overlap z_d does not depend on δ; p = max(0, min(z_d, o₁…o₄)). Its kinks, the complete list:
//   (K1) Δ ≡ 0 (mod π/2): |cos Δ|, |sin Δ| turn — CONVEX kinks (a V in p), the only ones that can hold a local minimum with J′ ≠ 0;
//        common to every pair (all parts of an object share its yaw);
//   (K2) n·d = 0 on an axis (the −|n·d|: a concave kink) — a sinusoid's zeros;
//   (K3) an axis switch, o_j = o_k or o_k = z_d (the min: a concave kink);
//   (K4) the onset o_k = 0 (the (·)₊: p² is C¹ there, its curvature jumps).
// Between consecutive K1/K2 points every sign is fixed, so each o_k is ONE sinusoid there and K3/K4 are its closed-form zeros.
// v₋ᵧ (pair_v_minus_yaw) changes form only where the active axis does, i.e. at these same points.
inline std::vector<double> yaw_breaks(const V6& to, const rc::ai::parts::Table& own, ZBase own_z0, const V6& tn,
                                      const rc::ai::parts::Table& nb, ZBase nb_z0, double lo, double hi)
{
    constexpr double kPi = 3.14159265358979323846;
    const auto A = solid_of(to, own, own_z0.at(to(2))), Bs = solid_of(tn, nb, nb_z0.at(tn(2)));
    const double ya = to(5), yn = tn(5), D0 = yn - ya, cyn = std::cos(yn), syn = std::sin(yn), cya = std::cos(ya), sya = std::sin(ya);
    const Eigen::Vector2d cn(tn(0), tn(1));
    std::vector<double> out;
    images(0.0, D0, lo, hi, 0.5 * kPi, out);                                       // K1
    std::vector<double> roots, prim;
    for (const auto& a : A)
        for (const auto& b : Bs)
        {
            const double zd = axis_depth(a.z0, a.z1, b.z0, b.z1);
            if (not (zd > 0.0)) continue;                                           // p ≡ 0 for every δ
            const Eigen::Vector2d dl = b.c - cn, dc = cn - a.c;
            const double lx = cyn * dl.x() + syn * dl.y(), ly = -syn * dl.x() + cyn * dl.y();
            const double u0 = cya * dc.x() + sya * dc.y(), w0 = -sya * dc.x() + cya * dc.y();
            const Sinus N[4] = {{u0, lx, -ly}, {w0, ly, lx}, {lx, u0, w0}, {ly, w0, -u0}};
            prim.clear();
            prim.push_back(lo); prim.push_back(hi);
            images(0.0, D0, lo, hi, 0.5 * kPi, prim);                               // K1
            for (const auto& n : N)                                                  // K2
            {
                roots.clear();
                sinus_zeros(n, roots);
                for (const double r : roots) images(r, D0, lo, hi, 2.0 * kPi, prim);
            }
            out.insert(out.end(), prim.begin() + 2, prim.end());
            std::ranges::sort(prim);
            for (std::size_t i = 0; i + 1 < prim.size(); ++i)
            {
                const double il = prim[i], ih = prim[i + 1];
                if (not (ih > il)) continue;
                const double Dm = 0.5 * (il + ih) + D0;
                const double sc = std::cos(Dm) < 0.0 ? -1.0 : 1.0, ss = std::sin(Dm) < 0.0 ? -1.0 : 1.0;
                const auto sgn = [&](const Sinus& f) { return f(Dm) < 0.0 ? -1.0 : 1.0; };
                const auto lin = [](const Sinus& f, double g) { return Sinus{g * f.k, g * f.c, g * f.s}; };
                const Sinus o[4] = {Sinus{a.hw, b.hw * sc, b.hh * ss} - lin(N[0], sgn(N[0])),
                                    Sinus{a.hh, b.hh * sc, b.hw * ss} - lin(N[1], sgn(N[1])),
                                    Sinus{b.hw, a.hw * sc, a.hh * ss} - lin(N[2], sgn(N[2])),
                                    Sinus{b.hh, a.hh * sc, a.hw * ss} - lin(N[3], sgn(N[3]))};
                roots.clear();
                for (int j = 0; j < 4; ++j)
                {
                    sinus_zeros(o[j], roots);                                       // K4
                    sinus_zeros(o[j] - Sinus{zd, 0.0, 0.0}, roots);                // K3 (z)
                    for (int k = j + 1; k < 4; ++k) sinus_zeros(o[j] - o[k], roots);   // K3
                }
                for (const double r : roots) images(r, D0, il, ih, 2.0 * kPi, out);
            }
        }
    std::ranges::sort(out);
    const auto [first, last] = std::ranges::unique(out);
    out.erase(first, last);
    return out;
}
}  // namespace detail

// R9: the inner objective of the yaw profile at the neighbour's yaw shifted by δ:
//     J(δ) = Σ_pairs ½ p(θ_own; yaw_nb + δ)² / (σ_s² + v₋ᵧ) + ½ δ² / σ_y²       (σ_y = std_nb(5); the δ term absent at σ_y = 0)
inline double profile_objective(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, ZBase own_z0,
                                const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                                const rc::ai::parts::Table& nb, ZBase nb_z0, double sigma_s, double delta)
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
// The minimiser lies in |δ| ≤ B = σ_y √(2 J(0)) (outside it the quadratic alone exceeds J(0)). σ_y = 0 ⇒ δ* = 0, the exact form.
// GLOBAL, not local (final-review I1). The published yaw std is the marginal over the quarter-turn front modes (up to ~1.9 rad live), so
// the bracket spans several quarter turns and J has a local minimum in each: one golden section over [−B, B] picked one of them
// (measured 0.4–0.8 above the true minimum at σ_y 1–2, E jumping by as much per mm of neighbour motion). Instead [−B, B] is cut at
// every kink of J (detail::yaw_breaks: K1–K4, all closed form), every kink is a candidate, and each smooth piece between two of them is
// golden-sectioned; the minimum over all of it is E.
// Why that is the global minimum. A minimiser of J on [−B, B] is (i) a kink — a candidate, evaluated exactly; or (ii) a stationary
// point inside a smooth piece. On a piece every pair's depth is ONE sinusoid of the relative yaw, p_i = α_i + R_i cos(Δ − φ_i) (or 0),
// and pieces never cross a convex kink, so each p_i is monotone or has a single extremum on it (a piece is shorter than a quarter
// turn); J = Σ ½p_i²/(σ_s² + v_i) + ½δ²/σ_y² is then unimodal on the piece whenever it is convex there, J″ ≥ 1/σ_y² + Σ λ_i p_i p_i″,
// which only a CONCAVE stretch of some p_i (p_i″ = −R_i cos(Δ − φ_i) < 0, near the depth's maximum over the turn) can break. That is
// not proved in general; it is checked against a dense grid at σ_y ∈ {0.3, 1, 2} on the live chair/table geometry
// (interpenetration_test: profile_min_global) and its consequence — E continuous within the derived 1-Lipschitz bound along a 1 mm
// sweep — is asserted there.
struct ProfileMin { double E = 0.0, delta = 0.0; };
inline ProfileMin profile_min(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, ZBase own_z0,
                              const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                              const rc::ai::parts::Table& nb, ZBase nb_z0, double sigma_s)
{
    const auto J = [&](double d) { return profile_objective(theta_own, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s, d); };
    ProfileMin out;
    const double J0 = J(0.0);
    if (not (J0 > 0.0)) return out;
    out.E = J0;
    const double sy = std_nb(5);
    if (not (sy > 0.0)) return out;
    const double B = sy * std::sqrt(2.0 * J0);
    std::vector<double> cut = detail::yaw_breaks(theta_own, own, own_z0, theta_nb, nb, nb_z0, -B, B);
    const auto keep = [&](double x, double f) { if (f < out.E) { out.E = f; out.delta = x; } };
    for (const double x : cut) keep(x, J(x));                                       // the kinks
    cut.insert(cut.begin(), -B);
    cut.push_back(B);
    const double g = 0.5 * (std::sqrt(5.0) - 1.0);
    for (std::size_t i = 0; i + 1 < cut.size(); ++i)                                // each smooth piece
    {
        double lo = cut[i], hi = cut[i + 1], x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo), f1 = J(x1), f2 = J(x2);
        // to the floating-point resolution of the bracket (x1 < x2 fails once it has none left), capped by kGoldenIters
        for (int it = 0; it < detail::kGoldenIters and x1 < x2; ++it)
        {
            if (f1 <= f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - g * (hi - lo); f1 = J(x1); }
            else          { lo = x1; x1 = x2; f1 = f2; x2 = lo + g * (hi - lo); f2 = J(x2); }
        }
        if (f1 <= f2) keep(x1, f1); else keep(x2, f2);
    }
    return out;
}

// The profile term of this object's solid against one neighbour's (see the header). R9 (replaces R8): the neighbour's yaw error is
// PROFILED, as CW1 profiles the wall's error — E(θ) = min_δ J(δ) — not marginalised into p (a marginal pushes on the legal side). The
// exact |·| geometry is kept; the V-kink of |sin Δ| at aligned orientations is absorbed by the inner minimum (E is C¹ there for σ_y > 0).
// Aligned contact (no penetration at δ = 0) ⇒ J(0) = 0 ⇒ E = 0 and grad = 0 exactly.
// VARIABLE PROJECTION (task-3 review fix 2). E = ½|r(θ)|², the profiled residual vector
//     r(θ) = [ p_i(θ; yaw_nb + δ*(θ))₊ / √(σ_s² + v₋ᵧ,i) …,  δ*(θ)/σ_y ],
// and the Gauss–Newton form is the one of r: grad = Jᵀr, hess_gn = JᵀJ over all six DOF (PSD, coupled, bounded — r is Lipschitz, so J
// is bounded however small the overlap). Columns:
//   • (cx, cy, H, w, h): the envelope theorem — ∂p_i/∂θ_k at yaw_nb + δ* held fixed, v₋ᵧ held fixed as CW1 holds v; the δ entry 0.
//     These DOF do not move the relative yaw, so J is differentiable in them at δ*.
//   • the own yaw (σ_y > 0): δ* often lands ON the relative-yaw kink (the inner min aligns the boxes), where the envelope theorem fails
//     (a difference at fixed δ* straddles the symmetric V). So the θ₅ column is the central difference of r itself, δ* RE-SOLVED at each
//     side (kProfileStep), v₋ᵧ re-evaluated there: dr/dθ₅ including dδ*/dθ₅ (= 1 on the kink, −J_δθ/J_δδ off it), with no regime test.
//     rᵀ·(that column) is dE/dθ₅ (E = ½|r|² at every θ), and its stationarity in δ makes it insensitive to the search's stopping error.
//   • σ_y = 0: no profile, δ* = 0, the envelope column on the yaw too (the exact form).
// Off the kink the coupled JᵀJ is the envelope's own curvature plus the δ*-motion it ignored; on it, the only correct one.
inline Term interpenetration_term(const Eigen::Matrix<double, 6, 1>& theta_own, const rc::ai::parts::Table& own, ZBase own_z0,
                                  const Eigen::Matrix<double, 6, 1>& theta_nb, const Eigen::Matrix<double, 6, 1>& std_nb,
                                  const rc::ai::parts::Table& nb, ZBase nb_z0, double sigma_s)
{
    using V6 = detail::V6;
    Term out;
    const ProfileMin pm = profile_min(theta_own, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s);
    if (not (pm.E > 0.0)) return out;                                  // apart or touching at the published yaw: exactly nothing
    const double delta = pm.delta, sy = std_nb(5);
    const bool profiled = sy > 0.0;
    out.delta = delta;
    out.E = pm.E;
    // the profiled residual vector at (θ, δ): the pairs' p₊/√(σ_s²+v₋ᵧ) (v₋ᵧ evaluated there), then δ/σ_y when profiled
    const auto residuals = [&](const V6& to, double d)
    {
        V6 tn = theta_nb;
        tn(5) += d;
        const auto p = detail::pair_p(to, own, own_z0, tn, nb, nb_z0);
        Eigen::VectorXd r = Eigen::VectorXd::Zero(Eigen::Index(p.size()) + (profiled ? 1 : 0));
        if (std::ranges::any_of(p, [](double x) { return x > 0.0; }))
        {
            const auto v = detail::pair_v_minus_yaw(to, own, own_z0, tn, std_nb, nb, nb_z0, p.size());
            for (std::size_t i = 0; i < p.size(); ++i)
                if (p[i] > 0.0) r(Eigen::Index(i)) = p[i] / std::sqrt(sigma_s * sigma_s + v[i]);
        }
        if (profiled) r(r.size() - 1) = d / sy;
        return r;
    };
    const Eigen::VectorXd r0 = residuals(theta_own, delta);
    const Eigen::Index m = r0.size(), np = m - (profiled ? 1 : 0);
    Eigen::Matrix<double, Eigen::Dynamic, 6> J = Eigen::Matrix<double, Eigen::Dynamic, 6>::Zero(m, 6);
    // envelope columns: ∂p/∂θ_k at yaw_nb + δ*, v₋ᵧ fixed (the yaw too when not profiled)
    {
        V6 tn = theta_nb;
        tn(5) += delta;
        const auto p0 = detail::pair_p(theta_own, own, own_z0, tn, nb, nb_z0);
        if (std::ranges::any_of(p0, [](double x) { return x > 0.0; }))
        {
            const auto v = detail::pair_v_minus_yaw(theta_own, own, own_z0, tn, std_nb, nb, nb_z0, p0.size());
            for (int k = 0; k < (profiled ? 5 : 6); ++k)
            {
                V6 up = theta_own, dn = theta_own;
                up(k) += detail::kStep; dn(k) -= detail::kStep;
                const auto pu = detail::pair_p(up, own, own_z0, tn, nb, nb_z0), pd = detail::pair_p(dn, own, own_z0, tn, nb, nb_z0);
                for (Eigen::Index i = 0; i < np; ++i)
                    if (p0[std::size_t(i)] > 0.0)
                        J(i, k) = (pu[std::size_t(i)] - pd[std::size_t(i)]) / (2.0 * detail::kStep) / std::sqrt(sigma_s * sigma_s + v[std::size_t(i)]);
            }
        }
    }
    // the own-yaw column of the profiled residuals: δ* re-solved at each side
    if (profiled)
    {
        V6 up = theta_own, dn = theta_own;
        up(5) += detail::kProfileStep; dn(5) -= detail::kProfileStep;
        const double du = profile_min(up, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s).delta;
        const double dd = profile_min(dn, own, own_z0, theta_nb, std_nb, nb, nb_z0, sigma_s).delta;
        J.col(5) = (residuals(up, du) - residuals(dn, dd)) / (2.0 * detail::kProfileStep);
    }
    out.grad = J.transpose() * r0;
    out.hess_gn = J.transpose() * J;
    return out;
}

}  // namespace rc::interp
