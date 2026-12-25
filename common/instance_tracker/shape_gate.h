/*
 * shape_gate.h — SIZE- AND HEIGHT-AWARE association (spec docs/superpowers/specs/2026-12-14-instability-raises-look-value-design.md,
 * rev 1, bed fault c). Pure Eigen + std, header-only; the countable tracker fills it, InstanceTracker reads it.
 *
 * WHY (tourDYw_p2, bed_29): the association gate scored the detection's CENTRE alone. Once the bed's σ had blown up (a capped
 * partial-view fit read as a move), the gate admitted the robot's own tray (z 0.79–0.80 m, inside the robot's silhouette) and a
 * floor-spanning mask as "bed": both centroids were inside a wide centre ellipse, and nothing asked whether their POINTS could be
 * the bed's at all.
 *
 * THE MODEL. A detection of this object puts its points ON the object's solid (the belief's parts, the same parts the LiDAR beam
 * and the offer use), up to the mask boundary error. A partial view (occlusion, framing) shows LESS of the object, never more —
 * so the test is ONE-SIDED (censored): only points BEYOND the believed solid cost anything. Three one-sided terms, each a robust
 * excess over the detection's points (the upper-tail quantile kRobustQ, the convention the fitter already uses for the cloud's
 * top, z_top_obs: a handful of stray boundary points must not decide):
 *    horizontal: the distance of a point OUTSIDE the union of the parts' footprints (0 inside);
 *    top:        a point's height above the top of the part it stands over (the NEAREST part's top when it is outside all);
 *    bottom:     a point's depth below that part's bottom.
 * Each excess e is scored as a half-Gaussian tail: t = e² / (var_belief + var_edge) — var_belief the belief's own uncertainty on
 * that boundary (centre + half extent, or the top / bottom), var_edge the detector's boundary error (kZedYoloBoundaryStdM², the
 * measured one). Plus the detection's SELF-BODY share: a mask whose points are the robot's own body is not this object's,
 * −2 ln f with f = the world fraction (common/self_body/self_body.h), the log-likelihood of "its points are the world's".
 *
 * NO NEW GATE CONSTANT. The tracker's gate is a χ²₂ quantile on the centre (gate_mahalanobis); its TAIL PROBABILITY p₀ = e^{−g/2}
 * is carried to the joint statistic T = m²_centre + Σ t_j, whose null distribution is χ²₂ + Σ_j (½δ₀ + ½χ²₁) (each one-sided term is
 * 0 with probability ½ under a correct belief): the joint gate is the T with P(T > T*) = p₀ (joint_gate below).
 * ⚑ APPROXIMATIONS (flagged): (1) the robust quantile of a per-point excess is treated as one half-normal draw per term; (2) the
 *   belief's per-boundary variance is its marginal (no cross terms); (3) kRobustQ = 0.97 is the fitter's z_top_obs convention,
 *   inherited, not re-derived.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Dense>

namespace rc::assoc
{

inline constexpr float kRobustQ = 0.97f;   // ⚑ inherited: the fitter's z_top_obs robust top (countable_fitter.cpp)

// One part of the believed solid: an oriented box (plan centre, yaw, half extents, vertical band).
struct ShapePart
{
    Eigen::Vector2f c = Eigen::Vector2f::Zero();
    float yaw = 0.0f, hx = 0.0f, hy = 0.0f, z_lo = 0.0f, z_hi = 0.0f;
};

// The track's believed solid and the variances of its boundaries.
struct ShapeEnvelope
{
    std::vector<ShapePart> parts;
    float var_side = 0.0f;   // a footprint edge's variance: centre (mean of the two axes) + half-extent ((σ_w² + σ_h²)/8)
    float var_top  = 0.0f;   // the top's (H)
    float var_bot  = 0.0f;   // the bottom's (0 for a floor-anchored body; H's for a hanging one)
};

// t, k: the statistic and its dof. The rest is a DIAGNOSTIC breakdown (never read by the gate): each term's contribution to t, its
// robust-quantile excess x (m) and the total variance v (m²) it was divided by, and the number of points.
struct ShapeStat
{
    double t = 0.0; int k = 0;
    double t_self = 0.0, t_out = 0.0, t_top = 0.0, t_bot = 0.0;
    float x_out = 0.f, x_top = 0.f, x_bot = 0.f, v_out = 0.f, v_top = 0.f, v_bot = 0.f;
    int n_pts = 0;
};

namespace detail
{
inline float quantile(std::vector<float>& v, float q)
{
    if (v.empty()) return 0.0f;
    const std::size_t k = static_cast<std::size_t>(q * float(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}
// distance of a plan point outside an oriented box (0 inside)
inline float outside(const ShapePart& b, const Eigen::Vector2f& p)
{
    const Eigen::Vector2f d = p - b.c;
    const float c = std::cos(b.yaw), s = std::sin(b.yaw);
    const float lx = std::abs(c * d.x() + s * d.y()) - b.hx, ly = std::abs(-s * d.x() + c * d.y()) - b.hy;
    return std::hypot(std::max(0.0f, lx), std::max(0.0f, ly));
}
}  // namespace detail

// The one-sided statistic of a detection's points against the believed solid (k = the number of one-sided terms scored), plus the
// self-body term −2 ln f. No points or no parts ⇒ {−2 ln f, 0}.
inline ShapeStat shape_statistic(const ShapeEnvelope& env, const std::vector<Eigen::Vector3f>& pts, float var_edge,
                                 float world_fraction = 1.0f)
{
    ShapeStat st;
    const float f = std::clamp(world_fraction, 0.0f, 1.0f);
    st.t = f > 0.0f ? -2.0 * std::log(double(f)) : std::numeric_limits<double>::infinity();
    st.t_self = st.t;
    st.n_pts = int(pts.size());
    if (pts.empty() or env.parts.empty()) return st;
    std::vector<float> e_out, e_top, e_bot;
    e_out.reserve(pts.size()); e_top.reserve(pts.size()); e_bot.reserve(pts.size());
    for (const auto& p : pts)
    {
        const Eigen::Vector2f q(p.x(), p.y());
        float dmin = std::numeric_limits<float>::infinity();
        const ShapePart* near = nullptr;
        for (const auto& b : env.parts)
        {
            const float d = detail::outside(b, q);
            if (d < dmin or (d == dmin and near and b.z_hi > near->z_hi)) { dmin = d; near = &b; }   // inside several: the tallest
        }
        e_out.push_back(dmin);
        e_top.push_back(std::max(0.0f, p.z() - near->z_hi));
        e_bot.push_back(std::max(0.0f, near->z_lo - p.z()));
    }
    const auto term = [&](std::vector<float>& e, float var, double& t_term, float& x_rec, float& v_rec)
    {
        const double x = detail::quantile(e, kRobustQ);
        const double v = double(var) + double(var_edge);
        const double c = v > 0.0 ? x * x / v : (x > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        st.t += c;
        t_term = c; x_rec = float(x); v_rec = float(v);
        ++st.k;
    };
    term(e_out, env.var_side, st.t_out, st.x_out, st.v_out);
    term(e_top, env.var_top, st.t_top, st.x_top, st.v_top);
    term(e_bot, env.var_bot, st.t_bot, st.x_bot, st.v_bot);
    return st;
}

// χ²_ν upper tail Q(ν/2, x/2), ν ≥ 1 integer: Q₁ = erfc(√(x/2)), Q₂ = e^{−x/2}, Q_{ν+2} = Q_ν + (x/2)^{ν/2} e^{−x/2} / Γ(ν/2 + 1).
inline double chi2_tail(int nu, double x)
{
    if (not (x > 0.0)) return 1.0;
    double q = (nu % 2 == 1) ? std::erfc(std::sqrt(0.5 * x)) : std::exp(-0.5 * x);
    for (int v = (nu % 2 == 1) ? 1 : 2; v < nu; v += 2)
        q += std::exp(0.5 * double(v) * std::log(0.5 * x) - 0.5 * x - std::lgamma(0.5 * double(v) + 1.0));
    return std::min(1.0, q);
}

// P(T > x) for T = χ²₂ + Σ_{j<k} (½δ₀ + ½χ²₁): a binomial mixture of χ²_{2+i}.
inline double joint_tail(int k, double x)
{
    double p = 0.0;
    for (int i = 0; i <= k; ++i)
        p += std::exp(std::lgamma(double(k + 1)) - std::lgamma(double(i + 1)) - std::lgamma(double(k - i + 1)) - double(k) * std::log(2.0))
           * chi2_tail(2 + i, x);
    return p;
}

// The joint gate: the T* with joint_tail(k, T*) = the centre gate's tail probability e^{−g/2} (bisection; exact for k = 0).
inline double joint_gate(double gate_centre, int k)
{
    if (k <= 0) return gate_centre;
    const double p0 = std::exp(-0.5 * gate_centre);
    double lo = gate_centre, hi = gate_centre + 10.0;
    while (joint_tail(k, hi) > p0) hi *= 2.0;
    for (int it = 0; it < 100; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        (joint_tail(k, mid) > p0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace rc::assoc
