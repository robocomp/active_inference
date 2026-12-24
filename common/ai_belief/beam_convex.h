// beam_convex.h — the per-ray LiDAR beam likelihood of beam_ray.h for ONE convex primitive, through its signed distance only
// (spec 2026-12-23-cylinder-primitive, Task 3). beam_ray.h is untouched; this file reuses its 1-D math (StudentT, GaussLegendre01,
// quantile_nodes_z, ray_likelihood, Phi, BeamRays, BeamConfig).
//
// THE MODEL (the box's, beam_ray.h:1-14, on one convex solid):
//   p(rho|th) = (1-pi)(1-m) p_pass + pi E_{delta|delta>d}[ m St(t(delta)-rho) + (1-m) p_pass G(t(delta)-rho) ],  pi = Phi(-d/s),
//   d = min over t in [0, rho_max] of sdf(o + t u)   (convex in t for a convex solid: a 1-D convex minimum, golden section),
//   t(delta) = the SMALLEST t in [0, t*] with sdf(o + t u) = delta   (0 when sdf(o) <= delta: the atom, beam_ray.h:1130 "t = 0").
//   E = -log[p/((1-m) p_pass)]; a ray with d > kBeamFarSigmas*s adds exactly 0 (beam_ray.h:1031, the 8 sigma floor).
//
// OUTPUT CONVENTION (binding, Task 5 converts): E is the ENERGY (-log-likelihood, the same additive constant as beam_rays_energy:
// 0 for a ray that does not see the model); g = grad_theta E is the GRADIENT of E (NOT negated); W is the PSD curvature
// (information) of the sum of the rays. accumulate_* ADDS into W, g, *E (never assigns; null pointers allowed). The engine's hook
// convention is I += W, b += -g.
//
// QUADRATURE (what mirrors what in beam_ray.h). The box integrates in t on a composite rule between breakpoints (beam_ray.h:1135-
// 1195). For ONE convex primitive of unknown face structure the same expectation is taken in delta (the form of the spec's p and of
// ray_likelihood), at the conditional quantiles of the upper tail (quantile_nodes_z, beam_ray.h:365), kConvexNodes Gauss-Legendre
// nodes per panel (the box's rule has kBeamN = 4 per t-subinterval; 4 per delta-panel measured 1e-3..1e-2 off, 12 meets 1e-4: the test).
// The panel LEVELS are the box's breakpoint sets carried into delta (delta = sdf at the box's breakpoint t):
//   - the box's z_levels (beam_ray.h:1142-1150: delta = -s z_j, z_j = -3 ... +3 step 0.6, cfg.z_levels), those with delta > d, and the
//     same 0.6 spacing CONTINUED below -3 down to d (the box stops at kBeamZMax; in delta the lower tail past it is one wide panel
//     where m St + a G still varies 10x: measured 14 % error in that panel's mean);
//   - the box's e_levels (beam_ray.h:1140-1141: t = rho + G^-1(Phi(z_j)), where the range density's mass is), mapped by sdf(o + t u)
//     for t in (0, t*);
//   - the kinks of sdf inside the solid (the box's face changes, beam_ray.h:1152-1153), found from the convex f's tangents (kinks());
//   - s(0) (the atom boundary: delta >= s(0) maps to t = 0, beam_ray.h:1124);
//   - a graded refinement d + theta (L_prev - d), theta = 1/2, 1/4, 1/8, toward the tail's lower limit (the sqrt end-point of t(delta)
//     at a minimum; the box's t-space rule has none);
//   - the first level is +inf and the last is d/s (beam_ray.h:1244 lb/bc).
// A level within 1e-9 of the previous one is dropped: a numerical dedupe (a zero-width panel), not a model gate.
//
// GRADIENT: that of the DISCRETISED energy (as beam_ray.h:1230 "the gradient is that of the discretised energy"): through the
// nodes' crossings t_k, their delta_k and weights w_k, which move with the panel levels (d and s(0) depend on p; the z_levels
// are fixed). dt_k/dp = (d delta_k/dp - d_p sdf(x_k))/d_t sdf(x_k) (implicit function); d d/dp = d_p sdf(x*) (envelope); d s(0)/dp =
// d_p sdf(o). d_t sdf is -(g_cx, g_cy, g_z0+g_z1) . u (translation identity, primitive.h:123: the first four entries of p are
// (cx, cy, z0, z1) for every primitive).
//
// CURVATURE (beam_ray.h:1241-1270, one part): W_p = r J̄J̄ᵀ/V + (1-o) I_d dd ddᵀ with r = m S̄ pi/p, o = a Ḡ/(m S̄ + a) (beam_ray.h:1261
// o_front on the quadrature that integrated B: here the same weights, so B <= pi_rule holds termwise), V = (1+e²/c²)/p0 + Var t
// (Var t scaled by the truncated normal's exact variance), I_d = (phi(z_d)/s)²[1/pi + 1/(1-pi)]; J̄ = the mean of dt_k/dp at
// FIXED delta over the K_m = cfg.gl nodes of the tail. The information rule accumulate_beam_rays uses (beam_ray.h:1319-1345) is
// the plain SUM of the rays' W, g, E, each ray weighted by its own m_i, no sweep weight (kappa == 1): reproduced here, mapped to theta
// by W_theta = Jᵀ W_p J, g_theta = Jᵀ g_p.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include "beam_ray.h"
#include "primitive.h"

#ifndef BEAM_CONVEX_NODES
#define BEAM_CONVEX_NODES 12   // test hook: beam_bias_test_n24 builds the 24-node rule; production keeps 12
#endif

namespace rc::ai::beam
{
namespace detail
{
inline constexpr int    kConvexNodes    = BEAM_CONVEX_NODES;     // Gauss-Legendre nodes per delta-panel (see QUADRATURE; the box's kBeamN = 4 is for its t-space rule)
inline constexpr double kConvexLevelTol = 1e-9;   // numerical dedupe of panel levels (z units); see the header comment

template <prim::Primitive Pr>
struct ConvexRay
{
    using Vp = Eigen::Matrix<double, Pr::P, 1>;
    using Mp = Eigen::Matrix<double, Pr::P, Pr::P>;
    const Pr* s = nullptr;
    Eigen::Vector3d o, u;
    double rho_max = 0.0;

    double f(double t) const { return prim::sdf(*s, o + t * u); }
    // sdf, its p-gradient and its derivative along the ray, at t
    double fg(double t, Vp& gp, double& st) const
    {
        gp = Vp::Zero();
        const double v = prim::sdf(*s, o + t * u, &gp);
        st = -(gp[0] * u.x() + gp[1] * u.y() + (gp[2] + gp[3]) * u.z());
        return v;
    }
    // t* (the minimiser of the convex f on [0, rho_max]) by golden section; the endpoints are candidates
    double argmin() const
    {
        constexpr double gr = 0.6180339887498949;
        double lo = 0.0, hi = rho_max;
        double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo), f1 = f(x1), f2 = f(x2);
        for (int it = 0; it < 120 and hi - lo > 1e-14 * rho_max; ++it)
        {
            if (f1 <= f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = f(x1); }
            else          { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = f(x2); }
        }
        double tb = 0.5 * (lo + hi), fb = f(tb);
        for (double c : {0.0, rho_max}) if (const double fc = f(c); fc <= fb) { fb = fc; tb = c; }
        return tb;
    }
    // d d/dp at the minimiser t*: the envelope theorem. An interior minimum of a convex sdf can sit on a KINK (inside the solid the
    // sdf is the max of its faces' distances, and a ray's deepest point is where two faces meet; the box's "(s+ J- + s- J+)/(s- + s+)",
    // beam_ray.h:1165 area). There the gradient is the convex combination of the two one-sided gradients whose along-ray slopes
    // cancel: (s'_+ g_- - s'_- g_+)/(s'_+ - s'_-), the one-sided slopes read at t* -/+ eps. A smooth minimum gives their mean
    // (O(eps) from g); a boundary minimum (t* = 0 or rho_max), or one-sided slopes that do not straddle zero, gives g(t*).
    Vp envelope(double ts, double d) const
    {
        constexpr double eps = 1e-8;
        Vp g0;
        double s0t = 0.0;
        fg(ts, g0, s0t);
        (void)d;
        if (not (ts > eps and ts < rho_max - eps)) return g0;
        Vp gm, gp;
        double sm = 0.0, sp = 0.0;
        fg(ts - eps, gm, sm);
        fg(ts + eps, gp, sp);
        if (not (sm < 0.0 and sp > 0.0)) return g0;
        return (sp * gm - sm * gp) / (sp - sm);
    }
    // The kinks of the convex f on [a, b] (inside the solid f is the max of its faces' distances: the box's "face changes",
    // part_geometry, beam_ray.h:1004-1021; outside f is C1, so the caller passes only the inside stretch). f' is non-decreasing;
    // a kink is a jump of f'. On a piece with end tangents (f_a, s_a), (f_b, s_b) meeting at t_x, the gap g = f(t_x) - max(tangents)(t_x)
    // satisfies g/((s_b - s_a)(t_b - t_a)) = 1/8 for a parabola and 0 for a kink between two linear pieces. A piece whose slope changes by
    // less than kKinkJump is taken as straight; otherwise it is split at t_x when kink-like (kappa < 1/16) and at the midpoint when not
    // (a kink can hide in a curved piece: a first version that stopped at kappa >= 1/16 missed one, measured), down to 1e-6 rho_max,
    // where t_x is emitted. kKinkJump (1e-2, in slope = sdf per metre): a kink with a smaller jump bends t(delta) by < 1 % and is not
    // worth a panel; it bounds the work to ~ 100 pieces per curved face. Both numbers only decide where to ADD a panel level.
    static constexpr double kKinkJump = 1e-2;
    void kinks(double a, double b, int depth, std::vector<double>& out) const
    {
        const double eta = 1e-9 * rho_max;
        if (depth > 60 or not (b - a > 4.0 * eta)) return;
        Vp g; double sa = 0.0, sb = 0.0;
        const double fa = fg(a + eta, g, sa), fb = fg(b - eta, g, sb);
        if (not (sb - sa > kKinkJump)) return;   // straight (to the jump that matters)
        const double ta = a + eta, tb = b - eta;
        const double tx = std::clamp((fb - fa + sa * ta - sb * tb) / (sa - sb), ta, tb);
        const double gap = f(tx) - std::max(fa + sa * (tx - ta), fb + sb * (tx - tb));
        const bool kink_like = gap < (sb - sa) * (tb - ta) / 16.0;
        if (tb - ta < 1e-6 * rho_max or (kink_like and not (tx > ta + eta and tx < tb - eta)))
        {   // isolated: polish by intersecting the one-sided tangents at tx -/+ 1e-8 (quadratic for a piecewise-smooth kink)
            double tk = tx;
            for (int it = 0; it < 6; ++it)
            {
                constexpr double e = 1e-8;
                double sl = 0.0, sr = 0.0;
                const double fl = fg(tk - e, g, sl), fr = fg(tk + e, g, sr);
                if (not (sr - sl > 1e-9)) break;
                const double tn = (fr - fl + sl * (tk - e) - sr * (tk + e)) / (sl - sr);
                if (not (std::abs(tn - tk) > 0.0)) break;
                tk = tn;
            }
            out.push_back(tk);
            return;
        }
        const double cut = kink_like ? tx : 0.5 * (a + b);
        kinks(a, cut, depth + 1, out);
        kinks(cut, b, depth + 1, out);
    }
    // d level / dp at a kink t_k: the two one-sided gradients combined so the along-ray slopes cancel (same form as envelope()).
    Vp kink_grad(double tk) const
    {
        constexpr double eps = 1e-8;
        Vp gm, gp;
        double sm = 0.0, sp = 0.0;
        fg(tk - eps, gm, sm);
        fg(tk + eps, gp, sp);
        if (not (sp - sm > 0.0)) return gm;
        return (sp * gm - sm * gp) / (sp - sm);
    }
    // the smallest t in [0, ts] with f(t) = delta; 0 when f(0) <= delta. f decreases from f(0) to f(ts) <= delta there (convex).
    double crossing(double delta, double ts, double f0) const
    {
        if (not (f0 > delta)) return 0.0;
        double lo = 0.0, hi = ts, flo = f0 - delta, fhi = f(hi) - delta;
        if (not (fhi < 0.0)) return ts;   // delta at the minimum within rounding
        // Illinois (regula falsi with the retained end's value halved) on the bracket [lo, hi], f(lo) > 0 > f(hi), with a bisection
        // step every third iteration so the bracket always closes; stops when it is at rounding width or the residual is 0.
        int side = 0;
        for (int it = 0; it < 200; ++it)
        {
            double mid = (lo * fhi - hi * flo) / (fhi - flo);
            if (not (mid > lo and mid < hi) or it % 3 == 2) mid = 0.5 * (lo + hi);   // safeguard: a bisection step every third, and whenever the
            if (not (mid > lo and mid < hi)) break;                                 // interpolant leaves the bracket (rounding): the bracket then closes
            const double fm = f(mid) - delta;
            if (fm == 0.0) return mid;
            if (fm > 0.0) { lo = mid; flo = fm; if (side == +1) fhi *= 0.5; side = +1; }
            else          { hi = mid; fhi = fm; if (side == -1) flo *= 0.5; side = -1; }
            if (hi - lo <= 4e-16 * hi) break;
        }
        return 0.5 * (lo + hi);
    }
};

template <int P>
struct ConvexOut
{
    double E = 0.0;
    Eigen::Matrix<double, P, 1> g = Eigen::Matrix<double, P, 1>::Zero();
    Eigen::Matrix<double, P, P> W = Eigen::Matrix<double, P, P>::Zero();
};

// One ray. false iff it contributes exactly 0 (not a usable ray, or d > 8 s).
template <prim::Primitive Pr, bool Deriv>
inline bool convex_ray_term(const Pr& pr, const BeamRays& rays, std::size_t i, const BeamConfig& cfg, ConvexOut<Pr::P>& out)
{
    constexpr int P = Pr::P;
    using Vp = Eigen::Matrix<double, P, 1>;
    out = ConvexOut<P>{};
    if (not p_f_consistent(rays) or i >= rays.endpoints.size()) return false;            // beam_ray.h:1013
    const Eigen::Vector3d du = rays.endpoints[i] - rays.origin;
    const double rho = du.norm();
    if (not (rho > 0.0)) return false;
    const double sigma = rays.sigma_s, m = rays.m[i];
    ConvexRay<Pr> R;
    R.s = &pr; R.o = rays.origin; R.u = du / rho; R.rho_max = rays.rho_max;

    const double ts = R.argmin();
    Vp dd;
    double st_unused = 0.0;
    const double d = R.fg(ts, dd, st_unused);
    dd = R.envelope(ts, d);
    if (not (d <= kBeamFarSigmas * sigma)) return false;   // the 8 sigma floor: exactly 0 (beam_ray.h:1031)
    Vp ds0;
    double stmp = 0.0;
    const double s0 = R.fg(0.0, ds0, stmp);
    const double zd = d / sigma, pi = Phi_upper(zd);
    const double rho_pass = rays.p_f.empty() ? rays.rho_max : 1.0 / rays.p_f[i];   // a_ref's p_f (beam_ray.h:1017)

    // ── panel levels: z = +inf, the tail's levels descending, d/s ──
    struct Level { double z; Vp dL; };   // dL = d(delta-level)/dp
    std::vector<Level> lv;
    lv.push_back({std::numeric_limits<double>::infinity(), Vp::Zero()});
    {
        std::vector<Level> mid;
        for (double zl : cfg.z_levels) if (-zl > zd) mid.push_back({-zl, Vp::Zero()});
        // The box stops its z_levels at +-kBeamZMax because its t-space rule integrates the Gaussian's weight exactly through the
        // crossings. In delta, with 4 nodes per panel, the lower tail past -kBeamZMax is one wide panel where H = m St + a G still
        // varies by 10x (measured: 14 % error in that panel's mean, 5e-3 in E for a shallow ray whose p is dominated by it): the same
        // spacing is continued down to d.
        for (double zl = -kBeamZMax - kBeamZStep; zl > zd; zl -= kBeamZStep) mid.push_back({zl, Vp::Zero()});
        if (s0 / sigma > zd) mid.push_back({s0 / sigma, ds0});
        // the kinks of sdf on the descending branch (the box's face changes, beam_ray.h:1152-1153): delta = sdf there, and the level
        // moves with p by kink_grad (the two faces' gradients combined).
        {
            std::vector<double> ks;
            if (d < 0.0) R.kinks(R.crossing(0.0, ts, s0), ts, 0, ks);   // outside the solid sdf is C1: only the inside stretch has kinks
            for (double tkk : ks)
            {
                Vp gp; double stt;
                const double lev = R.fg(tkk, gp, stt) / sigma;
                if (lev > zd) mid.push_back({lev, R.kink_grad(tkk)});
            }
        }
        // the box's e_levels (beam_ray.h:1140-1141: breakpoints t = rho + G^-1(Phi(z_j)), where St's mass is) carried into delta:
        // the level is delta = sdf at that t (t fixed in p, so d level/dp = d_p sdf there). Without them the 4 nodes per panel
        // cannot resolve the range density's peak (measured: relative error 1e-3..1e-2 on a third of the rays).
        for (double e : cfg.e_levels)
            if (const double tb = rho + e; tb > 0.0 and tb < ts)
            {
                Vp gp; double stt;
                const double lev = R.fg(tb, gp, stt) / sigma;
                if (lev > zd) mid.push_back({lev, gp});
            }
        std::ranges::sort(mid, [](const Level& a, const Level& b) { return a.z > b.z; });
        for (const Level& l : mid)
        {
            if (not (l.z > zd + kConvexLevelTol)) continue;
            if (l.z < lv.back().z - kConvexLevelTol) lv.push_back(l);
            else if (not l.dL.isZero()) lv.back().dL = l.dL;   // the s(0) level wins a coincidence with a fixed level
        }
        // Graded refinement toward d: t(delta) ~ t* - sqrt(2 (delta - d)/sdf'') at the minimum (a sqrt end-point singularity in delta that
        // a 4-node Gauss-Legendre panel cannot integrate; the box's t-space rule has none). Levels d + theta (L_prev - d), theta = 1/2,
        // 1/4, 1/8 (a graded mesh: the standard remedy for an end-point singularity), L_prev the last level above d (d + 1 sigma if
        // that is +inf). A mesh refinement of the quadrature, not a model gate.
        {
            const Level prev = lv.back();
            const double zp = std::isinf(prev.z) ? zd + 1.0 : prev.z;
            const Vp dLp = std::isinf(prev.z) ? Vp(dd * 0.0) : prev.dL;
            for (double th : {0.5, 0.25, 0.125})
            {
                const Level l{zd + th * (zp - zd), th * dLp + (1.0 - th) * dd};
                if (l.z < lv.back().z - kConvexLevelTol and l.z > zd + kConvexLevelTol) lv.push_back(l);
            }
        }
        lv.push_back({zd, dd});
    }
    std::vector<double> zs;
    for (const Level& l : lv) zs.push_back(l.z);
    std::vector<double> delta, w;
    static const GaussLegendre01 glc = GaussLegendre01::make(kConvexNodes);
    quantile_nodes_z(sigma, zs, glc, delta, w);

    const std::size_t K = glc.u.size(), n = lv.size() - 1;
    std::vector<double> tk(n * K), dEdt(n * K), dEdw(n * K);
    std::vector<Vp> dtk;
    std::vector<double> sdt(n * K, 0.0);
    std::vector<Vp> gk(n * K, Vp::Zero());
    for (std::size_t q = 0; q < n * K; ++q)
    {
        tk[q] = R.crossing(delta[q], ts, s0);
        if (tk[q] > 0.0) R.fg(tk[q], gk[q], sdt[q]);
    }
    double dE_dpi = 0.0;
    const double rm = rho_pass;
    const RayLik rl = ray_likelihood(cfg.st, rho, m, pi, rm, tk, w, dEdt, &dE_dpi, dEdw);
    out.E = rl.E;
    if constexpr (not Deriv) return true;

    // ── gradient of the discretised energy ──
    const double lphn = log_phi(zd);
    const double dpi_scale = -std::exp(lphn) / sigma;        // d pi / d d
    Vp g = dE_dpi * dpi_scale * dd;
    const double inv_pi = std::exp(-log_Phi_upper(zd));
    auto phi_of = [](double z) { return std::isinf(z) ? 0.0 : std::exp(log_phi(z)); };
    for (std::size_t j = 1; j <= n; ++j)
    {
        const double phj = phi_of(lv[j].z), phj1 = phi_of(lv[j - 1].z);
        const Vp dDelta = (-phj * lv[j].dL + phj1 * lv[j - 1].dL) / sigma;   // d(b_j - b_{j-1})/dp
        const Vp dpi = dpi_scale * dd;
        for (std::size_t k = 0; k < K; ++k)
        {
            const std::size_t q = (j - 1) * K + k;
            const double uk = glc.u[k], phk = phi_of(delta[q] / sigma);
            const Vp ddel = (phk > 0.0) ? Vp((uk * phj * lv[j].dL + (1.0 - uk) * phj1 * lv[j - 1].dL) / phk) : Vp(Vp::Zero());
            const Vp dw = (glc.w[k] * inv_pi) * dDelta - (w[q] * inv_pi) * dpi;
            g += dEdw[q] * dw;
            if (tk[q] > 0.0 and sdt[q] != 0.0) g += dEdt[q] * ((ddel - gk[q]) / sdt[q]);
        }
    }
    out.g = g;

    // ── curvature: moments on the K_m delta-quantile nodes of the tail ──
    {
        const std::size_t Km = cfg.gl.u.size();
        const std::array<double, 2> lb{-kInf, log_Phi_upper(zd)}, bc{1.0, Phi(zd)};
        std::vector<double> md, mw;
        quantile_nodes_log(sigma, lb, bc, cfg.gl, md, mw);
        double tbar = 0.0, dbar = 0.0;
        Vp Jbar = Vp::Zero();
        std::vector<double> tks(Km, 0.0);
        for (std::size_t k = 0; k < Km; ++k)
        {
            const double tb = R.crossing(md[k], ts, s0);
            tks[k] = tb;
            if (tb > 0.0)
            {
                Vp gp; double st;
                R.fg(tb, gp, st);
                if (st != 0.0) Jbar += mw[k] * (-gp / st);   // at fixed delta: the box's dt_of_level (beam_ray.h:1056)
            }
            tbar += mw[k] * tb; dbar += mw[k] * md[k];
        }
        double vt = 0.0, vd = 0.0;
        for (std::size_t k = 0; k < Km; ++k) { vt += mw[k] * (tks[k] - tbar) * (tks[k] - tbar); vd += mw[k] * (md[k] - dbar) * (md[k] - dbar); }
        const double lam = std::exp(lphn - log_Phi_upper(zd));
        const double v_exact = sigma * sigma * (1.0 + zd * lam - lam * lam);
        const double var_t = (vd > 0.0) ? vt * v_exact / vd : vt;
        const double eb = tbar - rho, c2 = cfg.st.c * cfg.st.c;
        const double V = (1.0 + eb * eb / c2) / cfg.st.p0 + var_t;
        const double Id = (std::exp(2.0 * lphn - log_Phi_upper(zd)) + std::exp(2.0 * lphn - log_Phi_upper(-zd))) / (sigma * sigma);
        out.W = (V > 0.0 ? rl.r_member / V : 0.0) * (Jbar * Jbar.transpose()) + ((1.0 - rl.o_front) * Id) * (dd * dd.transpose());
    }
    return true;
}
}  // namespace detail

// Energy of ray i on one convex primitive; optionally its gradient in the primitive's parameters p (NOT negated).
template <prim::Primitive Pr>
inline double convex_ray_energy(const Pr& pr, const BeamRays& rays, std::size_t i, const BeamConfig& cfg,
                                Eigen::Matrix<double, Pr::P, 1>* grad = nullptr)
{
    detail::ConvexOut<Pr::P> o;
    if (grad)
    {
        if (not detail::convex_ray_term<Pr, true>(pr, rays, i, cfg, o)) { grad->setZero(); return 0.0; }
        *grad = o.g;
    }
    else if (not detail::convex_ray_term<Pr, false>(pr, rays, i, cfg, o)) return 0.0;
    return o.E;
}

// Sum over the ray-set, mapped to the model state th by p = p(th), J = dp/dth (P x N). ADDS into W, g, *E (null allowed).
template <prim::Primitive Pr, int N>
inline void accumulate_beam_rays_convex(const Pr& pr, const Eigen::Matrix<double, Pr::P, N>& J, const BeamRays& rays,
                                        const BeamConfig& cfg, Eigen::Matrix<double, N, N>* W, Eigen::Matrix<double, N, 1>* g,
                                        double* E)
{
    constexpr int P = Pr::P;
    assert(rays.m.size() == rays.endpoints.size());
    assert(detail::p_f_consistent(rays));
    Eigen::Matrix<double, P, P> Wp = Eigen::Matrix<double, P, P>::Zero();
    Eigen::Matrix<double, P, 1> gp = Eigen::Matrix<double, P, 1>::Zero();
    double Esum = 0.0;
    detail::ConvexOut<P> o;
    const bool deriv = (W != nullptr or g != nullptr);
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
    {
        const bool hit = deriv ? detail::convex_ray_term<Pr, true>(pr, rays, i, cfg, o) : detail::convex_ray_term<Pr, false>(pr, rays, i, cfg, o);
        if (hit) { Esum += o.E; gp += o.g; Wp += o.W; }
    }
    if (W) *W += J.transpose() * Wp * J;
    if (g) *g += J.transpose() * gp;
    if (E) *E += Esum;
}
}  // namespace rc::ai::beam
