// beam_reference.h — the independent reference for the per-ray beam energy on ONE convex primitive (moved out of
// beam_convex_test.cpp so beam_bias_test shares it). Code independent of the kernel: t(delta) by bisection on sdf, t* by a ternary
// search, a 20 000-point-and-up trapezoid over the upper tail of delta (delta = d + v^2 removes the sqrt end-point of t(delta)).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "ai_belief/beam_convex.h"

template <class Pr>
inline double reference_energy(const Pr& s, const rc::ai::beam::BeamRays& rays, std::size_t i, const rc::ai::beam::BeamConfig& cfg, int N)
{
    const Eigen::Vector3d du = rays.endpoints[i] - rays.origin;
    const double rho = du.norm(), sg = rays.sigma_s, m = rays.m[i], rmax = rays.rho_max;
    const Eigen::Vector3d u = du / rho;
    auto f = [&](double t) { return rc::ai::prim::sdf(s, rays.origin + t * u); };
    double lo = 0.0, hi = rmax;
    for (int it = 0; it < 300; ++it)   // ternary search on the convex f
    {
        const double a = lo + (hi - lo) / 3.0, b = hi - (hi - lo) / 3.0;
        if (f(a) <= f(b)) hi = b; else lo = a;
    }
    double ts = 0.5 * (lo + hi), d = f(ts);
    if (f(0.0) <= d) { ts = 0.0; d = f(0.0); }
    if (f(rmax) < d) { ts = rmax; d = f(rmax); }
    const double s0 = f(0.0), a_ref = (1.0 - m) / rmax;
    if (not (d <= 8.0 * sg)) return 0.0;
    const double pi = 0.5 * std::erfc(d / sg / std::numbers::sqrt2);
    const double top = std::max(d, 0.0) + 10.0 * sg;
    double integral = 0.0;
    auto h = [&](double delta)
    {
        double t = 0.0;
        if (s0 > delta)
        {
            double a = 0.0, b = ts;
            for (int it = 0; it < 42; ++it) { const double mid = 0.5 * (a + b); if (f(mid) > delta) a = mid; else b = mid; }
            t = 0.5 * (a + b);
        }
        const double ph = std::exp(-0.5 * delta * delta / (sg * sg)) / (sg * std::sqrt(2.0 * std::numbers::pi));
        return ph * (m * cfg.st.pdf(t - rho) + a_ref * cfg.st.cdf(t - rho));
    };
    // trapezoid in v with delta = d + v^2: the same N-point trapezoid over the upper tail, with the sqrt end-point singularity of t(delta)
    // at the minimum removed (in plain delta its error is O(h^1.5): 3e-4 relative to |E| where E is small, measured vs N = 1e5)
    const double Vmax = std::sqrt(top - d), dv = Vmax / N;
    for (int k = 0; k <= N; ++k) { const double v = k * dv; integral += h(d + v * v) * 2.0 * v * ((k == 0 or k == N) ? 0.5 : 1.0); }
    integral *= dv;
    const double p = (1.0 - pi) * a_ref + integral;
    return -std::log(p / a_ref);
}

// Doubles N from 20000 until |E(N) - E(2N)| <= 1e-10 max(1, |E|), up to N = 1.28e6. *converged = whether that was met.
template <class Pr>
inline double reference_energy_converged(const Pr& s, const rc::ai::beam::BeamRays& rays, std::size_t i,
                                         const rc::ai::beam::BeamConfig& cfg, bool* converged)
{
    int N = 20000;
    double E = reference_energy(s, rays, i, cfg, N);
    for (;;)
    {
        const double E2 = reference_energy(s, rays, i, cfg, 2 * N);
        if (std::abs(E - E2) <= 1e-10 * std::max(1.0, std::abs(E2))) { if (converged) *converged = true; return E2; }
        N *= 2; E = E2;
        if (N >= 1280000) { if (converged) *converged = false; return E; }
    }
}
