/*
 * size_mixture_math.h — the class size MIXTURE's components and the arithmetic the countable engine uses on them (TB1). No toml:
 * the loader is size_mixture.h (it includes this). See size_mixture.h for the model.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace rc::manifest {

// One Gaussian component over z = (H, w, h), diagonal.
struct SizeComponent
{
    double weight = 0.0;
    std::array<double, 3> mean{}, std{};   // (H, w, h)
};

// The mixture's mean and standard deviation per coordinate (H, w, h): what the engine's Gaussian class prior N(μ̄, Σ̄) carries.
struct SizeMoments { std::array<double, 3> mean{}, std{}; };
inline SizeMoments moments(const std::vector<SizeComponent>& comps)
{
    SizeMoments r;
    for (int i = 0; i < 3; ++i)
    {
        double m = 0.0, v = 0.0;
        for (const auto& c : comps) m += c.weight * c.mean[std::size_t(i)];
        for (const auto& c : comps)
        {
            const double d = c.mean[std::size_t(i)] - m;
            v += c.weight * (c.std[std::size_t(i)] * c.std[std::size_t(i)] + d * d);
        }
        r.mean[std::size_t(i)] = m; r.std[std::size_t(i)] = std::sqrt(v);
    }
    return r;
}

// The correction term E_corr(z) = −log mix(z) + log N(z; base) at z = (H, w, h): its energy (up to a constant), its exact gradient and
// its Gauss-Newton information diag(Σ_k r_k Λ_k − Λ_base). That is ≥ 0 on every coordinate when no component is broader than the base
// on it (the loader's well-posedness check, base = the mixture's moments), so the first update's prior information Λ_base + that =
// Σ_k r_k Λ_k is positive definite. r is returned for diagnostics.
struct SizeCorrection
{
    double energy = 0.0;
    std::array<double, 3> grad{}, info{};
    std::vector<double> r;
};
inline SizeCorrection size_mixture_correction(const std::vector<SizeComponent>& comps, const std::array<double, 3>& z,
                                              const std::array<double, 3>& base_mean, const std::array<double, 3>& base_std)
{
    SizeCorrection c;
    const std::size_t K = comps.size();
    c.r.assign(K, 0.0);
    std::vector<double> lg(K);
    double lmax = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k)
    {
        double l = std::log(comps[k].weight);
        for (int i = 0; i < 3; ++i)
        {
            const double s = comps[k].std[std::size_t(i)], d = (z[std::size_t(i)] - comps[k].mean[std::size_t(i)]) / s;
            l += -0.5 * d * d - std::log(s);
        }
        lg[k] = l; lmax = std::max(lmax, l);
    }
    double sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) sum += std::exp(lg[k] - lmax);
    const double logmix = lmax + std::log(sum);
    for (std::size_t k = 0; k < K; ++k) c.r[k] = std::exp(lg[k] - logmix);
    double logbase = 0.0;
    for (int i = 0; i < 3; ++i)
    {
        const std::size_t u = std::size_t(i);
        const double sb = base_std[u], db = (z[u] - base_mean[u]) / sb;
        logbase += -0.5 * db * db - std::log(sb);
        double g = 0.0, I = 0.0;
        for (std::size_t k = 0; k < K; ++k)
        {
            const double lam = 1.0 / (comps[k].std[u] * comps[k].std[u]);
            g += c.r[k] * lam * (z[u] - comps[k].mean[u]);
            I += c.r[k] * lam;
        }
        const double lb = 1.0 / (sb * sb);
        c.grad[u] = g - lb * (z[u] - base_mean[u]);
        // The Gauss-Newton (Laplace) information Σ_k r_k Λ_k: the curvature of the chosen mode. It ignores the OTHER modes' spread
        // (a moment-matched 1/v_r was tried: the GN then overshoots — the curvature it reports is below the energy's — and the
        // first update never converges, tb1_table_test (a) 30/30 capped). Known limit: when the view cannot tell two types apart,
        // the reported σ is the chosen type's (task-TB1-report.md).
        c.info[u] = I - lb;
    }
    c.energy = -logmix + logbase;
    return c;
}

}  // namespace rc::manifest
