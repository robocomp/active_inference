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
    // NI1 follow-up 1: the fraction of this component's objects whose outline-variant parts ([[shape.part]] outline = "variant") are
    // DISCS rather than boxes (the manifest row's round_frac; 0 = every one a box). Read only by round_share below — the object's
    // non-interpenetration solid (countable_interpenetration.h). The size prior (the recursion) never reads it.
    double round_frac = 0.0;
};

// NI1 follow-up 1: P(the outline-variant parts are discs | z = (H, w, h)) under the mixture — Σ_k r_k(z)·round_frac_k, r_k the
// components' responsibilities at z (the same r size_mixture_correction computes). A component that does not say which outline its
// objects have (round_frac 0) and a mixture with no rows give 0: the box. No switch: a continuous probability, the solid follows it.
inline double round_share(const std::vector<SizeComponent>& comps, const std::array<double, 3>& z)
{
    if (comps.empty()) return 0.0;
    std::vector<double> lg(comps.size());
    double lmax = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < comps.size(); ++k)
    {
        double l = std::log(comps[k].weight);
        for (std::size_t i = 0; i < 3; ++i)
        {
            const double s = comps[k].std[i], d = (z[i] - comps[k].mean[i]) / s;
            l += -0.5 * d * d - std::log(s);
        }
        lg[k] = l; lmax = std::max(lmax, l);
    }
    if (not std::isfinite(lmax)) return 0.0;
    double num = 0.0, den = 0.0;
    for (std::size_t k = 0; k < comps.size(); ++k)
    {
        const double e = std::exp(lg[k] - lmax);
        den += e; num += e * comps[k].round_frac;
    }
    return num / den;
}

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
        // The engine already carries Λ̄ (the base Gaussian, P̄), so this term's curvature is Σ r Λ − Λ̄, which goes NEGATIVE where the
        // responsible component is broader than the moments on u (dining_rect's long side, 0.399 vs 0.396). The step's curvature is
        // its PSD part — the Gauss-Newton matrix must be PSD, and the solver damps by diag W — so the total it uses is max(Σ r Λ, Λ̄):
        // at most Λ̄ − Σ r Λ (0.13 m⁻² of 6.4 here) over. The first update's covariance does not come from this matrix: it is the
        // moment-matched one (CountableEngineModel::first_update_cov_info). A projection of an approximation, not a tuned cutoff.
        c.info[u] = std::max(I - lb, 0.0);
    }
    c.energy = -logmix + logbase;
    return c;
}

// TB1 round 1 (review I1): the birth SEED of an extent the first view did not span. One view of a table sees its top only out to some
// depth L from the near edge (the strip the camera resolves), so L is a LOWER BOUND on the unseen extent h, not its value; seeding
// h = L put the GN start, and through it the first update's mode, at the strip (end-on 1.8 × 0.9: h 0.296 ± 0.035, NEES 2424).
// The seed is the prior's conditional mean given what the view did measure: E[h | H = H_seen, w = w_seen, h ≥ L] under the mixture
// — each component weighted by its likelihood of (H_seen, w_seen) and its mass above L, its h by its truncated mean
// μ + σ·φ(α)/(1 − Φ(α)), α = (L − μ)/σ. No band, no switch: a strip as long as a type's whole short side leaves only the types
// whose h can exceed it. The seed is only the GN start (the class prior enters at the class mean regardless).
inline double conditional_unseen_extent(const std::vector<SizeComponent>& comps, double H_seen, double w_seen, double L)
{
    constexpr double kInvSqrt2Pi = 0.3989422804014327;
    std::vector<double> lw(comps.size()), hm(comps.size());
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < comps.size(); ++k)
    {
        const auto& c = comps[k];
        const double zH = (H_seen - c.mean[0]) / c.std[0], zw = (w_seen - c.mean[1]) / c.std[1];
        const double a = (L - c.mean[2]) / c.std[2];
        const double tail = 0.5 * std::erfc(a / std::sqrt(2.0));                    // P(h ≥ L) under the component
        const double logtail = tail > 0.0 ? std::log(tail) : -0.5 * a * a - std::log(std::max(a, 1e-300) / kInvSqrt2Pi);   // Mills asymptote
        lw[k] = std::log(c.weight) - 0.5 * (zH * zH + zw * zw) - std::log(c.std[0] * c.std[1]) + logtail;
        // truncated mean; for a deep tail φ/(1 − Φ) → a, i.e. the mean tends to L from above
        const double lam = tail > 1e-300 ? kInvSqrt2Pi * std::exp(-0.5 * a * a) / tail : a;
        hm[k] = c.mean[2] + c.std[2] * lam;
        mx = std::max(mx, lw[k]);
    }
    double num = 0.0, den = 0.0;
    for (std::size_t k = 0; k < comps.size(); ++k) { const double w = std::exp(lw[k] - mx); num += w * hm[k]; den += w; }
    return den > 0.0 ? num / den : L;
}

}  // namespace rc::manifest
