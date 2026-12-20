#pragma once
// Step 3c (2026-12-20) — BIRTH WITH CENSORED EXTENTS (docs/superpowers/specs/2026-12-20-step3-visibility-design.md §3c).
//
// The free-standing seed took the cloud's extent as the object's width (s0.w = ext_major). A cloud cut by the image border or
// hidden at one end is SHORTER than the object, so a cut mask seeded a fragment (12-20 sofa_11: born 0.8 m for a 1.8 m sofa) and the
// fit then had to grow it against the first frame's own evidence. Here each end of the cloud along the box axis is uncut (the object
// ends there: a measurement) or cut (the object reaches AT LEAST there: a bound), with the probabilities P(cut_lo), P(cut_hi) the
// renderer's cut test gives at the seed's yaw. Per case:
//   both uncut      w = E (the cloud's extent),                    centre = the cloud's middle
//   hi cut only     w = E[w | w ≥ E] under the class prior,       centre = lo end + w/2   (anchored at the uncut end)
//   lo cut only     w = E[w | w ≥ E],                             centre = hi end − w/2
//   both cut        w = E[w | w ≥ E],                             centre = the cloud's middle (nothing anchors it)
// and the seed is the mixture over the four cases (the ends' cut events independent). E[w | w ≥ E] is the truncated-normal mean
// μ + σ·φ(α)/(1 − Φ(α)), α = (E − μ)/σ: the class prior given that the object is at least as long as what was seen — never the cut
// cloud's extent, and never shorter than it. The cloud's ends are its p5/p95 extended by the uniform-spread factor 1/0.9 (the same
// convention as rc::birth_footprint). Pure; tested by birth_censored_test.
#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace rc
{
struct CensoredExtent { bool ok = false; double w = 0.0, centre = 0.0, lo = 0.0, hi = 0.0, w_trunc = 0.0; };

// E[w | w ≥ L] for w ~ N(mu, sd²); the upper-tail Mills ratio form, stable far in the tail (→ L as α → ∞)
inline double truncated_normal_mean_above(double mu, double sd, double L)
{
    if (not (sd > 0.0)) return std::max(mu, L);
    const double a = (L - mu) / sd;
    const double tail = 0.5 * std::erfc(a / std::sqrt(2.0));
    const double pdf = std::exp(-0.5 * a * a) / std::sqrt(2.0 * M_PI);
    if (tail > 1e-12) return mu + sd * pdf / tail;
    return L + sd / std::max(a, 1e-12);   // asymptote: φ/(1−Φ) ≈ a + 1/a
}

// a: the cloud's coordinates along the axis (any origin). p_cut_lo / p_cut_hi: P(the low / high end is cut). Returns the seed's
// width and centre (same coordinate as a).
inline CensoredExtent censored_extent(std::span<const float> a, double p_cut_lo, double p_cut_hi, double prior_mean, double prior_std)
{
    CensoredExtent out;
    if (a.size() < 2) return out;
    std::vector<float> v(a.begin(), a.end());
    const auto pct = [&](double f)
    {
        const std::size_t k = static_cast<std::size_t>(f * double(v.size() - 1));
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
        return double(v[k]);
    };
    const double a5 = pct(0.05), a95 = pct(0.95);
    const double mid = 0.5 * (a5 + a95), E = (a95 - a5) / 0.9;
    out.lo = mid - 0.5 * E; out.hi = mid + 0.5 * E;
    const double wt = truncated_normal_mean_above(prior_mean, prior_std, E);
    out.w_trunc = wt;
    const double cl = std::clamp(p_cut_lo, 0.0, 1.0), ch = std::clamp(p_cut_hi, 0.0, 1.0);
    const double p00 = (1.0 - cl) * (1.0 - ch), p01 = (1.0 - cl) * ch, p10 = cl * (1.0 - ch), p11 = cl * ch;
    out.w = p00 * E + (1.0 - p00) * wt;
    out.centre = p00 * mid + p01 * (out.lo + 0.5 * wt) + p10 * (out.hi - 0.5 * wt) + p11 * mid;
    out.ok = true;
    return out;
}
}  // namespace rc
