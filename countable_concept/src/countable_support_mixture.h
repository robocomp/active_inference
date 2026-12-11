#pragma once
// OF1: which surface does a `rests_on` object stand on? A soft mixture over candidates, pure arithmetic (no graph).
//
// Candidates: the floor (top 0, var 0, everywhere), one broad "unmodelled surface" (top/var from the manifest, everywhere), and
// every support node (top belief from rc::support::top_belief, footprint from its RT + width_m/depth_m + obj_shape).
//
// Generative model. π_k = P(the object rests on k). Given "rests on k" (top μ_k ~ N(top_mean, top_var)):
//   contact point c_true uniform on k's top (area A_k); centre c ~ N(c_true, Sc + Σ_k)
//       ⇒ footprint_k = p(c | k) = mass_k / A_k,   mass_k = ∫_{top of k} N(x; c, Sc + Σ_k) dx
//     floor and the unmodelled surface: c_true uniform over the room's free area ⇒ p(c | k) = 1 / A_room
//   own height h ~ N(h̄, σ_h²) truncated to h > 0, top H = μ_k + h   ⇒ height_k = p(H data | k)   (H's data-only evidence)
// The 1/A_k factor is the Occam term: a small support that contains the centre explains it better than a large one, and a
// support's π is a probability of resting on it, not a prior per square metre.
// A_room comes from the room node; if the room's area is unknown the caller passes the class's documented room-area prior
// (a manifest value, cited, never measured on a graded room).
// The engine's xy and H beliefs are cumulative, so the support posterior is a READOUT of them each tick (readout()):
// r ∝ π ⊙ footprint ⊙ height, no recursion. step() is an HMM with a switching hazard λ (re-draw from π with probability
// p = 1 − e^(−λ·dt)) kept only for a future per-observation evidence path; it must never see cumulative evidence. Nothing here snaps to the nearest surface or gates on a distance: every term is a probability.
// The base the span uses is the moment-matched mixture: b̄ = Σ r_k μ_k,  σ_b² = Σ r_k (σ_k² + μ_k²) − b̄².
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace rc::countable::support
{
enum class Kind { floor, unmodelled, node };

struct Candidate
{
    Kind kind;
    std::uint64_t id;               // node id (ignored for floor / unmodelled: they use the reserved keys below)
    float top_mean;                 // m, room frame
    float top_var;                  // m²
    Eigen::Vector2f centre;         // footprint centre, room frame (node only)
    float yaw;                      // footprint orientation, rad (node only)
    Eigen::Vector2f half_extent;    // {width_m/2, depth_m/2}; a round support uses half_extent.x() as its radius
    bool round;                     // obj_shape round ⇒ disc footprint
    float prior;                    // π_k = P(object rests on k), normalised over the candidate set
    Eigen::Matrix2f xy_cov = Eigen::Matrix2f::Zero();   // Σ_k: the support's own xy covariance from its RT (0 if unpublished)
};

struct ClassHeight { float mean; float var; };   // the object's own height prior (H − b)

struct Evidence
{
    Eigen::Vector2f centre;
    Eigen::Matrix2f centre_cov;
    std::optional<std::pair<float, float>> H_data;   // H's data-only (mean, var); nullopt ⇒ the height term is 1
};

struct State { std::vector<std::pair<std::uint64_t /*key*/, float /*r*/>> r; };

struct Base { float mean; float var; };

// Reserved keys: DSR node ids are allocated upward from small integers, so the top of the range is free.
inline constexpr std::uint64_t kFloorKey = std::numeric_limits<std::uint64_t>::max();
inline constexpr std::uint64_t kUnmodelledKey = std::numeric_limits<std::uint64_t>::max() - 1;

inline std::uint64_t key_of(const Candidate& k)
{
    switch (k.kind)
    {
        case Kind::floor: return kFloorKey;
        case Kind::unmodelled: return kUnmodelledKey;
        case Kind::node: return k.id;
    }
    return k.id;
}

namespace detail
{
// log Φ(z), accurate in the far left tail where Φ itself underflows. The branch at −20 is a numerical switch between two
// evaluations of the same function (erfc vs its asymptotic series, relative error < 1e-9 there), not a model cut.
inline double log_Phi(double z)
{
    if (z > -20.0) return std::log(0.5 * std::erfc(-z / std::numbers::sqrt2));
    const double z2 = z * z;
    return -0.5 * z2 - std::log(-z) - 0.5 * std::log(2.0 * std::numbers::pi) + std::log1p(-1.0 / z2 + 3.0 / (z2 * z2) - 15.0 / (z2 * z2 * z2));
}

inline double Phi(double z) { return 0.5 * std::erfc(-z / std::numbers::sqrt2); }

// Mass of N(0, σ²) on [lo, hi], cancellation-free on either side. σ = 0 is the point-mass limit (purely numerical guard:
// a zero sum of covariances only arises from degenerate inputs; the half on a boundary is that limit's value).
inline double interval_mass(double lo, double hi, double sigma)
{
    if (sigma <= 0.0) return (lo < 0.0 and hi > 0.0) ? 1.0 : ((lo == 0.0 or hi == 0.0) and lo < hi ? 0.5 : 0.0);
    const double a = lo / sigma, b = hi / sigma;
    if (a >= 0.0) return std::max(0.0, Phi(-a) - Phi(-b));   // upper tail: difference of small numbers; max only absorbs rounding
    return std::max(0.0, Phi(b) - Phi(a));                    // numerical guard: max only absorbs rounding
}

// 1 − Q₁(d/σ, R/σ): the mass of N(0, σ² I) on a disc of radius R centred at distance d (Marcum Q₁ complement), evaluated as
//   ∫_{−R}^{R} φ_σ(y) [Φ((d + w(y))/σ) − Φ((d − w(y))/σ)] dy,  w = √(R² − y²),  substituted y = R sin θ (smooth integrand),
// by composite Simpson. The θ range stops where |y| = 9σ (Gaussian tail beyond it < 3e-19 of the mass): numerical truncation.
inline double disc_mass(double d, double R, double sigma)
{
    if (R <= 0.0) return 0.0;
    if (sigma <= 0.0) return d < R ? 1.0 : (d == R ? 0.5 : 0.0);   // point-mass limit (numerical guard, as above)
    const double tmax = std::asin(std::min(1.0, 9.0 * sigma / R));
    constexpr int N = 512;   // even
    const double h = 2.0 * tmax / N;
    double sum = 0.0;
    for (int i = 0; i <= N; ++i)
    {
        const double t = -tmax + i * h, y = R * std::sin(t), w = R * std::cos(t);
        const double f = R * std::cos(t) * std::exp(-0.5 * y * y / (sigma * sigma)) / (sigma * std::sqrt(2.0 * std::numbers::pi))
                         * interval_mass(-d - w, -d + w, sigma);
        sum += f * ((i == 0 or i == N) ? 1.0 : (i % 2 ? 4.0 : 2.0));
    }
    return std::clamp(sum * h / 3.0, 0.0, 1.0);   // clamp only absorbs quadrature rounding of a probability
}
}  // namespace detail

// Gaussian mass of N(c, Sc + Σ_k) over the candidate's footprint; 1 for floor and unmodelled (they are everywhere).
// Rectangle: rotate into the support frame and take the product of the two marginal interval masses (exact when the rotated
// covariance is diagonal; otherwise the correlation term is dropped). Disc: isotropic σ² = trace/2, then 1 − Q₁.
inline double footprint_prob(const Candidate& k, const Eigen::Vector2f& c, const Eigen::Matrix2f& Sc)
{
    if (k.kind != Kind::node) return 1.0;
    const Eigen::Matrix2d S = (Sc + k.xy_cov).cast<double>();
    const Eigen::Vector2d delta = (c - k.centre).cast<double>();
    // numerical guard (both sqrt(max(0, ·)) below): a covariance diagonal < 0 is rounding of a PSD matrix, not a variance
    if (k.round)
        return detail::disc_mass(delta.norm(), k.half_extent.x(), std::sqrt(std::max(0.0, 0.5 * S.trace())));
    const double cy = std::cos(k.yaw), sy = std::sin(k.yaw);
    Eigen::Matrix2d R; R << cy, -sy, sy, cy;
    const Eigen::Vector2d d = R.transpose() * delta;            // object centre in the support frame
    const Eigen::Matrix2d Sr = R.transpose() * S * R;
    const double mu = detail::interval_mass(-k.half_extent.x() - d.x(), k.half_extent.x() - d.x(), std::sqrt(std::max(0.0, Sr(0, 0))));
    const double mv = detail::interval_mass(-k.half_extent.y() - d.y(), k.half_extent.y() - d.y(), std::sqrt(std::max(0.0, Sr(1, 1))));
    return mu * mv;
}

// Top area A_k of a node support (rectangle 4·hx·hy, disc π R²).
inline double top_area(const Candidate& k)
{
    return k.round ? std::numbers::pi * double(k.half_extent.x()) * k.half_extent.x() : 4.0 * double(k.half_extent.x()) * k.half_extent.y();
}

// log p(centre | k): log(mass_k / A_k) for a node, log(1 / A_room) for floor and unmodelled. A node with a zero top area has no
// surface to rest on: likelihood 0 (log −inf), stated rather than computed as 0/0.
inline double log_footprint_lik(const Candidate& k, const Eigen::Vector2f& c, const Eigen::Matrix2f& Sc, double room_area_m2)
{
    if (k.kind != Kind::node) return -std::log(room_area_m2);
    const double A = top_area(k);
    if (not (A > 0.0)) return -std::numeric_limits<double>::infinity();
    return std::log(footprint_prob(k, c, Sc)) - std::log(A);
}

// log p(H data | k). With x = H̄_data − μ_k and s² = σ_k² + σ_H², x = h + ε with h ~ N(h̄, σ_h²) truncated to (0, ∞), ε ~ N(0, s²):
//   p(x) = N(x; h̄, σ_h² + s²) · Φ(m_p/√v_p) / Φ(h̄/σ_h),  m_p, v_p the (untruncated) posterior of h given x.
// A surface above the seen top is not cut off: its likelihood falls continuously with how far above, in units of the σ's.
inline double log_height_lik(const Candidate& k, const ClassHeight& ch, const Evidence& e)
{
    if (not e.H_data.has_value()) return 0.0;
    const double x = double(e.H_data->first) - k.top_mean;
    const double s2 = double(k.top_var) + e.H_data->second, h2 = ch.var;
    // Purely numerical guard: an all-zero variance (no uncertainty anywhere) would make the density 0/0.
    const double tot = std::max(h2 + s2, std::numeric_limits<double>::min());
    const double r = x - ch.mean;
    const double log_n = -0.5 * r * r / tot - 0.5 * std::log(2.0 * std::numbers::pi * tot);
    const double mp = (double(ch.mean) * s2 + x * h2) / tot, vp = h2 * s2 / tot;
    const auto z = [](double m, double v) { return v > 0.0 ? m / std::sqrt(v) : (m > 0.0 ? std::numeric_limits<double>::infinity()
                                                                                         : -std::numeric_limits<double>::infinity()); };
    return log_n + detail::log_Phi(z(mp, vp)) - detail::log_Phi(z(ch.mean, h2));
}

inline double height_lik(const Candidate& k, const ClassHeight& ch, const Evidence& e) { return std::exp(log_height_lik(k, ch, e)); }

namespace detail
{
// r ∝ w ⊙ footprint ⊙ height over the candidates, normalised in log space.
// Numerical guard: if the normaliser is not a finite positive number — every weighted likelihood underflows to 0, or a NaN /
// +inf arrives from inputs outside the contract (a negative variance, A_room ≤ 0) — the evidence carries no usable information
// in double, and the weights w (the priors, or step()'s prediction) are returned unchanged instead of NaN.
inline State posterior(std::span<const Candidate> cands, const std::vector<double>& w, const ClassHeight& ch, const Evidence& e,
                       double room_area_m2)
{
    State out;
    const std::size_t n = cands.size();
    std::vector<double> lw(n);
    double lmax = -std::numeric_limits<double>::infinity();
    bool usable = true;
    for (std::size_t i = 0; i < n; ++i)
    {
        lw[i] = std::log(w[i]) + log_footprint_lik(cands[i], e.centre, e.centre_cov, room_area_m2) + log_height_lik(cands[i], ch, e);
        usable = usable and not std::isnan(lw[i]);
        lmax = std::max(lmax, lw[i]);
    }
    out.r.reserve(n);
    if (not usable or not std::isfinite(lmax))
    {
        for (std::size_t i = 0; i < n; ++i) out.r.emplace_back(key_of(cands[i]), float(w[i]));
        return out;
    }
    double z = 0.0;
    for (std::size_t i = 0; i < n; ++i) z += std::exp(lw[i] - lmax);
    for (std::size_t i = 0; i < n; ++i) out.r.emplace_back(key_of(cands[i]), float(std::exp(lw[i] - lmax) / z));
    return out;
}

// π̂: the priors normalised over the current candidate set; all-zero priors read as uniform (numerical guard).
inline std::vector<double> normalised_prior(std::span<const Candidate> cands)
{
    double psum = 0.0;
    for (const auto& k : cands) psum += std::max(0.0, double(k.prior));   // numerical guard: a negative prior is not a probability
    std::vector<double> pi(cands.size());
    for (std::size_t i = 0; i < cands.size(); ++i)
        pi[i] = psum > 0.0 ? std::max(0.0, double(cands[i].prior)) / psum : 1.0 / double(cands.size());   // same guard
    return pi;
}
}  // namespace detail

// THE support posterior for the engine: the path every tick uses. The object's xy belief and H's data-only evidence are
// CUMULATIVE (they already hold every observation so far), so the posterior over supports is a READOUT of them, evaluated
// fresh each tick:   r = normalise(π̂ ⊙ footprint(current xy belief) ⊙ height(current H, data-only)).
// Nothing is carried between ticks. Chaining posteriors over cumulative evidence would count the same data once per tick and
// drive r to certainty on data that cannot decide it (a 10 cm cup on a tray vs a 13 cm cup on the table, same top). Calling it
// N times on the same belief returns the identical r. A vanished support is simply absent from `cands`; a new one enters at π.
// room_area_m2: the room's free area (room node), or the class's documented room-area prior when the room's is unknown.
inline State readout(std::span<const Candidate> cands, const ClassHeight& ch, const Evidence& e, double room_area_m2)
{
    if (cands.empty()) return {};
    return detail::posterior(cands, detail::normalised_prior(cands), ch, e, room_area_m2);
}

// HMM update — ONLY for a future per-observation (incremental) evidence path; NOT wired into the engine.
// CONTRACT: `e` must carry the information of THIS update alone (one observation's centre and one observation's H likelihood),
// NEVER a cumulative belief. Fed cumulative evidence it counts that evidence once per call — use readout() for those.
// Predict: carried r over the current candidates (a vanished candidate is dropped, a new one enters at π̂_k, then renormalised),
// r⁻ = (1 − p) r + p π̂ with p = 1 − e^(−λ·dt). Update: r ∝ r⁻ · footprint · height, in log space.
inline State step(const State& prev, std::span<const Candidate> cands, const ClassHeight& ch, const Evidence& e,
                  double dt_s, double hazard_per_s, double room_area_m2)
{
    const std::size_t n = cands.size();
    if (n == 0) return {};
    const auto pi = detail::normalised_prior(cands);
    std::vector<double> r(n);
    double carried = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto it = std::ranges::find(prev.r, key_of(cands[i]), &std::pair<std::uint64_t, float>::first);
        r[i] = it != prev.r.end() ? std::max(0.0, double(it->second)) : pi[i];   // numerical guard: a stored r < 0 is rounding
        carried += r[i];
    }
    // numerical guard: a negative hazard or dt (clock jitter) is no time / no hazard, not a negative switch probability
    const double p = -std::expm1(-std::max(0.0, hazard_per_s) * std::max(0.0, dt_s));
    for (std::size_t i = 0; i < n; ++i)
    {
        const double ri = carried > 0.0 ? r[i] / carried : pi[i];   // every survivor at 0: restart at π (numerical guard)
        r[i] = (1.0 - p) * ri + p * pi[i];
    }
    return detail::posterior(cands, r, ch, e, room_area_m2);
}

// Moment-matched base over the candidates the state holds. Written as Σ r (σ² + (μ − b̄)²), which equals Σ r (σ² + μ²) − b̄²
// and cannot go negative by cancellation. A state that covers no candidate has no base: {0, 0} (callers always carry the floor).
inline Base moment_match(const State& st, std::span<const Candidate> cands)
{
    double w = 0.0, m = 0.0;
    std::vector<double> rk(cands.size(), 0.0);
    for (std::size_t i = 0; i < cands.size(); ++i)
    {
        const auto it = std::ranges::find(st.r, key_of(cands[i]), &std::pair<std::uint64_t, float>::first);
        if (it != st.r.end()) rk[i] = it->second;
        w += rk[i];
        m += rk[i] * cands[i].top_mean;
    }
    if (w <= 0.0) return {0.0f, 0.0f};
    m /= w;
    double v = 0.0;
    for (std::size_t i = 0; i < cands.size(); ++i)
    {
        const double d = cands[i].top_mean - m;
        v += rk[i] * (cands[i].top_var + d * d);
    }
    return {float(m), float(v / w)};
}
}  // namespace rc::countable::support
