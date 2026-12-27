// countable_class_evidence — is this cloud a <class>, or just some other furniture? Pure math, no Qt, no DSR.
//
// Λ (nats) is the log evidence ratio between "the fitted size belongs to this class" and "it belongs to some other
// furniture". Both are Gaussians on (H, w, h) CONVOLVED with the fit's own uncertainty (Σ_lik), so a poorly-seen shape
// is neither accepted nor rejected: with no information Λ = 0, with wide information Λ → 0. No threshold anywhere; the
// caller adds logit(π_cls) and reads a probability.
// Size order is (H, w, h). The w↔h labelling of a box is arbitrary, so BOTH sides are a 50/50 mixture over it.
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <vector>
#include "../../common/existence_belief/existence_belief.h"   // ExistenceBelief, RemovalDebounce, decide_removal

namespace rc::countable
{
struct SizeGaussian
{
    Eigen::Vector3f mean = Eigen::Vector3f::Zero();   // (H, w, h)
    Eigen::Matrix3f info = Eigen::Matrix3f::Zero();   // information (Σ⁻¹); zero = no data
    // CF1: the CANONICAL vector η of the likelihood exp(ηᵀθ − ½θᵀ·info·θ), when the summary is kept in canonical form (the
    // persistent path, CountableBelief::update_size_likelihood_persistent). `mean` is then only a reading, info⁺η. class_log_evidence
    // uses η, never the mean: a weakly informed direction with a non-zero slope (η ≠ 0, info ≈ 0) is a finite statement in canonical
    // form and an exploding one (info⁺η) in moment form. canonical = false: η = info·mean (the flag-off path's moment summary).
    Eigen::Vector3f eta = Eigen::Vector3f::Zero();
    bool canonical = false;
    Eigen::Vector3f eta_or_moment() const { return canonical ? eta : Eigen::Vector3f(info * mean); }
};

struct ClassShapePrior
{
    float H_mean = 0, H_std = 1, w_mean = 0, w_std = 1, h_mean = 0, h_std = 1;
    float H_top = 0;            // tallest declared part (bed: headboard 1.25; else H_mean)
    float p_label_true = 0.5f;  // π_cls
    // Box-fit error (m): what the FITTER reports for a REAL member differs from the true size by this much (a toilet is
    // not a box). The class side of Λ is the size spread CONVOLVED with it: variance std² + fit_std². The "other
    // furniture" side is unchanged. 0 = the fitter is exact (the old class side).
    float H_fit_std = 0, w_fit_std = 0, h_fit_std = 0;
};

namespace detail
{
inline double log_sum_exp(double a, double b) { const double m = std::max(a, b); return m + std::log(std::exp(a - m) + std::exp(b - m)); }

// log N(d; 0, S) for a k×k covariance S
inline double log_gauss(const Eigen::VectorXd& d, const Eigen::MatrixXd& S)
{
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
    const Eigen::VectorXd D = ldlt.vectorD();
    double logdet = 0; for (int i = 0; i < D.size(); ++i) logdet += std::log(D[i]);
    return -0.5 * (d.dot(ldlt.solve(d)) + logdet + double(d.size()) * std::log(2.0 * std::numbers::pi));
}

inline double log_phi(double x) { return -0.5 * x * x - 0.5 * std::log(2.0 * std::numbers::pi); }
inline double log_normal(double x, double m, double s) { return log_phi((x - m) / s) - std::log(s); }
}

// Λ = log p(cloud | class) − log p(cloud | other furniture), with the likelihood the size summary (D = info, η) in CANONICAL form:
//   Z(μ, Σ) = ∫ exp(ηᵀθ − ½θᵀDθ) N(θ; μ, Σ) dθ
//           = exp(ηᵀμ − ½μᵀDμ + ½ gᵀ(D + Σ⁻¹)⁻¹g) · |I + ΣD|^{-½},   g = η − Dμ.
// The likelihood's own normaliser cancels in the ratio. Only (D + Σ⁻¹)⁻¹ is inverted, which the class's (or the alternative's) own
// precision conditions: no D⁻¹, so a direction the data barely inform is not extrapolated (CF1: the persistent summary's transient
// dips to Λ ≈ −1776 were info⁺η of a near-singular info). Directions with a non-positive eigenvalue of D carry no data (the
// information a likelihood holds is PSD); they and their part of η are dropped. For η = D·mean and D ⪰ 0 this is the moment form's
// Gaussian convolution N(mean; μ, Σ + D⁻¹) on the informed subspace, exactly (the class side: Σ = diag(std² + fit_std²), with the
// w ↔ h labelling mixture, mean and std swapped; the other side: alt_std² I, mean swapped).
inline float class_log_evidence(const SizeGaussian& lik, const ClassShapePrior& c, float alt_std)
{
    using namespace detail;
    const Eigen::Matrix3d info = lik.info.cast<double>();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (info + info.transpose()));
    Eigen::Vector3d ev = es.eigenvalues();
    const Eigen::Matrix3d V = es.eigenvectors();
    Eigen::Vector3d eta_v = V.transpose() * lik.eta_or_moment().cast<double>();
    bool any = false;
    for (int i = 0; i < 3; ++i)
        if (ev(i) > 0.0) any = true;
        else { ev(i) = 0.0; eta_v(i) = 0.0; }
    if (not any) return 0.0f;
    const Eigen::Matrix3d D = V * ev.asDiagonal() * V.transpose();
    const Eigen::Vector3d eta = V * eta_v;

    const auto log_z = [&](const Eigen::Vector3d& mu, const Eigen::Matrix3d& S)
    {
        const Eigen::Matrix3d Si = S.inverse();
        const Eigen::Vector3d g = eta - D * mu;
        const Eigen::LDLT<Eigen::Matrix3d> A(D + Si);
        const double logdet = std::log((Eigen::Matrix3d::Identity() + S * D).determinant());
        return eta.dot(mu) - 0.5 * mu.dot(D * mu) + 0.5 * g.dot(A.solve(g)) - 0.5 * logdet;
    };
    const Eigen::Matrix3d Sc = Eigen::Vector3d(double(c.H_std) * c.H_std + double(c.H_fit_std) * c.H_fit_std,
                                               double(c.w_std) * c.w_std + double(c.w_fit_std) * c.w_fit_std,
                                               double(c.h_std) * c.h_std + double(c.h_fit_std) * c.h_fit_std).asDiagonal();
    const Eigen::Matrix3d Sa = Eigen::Matrix3d::Identity() * (double(alt_std) * alt_std);
    const auto side = [&](const Eigen::Matrix3d& S, bool swap_std)
    {
        double lp[2];
        for (int s = 0; s < 2; ++s)
        {
            const Eigen::Vector3d mu = s == 0 ? Eigen::Vector3d(c.H_mean, c.w_mean, c.h_mean) : Eigen::Vector3d(c.H_mean, c.h_mean, c.w_mean);
            Eigen::Matrix3d P = S;
            if (swap_std and s == 1) std::swap(P(1, 1), P(2, 2));
            lp[s] = log_z(mu, P);
        }
        return log_sum_exp(lp[0], lp[1]) - std::log(2.0);
    };
    return float(side(Sc, true) - side(Sa, false));
}

// Birth: class side = (1−ε)·[Uniform(H_mean, H_top) ⊛ N(0,σ_z²+H_std²)] (the uniform's edges are uncertain by the class's own
// height spread, which also makes it continuous with the degenerate branch)
//   was: (1−ε)·[Uniform(H_mean, H_top) ⊛ N(0,σ_z²)] + ε·N(H_mean, alt_std²); other = N(H_mean, alt_std²).
// For H_top ≤ H_mean the uniform degenerates to N(H_mean, H_std²+σ_z²).
inline float birth_height_log_evidence(float z_extent, const ClassShapePrior& c, float sigma_z, float eps, float alt_std)
{
    using namespace detail;
    const double x = z_extent, sz = sigma_z;
    const double l_alt = log_normal(x, c.H_mean, alt_std);
    double l_cls;
    if (c.H_top <= c.H_mean) l_cls = log_normal(x, c.H_mean, std::sqrt(double(c.H_std) * c.H_std + sz * sz));
    else
    {
        const double a = c.H_mean, b = c.H_top;
        const double se = std::sqrt(sz * sz + double(c.H_std) * c.H_std);              // edge uncertainty
        const double hi = 0.5 * std::erfc(-(x - a) / (se * std::numbers::sqrt2));     // Φ((x−a)/σ)
        const double lo = 0.5 * std::erfc(-(x - b) / (se * std::numbers::sqrt2));     // Φ((x−b)/σ)
        l_cls = std::log(std::max(hi - lo, 1e-300) / (b - a));
    }
    const double mix = log_sum_exp(std::log1p(-double(eps)) + l_cls, std::log(double(eps)) + l_alt);
    return float(mix - l_alt);
}

// OF1 Task 7: the birth height evidence of a body that RESTS on one of several candidate surfaces k (weight w_k, top μ_k, variance
// σ_k²). Its cloud's top is z_top = μ_k + h + noise, h the class's OWN height (`own`: H_mean, H_std, H_top about the base). Per k,
// with x = z_top − μ_k, the class side is birth_height_log_evidence's density with the noise σ_z² widened by σ_k², and the "other
// furniture" side N(x; H_mean, alt² + σ_k²) (other furniture on the same surface); both sides are then marginalised over k:
//   Λ = log Σ_k w_k [(1−ε) p_cls,k + ε p_alt,k] − log Σ_k w_k p_alt,k.
// One candidate at the floor (μ = 0, σ² = 0) is birth_height_log_evidence(z_top) itself. A weight ≤ 0 contributes nothing; no
// positive weight (or no candidate) states no surface, so no evidence: 0.
struct SupportTop { double weight, mean, var; };
inline float birth_top_log_evidence(float z_top, const ClassShapePrior& own, float sigma_z, float eps, float alt_std,
                                    std::span<const SupportTop> sup)
{
    using namespace detail;
    const double sz2 = double(sigma_z) * sigma_z, hs2 = double(own.H_std) * own.H_std, alt2 = double(alt_std) * alt_std;
    double num = -std::numeric_limits<double>::infinity(), den = num;
    bool any = false;
    for (const SupportTop& k : sup)
    {
        if (not (k.weight > 0.0)) continue;
        const double x = double(z_top) - k.mean, lw = std::log(k.weight);
        const double l_alt = log_normal(x, own.H_mean, std::sqrt(alt2 + k.var));
        double l_cls;
        if (own.H_top <= own.H_mean) l_cls = log_normal(x, own.H_mean, std::sqrt(hs2 + sz2 + k.var));
        else
        {
            const double a = own.H_mean, b = own.H_top;
            const double se = std::sqrt(sz2 + k.var + hs2);
            const double hi = 0.5 * std::erfc(-(x - a) / (se * std::numbers::sqrt2));
            const double lo = 0.5 * std::erfc(-(x - b) / (se * std::numbers::sqrt2));
            l_cls = std::log(std::max(hi - lo, 1e-300) / (b - a));   // numerical guard (as birth_height_log_evidence): log of an underflowed 0
        }
        const double t_num = lw + log_sum_exp(std::log1p(-double(eps)) + l_cls, std::log(double(eps)) + l_alt), t_den = lw + l_alt;
        num = any ? log_sum_exp(num, t_num) : t_num;
        den = any ? log_sum_exp(den, t_den) : t_den;
        any = true;
    }
    return any ? float(num - den) : 0.0f;
}

inline float robust_z_extent(const std::vector<Eigen::Vector3f>& pts)      // q0.97 − q0.03 of z
{
    if (pts.size() < 2) return 0.0f;
    std::vector<float> z; z.reserve(pts.size());
    for (const auto& p : pts) z.push_back(p.z());
    std::ranges::sort(z);
    auto q = [&](double t) { return z[size_t(std::lround(t * double(z.size() - 1)))]; };
    return q(0.97) - q(0.03);
}

// The robust TOP of a cloud (q0.97 of z): a HANGING class's birth height. Its mask spans the canopy, not floor→top, so its
// z-extent measures the class's fixed vertical extent and says nothing about H; the top above the floor is what the H prior
// (the top above the floor, θ's H) scores.
inline float robust_z_top(const std::vector<Eigen::Vector3f>& pts)
{
    if (pts.empty()) return 0.0f;
    std::vector<float> z; z.reserve(pts.size());
    for (const auto& p : pts) z.push_back(p.z());
    std::ranges::sort(z);
    return z[size_t(std::lround(0.97 * double(z.size() - 1)))];
}
inline float class_probability(float L) { return 1.0f / (1.0f + std::exp(-L)); }
inline float logit(float p) { return std::log(p / (1.0f - p)); }

// ── The class factor of existence ───────────────────────────────────────────────────────────────────────────────
// existence = occupancy x class. L_cls is its own log-odds, starting at logit(π_cls) and moved ONLY by the shape
// evidence Λ of measured cycles; it removes an instance only on that evidence (never on the occupancy channels').
struct ClassStep { float L_cls = 0.0f; bool argued_against = false; };

// One step for every fitted instance. VO1 (review 2026-12-10 item 6) replaced the SingletonInhibition weight (a constant nat penalty
// per stronger sibling, at ANY distance: the weakest of N real chairs lost N−1 nats for being a chair among chairs). Two terms, each
// from the model of what it says:
//   · EXCLUSION, only between hypotheses that claim the SAME data. w_ij = P(i and j are ONE object) (the merge sweep's one_or_two,
//     p_one). i (as a separate object) exists only if no stronger j is the same object that exists: P(distinct_i) = Π_j (1 − p_j w_ij).
//     Two separated chairs have w ≈ 0 and exclude nothing; two hypotheses on one cloud (w → 1) exclude each other as hard as p_j
//     says j exists. No weight to tune: the probabilities are the penalty.
//     ★CF1: P(distinct) is a PROBABILITY of a second, independent condition, so it MULTIPLIES the class probability:
//     P_cls,i = σ(logit π + Λ_i + cardinality_i) · P(distinct_i). VO1 added log P(distinct) to the LOG-ODDS, which is not the
//     same thing: a duplicate on one chair's cloud (Λ +7.4, w = 1, p_j 0.99) kept L = 1.39 + 7.4 + log 0.01 = +4.2, P(class) 0.985,
//     where the product gives P(class) ≈ 0.01 (tests/dining_set_class_test.cpp). For a weak Λ the two agree (σ(a) ≈ e^a).
//   · CARDINALITY, the class's count per room N ~ zero-truncated Poisson(λ) (manifest [prior.cardinality]): given m OTHER distinct
//     objects of the class, the odds this is a further one are P(N=m+1)/P(N=m) = λ/(m+1). m is not known, it is the Poisson-binomial
//     count of the stronger distinct siblings (each exists with p_j, is distinct with 1 − w_ij), so the term is its expectation
//     Σ_m P(m) log(λ/(m+1)) over m ≥ 1 (m = 0 is the first object: no term, the class's own p_label_true is its prior). Continuous
//     in every p and w. A hood (λ = 0.05) loses 3.7 nats as a second, a chair (λ = 4) gains for the 2nd and 3rd and loses 0.2 nats at
//     the 5th. cardinality_rate ≤ 0: the class declares none, no term.
//   L_cls,i = logit( σ(logit(p_label_true) + Λ_i + cardinality_i) · Π_j (1 − p_j w_ij) );
//   argued_against = L_cls,i < logit(p_label_true)   (the class factor, with its siblings, says less than the label alone).
// `p_one` is the n×n row-major matrix of w_ij (symmetric); empty ⇒ every pair distinct.
// `said` (ask-when-unsure, 2026-12-27): the nats of a person's answer to "is it a <class>?", signed (+ yes), NaN where nobody answered;
//   empty ⇒ nobody. It REPLACES Λ and the cardinality of that instance: L_cls = logit(p_label_true) + said, then the exclusion. What the
//   shapes say is what the question doubted. An instance confirmed by a person is stronger than any that is not, and a denied one weaker:
//   a duplicate never excludes the confirmed object, whatever its shape.
inline std::vector<ClassStep> class_factor_step(const std::vector<float>& lambda, const std::vector<float>& p_product,
                                                float p_label_true, float cardinality_rate, const std::vector<float>& p_one = {},
                                                const std::vector<float>& said = {})
{
    const std::size_t n = lambda.size();
    std::vector<ClassStep> out(n);
    const auto answered = [&](std::size_t i) { return i < said.size() and not std::isnan(said[i]); };
    const auto stronger = [&](std::size_t j, std::size_t i)
    {
        const int tj = answered(j) ? (said[j] > 0.0f ? 1 : -1) : 0, ti = answered(i) ? (said[i] > 0.0f ? 1 : -1) : 0;
        return tj != ti ? tj > ti : lambda[j] > lambda[i];
    };
    for (std::size_t i = 0; i < n; ++i)
    {
        double exclusion = 0.0;
        std::vector<double> count{1.0};                           // P(m distinct stronger objects exist), built one sibling at a time
        for (std::size_t j = 0; j < n; ++j)
        {
            if (j == i or not stronger(j, i)) continue;
            const double pj = j < p_product.size() ? double(p_product[j]) : 0.5;
            const double w  = (p_one.size() == n * n) ? double(p_one[i * n + j]) : 0.0;
            exclusion += std::log1p(-std::min(pj * w, 1.0 - 1e-6));        // 1e-6: the log's domain; the existence clamp bounds L anyway
            const double q = pj * (1.0 - w);
            count.push_back(0.0);
            for (std::size_t m = count.size() - 1; m > 0; --m) count[m] = count[m] * (1.0 - q) + count[m - 1] * q;
            count[0] *= (1.0 - q);
        }
        double cardinality = 0.0;
        if (cardinality_rate > 0.0f and not answered(i))
            for (std::size_t m = 1; m < count.size(); ++m)
                cardinality += count[m] * (std::log(double(cardinality_rate)) - std::log(double(m + 1)));
        // log P_cls = log σ(a) + exclusion, a = logit π + Λ + cardinality; L = log P − log(1 − P), stable for P near 0 and 1
        const double a     = double(logit(p_label_true)) + double(answered(i) ? said[i] : lambda[i]) + cardinality;
        const double log_p = -std::log1p(std::exp(-a)) + exclusion;
        const double L     = exclusion == 0.0 ? a : log_p - std::log(-std::expm1(log_p));
        out[i].L_cls          = float(L);
        out[i].argued_against = L < double(logit(p_label_true));
    }
    return out;
}

// The worker-side application to ONE instance's class fields. An unmeasured cycle (no geometric update, or gated)
// changes nothing: the same shape said again is not new evidence. Measured: L_cls := step.L_cls and the debounce
// advances only when the class has itself argued against the object (and the instance is past its warm-up), through
// the SAME RemovalPolicy as the occupancy debounce. Returns "remove".
inline bool apply_class_step(rc::exist::ExistenceBelief& class_belief, rc::exist::RemovalDebounce& class_debounce,
                             float& class_lambda, bool measured, bool warm, float lambda, const ClassStep& step,
                             const rc::exist::RemovalPolicy& policy, float span = 1.0f)
{
    if (not measured) return false;
    class_lambda = lambda;
    class_belief.set(step.L_cls);
    // span (ET1): the measured look's worth in nominal looks (elapsed time / T₀), so the debounce is looking time, not cycles
    return rc::exist::decide_removal(class_belief, class_debounce, policy, (warm and step.argued_against) ? 1.0f : 0.0f, span).remove;
}

// p(exists) = p(occupied) · p(is this class): the two factors are independent questions about one object.
inline float existence_product(const rc::exist::ExistenceBelief& occupancy, const rc::exist::ExistenceBelief& class_belief)
{
    return occupancy.p_exists() * class_belief.p_exists();
}
// The P(exists) consumers read (CountableInstance::p_exists): a PMB1-born node carries the label confusion in its occupancy, so the
// class factor adds only its evidence, P = σ(L_occ + L_cls − logit π); any other node the product. One function, so the existence
// step (countable_existence_step.h) and its tape replay decide on the same number the agent publishes.
inline float existence_p(const rc::exist::ExistenceBelief& occupancy, const rc::exist::ExistenceBelief& class_belief,
                         bool label_in_occupancy, float label_prior_L)
{
    if (label_in_occupancy)
        return 1.0f / (1.0f + std::exp(-(occupancy.logodds() + class_belief.logodds() - label_prior_L)));
    return existence_product(occupancy, class_belief);
}

// The class factor removes ONLY on its own evidence (owner 12-25): keep iff σ(L_cls) >= 1/2, i.e. the same rule as
// existence::keep(σ(L_cls)) (countable_existence_model.h, not included here: it drags the PMB), written on the log-odds.
// A NaN L_cls (no verdict) is kept: removal needs evidence.
inline bool class_keep(float L_cls) { return std::isnan(L_cls) or L_cls >= 0.0f; }
}
