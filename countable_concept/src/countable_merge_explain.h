/*
 * countable_merge_explain.h — WF1 (owner 12-06): which of two overlapping instances to keep is MODEL COMPARISON, not
 * "keep the more-observed". Pure (no DSR): SpecificWorker::merge_overlapping_instances calls it, merge_explain_test tests it.
 *
 * Two same-class instances whose footprints overlap cannot both be objects (no two chairs share space) — that part of the merge
 * stands. Which one is the object is a question the latest look answers: the instance under which the latest detections are more
 * probable. The measurement model is the tracker's own (common/instance_tracker/instance_tracker.h): a detection d of the object at
 * μ with position covariance P is N(d; μ, P + R² I), R = Tracker.DetectionNoiseM. Each detection is a priori equally likely to be
 * the object (the others are other objects or clutter, common to both instances), so the latest look's likelihood under an
 * instance is (1/D) Σ_d N(d; μ, P + R² I). No new constant.
 *
 * Before (task-RC1-report B.1, step 7): keep = max matched_frames retired the newborn that sat on the data and kept the older
 * instance a wall prior had displaced 0.6–1.4 m with σ 7 cm — 49 merges in 40 s, each ending the instance that was right.
 * With no detection in the latest look there is nothing to compare: the key falls back to matched_frames (BASE), as a tie-break
 * of the lexicographic key, not a switch on the data.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <compare>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Dense>

namespace rc
{

// log (1/D) Σ_d N(d; μ, P + R² I); 0 when there is no detection (nothing to compare — the key's tie-break decides).
inline double latest_look_loglik(const Eigen::Vector2f& mu, const Eigen::Matrix2f& P, std::span<const Eigen::Vector2f> dets, float R)
{
    if (dets.empty()) return 0.0;
    const Eigen::Matrix2d S = P.cast<double>() + double(R) * double(R) * Eigen::Matrix2d::Identity();
    const Eigen::LDLT<Eigen::Matrix2d> ldlt(S);
    const double logdet = std::log(std::max(std::numeric_limits<double>::min(), S.determinant()));
    double hi = -std::numeric_limits<double>::infinity();
    std::vector<double> l;
    l.reserve(dets.size());
    for (const auto& d : dets)
    {
        const Eigen::Vector2d e = (d - mu).cast<double>();
        const double m2 = e.dot(ldlt.solve(e));
        l.push_back(-0.5 * m2 - 0.5 * logdet - std::log(2.0 * M_PI));
        hi = std::max(hi, l.back());
    }
    double acc = 0.0;
    for (const double v : l) acc += std::exp(v - hi);
    return hi + std::log(acc) - std::log(double(dets.size()));
}

// The merge sweep's "observed" key (Fable step 1, 2026-12-20): the ABSORBED information first — the number of measured updates whose
// fit converged — then the latest look's log-likelihood, then matched frames (BASE). An instance that never converged has absorbed
// nothing and cannot win against one that has. The likelihood key used to come first: the instance born ON the latest centroid
// always won, and a confident correct instance was penalised for being confident (sofa_12 lost to its cut-view fragment sofa_17
// two seconds after the fragment's birth, verdict §1.4). ⚠ Cost (WF1 case e): a displaced instance with many converged updates now
// beats a newborn on the data; the visibility-aware association (step 3) is what keeps a displaced instance from staying displaced.
struct MergeKeepKey
{
    int absorbed = 0;
    double loglik = 0.0;
    int matched = 0;
    auto operator<=>(const MergeKeepKey&) const = default;
};
inline MergeKeepKey merge_keep_key(const Eigen::Vector2f& mu, const Eigen::Matrix2f& P, std::span<const Eigen::Vector2f> dets,
                                   float R, int matched_frames, int absorbed_updates = 0)
{
    return {absorbed_updates, latest_look_loglik(mu, P, dets, R), matched_frames};
}

/*
 * RO5 — WHETHER two instances are one object is ALSO a model comparison (it was a footprint-overlap fraction ≥ MergeOverlap).
 *
 * GR5 finding 3: two real chairs 0.92 m apart were merged twice (store3 p1 at overlap 0.40, store3w p2 at 0.11) because one of
 * them was a resurrected cold start whose fitted footprint was the CLOUD extent (0.98–1.09 m long) and whose belief had drifted
 * with σ 30 cm. An overlap fraction reads that footprint as a fact; the evidence says nothing of the kind.
 *
 *   H1 ONE object of the class, of true size (W, D) ~ the class prior N(W̄, σ_W²) × N(D̄, σ_D²).
 *      A track fitted to a PART of it (a bed's head half, a hood's end, one side of a chair) has its centre anywhere the part fits
 *      inside the object; a track fitted to the WHOLE object has its centre at the object's (round 2, re-review N1: round 1 gave
 *      every track the whole-footprint spread, and two real whole chairs 0.5 m apart became "one"). For a part of fitted size w
 *      inside an object of size W, the part's centre is uniform over the remaining W − w, so along that axis
 *        offset variance = E[max(0, W − w)²] / 12,   W − w ~ N(W̄ − ŵ, σ_W² + σ_ŵ²)    (exact: (m² + s²)Φ(m/s) + m s φ(m/s))
 *      ŵ, σ_ŵ the track's fitted size and its belief σ. max(0, ·) is the geometry's support (a part is not larger than its object),
 *      not a tuned cut: a whole fit (ŵ ≈ W̄) gives ≈ s²/2 /12, a half-fit gives (W/2)²/12, and everything between is continuous.
 *      The per-axis variances are rotated by the track's yaw belief exactly:
 *        E = (a+b)/2 I + (a−b)/2 e^{−2σψ²} [[cos 2ψ, sin 2ψ], [sin 2ψ, −cos 2ψ]]
 *      Track k's mean ~ N(x, P_k + E_k).
 *   H2 TWO objects, each uniform over the room (area A), that cannot share space; track k's mean ~ N(x_k, P_k).
 *
 *   beliefs:  p(Δ | H1) = N(Δ; 0, S1) / A,   S1 = P_a + E_a + P_b + E_b
 *             p(Δ | H2) = E_r[ ∫_{|δ|≥r} N(Δ; δ, S2) dδ / (A (A − π r²)) ],   S2 = P_a + P_b
 *             r = the separation below which two objects of the class MUST overlap whatever their yaws: half the sum of their
 *             inscribed diameters, min(W1, D1)/2 + min(W2, D2)/2. Its mean is min(W̄, D̄) and its sd σ_min/√2 (σ_min the sd of
 *             the smaller axis); E_r by 5-node Gauss–Hermite (re-review M2: round 1 used the class mean as if every object had it).
 *   the latest look (the previous cycle's detections): a DETECTOR model with at most one mask per object (re-review N1b: round 1's
 *   Poisson count let one object emit two masks cheaply). Per object: no mask 1 − P_D; one mask P_D (1 − p_s); a SPLIT mask, two
 *   masks around it, P_D p_s. Masks of nothing: Poisson clutter κ = λ_fa / A_view (λ_fa = the class's MEASURED residual false-mask
 *   rate, mask_pd_by_visibility.csv `clutter` row, Jeffreys). Positions given the beliefs: H1 the fused N(μ_f, P_f) of the two
 *   (P_k + E_k); H2 each N(μ_k, P_k); a mask is N(d; μ, P + R²I). L_H sums over every assignment of masks to the hypothesis's
 *   objects (each mask to at most one object, the rest clutter), with Σ log κ over all masks common and cancelled.
 *
 *   log odds(one : two) = log p(Δ|H1) − log p(Δ|H2) + log L1 − log L2 − log_prior_two
 *   The merge is the MAP (log odds > 0, as recall decides). log_prior_two = Tracker.MergeLogPriorTwo (re-review N2: its own key;
 *   0 = no preference, the value the evidence is weighed at).
 *
 * ⚑ FLAGGED: P_D = ½. The measured P_D (the same table) is by the object's visibility (in-FOV fraction × range) in the frame; the
 *   sweep has no view per instance, so the maximum-entropy ½ stands. merge_identity_test sweeps it over 0.2 … 0.9.
 * ⚑ FLAGGED: p_s = Tracker.MergeSplitProb (chair 0.0178). MEASURED, crudely and in-sample: the chair logs of store3 p1, store3w p2
 *   and store2w p2 print, on a sample of cycles, how many masks the tracker assigned against how many instances; with
 *   multi_det_per_track on, every assigned mask beyond one per instance is a mask the tracker took as a second mask of an
 *   instance it already explained. 4 such of 252 assigned → Jeffreys (4 + ½)/(252 + 1). It is an UPPER bound on splits (two
 *   objects on one track count too) and comes from the graded runs (a detector property, not an object prior). Not the FD1
 *   dumps the clutter row came from: those were not re-read for this.
 * ⚑ FLAGGED: A_view = A. The PMB divides λ_fa by the room area IN VIEW this frame, which the sweep does not have. A ≥ A_view, so κ
 *   here is the smallest κ the frame could have. merge_identity_test sweeps κ over every class's measured λ_fa and A_view 5 m²…A.
 * ⚑ No measured clutter ⇒ the agent refuses to start (countable_config.cpp, like the PMB arm); κ ≤ 0 here only on a tape written
 *   before the field existed, which therefore replays with the beliefs alone (re-review N4).
 * ⚑ Approximations: the look reuses the beliefs (which absorbed earlier looks) as its position prior; under H2 the look's
 *   position prior ignores the exclusion; the exclusion ignores the room boundary; S2 = P_a + P_b counts a pose error SHARED by
 *   the two tracks twice — merge_track drops the chain's published share (0 on the persistent path anyway), but a common pose
 *   error inside Σ itself cannot be separated out (it widens S, the side of "one").
 */
struct OneOrTwo { double log_belief = 0, log_look = 0, log_odds = 0, p_one = 0; };
struct MergeTrack
{
    Eigen::Vector2f mu = Eigen::Vector2f::Zero();
    Eigen::Matrix2f P = Eigen::Matrix2f::Zero();
    float yaw = 0.f, yaw_var = 0.f;
    float w = 0.f, h = 0.f, w_var = 0.f, h_var = 0.f;   // the fitted footprint (local x, local y) and its belief variances
};
struct MergeModel
{
    float R = 0.2f;              // Tracker.DetectionNoiseM
    float area_m2 = 20.f;        // the room's (A)
    float width_m = 0.5f, depth_m = 0.5f;          // the class's typical footprint (AI2PriorFootprintM, AI2PriorDepthM)
    float width_sd = 0.f, depth_sd = 0.f;          // its spread across objects (AI2PriorFootprintStd, AI2PriorDepthStd)
    float kappa = 0.f;           // clutter density per m² per frame, λ_fa / A_view; ≤ 0 ⇒ the look is not weighed (an old tape)
    float p_d = 0.5f;            // ⚑ flagged above
    float p_split = 0.f;         // ⚑ flagged above (Tracker.MergeSplitProb)
    float log_prior_two = 0.f;   // Tracker.MergeLogPriorTwo
};

namespace merge_detail
{
inline double log_gauss2(const Eigen::Vector2d& e, const Eigen::Matrix2d& S)
{
    const double det = std::max(std::numeric_limits<double>::min(), S.determinant());
    return -0.5 * e.dot(S.ldlt().solve(e)) - 0.5 * std::log(det) - std::log(2.0 * M_PI);
}
inline double log_add(double a, double b)
{
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}
// log P(δ ∉ disc(0, r)) for δ ~ N(m, S), in log space (finite however close the inside mass is to 1). Exact along each ray from the
// MEAN in whitened coordinates (δ = m + L z, z = t u_φ: the radial law of t is Rayleigh, so a ray's chord [t1, t2] through the disc
// has mass e^{−t1²/2} − e^{−t2²/2} in closed form); the angle φ is uniform and the integrand smooth and periodic, so the
// trapezoid rule over φ converges geometrically (NT is a numerical resolution, not a model constant).
inline double log_outside_disc(const Eigen::Vector2d& m, const Eigen::Matrix2d& S, double r)
{
    if (r <= 0.0) return 0.0;
    const Eigen::LLT<Eigen::Matrix2d> llt(S);
    const Eigen::Matrix2d L = llt.matrixL();
    constexpr int NT = 128;
    double acc = -std::numeric_limits<double>::infinity();
    const double c = m.dot(m) - r * r;
    for (int j = 0; j < NT; ++j)
    {
        const double ph = 2.0 * M_PI * (j + 0.5) / NT;
        const Eigen::Vector2d w = L * Eigen::Vector2d(std::cos(ph), std::sin(ph));
        const double a = w.dot(w), b = 2.0 * m.dot(w), disc = b * b - 4.0 * a * c;
        double lo = 0.0;   // log of this ray's outside mass
        if (disc > 0.0)
        {
            const double sq = std::sqrt(disc), t2 = (-b + sq) / (2.0 * a), t1 = std::max(0.0, (-b - sq) / (2.0 * a));
            if (t2 > 0.0)
            {
                if (t1 <= 0.0) lo = -0.5 * t2 * t2;                                                   // the mean is inside
                else lo = std::log1p(-(std::exp(-0.5 * t1 * t1) - std::exp(-0.5 * t2 * t2)));       // a chord ahead
            }
        }
        acc = log_add(acc, lo);
    }
    return acc - std::log(double(NT));
}
// E[max(0, u)²] for u ~ N(m, s²) (exact).
inline double mean_pos_sq(double m, double s)
{
    if (s <= 0.0) return m > 0.0 ? m * m : 0.0;
    const double z = m / s, phi = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI), Phi = 0.5 * std::erfc(-z / std::sqrt(2.0));
    return (m * m + s * s) * Phi + m * s * phi;
}
// The spread of a part's centre inside ONE object (header): per local axis E[max(0, W − ŵ)²]/12, rotated by the yaw belief.
inline Eigen::Matrix2d part_offset_cov(const MergeTrack& t, const MergeModel& M)
{
    const double a = mean_pos_sq(double(M.width_m) - t.w, std::sqrt(double(M.width_sd) * M.width_sd + std::max(0.f, t.w_var))) / 12.0;
    const double b = mean_pos_sq(double(M.depth_m) - t.h, std::sqrt(double(M.depth_sd) * M.depth_sd + std::max(0.f, t.h_var))) / 12.0;
    const double c = std::isfinite(t.yaw_var) ? std::exp(-2.0 * std::max(0.f, t.yaw_var)) : 0.0;
    Eigen::Matrix2d T;
    T << std::cos(2 * t.yaw), std::sin(2 * t.yaw), std::sin(2 * t.yaw), -std::cos(2 * t.yaw);
    return 0.5 * (a + b) * Eigen::Matrix2d::Identity() + 0.5 * (a - b) * c * T;
}
// log p(Δ | H2) · A: the exclusion radius averaged over the class's size spread (5-node Gauss–Hermite, a numerical resolution).
inline double log_two_density(const Eigen::Vector2d& D, const Eigen::Matrix2d& S2, const MergeModel& M)
{
    static constexpr double x[5] = {-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856};
    static constexpr double wq[5] = {0.019953242059045913, 0.39361932315223955, 0.9453087204829419, 0.39361932315223955, 0.019953242059045913};
    const bool w_min = M.width_m <= M.depth_m;
    const double rbar = std::min(M.width_m, M.depth_m), rsd = (w_min ? M.width_sd : M.depth_sd) / std::sqrt(2.0);
    double acc = -std::numeric_limits<double>::infinity();
    for (int n = 0; n < 5; ++n)
    {
        const double r = std::max(0.0, rbar + std::sqrt(2.0) * rsd * x[n]);   // a radius is not negative (support, not a cut)
        const double free_area = double(M.area_m2) - M_PI * r * r;
        if (free_area <= 0.0) continue;                                         // two such objects do not fit in the room
        acc = log_add(acc, std::log(wq[n] / std::sqrt(M_PI)) + log_outside_disc(D, S2, r) - std::log(free_area));
    }
    return acc;
}

// The look's likelihood ratio terms (each normalised by κ per mask). One object k with mask log-densities ln[i] = log N(d_i; μ_k, ·):
//   f(∅) = 1 − P_D,  f({i}) = P_D (1 − p_s) e^{ln_i} / κ,  f({i, j}) = P_D p_s e^{ln_i + ln_j} / κ²
// L(one object) = Σ_S f(S) over |S| ≤ 2;  L(two) = Σ over disjoint (S_a, S_b) f_a(S_a) f_b(S_b). In log space.
inline std::vector<std::pair<std::uint32_t, double>> subsets(const std::vector<double>& ln, const MergeModel& M)
{   // (bitmask of the masks taken, log f)
    const double lk = std::log(double(M.kappa)), pd = M.p_d, ps = M.p_split;
    std::vector<std::pair<std::uint32_t, double>> out{{0u, std::log1p(-pd)}};
    const std::size_t n = std::min<std::size_t>(ln.size(), 31);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (ps < 1.0) out.push_back({1u << i, std::log(pd) + std::log1p(-ps) + ln[i] - lk});
        if (ps > 0.0)
            for (std::size_t j = i + 1; j < n; ++j) out.push_back({(1u << i) | (1u << j), std::log(pd) + std::log(ps) + ln[i] + ln[j] - 2 * lk});
    }
    return out;
}
inline double log_L_one(const std::vector<double>& ln, const MergeModel& M)
{
    double acc = -std::numeric_limits<double>::infinity();
    for (const auto& [m, lf] : subsets(ln, M)) acc = log_add(acc, lf);
    return acc;
}
inline double log_L_two(const std::vector<double>& la, const std::vector<double>& lb, const MergeModel& M)
{
    const auto sa = subsets(la, M), sb = subsets(lb, M);
    double acc = -std::numeric_limits<double>::infinity();
    for (const auto& [ma, fa] : sa)
        for (const auto& [mb, fb] : sb)
            if ((ma & mb) == 0u) acc = log_add(acc, fa + fb);
    return acc;
}
}   // namespace merge_detail

inline OneOrTwo one_or_two(const MergeTrack& ta, const MergeTrack& tb, std::span<const Eigen::Vector2f> dets, const MergeModel& M)
{
    using namespace merge_detail;
    const Eigen::Matrix2d Pa = ta.P.cast<double>(), Pb = tb.P.cast<double>();
    const Eigen::Matrix2d Qa = Pa + part_offset_cov(ta, M), Qb = Pb + part_offset_cov(tb, M);
    const Eigen::Vector2d ma = ta.mu.cast<double>(), mb = tb.mu.cast<double>(), D = mb - ma;
    OneOrTwo o;
    // the beliefs (the common 1/A cancels)
    o.log_belief = log_gauss2(D, Qa + Qb) - log_two_density(D, Pa + Pb, M);
    // the latest look
    if (M.kappa > 0.0f and not dets.empty())
    {
        const Eigen::Matrix2d R2 = double(M.R) * double(M.R) * Eigen::Matrix2d::Identity();
        const Eigen::Matrix2d Ia = Qa.inverse(), Ib = Qb.inverse(), Pf = (Ia + Ib).inverse();
        const Eigen::Vector2d mf = Pf * (Ia * ma + Ib * mb);
        std::vector<double> l1, la, lb;
        for (const auto& d : dets)
        {
            const Eigen::Vector2d dd = d.cast<double>();
            l1.push_back(log_gauss2(dd - mf, Pf + R2));
            la.push_back(log_gauss2(dd - ma, Pa + R2));
            lb.push_back(log_gauss2(dd - mb, Pb + R2));
        }
        o.log_look = log_L_one(l1, M) - log_L_two(la, lb, M);
    }
    o.log_odds = o.log_belief + o.log_look - double(M.log_prior_two);
    o.p_one = std::isfinite(o.log_odds) ? 1.0 / (1.0 + std::exp(-o.log_odds)) : (o.log_odds > 0 ? 1.0 : 0.0);
    return o;
}

}  // namespace rc
