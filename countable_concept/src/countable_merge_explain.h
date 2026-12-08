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

// The merge sweep's "observed" key: the latest look's log-likelihood first, then matched frames (BASE) as the tie-break.
inline std::pair<double, int> merge_keep_key(const Eigen::Vector2f& mu, const Eigen::Matrix2f& P, std::span<const Eigen::Vector2f> dets,
                                             float R, int matched_frames)
{
    return {latest_look_loglik(mu, P, dets, R), matched_frames};
}

/*
 * RO5 — WHETHER two instances are one object is ALSO a model comparison (it was a footprint-overlap fraction ≥ MergeOverlap).
 *
 * GR5 finding 3: two real chairs 0.92 m apart were merged twice (store3 p1 at overlap 0.40, store3w p2 at 0.11) because one of
 * them was a resurrected cold start whose fitted footprint was the CLOUD extent (0.98–1.09 m long) and whose belief had drifted
 * with σ 30 cm. An overlap fraction reads that footprint as a fact; the evidence says nothing of the kind.
 *
 *   H1 ONE extended object of the class; each track's mean is an estimate of SOME point of it (a track born on a partial mask fits
 *      a part: a bed's head half, a hood's end). Track k's mean ~ N(x, P_k + E_k), E_k = the spread of a point uniform over the
 *      class's typical footprint (w²/12, d²/12 along its axes), averaged over the track's yaw belief N(ψ_k, σ_ψk²) exactly:
 *        E = (a+b)/2 I + (a−b)/2 e^{−2σ²} [[cos 2ψ, sin 2ψ], [sin 2ψ, −cos 2ψ]],   a = w²/12, b = d²/12
 *      (isotropic when the yaw is unknown, the chairs' ~100° σ; oriented when it is known, a hood on its wall).
 *   H2 TWO objects, each uniform over the room (area A), that cannot share space; track k's mean ~ N(x_k, P_k).
 *
 *   beliefs:  p(Δ | H1) = N(Δ; 0, S1) / A,   S1 = P_a + E_a + P_b + E_b
 *             p(Δ | H2) = ∫_{δ∉D} N(Δ; δ, S2) dδ / (A (A − |D|)),   S2 = P_a + P_b
 *             D = the separations at which two objects of the class MUST overlap whatever their yaws: the disc |δ| < min(w, d),
 *             where the inscribed circles of two typical footprints touch. The FITTED footprint is not read (a cold start's is
 *             its cloud's extent).
 *   the latest look (the previous cycle's detections): the extended-target Poisson model (Gilholm & Salmond 2005; the same κ the
 *   PMB birth uses): the masks of an object are Poisson with mean P_D around it; the masks of nothing are Poisson clutter of
 *   density κ = λ_fa / A_view (λ_fa = the class's MEASURED residual false-mask rate per frame, mask_pd_by_visibility.csv
 *   `clutter` row, Jeffreys). Positions given the beliefs: H1 the fused N(μ_f, P_f) of the two (P_k + E_k); H2 each N(μ_k, P_k).
 *        log L_H = −Λ_H + Σ_i log(κ + Λ_H g_H(d_i)) (− Σ_i log κ, common),   Λ1 = P_D, g1 = N(d; μ_f, P_f + R²I),
 *                                                                             Λ2 g2 = P_D [N(d; μ_a, P_a + R²I) + N(d; μ_b, P_b + R²I)]
 *   A split mask is two masks of ONE object (H1 explains both at its extent); two chairs seen at once are two masks a metre apart
 *   that one object explains only through R — that is what separates them, not a cheap clutter.
 *
 *   log odds(one : two) = log N(Δ;0,S1) + log(A − |D|) − log ∫_{δ∉D} N(Δ;δ,S2) dδ + log L1 − log L2 − log_prior_two
 *   The merge is the MAP (log odds > 0, as recall decides). log_prior_two is Tracker.RecallLogPriorNew: "the second track is a NEW
 *   object" is recall's own "new" hypothesis — no new constant.
 *
 * ⚑ FLAGGED: P_D = ½. The measured P_D (the same table) is by the object's visibility (in-FOV fraction × range) in the frame;
 *   the sweep has no view per instance, so the maximum-entropy ½ stands. It weighs only how many masks to expect (Λ): one mask
 *   favours one object by at most e^{P_D} = 1.65 (log 0.5).
 * ⚑ FLAGGED: A_view = A. The PMB divides λ_fa by the room area IN VIEW this frame, which the sweep does not have. A ≥ A_view, so κ
 *   here is the smallest κ the frame could have, the side that weighs a second mask most as an object. merge_identity_test
 *   sweeps κ over every class's measured λ_fa and A_view from 5 m² to A (1a, 1e hold throughout).
 * ⚑ No measured clutter (λ_fa ≤ 0: no table) ⇒ the look is not weighed (the beliefs alone decide), never a guessed κ.
 * ⚑ Approximations: the look reuses the beliefs (which absorbed earlier looks) as its position prior; under H2 the look's
 *   position prior ignores D; D ignores the room boundary; S2 = P_a + P_b counts a pose error SHARED by the two tracks twice —
 *   the merge uses the belief Σ without the chain share (merge_cov; that share is 0 on the persistent path anyway), but a common
 *   pose error inside Σ itself cannot be separated out and stays double-counted (it widens S, the side of "one").
 */
struct OneOrTwo { double log_belief = 0, log_look = 0, log_odds = 0, p_one = 0; };
struct MergeTrack { Eigen::Vector2f mu = Eigen::Vector2f::Zero(); Eigen::Matrix2f P = Eigen::Matrix2f::Zero(); float yaw = 0.f, yaw_var = 0.f; };
struct MergeModel
{
    float R = 0.2f;              // Tracker.DetectionNoiseM
    float area_m2 = 20.f;        // the room's (A)
    float width_m = 0.5f, depth_m = 0.5f;   // the class's typical footprint (AI2PriorFootprintM, AI2PriorDepthM)
    float kappa = 0.f;           // clutter density per m² per frame, λ_fa / A_view; ≤ 0 ⇒ the look is not weighed
    float p_d = 0.5f;            // ⚑ flagged above
    float log_prior_two = 0.f;   // Tracker.RecallLogPriorNew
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
// The yaw-averaged spread of a point uniform over a w × d footprint (exact under a Gaussian yaw belief).
inline Eigen::Matrix2d extent_cov(double w, double d, double yaw, double yaw_var)
{
    const double a = w * w / 12.0, b = d * d / 12.0, c = std::exp(-2.0 * std::max(0.0, yaw_var));
    Eigen::Matrix2d E = 0.5 * (a + b) * Eigen::Matrix2d::Identity();
    Eigen::Matrix2d T;
    T << std::cos(2 * yaw), std::sin(2 * yaw), std::sin(2 * yaw), -std::cos(2 * yaw);
    return E + 0.5 * (a - b) * c * T;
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
}   // namespace merge_detail

inline OneOrTwo one_or_two(const MergeTrack& ta, const MergeTrack& tb, std::span<const Eigen::Vector2f> dets, const MergeModel& M)
{
    using namespace merge_detail;
    constexpr double ninf = -std::numeric_limits<double>::infinity();
    const double A = M.area_m2, r = std::min(M.width_m, M.depth_m);
    const Eigen::Matrix2d Pa = ta.P.cast<double>(), Pb = tb.P.cast<double>();
    const Eigen::Matrix2d Qa = Pa + extent_cov(M.width_m, M.depth_m, ta.yaw, ta.yaw_var);
    const Eigen::Matrix2d Qb = Pb + extent_cov(M.width_m, M.depth_m, tb.yaw, tb.yaw_var);
    const Eigen::Vector2d ma = ta.mu.cast<double>(), mb = tb.mu.cast<double>(), D = mb - ma;
    OneOrTwo o;
    // the beliefs
    const double free_area = A - M_PI * r * r;
    const double log_h2 = free_area > 0.0 ? log_outside_disc(D, Pa + Pb, r) - std::log(free_area) : ninf;
    o.log_belief = log_gauss2(D, Qa + Qb) - log_h2;
    // the latest look
    if (M.kappa > 0.0f and not dets.empty())
    {
        const double lk = std::log(double(M.kappa)), pd = M.p_d;
        const Eigen::Matrix2d R2 = double(M.R) * double(M.R) * Eigen::Matrix2d::Identity();
        const Eigen::Matrix2d Ia = Qa.inverse(), Ib = Qb.inverse(), Pf = (Ia + Ib).inverse();
        const Eigen::Vector2d mf = Pf * (Ia * ma + Ib * mb);
        double l1 = -pd, l2 = -2.0 * pd;
        for (const auto& d : dets)
        {
            const Eigen::Vector2d dd = d.cast<double>();
            l1 += log_add(lk, std::log(pd) + log_gauss2(dd - mf, Pf + R2));
            l2 += log_add(lk, std::log(pd) + log_add(log_gauss2(dd - ma, Pa + R2), log_gauss2(dd - mb, Pb + R2)));
        }
        o.log_look = l1 - l2;
    }
    o.log_odds = o.log_belief + o.log_look - double(M.log_prior_two);
    o.p_one = std::isfinite(o.log_odds) ? 1.0 / (1.0 + std::exp(-o.log_odds)) : (o.log_odds > 0 ? 1.0 : 0.0);
    return o;
}

}  // namespace rc
