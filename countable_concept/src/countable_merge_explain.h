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
 *   H1 one object at x, the two tracks two estimates of it;  H2 two objects, each uniform over the room (area A), that cannot
 *   share space. Track k's position belief N(μ_k, P_k) (its Σ, a cold-start σ included), Δ = μ_b − μ_a, S = P_a + P_b.
 *
 *   beliefs:  p(Δ | H1) = N(Δ; 0, S) / A                          (flat prior on x; the A cancels against H2's first 1/A)
 *             p(Δ | H2) = ∫_{δ∉E} N(Δ; δ, S) dδ / (A·(A − |E|))    (δ = the true separation; E = separations at which two
 *                                                                  objects of the class MUST overlap, whatever their yaws:
 *                                                                  the disc |δ| < min(prior width, prior depth), where the
 *                                                                  inscribed circles of two class-typical footprints touch)
 *   the latest look (the previous cycle's detections d_i, R = Tracker.DetectionNoiseM), with the positions given the beliefs
 *   (H1: the fused N(μ_f, P_f); H2: each N(μ_k, P_k)); an object is detected with P_D, a detection that is not the object is
 *   another object or clutter, uniform over the room (density 1/A, the same "somewhere in this room" that recall's NEW uses):
 *             L1 = (1−P_D) + P_D Σ_i A N(d_i; μ_f, P_f + R²I)
 *             L2 = (1−P_D)² + P_D(1−P_D) Σ_i A [N_a(d_i) + N_b(d_i)] + P_D² Σ_{i≠j} A² N_a(d_i) N_b(d_j)
 *   log odds(one : two) = log N(Δ;0,S) + log(A − |E|) − log ∫_{δ∉E} N(Δ;δ,S) dδ + log L1 − log L2 − log_prior_two
 *
 * The merge is the MAP (P(one) > P(two), like recall's: no threshold). log_prior_two is Tracker.RecallLogPriorNew — "the second
 * track is a NEW object" is exactly recall's "new" hypothesis — so no new constant. The fitted footprint is not read: a cold
 * start's is the cloud's extent, and its yaw σ is ~100° (logged), so the yaw-free class disc is what the evidence supports.
 *
 * ⚑ FLAGGED (a modelling choice, not a fitted value): P_D = ½. The sweep has no per-instance detection probability (the
 *   existence channel's p_detect is per instance and per view, not exported here); ½ is the maximum-entropy value. Its role is
 *   only the occlusion branch: a look with ONE detection favours one object by at most (1−P_D)⁻¹ = 2 (log 0.69). The decisive
 *   evidence — two detections at once, one at each track — does not depend on its value.
 * ⚑ Approximations: the look reuses the beliefs as the position prior although they already absorbed earlier looks; under H2
 *   the look's position prior ignores the exclusion (the belief term carries it); E ignores the room boundary.
 */
struct OneOrTwo { double log_belief = 0, log_look = 0, log_odds = 0, p_one = 0; };

namespace merge_detail
{
inline double log_gauss2(const Eigen::Vector2d& e, const Eigen::Matrix2d& S)
{
    const double det = std::max(std::numeric_limits<double>::min(), S.determinant());
    return -0.5 * e.dot(S.ldlt().solve(e)) - 0.5 * std::log(det) - std::log(2.0 * M_PI);
}
// P(δ ∈ disc(0, r)) for δ ~ N(m, S): polar midpoint quadrature (a numerical resolution, not a model constant).
inline double disc_mass(const Eigen::Vector2d& m, const Eigen::Matrix2d& S, double r)
{
    if (r <= 0.0) return 0.0;
    constexpr int NR = 64, NT = 128;
    double acc = 0.0;
    for (int i = 0; i < NR; ++i)
    {
        const double rho = r * (i + 0.5) / NR;
        for (int j = 0; j < NT; ++j)
        {
            const double th = 2.0 * M_PI * (j + 0.5) / NT;
            acc += std::exp(log_gauss2(Eigen::Vector2d(rho * std::cos(th), rho * std::sin(th)) - m, S)) * rho;
        }
    }
    return std::clamp(acc * (r / NR) * (2.0 * M_PI / NT), 0.0, 1.0);
}
}   // namespace merge_detail

inline OneOrTwo one_or_two(const Eigen::Vector2f& mu_a, const Eigen::Matrix2f& Pa, const Eigen::Vector2f& mu_b, const Eigen::Matrix2f& Pb,
                           std::span<const Eigen::Vector2f> dets, float R, float room_area_m2, float exclusion_r_m, float log_prior_two)
{
    using namespace merge_detail;
    constexpr double P_D = 0.5;   // ⚑ flagged above
    const double A = room_area_m2, r = exclusion_r_m;
    const Eigen::Matrix2d Sa = Pa.cast<double>(), Sb = Pb.cast<double>();
    const Eigen::Matrix2d S = Sa + Sb;
    const Eigen::Vector2d D = (mu_b - mu_a).cast<double>();
    OneOrTwo o;
    // the beliefs
    const double free_area = A - M_PI * r * r;
    const double outside = 1.0 - disc_mass(D, S, r);
    const double log_h2 = (free_area > 0.0 and outside > 0.0) ? std::log(outside) - std::log(free_area)
                                                               : -std::numeric_limits<double>::infinity();
    o.log_belief = log_gauss2(D, S) - log_h2;
    // the latest look
    const Eigen::Matrix2d R2 = double(R) * double(R) * Eigen::Matrix2d::Identity();
    const Eigen::Matrix2d Ia = Sa.inverse(), Ib = Sb.inverse();
    const Eigen::Matrix2d Pf = (Ia + Ib).inverse();
    const Eigen::Vector2d mf = Pf * (Ia * mu_a.cast<double>() + Ib * mu_b.cast<double>());
    double L1 = 1.0 - P_D, L2s = 0.0, L2p = 0.0;
    std::vector<double> na, nb;
    for (const auto& d : dets)
    {
        const Eigen::Vector2d dd = d.cast<double>();
        L1 += P_D * A * std::exp(log_gauss2(dd - mf, Pf + R2));
        na.push_back(A * std::exp(log_gauss2(dd - mu_a.cast<double>(), Sa + R2)));
        nb.push_back(A * std::exp(log_gauss2(dd - mu_b.cast<double>(), Sb + R2)));
        L2s += na.back() + nb.back();
    }
    for (std::size_t i = 0; i < na.size(); ++i)
        for (std::size_t j = 0; j < nb.size(); ++j)
            if (i != j) L2p += na[i] * nb[j];
    const double L2 = (1.0 - P_D) * (1.0 - P_D) + P_D * (1.0 - P_D) * L2s + P_D * P_D * L2p;
    o.log_look = std::log(L1) - std::log(L2);
    o.log_odds = o.log_belief + o.log_look - double(log_prior_two);
    o.p_one = std::isfinite(o.log_odds) ? 1.0 / (1.0 + std::exp(-o.log_odds)) : (o.log_odds > 0 ? 1.0 : 0.0);
    return o;
}

}  // namespace rc
