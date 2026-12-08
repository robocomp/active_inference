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

}  // namespace rc
