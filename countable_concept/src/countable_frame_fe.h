/*
 * countable_frame_fe.h — GF1: the model terms that replaced three hard gates, and the published free energy's pieces. Pure
 * (Eigen + std), so every number here is checked by a synthetic test.
 *
 *  1. step_innovation / inlier_weight — the per-frame INNOVATION likelihood. The old step guard (MaxStepM) restored the belief when
 *     the state moved more than a metre: an outlier test with a fixed bound. The model form is a chi-square of the step under
 *     P̄ + R, feeding a two-component frame likelihood: the frame is an inlier (its innovation ν ~ N(0, S), S = P̄ + R) or an
 *     outlier (ν ~ N(0, κ S), a measurement whose noise is κ times larger). The posterior inlier weight tempers the frame.
 *
 *     No R is needed: the linear-Gaussian update gives S⁻¹ = P̄⁻¹ (P̄ − P) P̄⁻¹ and ν = S P̄⁻¹ s (s the step x* − x̄), so
 *         d² = νᵀ S⁻¹ ν = sᵀ (P̄ − P)⁻¹ s,
 *     on the range of P̄ − P (the directions the frame measured; k = its rank). Only the predicted and the posterior covariance
 *     are read — both are what the engine already reports.
 *
 *         log[ p(outlier | d²) / p(inlier | d²) ] = log[π_o / (1 − π_o)] − (k/2) log κ + (d²/2)(1 − 1/κ).
 *
 *  2. existence_surprise_nats — the existence step's evidence for THIS cycle, as a Bayes factor against "nothing there": an
 *     observation with log-likelihood-ratio Δ (the existence step's pre-clamp increment) is, under the belief P(E) = p, worth
 *     −log(1 − p + p·e^Δ) nats of surprise: negative when a probable object is seen, positive when it is not.
 *
 *  3. information_loss_nats / information_gained_nats — the log-det terms of an UNMEASURED object and of "STABLE".
 */
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>

namespace rc::fe
{

struct Innovation
{
    double d2 = 0.0;   // νᵀS⁻¹ν, the chi-square of the frame's innovation
    int    k  = 0;     // its degrees of freedom: the rank of P̄ − P (the DOFs this frame measured)
    double d2_out = 0.0;            // the same chi-square under the OUTLIER component's covariance (S + σ_o² on the metre DOFs)
    double half_logdet_ratio = 0.0; // ½ log(|S_outlier| / |S|) on those DOFs (nats)
};

// d² = sᵀ (P̄ − P)⁻¹ s on the range of P̄ − P. A numerical tolerance (eps · dim · the largest eigenvalue, the usual rank cut of a
// symmetric eigen-solve) decides which eigenvalues are zero — roundoff, not a model threshold. NaN input ⇒ {0, 0}: no evidence.
inline Innovation step_innovation(const Eigen::Matrix<float, 6, 6>& P_pred, const Eigen::Matrix<float, 6, 6>& P_post,
                                  const Eigen::Matrix<float, 6, 1>& step, double outlier_spread_m = 0.0)
{
    Eigen::Matrix<double, 6, 6> D = (P_pred - P_post).cast<double>();
    D = 0.5 * (D + D.transpose());
    if (not D.allFinite() or not step.allFinite()) return {};
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(D);
    if (es.info() != Eigen::Success) return {};
    const double lmax = es.eigenvalues().maxCoeff();
    if (not (lmax > 0.0)) return {};
    const double tol = std::numeric_limits<double>::epsilon() * 6.0 * lmax;
    Innovation out;
    const Eigen::Matrix<double, 6, 1> s = step.cast<double>();
    for (int i = 0; i < 6; ++i)
    {
        const double lam = es.eigenvalues()(i);
        if (lam <= tol) continue;
        const double c = es.eigenvectors().col(i).dot(s);
        out.d2 += c * c / lam;
        // the outlier component: a frame whose mask belongs to something else displaces the metre DOFs (cx,cy,H,w,h; not yaw) by
        // up to σ_o, the association gate's radius. In this eigen-direction that adds a_i = σ_o² · (the metre share of the vector)
        const Eigen::Matrix<double, 6, 1> v = es.eigenvectors().col(i);
        const double a = outlier_spread_m * outlier_spread_m * (v.head<5>().squaredNorm());
        out.d2_out += c * c / (lam + a);
        out.half_logdet_ratio += 0.5 * std::log((lam + a) / lam);
        ++out.k;
    }
    return out;
}

// Posterior weight of "this frame's innovation is an inlier", π_o the prior outlier rate (the detector's false-association share).
// The outlier component is N(0, S + σ_o²) (Innovation::d2_out, half_logdet_ratio); σ_o = 0 ⇒ no outlier component ⇒ weight 1.
inline double inlier_weight(const Innovation& in, double outlier_rate)
{
    if (in.k == 0 or not (outlier_rate > 0.0) or not (in.half_logdet_ratio > 0.0)) return 1.0;
    const double pi_o = std::min(outlier_rate, 1.0 - 1e-12);
    const double log_odds_out = std::log(pi_o / (1.0 - pi_o)) - in.half_logdet_ratio + 0.5 * (in.d2 - in.d2_out);
    // logistic, evaluated on the side that cannot overflow
    return log_odds_out > 0.0 ? 1.0 / (1.0 + std::exp(log_odds_out)) : 1.0 - 1.0 / (1.0 + std::exp(-log_odds_out));
}

// The frame's log likelihood under the two-component frame model, RELATIVE to its inlier branch: log[(1 − π_o) + π_o·N_out(ν)/N_in(ν)]
// = log[(1 − π_o) + π_o·exp(−half_logdet_ratio − (d2_out − d2)/2)] (nats). Added to an engine's Laplace evidence (which is the inlier
// branch, log N(ν; 0, S) up to the frame's normalisers) it gives the frame's marginal likelihood under the model the weighing assumes
// (GF1 ∘ OF1 per-support engines: the support hypotheses are compared on it). 0 with no measured DOF (N_out = N_in) or no outlier
// rate. Log-sum-exp form: never overflows.
inline double outlier_mixture_log_evidence(const Innovation& in, double outlier_rate)
{
    if (in.k == 0 or not (outlier_rate > 0.0)) return 0.0;
    const double pi_o = std::min(outlier_rate, 1.0 - 1e-12);
    const double a = std::log1p(-pi_o);
    const double b = std::log(pi_o) - in.half_logdet_ratio - 0.5 * (in.d2_out - in.d2);
    if (not std::isfinite(b)) return 0.0;
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

// ONE frame's update under the innovation likelihood. `belief` has just been updated from `pre` (its value before) with `frame`;
// `first_update` ⇒ the move is the class prior's correction of the birth seed, not an innovation (not weighed). When the inlier
// weight w < kRetemper the update is run again from `pre` with the frame's look weights scaled by w (`rerun(tempered)` does that:
// it restores `pre`, logs, updates and returns the energy; `Frame` must have look_weight and lidar_look_weight).
// ⚠ numerical shortcut (cost, not model): the second run is made only when the frame's outlier probability exceeds 1 %.
inline constexpr double kRetemper = 0.99;
struct TemperOut { Innovation in; double w = 1.0; bool retempered = false; };
template <class Belief, class Frame, class Rerun>
TemperOut weigh_frame(const Belief& belief, const Belief& pre, const Frame& frame, bool first_update, double outlier_rate,
                      double outlier_spread_m, Rerun&& rerun)
{
    TemperOut out;
    if (first_update) return out;
    Eigen::Matrix<float, 6, 1> step = belief.state().vec() - pre.state().vec();
    step(5) = std::remainder(step(5), 2.0f * static_cast<float>(M_PI));   // yaw is an angle
    out.in = step_innovation(belief.dbg_Pbar_tt(), belief.covariance(), step, outlier_spread_m);
    out.w = inlier_weight(out.in, outlier_rate);
    // THREE hypotheses, not two: the engine's own spike-and-slab already asked whether the object MOVED (P(moved | data), its
    // jump evidence at this very update). A frame a real move explains is not an outlier: P(outlier) = P(outlier | stayed)·(1 − P(moved)).
    // Without it a persistent move, whose lag grows frame by frame, would be weighed to zero for ever.
    if (const double pm = belief.last_jump_p(); std::isfinite(pm)) out.w = 1.0 - (1.0 - out.w) * (1.0 - std::clamp(pm, 0.0, 1.0));
    if (out.w < kRetemper)
    {
        Frame tempered = frame;
        tempered.look_weight       *= static_cast<float>(out.w);
        tempered.lidar_look_weight *= static_cast<float>(out.w);
        rerun(tempered);
        out.retempered = true;
    }
    return out;
}

// −log(1 − p + p·e^Δ), p = P(exists) BEFORE the increment Δ (nats; the increment is the existence step's log-likelihood ratio).
inline double existence_surprise_nats(double logodds_after, double increment)
{
    if (not std::isfinite(logodds_after) or not std::isfinite(increment)) return 0.0;
    const double logodds_before = logodds_after - increment;   // (the ±L_max clamp makes this approximate at the rails)
    const double p = 1.0 / (1.0 + std::exp(-logodds_before));
    // log(1 − p + p e^Δ) in a form that does not overflow: log1p(p·expm1(Δ)) for Δ ≤ 0, Δ + log(p + (1 − p)e^−Δ) for Δ > 0
    const double lg = increment <= 0.0 ? std::log1p(p * std::expm1(increment))
                                       : increment + std::log(p + (1.0 - p) * std::exp(-increment));
    return -lg;
}

// The information an UNMEASURED object has lost since its last measured update, ½log|P_now| − ½log|P_last| (nats, ≥ 0 while the
// predict only inflates): what a perfect look would have to win back. NaN when either reference is not a number.
inline double information_loss_nats(double half_logdet_now, double half_logdet_at_last_update)
{
    return half_logdet_now - half_logdet_at_last_update;
}

// The information a belief holds about itself against its class prior Σ₀: ½log|Σ₀| − ½log|P| (nats). 0 at birth (P = Σ₀), and it
// only grows through measurement — "STABLE" needs it, not just a state that stopped moving.
inline double information_gained_nats(double half_logdet_prior, double half_logdet_posterior)
{
    return half_logdet_prior - half_logdet_posterior;
}

}  // namespace rc::fe
