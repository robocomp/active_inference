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
 *
 *  4. GF2 (spec 2026-12-14 instability-raises-look-value): the per-instance MEASUREMENT-NOISE SCALE λ. The frame's noise is λ·R,
 *     λ unknown, with a Gamma posterior on its precision 1/λ (shape α, rate β): the variational-Bayes adaptive-noise filter
 *     (Särkkä & Nummenmaa 2009, IEEE TAC 54(3)) written in state space, the only space the engine reports. Each measured update
 *     adds ½k to α and ½·λ_used·q to β, q = E_q[ residualᵀ R_used⁻¹ residual ] + tr(R_used⁻¹ P) (noise_scale_statistic); λ̂ = β/α
 *     (= E[1/λ]⁻¹, the VB plug-in) scales the NEXT update's R. A run of innovations larger than the frame's own S raises λ̂, so the
 *     covariance becomes honest instead of the frames being tempered away one by one; a stable object's q ≈ k keeps λ̂ ≈ 1.
 *     Recovery is stabilised forgetting (Kulhavý & Kraus 1996): the data part of (α, β) decays by ρ toward the class hyperprior.
 */
#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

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

// ── GF2: the learned noise scale ──────────────────────────────────────────────────────────────────────────────────────
// The frame's evidence about λ, in the state space (P̄ = the predicted covariance, P = the posterior, s = the step x − x̄). The
// generalised eigenproblem (P̄ − P)v = μ P̄ v, vᵀP̄v = 1, diagonalises the update: in that basis the prior is I, the frame's
// information is g = μ/(1 − μ), and the step's coordinate is c = vᵀs. Per measured direction (μ above the rank cut):
//     d²ᵢ = c²/μ                                 (the innovation chi-square, the same d² as step_innovation)
//     qᵢ  = c²(1 − μ)/μ + μ = (d²ᵢ + g)/(1 + g)  (the VB statistic: the posterior residual's quadratic + the trace term)
// Under the model E[qᵢ] = 1 exactly (any g): a frame weak against the prior (g → 0) gives qᵢ → d²ᵢ, the clean noise draw; a frame
// that dominates its prior (g → ∞) gives qᵢ → 1, no information about λ, which is right: its innovation is mostly prior spread.
// The rank cut is step_innovation's (roundoff, not a model threshold). A P̄ that is not positive definite ⇒ no statistic.
struct NoiseStat
{
    double q  = 0.0;   // Σᵢ qᵢ over the measured directions
    double d2 = 0.0;   // Σᵢ d²ᵢ (= step_innovation's d², for the log)
    int    k  = 0;     // measured directions
};
inline NoiseStat noise_scale_statistic(const Eigen::Matrix<float, 6, 6>& P_pred, const Eigen::Matrix<float, 6, 6>& P_post,
                                       const Eigen::Matrix<float, 6, 1>& step)
{
    using M6 = Eigen::Matrix<double, 6, 6>;
    M6 A = P_pred.cast<double>();
    A = 0.5 * (A + A.transpose());
    M6 D = A - P_post.cast<double>();
    D = 0.5 * (D + D.transpose());
    if (not A.allFinite() or not D.allFinite() or not step.allFinite()) return {};
    if (Eigen::LLT<M6>(A).info() != Eigen::Success) return {};
    const Eigen::GeneralizedSelfAdjointEigenSolver<M6> es(D, A);   // D v = μ A v, vᵀ A v = 1
    if (es.info() != Eigen::Success) return {};
    const double mmax = es.eigenvalues().maxCoeff();
    if (not (mmax > 0.0)) return {};
    const double tol = std::numeric_limits<double>::epsilon() * 6.0 * std::max(1.0, mmax);
    const Eigen::Matrix<double, 6, 1> s = step.cast<double>();
    NoiseStat out;
    for (int i = 0; i < 6; ++i)
    {
        // μ ∈ [0, 1) in exact arithmetic (P ≼ P̄, P ≻ 0); roundoff can reach 1 when the posterior collapses a direction to ~0
        const double mu = std::min(es.eigenvalues()(i), 1.0 - tol);
        if (mu <= tol) continue;
        const double c = es.eigenvectors().col(i).dot(s);
        const double d2 = c * c / mu;
        out.d2 += d2;
        out.q  += d2 * (1.0 - mu) + mu;
        ++out.k;
    }
    return out;
}

// The Gamma posterior on 1/λ of ONE instance: (α, β) = the class hyperprior (α₀, β₀) + the instance's forgotten data part.
//   α₀ = kCalibrationShape: the prior's strength is the sampling precision of the calibration R was set from — the camera
//        boundary error kZedYoloBoundaryStdM (countable_latent_inputs.h) is a variance measured on n = 66 frames, whose Gamma
//        posterior on the precision has shape n/2 = 33. A model-derived number, not tuned; ⚠ FLAGGED: it is the camera's, and the
//        LiDAR's and the per-point R's own calibration sizes are not on record.
//   β₀ = α₀·λ̄, λ̄ the CLASS's pooled scale from its OTHER instances (class_hyperprior_mean) — the hyperprior is learned from the
//        class, and an instance never forgets toward itself.
// Forgetting: the data part decays by ρ per measured update — ρ = the frame's ρ_cam, the camera's shared error's lag-1 correlation
// since its last update (1 parked, → 0 a new view; the view kernel the engine already carries b_cam with). λ multiplies the same
// channel errors, so it persists exactly as long as they do: no new time constant. ⚠ FLAGGED (design §Recovery asked for an
// exponential in updates from the class's update rate): a time constant would be a second, unmeasured persistence of the same error.
inline constexpr double kCalibrationShape = 66.0 / 2.0;
struct NoiseScale
{
    double a = 0.0, b = 0.0;           // the data part (forgotten): Σ ½·r·w·k and Σ ½·r·λ_used·q
    double alpha0 = kCalibrationShape;
    double beta0  = kCalibrationShape; // λ̄ = 1 until the class says otherwise
    double alpha() const { return alpha0 + a; }
    double beta()  const { return beta0 + b; }
    double lambda() const { return beta() / alpha(); }
    void set_prior_mean(double lambda_bar)
    {
        if (std::isfinite(lambda_bar) and lambda_bar > 0.0) beta0 = alpha0 * lambda_bar;
    }
    void forget(double rho)
    {
        if (not std::isfinite(rho)) return;
        const double r = std::clamp(rho, 0.0, 1.0);
        a *= r; b *= r;
    }
    // One measured update's evidence. r = P(the frame is an inlier of an object that did not move) (TemperOut::r_noise), w = the
    // frame's worth in nominal looks (its tempering power, FX1), λ_used = the scale the update ran with. With the frame tempered by
    // w and scaled by λ_used, its λ-likelihood is [λ^{−k/2} exp(−q₀/2λ)]^w, q₀ = λ_used·q/w the quadratic under the BASE R, so
    // α += ½·r·w·k, β += ½·r·λ_used·q.
    void observe(const NoiseStat& st, double r, double w, double lambda_used)
    {
        if (st.k == 0 or not std::isfinite(st.q) or not (r > 0.0) or not (w > 0.0) or not (lambda_used > 0.0)) return;
        a += 0.5 * r * w * st.k;
        b += 0.5 * r * lambda_used * st.q;
    }
};

// The class hyperprior's mean for one instance: the pooled scale of the class's OTHER instances' data, with the calibration
// (shape α₀ at λ = 1) as the pool's own prior. `others` yields (a, b) of each other instance's data part.
template <class Range>
double class_hyperprior_mean(const Range& others, double alpha0 = kCalibrationShape)
{
    double A = alpha0, B = alpha0;
    for (const auto& [a, b] : others) { A += a; B += b; }
    return B / A;
}

// ONE frame's update under the innovation likelihood. `belief` has just been updated from `pre` (its value before) with `frame`;
// `first_update` ⇒ the move is the class prior's correction of the birth seed, not an innovation (not weighed). When the inlier
// weight w < kRetemper the update is run again from `pre` with the frame's look weights scaled by w (`rerun(tempered)` does that:
// it restores `pre`, logs, updates and returns the energy; `Frame` must have look_weight and lidar_look_weight).
// ⚠ numerical shortcut (cost, not model): the second run is made only when the frame's outlier probability exceeds 1 %.
inline constexpr double kRetemper = 0.99;
struct TemperOut
{
    Innovation in; double w = 1.0; bool retempered = false;
    NoiseStat noise;        // GF2: the untempered run's evidence about λ (noise_scale_statistic)
    double r_noise = 0.0;   // GF2: P(inlier AND did not move) — the share of the frame that speaks about λ (0: not weighed)
};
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
    out.noise = noise_scale_statistic(belief.dbg_Pbar_tt(), belief.covariance(), step);
    out.r_noise = out.w;
    // THREE hypotheses, not two: the engine's own spike-and-slab already asked whether the object MOVED (P(moved | data), its
    // jump evidence at this very update). A frame a real move explains is not an outlier: P(outlier) = P(outlier | stayed)·(1 − P(moved)).
    // Without it a persistent move, whose lag grows frame by frame, would be weighed to zero for ever.
    // GF2: of the three, only "an inlier of an object that stayed" speaks about the noise scale — a moved object's step is the
    // move's, an outlier's is another object's: r_noise = P(inlier | stayed)·(1 − P(moved)).
    if (const double pm = belief.last_jump_p(); std::isfinite(pm))
    {
        const double stay = 1.0 - std::clamp(pm, 0.0, 1.0);
        out.r_noise = out.w * stay;
        out.w = 1.0 - (1.0 - out.w) * stay;
    }
    // GF2: when the engine scored the three explanations on its data factor (the outlier branch on), its P(stayed, inlier | data)
    // is the noise scale's responsibility — one basis with the move posterior. GF1's step-based weight above still tempers.
    if constexpr (requires { belief.last_stay_inlier_p(); })
        if (const double ps = belief.last_stay_inlier_p(); std::isfinite(ps)) out.r_noise = std::clamp(ps, 0.0, 1.0);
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
