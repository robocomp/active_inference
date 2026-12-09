/*
 * common/ai_belief/volatility.h — inferred process noise from a class PERMANENCE prior (header-only, pure).
 *
 * The HISTORY stage of CONCEPT_AGENT_LIFECYCLE.md §4.1 / MODEL_HISTORY.md §3: no constant Q. Each instance carries a per-DOF
 * log-volatility ω, Q = e^ω per predict period, inferred online around the class hyperprior q₀. It is the spike-and-slab model
 * the countable classes run in PersistentEngine::learn_volatility (common/ai_belief/persistent_engine.h on the engine-v2 line,
 * commit 1efa8bf7 "Q from a class permanence prior", ET1's time-based interval), extracted here as free functions so a belief
 * that is NOT a PersistentEngine model (door_concept's DoorBelief, on the recursive-Laplace engine) runs the same model:
 *
 *   A passive object of the class is MOVED now and then — a Poisson process of rate r (the manifest's [prior.permanence]
 *   move_rate_per_day / 86400 per second) — by a step v ~ N(0, M), M = diag(jump_var) per θ component. Over one predict period
 *   T₀: jump_prob = 1 − exp(−r·T₀), and q₀ = r·T₀·M (the compound-Poisson variance per period). An update interval of k periods
 *   has P(moved) = 1 − (1 − jump_prob)^k = 1 − exp(−r·k·T₀).
 *   Each measured update weighs "moved in this interval" against "stayed" by the data's evidence under both (jump_evidence, in
 *   information form on the update's data factor (Λ, η) about the predicted mean): p = P(moved | data), and per component
 *   E[w²] = p·E[v² | moved, data] / k per period. Running mean over TIME, conjugate in the per-period variance, with the class q₀
 *   as a prior worth n₀ = 1/σ_ω² pseudo-periods and memory λ per period:
 *       n ← λᵏ n + k,   S ← λᵏ S + k·E[w²],   Q = (n₀ q₀ + S)/(n₀ + n),   ω = log Q.
 *   Q is a weighted mean of q₀ and non-negative statistics: positive with no clamp, never absorbing at 0, and a static object
 *   pulls it toward [n₀/(n₀ + n∞) q₀, q₀] (n∞ = 1/(1 − λ)) — precision both ACCUMULATES while observed (no (q/i)^¼ floor) and
 *   is RETAINED while unobserved for a time that grows with the evidence, the two things a constant Q holds fixed.
 *
 * ⚠ σ_ω = 2 and λ = 0.995 per period are the engine's values, carried unchanged (persistent_engine.h VolatilityConfig: "0.995 was
 *   a hand choice (~200 updates), never measured"). Not re-fitted here.
 * jump_evidence is persistent_engine.h detail::jump_evidence verbatim (round 7 A2's information form: 𝟙 + ΛP has eigenvalues ≥ 1
 * for PSD Λ, P, so nothing singular is inverted). When engine-v2 lands on this line, persistent_engine.h should call this header
 * instead of carrying its own copy.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <Eigen/Dense>

namespace rc::ai::volatility
{

// The evidence that the object moved in the interval, given the update's data as a Gaussian factor exp(−½xᵀΛx + ηᵀx) on
// x = θ − θ̄ (θ̄ the predicted mean). "Stayed": x ~ N(0, P̄); "moved": x ~ N(0, P̄ + E M Eᵀ). log Z(P) = ½ηᵀP(𝟙+ΛP)⁻¹η − ½ log det(𝟙+ΛP).
template <int N>
struct JumpEvidence
{
    double log_bf = 0.0, p = 0.0;
    Eigen::Matrix<double, N, 1> v_mean = Eigen::Matrix<double, N, 1>::Zero();
    Eigen::Matrix<double, N, N> v_cov = Eigen::Matrix<double, N, N>::Zero();
};
template <int N, int NX>
inline JumpEvidence<N> jump_evidence(const Eigen::Matrix<double, NX, NX>& Lambda, const Eigen::Matrix<double, NX, 1>& eta,
                                     const Eigen::Matrix<double, NX, NX>& P_bar, const Eigen::Matrix<double, N, 1>& m_var, double pi)
{
    using MatX = Eigen::Matrix<double, NX, NX>;
    using VecX = Eigen::Matrix<double, NX, 1>;
    JumpEvidence<N> out;
    const MatX L = 0.5 * (Lambda + Lambda.transpose());
    const auto logZ = [&](const MatX& P, Eigen::PartialPivLU<MatX>& lu)
    {
        lu.compute(MatX::Identity() + L * P);
        double logdet = 0.0;
        for (int i = 0; i < NX; ++i) logdet += std::log(std::abs(lu.matrixLU()(i, i)));
        const VecX y = lu.solve(eta);                                   // (𝟙 + ΛP)⁻¹ η
        return 0.5 * eta.dot(P * y) - 0.5 * logdet;
    };
    MatX Pm = P_bar;
    for (int i = 0; i < N; ++i) Pm(i, i) += m_var(i);
    Eigen::PartialPivLU<MatX> lu_s, lu_m;
    const double ls = logZ(P_bar, lu_s), lm = logZ(Pm, lu_m);
    out.log_bf = lm - ls;
    const double lo = std::log(pi) + out.log_bf, lst = std::log1p(-pi), mx = std::max(lo, lst);
    out.p = std::exp(lo - mx) / (std::exp(lo - mx) + std::exp(lst - mx));
    const VecX ym = lu_m.solve(eta);
    out.v_mean = m_var.cwiseProduct(ym.template head<N>());
    const MatX YL = lu_m.solve(L);                                     // (𝟙 + ΛP̄_m)⁻¹ Λ
    const Eigen::Matrix<double, N, N> Mm = m_var.asDiagonal();
    out.v_cov = Mm - Mm * YL.template topLeftCorner<N, N>() * Mm;
    return out;
}

// The class hyperprior, per predict period T₀ (the manifest's [prior.permanence] through the belief's own jump variances).
template <int N>
struct Hyperprior
{
    Eigen::Matrix<double, N, 1> jump_var = Eigen::Matrix<double, N, 1>::Zero();   // M: a move's step variance per θ component
    double rate_per_period = 0.0;    // r·T₀: expected moves per period
    double sigma_omega = 2.0;        // hyperprior width; strength n₀ = 1/σ_ω² pseudo-periods (engine value)
    double memory = 0.995;           // λ per period (engine value, ⚠ unmeasured)

    static Hyperprior from_rate(const Eigen::Matrix<double, N, 1>& M, double move_rate_per_day, double period_s)
    {
        Hyperprior h;
        h.jump_var = M;
        h.rate_per_period = std::max(0.0, move_rate_per_day) * std::max(0.0, period_s) / 86400.0;
        return h;
    }
    double jump_prob() const { return -std::expm1(-rate_per_period); }               // 1 − exp(−r·T₀)
    Eigen::Matrix<double, N, 1> q0() const { return rate_per_period * jump_var; }   // r·T₀·M
};

// The instance's volatility state. Before the first update it learns from, Q = q₀.
template <int N>
struct State
{
    Eigen::Matrix<double, N, 1> omega = Eigen::Matrix<double, N, 1>::Zero(), S = Eigen::Matrix<double, N, 1>::Zero();
    double n = 0.0;
    bool   init = false;
    double last_log_bf = std::numeric_limits<double>::quiet_NaN(), last_p = std::numeric_limits<double>::quiet_NaN();

    Eigen::Matrix<double, N, 1> q(const Hyperprior<N>& h) const { return init ? Eigen::Matrix<double, N, 1>(omega.array().exp()) : h.q0(); }
    Eigen::Matrix<double, N, 1> log_q(const Hyperprior<N>& h) const { return init ? omega : Eigen::Matrix<double, N, 1>(h.q0().array().log()); }
};

// ─── The move EVIDENCE accumulates over the updates since the move: a changepoint window (DU1) ─────────────────────────
// The engine's statistic (PersistentEngine::learn_volatility) weighs ONE update's data against "moved in its interval". A
// door's frame says where the leaf plane is only to the frame's common mode (σ ≈ 4 cm), so a real move smaller than ~7 of
// those σ is never decisive in one frame against a prior of e⁻²⁴ per period — and a belief tracked for minutes then follows
// the new truth only by 1/n averaging: the lock again, in slow motion (test_door_volatility (c)). The same spike-and-slab,
// asked of every candidate start j in the recent window, uses ALL the data since j: under "moved in interval j", θ at j is
// N(θ̄_j, P̄_j + M) and the factors of updates j…t (Σ Λ, Σ h, absolute form) are its data; under "stayed", N(θ̄_j, P̄_j). Their
// Bayes factor grows with every frame that agrees with the move (Bayesian online changepoint detection, Adams & MacKay 2007,
// with at most one move in the window). The belief is the moment-matched mixture of "stayed" (the filter's own posterior) and
// each "moved at j" posterior, weighted by their posteriors — continuous, no decision level: with a vanishing P(moved) it is
// the filter's posterior to the bit. The volatility's EM statistic holds E[w_j²] = P(moved at j)·E[v² | moved at j, data] per
// interval j, REVISED (not re-added) as the data since j accrue — a move is counted once; exactly the engine's statistic when
// the window holds one update.
// ⚑ The window spans the volatility's own memory 1/(1 − λ) PERIODS (200 × T₀ = 20 s at λ = 0.995, T₀ = 0.1 s): evidence older
//   than what the EM statistic remembers is not weighed. A separate count cap (kMaxWindowEntries) is a pure compute bound.
// ⚑ A ZERO-INTERVAL measurement (deviation from the engine, which never sees one): it opens no candidate (no move fits in no
//   time, π = 0) and its data are ADDED to the newest interval's factor — exactly as if the cycle had fused both measurements
//   in one update. It still revises the credit of the earlier intervals (it is evidence about them); it never adds to n
//   (k = 0 periods elapse), so the EM's time base is the engine's.
// ⚑ NOT IN THE SHARED ENGINE (owner ruling 2026-12-08): the window + GPB1 mixture is DOOR-ONLY for now; merge into
//   persistent_engine.h later, together with the duplicated jump_evidence / learn statistic below.
inline constexpr std::size_t kMaxWindowEntries = 400;   // ⚑ compute bound (2× the memory at one update per period)

template <int N>
struct Window
{
    using VecN = Eigen::Matrix<double, N, 1>;
    using MatN = Eigen::Matrix<double, N, N>;
    struct Entry
    {
        VecN theta_pred; MatN P_pred; MatN Lambda; VecN h;
        double pi0 = 0.0;                     // the class prior of a move in this interval
        double pi = 0.0;                      // what is left of it for the belief's mixture once a move here was merged
        double age = 0.0;                     // periods since this interval
        VecN credit = VecN::Zero();           // what the EM statistic S holds for a move in this interval (decayed as S is)
    };
    std::vector<Entry> entries;   // oldest first
};

template <int N>
struct UpdateResult
{
    Eigen::Matrix<double, N, 1> mean;
    Eigen::Matrix<double, N, N> cov;
    double p_moved = 0.0;         // P(a move in the window | data), after this update
};

// One measured update (k_steps ≥ 0). (theta_pred, P_bar): what the update predicted from; (theta_post, Sigma_post): the filter's posterior
// ("stayed"); (Lambda, eta): the update's data factor on θ − theta_pred (data_factor); k_steps: its interval in periods.
// Returns the belief to adopt (the mixture's moments) and updates the volatility state and the window.
template <int N>
inline UpdateResult<N> learn(State<N>& st, Window<N>& win, const Hyperprior<N>& h, double k_steps,
                             const Eigen::Matrix<double, N, 1>& theta_pred, const Eigen::Matrix<double, N, N>& P_bar,
                             const Eigen::Matrix<double, N, 1>& theta_post, const Eigen::Matrix<double, N, N>& Sigma_post,
                             const Eigen::Matrix<double, N, N>& Lambda, const Eigen::Matrix<double, N, 1>& eta)
{
    using VecN = Eigen::Matrix<double, N, 1>;
    using MatN = Eigen::Matrix<double, N, N>;
    UpdateResult<N> out{theta_post, Sigma_post, 0.0};
    const VecN q0 = h.q0();
    if (not st.init)
    {
        st.omega = q0.array().log().matrix();
        st.S.setZero();
        st.n = 0.0;
        st.init = true;
    }
    // A ZERO interval (a second measurement at the same instant: the LiDAR's along-wall fuse after the cycle's mask update) opens
    // no new candidate — no move fits in no time, π = 0 — but its data still count for every earlier candidate.
    k_steps = std::max(0.0, std::isfinite(k_steps) ? k_steps : 0.0);
    const double n0 = 1.0 / (h.sigma_omega * h.sigma_omega);
    const double pi_int = -std::expm1(k_steps * std::log1p(-std::min(h.jump_prob(), 1.0)));   // P(a move in this interval)
    const double lam_k = (k_steps == 1.0) ? h.memory : std::pow(h.memory, k_steps);
    for (auto& e : win.entries) { e.age += k_steps; e.credit *= lam_k; }
    if (k_steps > 0.0 or win.entries.empty())
        win.entries.push_back({theta_pred, P_bar, Lambda, eta + Lambda * theta_pred, pi_int, pi_int});
    else
    {   // a zero interval joins the newest interval's data (the factors are in absolute form, so they add): it consumes no slot
        win.entries.back().Lambda += Lambda;
        win.entries.back().h += eta + Lambda * theta_pred;
    }
    // The window holds the intervals of the last 1/(1 − λ) PERIODS — the EM statistic's memory, counted in time, not in updates.
    const double memory_periods = 1.0 / std::max(1e-9, 1.0 - h.memory);
    while (win.entries.size() > 1 and win.entries.front().age > memory_periods) win.entries.erase(win.entries.begin());
    // ⚑ COMPUTE BOUND (not a model level): at most kMaxWindowEntries intervals — the cost is O(K) 4×4 solves per update. Binds
    //   only if updates come faster than one per period (each update then covers < 1 period of the memory).
    while (win.entries.size() > kMaxWindowEntries) win.entries.erase(win.entries.begin());

    // every candidate start, newest first, with the suffix sums of the window's factors
    const std::size_t K = win.entries.size();
    std::vector<double> lbf(K);
    std::vector<VecN> m(K), vm(K);
    std::vector<MatN> C(K), vc(K);
    MatN LW = MatN::Zero();
    VecN hW = VecN::Zero();
    for (std::size_t r = 0; r < K; ++r)
    {
        const std::size_t j = K - 1 - r;
        const auto& e = win.entries[j];
        LW += e.Lambda;
        hW += e.h;
        const VecN etaW = hW - LW * e.theta_pred;
        const auto je = jump_evidence<N, N>(LW, etaW, e.P_pred, h.jump_var, std::clamp(e.pi0, 1e-300, 1.0 - 1e-12));   // π's domain (0, 1)
        lbf[j] = je.log_bf;
        MatN Pm = e.P_pred;
        Pm.diagonal() += h.jump_var;
        C[j] = Pm * (MatN::Identity() + LW * Pm).partialPivLu().solve(MatN::Identity());
        C[j] = 0.5 * (C[j] + C[j].transpose());
        m[j] = e.theta_pred + C[j] * etaW;
        vm[j] = je.v_mean; vc[j] = je.v_cov;
    }
    // posteriors over {stayed, moved at j} under a prior π per interval (at most one move in the window)
    const auto posterior = [&](auto pi_of, std::vector<double>& pj) -> double
    {
        double log_stay = 0.0;
        std::vector<double> lw(K);
        for (std::size_t j = 0; j < K; ++j)
        {
            const double pi = std::clamp(pi_of(win.entries[j]), 1e-300, 1.0 - 1e-12);   // π's domain (0, 1)
            lw[j] = std::log(pi) + lbf[j];
            log_stay += std::log1p(-pi);
        }
        double mx = log_stay;
        for (const double l : lw) mx = std::max(mx, l);
        double Z = std::exp(log_stay - mx);
        for (const double l : lw) Z += std::exp(l - mx);
        pj.resize(K);
        for (std::size_t j = 0; j < K; ++j) pj[j] = std::exp(lw[j] - mx) / Z;
        return std::exp(log_stay - mx) / Z;
    };
    // (1) THE SMOOTHED POSTERIOR (class prior π₀): P(moved at j | all data since j). What the volatility's EM statistic reads.
    std::vector<double> ps;
    const double ps0 = posterior([](const auto& e) { return e.pi0; }, ps);
    out.p_moved = 1.0 - ps0;
    st.last_p = out.p_moved;
    st.last_log_bf = std::log(std::max(out.p_moved, 1e-300)) - std::log(std::max(ps0, 1e-300));
    // (2) THE BELIEF'S MIXTURE (GPB1 collapse): "stayed" = the update's own posterior, which already holds every move merged by an
    //  earlier collapse — so each interval's prior here is what is LEFT of it (π_j ← π_j·P(stayed) after every collapse). A move is
    //  merged into the belief once, in proportion to its posterior; the filter then tracks it with relinearised updates and the
    //  inferred Q, instead of being pulled back every frame to a moved-branch mean built from linearisations at the old place.
    std::vector<double> pj;
    const double p0 = posterior([](const auto& e) { return e.pi; }, pj);
    VecN mean = p0 * theta_post;
    for (std::size_t j = 0; j < K; ++j) mean += pj[j] * m[j];
    MatN cov = p0 * (Sigma_post + (theta_post - mean) * (theta_post - mean).transpose());
    for (std::size_t j = 0; j < K; ++j)
    {
        cov += pj[j] * (C[j] + (m[j] - mean) * (m[j] - mean).transpose());
        win.entries[j].pi *= p0;
    }
    out.mean = mean;
    out.cov = 0.5 * (cov + cov.transpose());

    // The EM statistic over TIME (the engine's, ET1). S holds, for every interval j still in the window, E[w_j² | the data so far]
    // = P(moved at j)·E[v² | moved at j, data] (the smoothed posterior (1)), decayed by λ^(its age) as S itself is — REVISED as
    // the data since j accrue (S += new − old credit), so a move is counted ONCE however many frames go on confirming it. Exactly
    // the engine's statistic when the window holds one update. An interval leaving the window keeps its last credit in S.
    st.n = lam_k * st.n + k_steps;
    st.S *= lam_k;
    for (std::size_t j = 0; j < K; ++j)
    {
        const double dec = std::pow(h.memory, win.entries[j].age);
        VecN c;
        for (int i = 0; i < N; ++i) c(i) = dec * ps[j] * (vm[j](i) * vm[j](i) + vc[j](i, i));
        st.S += c - win.entries[j].credit;
        win.entries[j].credit = c;
    }
    for (int i = 0; i < N; ++i)
    {
        st.S(i) = std::max(0.0, st.S(i));   // roundoff of the credit revisions only (S is a sum of non-negative terms)
        st.omega(i) = std::log((n0 * q0(i) + st.S(i)) / (n0 + st.n));
    }
    return out;
}

// The data factor of one Gaussian update, recovered from its prior (θ̄, P̄) and posterior (θ⁺, Σ⁺): Λ = Σ⁺⁻¹ − P̄⁻¹, and η such
// that the factor combined with N(θ̄, P̄) reproduces the posterior MEAN, η = (P̄⁻¹ + Λ)(θ⁺ − θ̄) (on x = θ − θ̄). For a belief whose
// update does not hand out its information directly. Λ is projected onto the PSD cone and η is taken with the PROJECTED Λ, so the
// pair stays one consistent factor: a Laplace update only adds information (a negative eigenvalue is float roundoff of the
// difference of two inverses), while a probabilistic-data-association update can GROW Σ (its β(1 − β)Kν²Kᵀ term) — that
// direction then carries no precision, only the mean shift it caused. (Taking η = Σ⁺⁻¹(θ⁺ − θ̄) with a projected Λ made the
// moved-branch mean of volatility::learn run off by metres on test_door_slide (c).) Numerical domain guard, not a model level.
template <int N>
inline std::pair<Eigen::Matrix<double, N, N>, Eigen::Matrix<double, N, 1>>
data_factor(const Eigen::Matrix<double, N, 1>& theta_pred, const Eigen::Matrix<double, N, N>& P_bar,
            const Eigen::Matrix<double, N, 1>& theta_post, const Eigen::Matrix<double, N, N>& Sigma_post)
{
    using MatN = Eigen::Matrix<double, N, N>;
    const MatN Lpost = Sigma_post.ldlt().solve(MatN::Identity());
    const MatN Lpred = P_bar.ldlt().solve(MatN::Identity());
    MatN L = Lpost - Lpred;
    L = 0.5 * (L + L.transpose());
    Eigen::SelfAdjointEigenSolver<MatN> es(L);
    const MatN Lp = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose();
    return {Lp, (Lpred + Lp) * (theta_post - theta_pred)};
}

}  // namespace rc::ai::volatility
