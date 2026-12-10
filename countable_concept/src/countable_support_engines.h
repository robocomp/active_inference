#pragma once
// OF1 per-support engines (spec docs/superpowers/specs/2026-12-10-of1-per-support-engines.md; owner choice 12-10, replacing the
// prior swap PS1). PURE: no graph. The agent (CountableFitter) and the tests drive the same functions.
//
// A resting body (a cup) does not know which surface it stands on: k ∈ {floor, unmodelled surface, each support node}, the stager's
// candidate set (countable_support_stager.h). Given k it is the OF1 body: base b ~ N(μ_k, σ_k²), own height h = H − b with the
// class's own-height prior, contact point uniform on k's top. So p(y_1:t, k) = π_k · p(c | k) · p(y_1:t | k), and
//
//     r_k ∝ π̂_k · p(c | k) · Π_t p(y_t | y_<t, k).
//
// ONE persistent posterior per hypothesis (`Hypothesis::belief`), its span base = k's own top, never a mixture of tops. Its H prior
// (μ_k + h̄, σ_h² + σ_k²) and the short-height hinge enter ONCE, at its own first update, by the engine's existing once-only
// mechanism, and are never swapped. Every hypothesis sees the same frames. The per-update evidence is the engine's Laplace
// evidence (PersistentEngine::last_log_evidence); p(c | k) is the stager's contact term (log_footprint_lik) at k's own xy
// posterior, a PRIOR on the contact point, so it is evaluated fresh at each readout and never summed over time.
// The published belief is the mixture's moments on a copy of the most responsible engine (publish).
//
// The bank is the candidate set: a hypothesis is born when its candidate appears and dropped when its candidate leaves the set
// (the support no longer exists). Nothing prunes on evidence: the accumulated log evidence is kept in double LOG space, where it
// cannot underflow, and the cost is bounded by the candidate count (floor + unmodelled + the support nodes in the room). A
// hypothesis whose evidence is negligible simply carries r_k ≈ 0 in the readout.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <tuple>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include "countable_belief.h"
#include "countable_support_mixture.h"
#include "countable_vertical_span.h"

namespace rc::countable::support
{
struct Hypothesis
{
    std::uint64_t key = 0;          // key_of(candidate)
    rc::CountableBelief belief;     // this hypothesis's persistent posterior (base = k's top)
    double log_evidence = 0.0;      // Σ over its measured updates of log p(y_t | y_<t, k), the base's part excepted (below)
    bool rejected = false;          // its last update was refused by the step bound (state restored + predicted)
    BaseQuad base;                  // the camera points' energy as a quadratic in the COMMON-MODE base β (rc::BaseQuad)
};

// The hypothesis's whole log evidence: its per-update part + the base entered once, marginalised under k's CURRENT top
// (the belief's staged base, N(μ_k, σ_k² + σ_c²)). A hypothesis that never scored a base (a floor-anchored body) has base = {} ⇒ 0.
inline double total_log_evidence(const Hypothesis& h)
{
    const auto& P = h.belief.params();
    return h.log_evidence + h.base.log_marginal(double(P.support_base_m), double(P.bottom_face_var()));
}

// A hypothesis's belief, scoring its base for the evidence.
inline rc::CountableBelief scoring(rc::CountableBelief b) { b.set_score_base(true); return b; }

struct Bank
{
    std::vector<Hypothesis> hyps;
    bool empty() const { return hyps.empty(); }
    Hypothesis* find(std::uint64_t key)
    {
        const auto it = std::ranges::find(hyps, key, &Hypothesis::key);
        return it == hyps.end() ? nullptr : &*it;
    }
};

inline const Candidate* candidate_of(std::span<const Candidate> cands, std::uint64_t key)
{
    const auto it = std::ranges::find_if(cands, [&](const Candidate& k) { return key_of(k) == key; });
    return it == cands.end() ? nullptr : &*it;
}

// Hypothesis k's span: the instance's (kind, extent, rests flag) on k's own top.
inline VerticalSpan hypothesis_span(VerticalSpan proto, const Candidate& k)
{
    proto.base_m = k.top_mean;
    proto.base_var = k.top_var;
    return proto;
}

// The bank at an instance's birth: one hypothesis per candidate, each built by make(span) → rc::CountableBelief (the fitter's
// lazy-init recipe on that span: its seed, its seed_height under ITS H prior, the birth covariances).
template <class Make>
void birth(Bank& bank, std::span<const Candidate> cands, const VerticalSpan& proto, Make&& make)
{
    bank.hyps.clear();
    for (const auto& k : cands) bank.hyps.push_back({key_of(k), scoring(make(hypothesis_span(proto, k))), 0.0, false, {}});
}

// A recalled posterior (a remembered (state, Σ), first update done): every hypothesis starts from it. Its prior has entered (the
// posterior holds it), so no hypothesis enters a class prior again; the hypotheses differ only in their base, and r is decided by
// the data and the contact term from here on.
inline void birth_from_posterior(Bank& bank, std::span<const Candidate> cands, const rc::CountableBelief& posterior)
{
    bank.hyps.clear();
    for (const auto& k : cands)
    {
        Hypothesis h{key_of(k), scoring(posterior), 0.0, false, {}};
        h.belief.clear_published_mixture();   // its own engine from here on, never a published mixture's moments
        h.belief.set_support_base(k.top_mean, k.top_var);
        bank.hyps.push_back(std::move(h));
    }
}

// Sync with this update's candidates: drop the hypotheses whose candidate left the set; birth one for each new candidate (make, as
// at birth). A late-born hypothesis cannot be shown the past frames, so its log evidence starts at the prior-weighted mixture
// evidence of the hypotheses that saw them, log Σ_j π̂'_j e^{L_j} ("the past data are as probable under k as under the model so far"
// — STATED APPROXIMATION: its first update is a prior predictive over the shared parameters the others have already paid for, so it
// enters slightly handicapped; spec "Birth and pruning", parked). Returns true when the set changed.
template <class Make>
bool sync(Bank& bank, std::span<const Candidate> cands, const VerticalSpan& proto, Make&& make)
{
    const auto erased = std::erase_if(bank.hyps, [&](const Hypothesis& h) { return candidate_of(cands, h.key) == nullptr; });
    std::vector<const Candidate*> fresh;
    for (const auto& k : cands)
        if (bank.find(key_of(k)) == nullptr) fresh.push_back(&k);
    if (fresh.empty()) return erased > 0;
    double L0 = 0.0;
    if (not bank.hyps.empty())
    {
        double lmax = -std::numeric_limits<double>::infinity(), psum = 0.0;
        for (const auto& h : bank.hyps) lmax = std::max(lmax, total_log_evidence(h));
        double z = 0.0;
        for (const auto& h : bank.hyps)
        {
            const double p = std::max(0.0, double(candidate_of(cands, h.key)->prior));   // a negative prior is not a probability
            psum += p;
            z += p * std::exp(total_log_evidence(h) - lmax);
        }
        // all-zero priors over the survivors read as uniform (numerical guard, as normalised_prior)
        L0 = psum > 0.0 and z > 0.0 ? lmax + std::log(z / psum) : lmax;
    }
    for (const Candidate* k : fresh) bank.hyps.push_back({key_of(*k), scoring(make(hypothesis_span(proto, *k))), L0, false, {}});
    return true;
}

// Each hypothesis's base ← its candidate's CURRENT top (a support that republishes its top moves the base the SDF, the band and
// the bottom face read; the H prior that already entered is not re-entered: it is the prior, not a measurement).
inline void stage(Bank& bank, std::span<const Candidate> cands)
{
    for (auto& h : bank.hyps)
        if (const Candidate* k = candidate_of(cands, h.key)) h.belief.set_support_base(k->top_mean, k->top_var);
}

// One update's evidence, ev[i] for bank.hyps[i]. ⚠ NUMERICAL GUARD (flagged): a non-finite value (a NaN energy, an engine that
// could not score the frame) is replaced by the WORST finite value of this update — the frame counts against that hypothesis as
// much as against the model that explained it worst; with no finite value the update adds nothing to anyone. It never decides
// between models that could both score the frame.
inline void add_evidence(Bank& bank, std::span<const double> ev)
{
    double worst = std::numeric_limits<double>::infinity();
    for (const double e : ev) if (std::isfinite(e)) worst = std::min(worst, e);
    if (not std::isfinite(worst)) return;
    for (std::size_t i = 0; i < bank.hyps.size() and i < ev.size(); ++i)
        bank.hyps[i].log_evidence += std::isfinite(ev[i]) ? ev[i] : worst;
}

struct Readout
{
    State r;                     // (key, r_k) per hypothesis, the bank's order
    std::vector<double> rd;      // the same in double
    std::size_t map = 0;         // index of the most responsible hypothesis
};

// r_k ∝ π̂_k · p(c_k | k) · e^{L_k}, π̂ the priors normalised over the current candidates, c_k hypothesis k's xy posterior (mean and
// covariance), in log space. A hypothesis whose log weight is NaN (a NaN xy posterior) gets weight 0 (numerical guard); if no weight
// is finite the priors are returned (as support::detail::posterior).
inline Readout responsibilities(const Bank& bank, std::span<const Candidate> cands, double room_area_m2)
{
    Readout out;
    const std::size_t n = bank.hyps.size();
    if (n == 0) return out;
    const auto pi_all = detail::normalised_prior(cands);
    std::vector<double> lw(n, -std::numeric_limits<double>::infinity()), pi(n, 0.0);
    double lmax = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto& h = bank.hyps[i];
        const auto it = std::ranges::find_if(cands, [&](const Candidate& k) { return key_of(k) == h.key; });
        if (it == cands.end()) continue;                       // not a candidate any more (sync drops it): weight 0
        pi[i] = pi_all[std::size_t(it - cands.begin())];
        const auto& s = h.belief.state();
        const double l = std::log(pi[i]) + log_footprint_lik(*it, Eigen::Vector2f(s.cx, s.cy),
                                                             h.belief.covariance().topLeftCorner<2, 2>(), room_area_m2) + total_log_evidence(h);
        if (not std::isnan(l)) lw[i] = l;
        lmax = std::max(lmax, lw[i]);
    }
    out.rd.assign(n, 0.0);
    if (std::isfinite(lmax))
    {
        double z = 0.0;
        for (std::size_t i = 0; i < n; ++i) z += std::exp(lw[i] - lmax);
        for (std::size_t i = 0; i < n; ++i) out.rd[i] = std::exp(lw[i] - lmax) / z;
    }
    else
    {
        double z = 0.0;
        for (const double p : pi) z += p;
        for (std::size_t i = 0; i < n; ++i) out.rd[i] = z > 0.0 ? pi[i] / z : 1.0 / double(n);
    }
    out.r.r.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.r.r.emplace_back(bank.hyps[i].key, float(out.rd[i]));
    out.map = std::size_t(std::ranges::max_element(out.rd) - out.rd.begin());
    return out;
}

// The PUBLISHED belief: a copy of the most responsible hypothesis's engine (engine-side queries read one real posterior) carrying the
// mixture's moments — θ̄ = Σ r_k θ_k (each yaw taken on the MAP hypothesis's branch), Σ = Σ r_k (Σ_k + d_k d_kᵀ), and the base
// moment-matched over the hypotheses' bases, b̄ = Σ r_k μ_k, σ_b² = Σ r_k (σ_k² + (μ_k − b̄)²). For r_map = 1 (every other r exactly 0)
// it is that hypothesis's posterior, bit for bit (a zero-weight term is skipped, not multiplied by 0).
inline void publish(const Bank& bank, const Readout& ro, rc::CountableBelief& out)
{
    if (bank.empty()) return;
    const auto& m = bank.hyps[ro.map].belief;
    out = m;
    out.clear_published_mixture();   // a hypothesis's own engine (half_logdet_posterior reads it) until the moments below are set
    std::size_t live = 0;
    for (const double r : ro.rd) live += r > 0.0;
    if (live <= 1) return;
    const Eigen::Matrix<double, 6, 1> ym = m.state().vec().cast<double>();
    const auto on_branch = [&](const rc::CountableBelief& b)
    {
        Eigen::Matrix<double, 6, 1> v = b.state().vec().cast<double>();
        v(5) = ym(5) + std::remainder(v(5) - ym(5), 2.0 * std::numbers::pi);
        return v;
    };
    Eigen::Matrix<double, 6, 1> mean = Eigen::Matrix<double, 6, 1>::Zero();
    double bmean = 0.0;
    for (std::size_t i = 0; i < bank.hyps.size(); ++i)
        if (ro.rd[i] > 0.0)
        {
            mean += ro.rd[i] * on_branch(bank.hyps[i].belief);
            bmean += ro.rd[i] * double(bank.hyps[i].belief.params().support_base_m);
        }
    Eigen::Matrix<double, 6, 6> S = Eigen::Matrix<double, 6, 6>::Zero();
    double bvar = 0.0;
    for (std::size_t i = 0; i < bank.hyps.size(); ++i)
        if (ro.rd[i] > 0.0)
        {
            const auto& b = bank.hyps[i].belief;
            const Eigen::Matrix<double, 6, 1> d = on_branch(b) - mean;
            S += ro.rd[i] * (b.covariance().cast<double>() + d * d.transpose());
            const double db = double(b.params().support_base_m) - bmean;
            bvar += ro.rd[i] * (double(b.params().support_base_var) + db * db);
        }
    out.set_published_moments(rc::CountableBeliefState::from_vec(mean.cast<float>()), S.cast<float>());
    out.set_support_base(float(bmean), float(bvar));
}

// A fresh engine on span: the class recipe seeded from a frame's own points (the cloud's centre and robust p97 top, the class
// footprint, `like`'s yaw), then seed_height under THAT span's H prior — what a newly placed object on that support would be born as.
inline rc::CountableBelief fresh_from_points(rc::CountableBeliefParams q, const rc::countable::VerticalSpan& span,
                                             const std::vector<Eigen::Vector3f>& pts, const rc::CountableBeliefState& like, float sigma_top)
{
    q.set_span(span);
    rc::CountableBeliefState s = like;
    if (not pts.empty())
    {
        Eigen::Vector3f m = Eigen::Vector3f::Zero();
        std::vector<float> zs;
        zs.reserve(pts.size());
        for (const auto& p : pts) { m += p; zs.push_back(p.z()); }
        m /= float(pts.size());
        std::ranges::sort(zs);
        s.cx = m.x(); s.cy = m.y(); s.H = zs[std::size_t(0.97 * double(zs.size() - 1))];
        s.w = q.prior_footprint_m; s.h = q.depth_mean();
    }
    rc::CountableBelief b(s, q);
    if (q.persistent and not pts.empty()) { s.H = b.seed_height(pts, sigma_top); b = rc::CountableBelief(s, q); }
    return b;
}

// THE SUPPORT IS NOT FIXED FOR LIFE: the class's permanence hazard (the manifest's [prior.permanence] move_rate_per_day, the same
// rate the engine's volatility hyperprior reads). Over the elapsed interval dt the object is moved with probability
// ρ = 1 − exp(−rate · dt / 86400), dt = the predict periods the engine spans (q_scale_of · predict_period_s, as its predict). A move
// re-draws the support from its prior: the transition is T(i → j) = (1 − ρ) δ_ij + ρ π̂_j. ρ = 0 (rate 0): no transition at all.
inline double move_probability(const rc::CountableBeliefParams& P, float dt_s)
{
    const double periods = (dt_s >= 0.0f and P.predict_period_s > 0.0f) ? double(dt_s) / double(P.predict_period_s) : 1.0;
    const double dt = periods * double(P.predict_period_s);
    return -std::expm1(-double(P.move_rate_per_day) * dt / 86400.0);
}

// One MEASURED update of the bank (the agent's update_guarded and the tests share it). Every base is staged on its candidate, then
// each hypothesis j is the forward (HMM) recursion over the support with the transition above, its state kept on the more probable
// of its two branches (a GPB1 collapse: the branch weights are both kept, summed, in its evidence; only the state is the argmax):
//   STAYED   (1 − ρ) α_j · p(y_t | y_<t, j)          — the incumbent engine, `guarded(h)` on it;
//   ARRIVED  ρ π̂_j Σ_i α_i · p(y_t | fresh_j)          — the object was (re)placed on j: a FRESH engine on j's top, `fresh(span)`
//                                                       (the class recipe seeded from this frame), whose first update enters the
//                                                       class prior: its evidence is the prior predictive of a newly placed object.
// α_i = π̂_i · e^{total_log_evidence(i)} before this frame. `guarded(h)` runs the fitter's step-bounded update on h.belief and returns
// {accepted, this update's log evidence and base quadratic, read BEFORE any restore}. With ρ = 0 the fresh branch is never built
// (it has weight 0): the bank is the static one, bit for bit in every state.
struct GuardedResult { bool accepted = true; double log_evidence = 0.0; float energy = 0.0f; BaseQuad base; };
template <class Guarded, class Fresh>
Readout update(Bank& bank, std::span<const Candidate> cands, double room_area_m2, double rho, Guarded&& guarded, Fresh&& fresh,
               rc::CountableBelief& published)
{
    stage(bank, cands);
    const std::size_t n = bank.hyps.size();
    const auto pi_all = detail::normalised_prior(cands);
    std::vector<double> lpi(n, -std::numeric_limits<double>::infinity()), la(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto it = std::ranges::find_if(cands, [&](const Candidate& k) { return key_of(k) == bank.hyps[i].key; });
        if (it != cands.end()) lpi[i] = std::log(pi_all[std::size_t(it - cands.begin())]);
        la[i] = lpi[i] + total_log_evidence(bank.hyps[i]);
    }
    const auto lse = [](std::span<const double> v)
    {
        double mx = -std::numeric_limits<double>::infinity();
        for (const double x : v) mx = std::max(mx, x);
        if (not std::isfinite(mx)) return mx;
        double z = 0.0;
        for (const double x : v) z += std::exp(x - mx);
        return mx + std::log(z);
    };
    const double la_all = lse(la);
    std::vector<double> ev(n, 0.0);
    std::vector<std::optional<Hypothesis>> arrived(n);
    std::vector<double> l_arr(n, -std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < n; ++i)
    {
        Hypothesis& h = bank.hyps[i];
        const GuardedResult g = guarded(h);
        h.rejected = not g.accepted;
        ev[i] = g.log_evidence;
        if (std::isfinite(g.base.A) and std::isfinite(g.base.B) and std::isfinite(g.base.C)) h.base += g.base;   // numerical guard
        if (rho > 0.0 and std::isfinite(lpi[i]))
        {
            const Candidate* k = candidate_of(cands, h.key);
            Hypothesis t{h.key, scoring(fresh(hypothesis_span(h.belief.params().span(), *k))), 0.0, false, {}};
            const GuardedResult gt = guarded(t);
            t.rejected = not gt.accepted;
            t.base = gt.base;
            const double base_t = t.base.log_marginal(double(t.belief.params().support_base_m), double(t.belief.params().bottom_face_var()));
            if (std::isfinite(gt.log_evidence) and std::isfinite(base_t))
            {
                l_arr[i] = std::log(rho) + lpi[i] + la_all + gt.log_evidence + base_t;
                arrived[i] = std::move(t);
            }
        }
    }
    add_evidence(bank, ev);   // the STAYED branch's evidence (with the non-finite guard), then the transition below
    if (rho > 0.0)
        for (std::size_t i = 0; i < n; ++i)
        {
            Hypothesis& h = bank.hyps[i];
            if (not std::isfinite(lpi[i])) continue;
            // log α_j' = log[(1 − ρ) α_j p_stay + ρ π̂_j Σ α_i p_arr]: the stayed branch's log weight is the hypothesis's own total now
            const double l_stay = std::log1p(-rho) + lpi[i] + total_log_evidence(h);
            const double both[2] = {l_stay, l_arr[i]};
            const double l_new = lse(both);
            if (arrived[i] and l_arr[i] > l_stay) h = std::move(*arrived[i]);   // the state on the more probable branch
            const auto& P = h.belief.params();
            h.log_evidence = l_new - lpi[i] - h.base.log_marginal(double(P.support_base_m), double(P.bottom_face_var()));
        }
    Readout ro = responsibilities(bank, cands, room_area_m2);
    publish(bank, ro, published);
    return ro;
}

// GF1 ∘ OF1 (int10 merge): the published per-update VARIATIONAL free energy of a resting body, in nats. The model is the mixture over
// the support k, so its free energy at the posterior the agent holds is the discrete latent's term plus each hypothesis's own (GF1)
// Laplace free energy, weighed by the responsibilities it published:
//     F = Σ_k r_k F_k + KL(r ‖ r⁻),   F_k = data_k + prior_k + complexity_k (PersistentEngine::last_free_energy of hypothesis k),
// r the readout after this update, r⁻ the readout this frame was predicted under (before it). The KL is the support's complexity, so
// it is reported in `complexity`. For r_k = 1 (every other exactly 0) it is that hypothesis's own free energy. A hypothesis that
// carries weight but measured nothing (a non-finite FE, or its update refused) makes the cycle UNMEASURED (nullopt), as on the one
// belief (GF1: no number, never 0). (Tight, i.e. = −log Σ r⁻_k e^{−F_k}, only when r ∝ r⁻e^{−F}; r also carries the contact term
// and the base's common-mode marginal, so this is the bound evaluated at the agent's own q, which is what GF1 publishes.)
inline std::optional<rc::ai::engine::FreeEnergy> mixture_free_energy(const Bank& bank, const Readout& r_prev, const Readout& r)
{
    rc::ai::engine::FreeEnergy out{0.0, 0.0, 0.0};
    if (bank.empty() or r.rd.size() != bank.hyps.size() or r_prev.rd.size() != bank.hyps.size()) return std::nullopt;
    for (std::size_t i = 0; i < bank.hyps.size(); ++i)
    {
        const double q = r.rd[i];
        if (not (q > 0.0)) continue;
        const auto& h = bank.hyps[i];
        const rc::ai::engine::FreeEnergy f = h.belief.last_free_energy();
        if (h.rejected or not f.finite()) return std::nullopt;
        out.data += q * f.data;
        out.prior += q * f.prior;
        out.complexity += q * f.complexity;
        const double qp = r_prev.rd[i];
        out.complexity += qp > 0.0 ? q * std::log(q / qp) : std::numeric_limits<double>::infinity();
    }
    if (not out.finite()) return std::nullopt;
    return out;
}

// Anything else that changes a belief between updates (a predict, an age inflation, the staged room interior, a front cue): applied
// to every hypothesis, then the readout and the published belief rebuilt (the contact term reads the changed xy posteriors).
template <class F>
Readout apply(Bank& bank, std::span<const Candidate> cands, double room_area_m2, F&& f, rc::CountableBelief& published)
{
    for (auto& h : bank.hyps) f(h.belief);
    Readout ro = responsibilities(bank, cands, room_area_m2);
    publish(bank, ro, published);
    return ro;
}
}  // namespace rc::countable::support
