// reachability_belief.h — F1 (2026-10-21 doorway-release spec): "Unreachable" is an ACCUMULATED belief about a PLACE, not
// the verdict of one tick. Eigen + std only (no Qt/DSR); the Navigator owns one per goal (navigator.h) and decides what each
// tick observed, so the controller and the sim2d harness run the same code. This class holds the places, the evidence algebra
// and the decision.
//
// ★ WHY: a Stuck is a statement about ONE decision from ONE (often moving) state. rtD1b: 4 of 4 doorway Stucks were followed on
//   the very next tick by Drive with ~70 eligible motions, and each one handed the crossing back. The task layer needs a
//   statement about the PLACE: "from here no motion escapes".
//
// HYPOTHESES (per place): U = "no motion from here escapes" (none both stays within the policy's risk levels and shortens the
//   goal's remaining time); R = "some do". L = log P(U)/P(R) at the robot's place.
//
// THE GOAL'S REMAINING TIME (fix round 1, C1) is the one progress measure: T = route / v_max + |dyaw| / w_max — the field's
//   route metres at v_max, plus, for a goal that asks for a heading (Heading; Place with a yaw), the turn still owed at w_max.
//   A heading goal's or a final turn's progress is time like any descent (round 0 measured descent only, so every turn was
//   "no progress" and a Heading goal — route ~0 — was handed back on its first tick).
//
// EVIDENCE
//   · A CLAIM: every Drive commits to a plan. When that plan ENDS — completed, completed early, or replaced because its
//     remaining sweep turned risky — the realized shortening of T from the claim's place, r, is compared with what the plan
//     predicted for the time that actually elapsed, D(el) (the plan rolled out to el exactly as decide() predicts its holds:
//     latency coast, phase 1 from the claim's velocity, phase 2 entered while moving). sigma = the ProgressMonitor's own
//     resolution (field resolution over the displacement (+) pose drift over el, / v_max; (+) the relative heading sigma /
//     w_max for a goal that asks for a heading):
//       under R  r ~ N(D, sigma^2)          (it delivered what it predicted)
//       under U  r ~ N(min(D, 0), sigma^2)  (it cannot advance past the place — bounded by the obstruction, taken AT the place;
//                                            a predicted retreat is equally possible under both and says nothing)
//       evidence = ((r - D)^2 - (r - mu_U)^2) / (2 sigma^2) near either prediction, 0 far from both (claim(): the base's own model
//       can be wrong) — continuous, no clamp. A plan replaced 0.1 s in predicted ~nothing
//       and says ~nothing; a back-up-and-realign plan (D ~ 0) says ~nothing (I3); one that stopped short says much.
//       Dropped: an interruption, a Blind tick, a trap that rebuilt the route, a new goal.
//   · A COUNT — every decision is also a statement about its OPTIONS: "none of my n effective options escapes" has
//       P(0 of n | U) = 1, P(0 of n | R) = integral_0^1 (1 - theta)^n dtheta = 1/(n+1)  =>  +log(n+1),
//     n = Decision::n_effective (distinct end poses at the place resolution). It is GRADED by the probability that no option
//     really shortens T: from the best shortening any ELIGIBLE option offers over the policy's own two steps (a candidate,
//     then a coarse continuation), along the sweeps (Decision::best_shortening_s), D_best, and two hypotheses of equal prior —
//     NONE: D_best ~ N(0, sigma^2); SOME: the true shortening is uniform on (0, T] (no escape shortens more than what remains),
//     p(D_best) = [Phi((T - D_best)/sigma) - Phi(-D_best/sigma)] / T — so P(none | D_best) needs no new scale. No eligible
//     option at all: 1 (a full count). Weighted by the EXPOSURE w = exp(-coast / cell): a moving decision's options all carry
//     the coast; at 0.35 m/s, WheelDecel 0.5 (coast ~0.16 m) w ~ 0.04.
//     Decisions at the SAME place share one theta: their options add up inside the log (add_count).
//   · Release(stop), a continued plan, Blind, Arrived, a sensing contradiction, a frozen pose: nothing.
//
// PRIOR: the base rate of what the map cannot hold — UnseenContact::kPriorBlocked = 0.01, "the fraction of commanded motions
//   blocked by something the LiDAR cannot see": L0 = logit(0.01) = -4.6, from the reset on, the same at every place; then the
//   claims and counts speak. (Fix round 2, live rtD1c: a prior from the planner's price, (priced - length) / (weight x body
//   length), summed correlated residual-cell log-odds as independent nats — 22.95 / 81.65 / 5.15 nats — and handed goals
//   back on their first tick. A per-blob existence prior is PARKED.)
//
// PLACE: the cost-to-go field's cells; each keeps the sum of the evidence gathered in it, and
//   L(here) = prior(here) + sum_cells exp(-|cell - here| / cell) x evidence(cell)
//   (M2: the kernel is NOT normalised — evidence gathered in this cell counts once, a neighbour's at e^-1 — and the prior is
//   added once, not per cell). Evidence is folded only while the goal's remaining time is finite (fix round 2). Distance FROM the place, not travelled: a dither returning to a cell recalls it. Cells beyond
//   10 cell lengths (weight e^-10 = 4.5e-5) are skipped in the sum (M1; they are kept, the robot may come back).
//   FROZEN POSE (rtD1b: the pose did not move for 3 ticks at 0.34 m/s): identical to the last sample while the base moves above
//   its deadband — not an observation.
//
// DECISION (the objective's own terms). Waiting for the next observation costs P(U) x dt_obs (wasted if this is a trap);
//   handing back forfeits P(R) x (dt_obs + T): a new attempt looks, then drives what remains. Hand back iff L > bar = log(1 + T / dt_obs). dt_obs is the
//   measured interval BETWEEN OBSERVATIONS (I1) — independent of the tick rate; (fix round 2) before a second observation there
//   is no bar (+inf) — no decision on an interval not yet measured. The progress
//   scale of the score cancels: both terms are times.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include "policy_types.h"

namespace rc::policy
{
class ReachabilityBelief
{
public:
    void reset(float cell_m, float body_r_m) { *this = ReachabilityBelief{}; cell_ = std::max(cell_m, 1e-3f); r_ = std::max(body_r_m, 0.f); }

    // Every tick: where the robot is. Returns false for a FROZEN pose sample (nothing read on it is an observation).
    bool tick(const Pose2& pose, float v_now, float w_now, const BaseLimits& base)
    {
        const bool moving = std::abs(v_now) >= base.v_min_eff or std::abs(w_now) >= base.w_min_eff;
        const bool frozen = has_pose_ and moving and pose.p == last_pose_.p and pose.yaw == last_pose_.yaw;
        has_pose_ = true; last_pose_ = pose; here_ = key(pose.p);
        return not frozen;
    }
    // An observation (a decision) was made at now_s. ★ Fix round 2 (live rtD1c): the bar is priced only on a MEASURED interval
    //   between two observations — the first observation's own plan duration made the bar finite on tick 1, and a goal was
    //   handed back before the robot had moved
    void observed(double now_s)
    {
        dt_obs_ = has_obs_ ? float(now_s - last_obs_t_) : 0.f;
        has_obs_ = true; last_obs_t_ = now_s;
    }
    // An interruption (Pause / Halt / a hold): the places are kept, the next interval is a gap, not an observation interval
    void interrupt() { has_obs_ = false; }

    float prior() const { return prior_; }

    // COUNT evidence: no escape among n effective options
    static float no_escape(int n) { return n > 0 ? std::log(float(n) + 1.f) : 0.f; }
    // CLAIM evidence: predicted shortening D, realized r, resolution sigma (same units), T = the remaining time at the claim
    // ★ THE THIRD EXPLANATION (2026-12-27, acceptA1): "delivered as predicted" and "blocked at the place" are not exhaustive - the
    //   model of the BASE can be wrong. All 16 hand backs of that tour were claims of this kind: the wheels accelerated at 0.21 m/s^2
    //   where the policy's limits say 0.5 (a turn predicted 0.59 rad, realized 0.25, sigma 0.01), tens of sigmas from BOTH hypotheses,
    //   and the ratio of two vanishing densities read +264 nats of "unreachable" on a robot turning normally among 76 free motions.
    //   A realization neither explains is evidence about the base, not about the place: under either hypothesis it comes, with the
    //   base rate of what the models here cannot hold (1 - kFreeBase = 0.01, the prior's own number), from anywhere in the remaining
    //   time T - the same density under both, so it cancels:
    //     evidence = log[(1-e) N(r; mu_U, s) + e/T] - log[(1-e) N(r; D, s) + e/T].
    //   Near either prediction this is the old ratio; far from both it tends to 0; and one claim is worth at most
    //   log(1 + (1-e) T / (e s sqrt(2 pi))) (~8-10 nats: one plan stopped dead still clears the prior's -4.6).
    static float claim(float D, float r, float sigma, float T)
    {
        if (not (sigma > 0.f) or not std::isfinite(D) or not std::isfinite(r) or not (T > 0.f) or not std::isfinite(T)) return 0.f;
        const float mu_u = std::min(D, 0.f), e = 1.f - kFreeBase, other = e / std::max(T, std::abs(D));
        const auto density = [&](float mu) { const float z = (r - mu) / sigma; return kFreeBase * std::exp(-0.5f * z * z) / (sigma * 2.50662827f) + other; };
        return std::log(density(mu_u)) - std::log(density(D));
    }
    // ★ FIX ROUND 3 (live rtD1d leg 4: one claim, +27.5 nats — a back-up decided at 0.33 m/s right after a one-tick Stuck hold
    //   predicted 0.123 m of shortening, all of it braking coast, and realized 0.010 m; sigma held only the field resolution
    //   (+) drift, so the dynamics model's own error scored ~7 sigma).
    // (2) Only the part of D a CHOICE made is tested: the stop rollout's predicted shortening D_stop (the coast every candidate
    //     carries — under U and R alike) is subtracted from both the prediction and the realization.
    static float claim_choice(float D, float r, float D_stop, float sigma, float T) { return claim(D - D_stop, r - D_stop, sigma, T); }
    // (1) The variance of the PREDICTED displacement under the dynamics model, in time units (route part / v_max, heading part /
    //     w_max), from three sources:
    //       the deceleration — coast c = v0^2 / (2 d), dc = c x sigma_d / d with sigma_d / d = kDecelRelSigma;
    //       the latency — the latency coast v0 x lat, d = v0 x kLatencySigmaS;
    //       the speed itself — v0 is a sample of the past: over the unobserved interval tau (pose age + command latency; plus,
    //         (3), the time a HOLD has been in force, during which the base brakes while the samples lag) the speed can have
    //         changed by up to d x tau toward rest (never past it): uniform, sigma_v = min(|v0|, d tau) / sqrt(3), and it moves
    //         the latency coast and the brake coast together, d(lat v0 + v0^2/(2d))/dv0 = lat + |v0| / d.
    //     A claim opened under a hold is therefore DOWN-WEIGHTED by the larger sigma, not dropped by a rule.
    // ★ ctrlC3 (2026-12-27; 155 of 164 deg turned, then one 0.34 s claim worth +5.0 nats): "toward rest" and "a coast" are the case of a
    //     base commanded to stop. The base answers the command IN FORCE (cmd_*: w was +0.04 and still rising to the +0.36 commanded
    //     before), and the plan's own command (to_*) is answered with the same uncertain ramp and latency. So the speed's unobserved
    //     change is toward cmd (uniform, at most rate x tau), and the ramp is of |to - x0|: with cmd = to = 0, exactly the terms above.
    static float dynamics_sigma_s(float v0, float w0, float lat, float tau, const BaseLimits& b, bool route_term, bool heading_term,
                                  float cmd_v = 0.f, float cmd_w = 0.f, float to_v = 0.f, float to_w = 0.f)
    {
        auto part = [&](float x0, float cmd, float to, float acc, float dec) {
            const auto rate = [&](float from, float target) { return std::abs(target) > std::abs(from) and target * from >= 0.f ? acc : dec; };
            const float r_cmd = rate(x0, cmd), r_to = rate(x0, to), x = std::abs(to - x0);
            if (not (r_cmd > 0.f) or not (r_to > 0.f)) return 0.f;
            const float s_x0 = std::min(std::abs(cmd - x0), r_cmd * std::max(tau, 0.f)) / 1.7320508f;
            const float a = x * x / (2.f * r_to) * kDecelRelSigma, l = x * kLatencySigmaS, v = (std::max(lat, 0.f) + x / r_to) * s_x0;
            return a * a + l * l + v * v; };
        float var = 0.f;
        if (route_term and b.v_max > 0.f) var += part(v0, cmd_v, to_v, b.a_lin, b.d_lin) / (b.v_max * b.v_max);
        if (heading_term and b.w_max > 0.f) var += part(w0, cmd_w, to_w, b.a_rot, b.d_rot) / (b.w_max * b.w_max);
        return std::sqrt(var);
    }
    // PROVISIONAL, from the config's own provisional values (controller etc/config.toml [Policy]):
    //   WheelDecelMps2 = 0.5 was fitted to ONE reversal whose body deceleration measured 0.56 m/s^2 — no spread is measured, so
    //   the relative spread is that one discrepancy, (0.56 - 0.5) / 0.5 = 0.12;
    //   CommandLatencyS = 0.06 is "the Task-6 harness's plant value", whose jitter is 0.02 s (sim2d Base) — the latency spread.
    static constexpr float kDecelRelSigma = 0.12f, kLatencySigmaS = 0.02f;

    float coast_m(float v_now, float w_now, float latency_s, const BaseLimits& b) const
    {
        const float v = std::abs(v_now), w = std::abs(w_now), lat = std::max(latency_s, 0.f);
        const float lin = v * lat + (b.d_lin > 0.f ? v * v / (2.f * b.d_lin) : 0.f);
        const float rot = w * lat + (b.d_rot > 0.f ? w * w / (2.f * b.d_rot) : 0.f);
        return lin + r_ * rot;
    }
    float exposure(float v_now, float w_now, float latency_s, const BaseLimits& b) const { return std::exp(-coast_m(v_now, w_now, latency_s, b) / cell_); }
    // Fold evidence into the place `at`, gathered while the goal's remaining time was T_goal. ★ Fix round 2 (live rtD1c): at
    //   T = inf (the field is infinite at the robot — a statement about the MAP, not about the robot's options; the no-route
    //   clock reports it) nothing is folded: 105 s of releases against an infinite cross field stored ~17.9 nats that were
    //   released against the finite route in one tick
    void add(const Eigen::Vector2f& at, float nats, float T_goal)
    { if (std::isfinite(T_goal) and nats != 0.f and std::isfinite(nats)) cells_[key(at)] += nats; }

    // Fold a COUNT into the place: `nats` = this decision's own graded no_escape(n).
    // ★ ONE PLACE HAS ONE THETA (2026-12-27). theta, the fraction of the options that escape, belongs to the PLACE, so the options of
    //   every decision made there are draws at the same theta: P(0 of n1 + n2 | R) = 1 / (n1 + n2 + 1), not 1/(n1+1) x 1/(n2+1).
    //   Summing the decisions' logs counted one look once per decision: six replans within 0.3 s in one cell, on the same obstacles,
    //   read +3.4 nats, and the verdict depended on how OFTEN the robot decides (apt_unmapped_chair, 60 seeds: 15 false hand backs
    //   with one-phase turns, 7 with two-phase ones). A single decision is worth what it was; the k-th at the same place ~log(k/(k-1)).
    void add_count(const Eigen::Vector2f& at, float nats, float T_goal)
    { if (std::isfinite(T_goal) and nats > 0.f and std::isfinite(nats)) counts_[key(at)] += std::expm1(nats); }

    float log_odds() const
    {
        float L = prior_;
        const auto weight = [&](const auto& k) {
            const float d = std::hypot(float(k.first - here_.first), float(k.second - here_.second));
            return d <= kReachCells ? std::exp(-d) : 0.f; };
        for (const auto& [k, e] : cells_) L += weight(k) * e;
        for (const auto& [k, m] : counts_) L += weight(k) * std::log1p(m);
        return L;
    }
    float p_unreachable() const { return 1.f / (1.f + std::exp(-log_odds())); }
    // bar = log(1 + T / dt_obs); +inf while no observation interval is known or T is not finite.
    // ★ ctrlC2 / ctrlC3 (2026-12-27): it was log(T / dt_obs), as if a hand back lost only the time that REMAINED. The goal is still owed
    //   after it: the attempt that replaces this one must first look (dt_obs) and then drive T. With T alone the bar went to -inf at
    //   the goal, and three turns were given up 0.1-0.2 s short of it with P(U) 0.18-0.49. With T + dt_obs a goal that is probably
    //   reachable is never handed back, and far from the goal nothing changes.
    float bar(float T_goal) const
    {
        if (not std::isfinite(T_goal) or not (dt_obs_ > 0.f)) return INFINITY;
        return std::log1p(std::max(T_goal, 0.f) / dt_obs_);
    }
    bool hand_back(float T_goal) const { return log_odds() > bar(T_goal); }
    float dt_obs() const { return dt_obs_; }

    static constexpr float kFreeBase = 1.f - 0.01f;   // 1 - UnseenContact::kPriorBlocked (unseen_contact.h)
    static constexpr float kReachCells = 10.f;        // M1: e^-10 = 4.5e-5 of a cell's evidence — skipped in the sum

private:
    std::pair<std::int32_t, std::int32_t> key(const Eigen::Vector2f& p) const
    { return {std::int32_t(std::floor(p.x() / cell_)), std::int32_t(std::floor(p.y() / cell_))}; }
    std::map<std::pair<std::int32_t, std::int32_t>, float> cells_;    // claims: nats
    std::map<std::pair<std::int32_t, std::int32_t>, float> counts_;   // counts: options tried without an escape (add_count)
    std::pair<std::int32_t, std::int32_t> here_{0, 0};
    float cell_ = 0.05f, r_ = 0.f, dt_obs_ = 0.f, prior_ = std::log(0.01f / 0.99f);
    bool has_pose_ = false, has_obs_ = false; double last_obs_t_ = 0.0; Pose2 last_pose_{};
};
}  // namespace rc::policy
