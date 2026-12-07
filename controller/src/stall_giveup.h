#pragma once
/*
 * stall_giveup.h — WHEN A STALLED DOOR STEP GIVES UP (CD2, 2026-12-06; round 1 2026-12-07). A measured recovery hazard
 * against the value at stake. ⚑ IN EFFECT A FIXED GIVE-UP AGE TODAY (see "WHAT THIS IS TODAY") — read that first.
 *
 * THE SITUATION. While the binding [why] cause (motion_verdict.h) says the controller has NO ELIGIBLE ACTION — the door
 * passage waits for an offer, no route, the policy holds, nothing eligible — the robot is waiting for the WORLD to
 * change: a door to open, a blocker to leave, a belief to recover. Only the controller knows this, so it ends its own
 * step: "mission 'leg N': failed at step K: deadlock: …". The leg runners already record a failed mission and replan.
 *
 * THE DOMAIN (review C1). Only the cross / open / close steps of `leg` missions: the steps the hazard was fitted on.
 * An explore's budget expiry is SUCCESS and its NO TARGET is idling, not a stall; look/lookround/chat explores,
 * go_to, approach, move and wait are out of the data and out of the rule. budget_s is a time CAP, never a value.
 *
 * THE MODEL. T = time from the start of a stall to a recovery in a leg that ends OK. Its hazard h(t) is estimated from
 * the controller's own [why] log (controller/tools/stall_hazard.py --fit, crossing runs to 12-06: 7666 stalls in the
 * door steps of `leg` missions, 374 runs, 6249 with a known leg outcome, 5585 events): a censored mixture of
 * exponentials  S(t) = sum_i w_i exp(-t/m_i),  h = -S'/S,  K = 4 by BIC (BIC is earned by the sub-15 s body, NOT by the
 * tail — see I4 below). Kaplan–Meier and a piecewise-constant hazard were used to CHECK it. Generative reading: a stall
 * is a sub-second blip, a short wait (m_3 ≈ 15 s: an offer re-published, a turn), or a deadlock (w_4 ≈ 1.1 %) that only
 * the world ends. The longer the stall, the more the posterior says "deadlock", so h falls monotonically (a mixture of
 * exponentials is DFR).
 *   Event = a recovery (an action, or the step satisfied) IN A LEG THAT ENDED OK — the cause-specific hazard, the rate of
 *   transitions into success. A recovery into a failed leg, a failure/abort/timeout, a halt, a fault or a step change
 *   end the observation (censored).
 *
 * THE DECISION, with the value of giving up (review I1). Per second of robot time (c = 1 robot-second per second):
 *   waiting dt more:  with prob h dt the stall resolves into a success worth V; otherwise we are where we were;
 *   giving up now:    the step fails and the caller replans, which is worth G.
 *   Continue iff  h dt V + (1 - h dt) G - c dt  >  G   ⇔   h(t) · (V − G) > c.          Give up when h(t)·(V−G) < 1.
 * G, the value of the alternative, is MEASURED: failing and replanning returns the robot to its ordinary production of
 * successful legs, one OK leg per 1/ρ = 73.09 s of leg time over the same runs (951 OK legs in 69 510 leg-seconds). So
 * the alternative delivers the leg's value V at an expected cost of 1/ρ seconds:  G = V − 1/ρ  (floored at 0 when V < 1/ρ),
 * and the value at stake in waiting is  V − G = min(V, 1/ρ) = 73.09 s.  V itself cancels while V > 1/ρ. (This is the
 * marginal-value theorem: leave the patch when its yield rate h falls to the environment's rate ρ.)
 *   The rule is evaluated as an optimal-stopping LOOK-AHEAD, not myopically (review I3): give up at t iff no later
 *   stopping age s pays,  max_s ∫_t^s S(u)/S(t)·[h(u)(V−G) − 1] du ≤ 0.  For a DFR hazard (this mixture) that is exactly
 *   h(t)(V−G) < 1; for a hazard that RISES (a door on a timer) it keeps waiting where the myopic rule would quit.
 *   The scan ends without any horizon constant: the remaining gain is bounded by (V−G)·S(s)/S(t).
 *
 * ⚑ WHAT THIS IS TODAY (review I2). h depends only on the stall's age, ρ is one measured number and V is the flagged
 *   600 s interim. So the runtime behaviour is A DATA-DERIVED FIXED GIVE-UP AGE: t* = 75.4 s of no eligible action,
 *   95 % cluster-bootstrap interval [71.0, 81.2] s (400 resamples of runs, mixture and ρ refitted together). It stops being
 *   a fixed age only when a covariate feeds h (the door's own evidence: P(passable), clear span) or a live ρ / mission
 *   value feeds G. The owner's ruling on legs like warm66 should be made on that basis.
 *
 * ⚑ HOW MUCH RESTS ON THE TAIL (review I4). t* rests on the tail's EXISTENCE, not its size: remove the deadlock
 *   component and h never falls below 1/15 s (never give up); send its mean m_4 → ∞ and t* moves 75.4 → 74.2 s. m_4 itself
 *   (fit 1831 s, bootstrap [933, 9018] s) is barely identified beyond the 600 s window, so nothing here rests on it.
 *   Cross-check, piecewise-constant hazard of OK recoveries: [60,120) s 6.8e-3/s [4.1e-3, 1.1e-2], h·(V−G) = 0.50
 *   [0.30, 0.77]; [120,300) s 3.2e-4/s, 0.02 [0.00, 0.13]; [300,600) s 8.0e-4/s, 0.06 [0.01, 0.17] — waiting does not pay
 *   anywhere past one minute, consistent with t* inside [60,120).
 *
 * ⚑ FLAGGED CONSTANTS. (1) kLegValueS = 600 s: the runners' leg timeout read as the leg's worth; with V > 1/ρ it only
 *   decides that G > 0 — t* does not depend on it. (2) kReplanSecondsPerSuccess = 73.09 s and the hazard parameters:
 *   MEASURED (stall_hazard.py), data like a calibration. They hold for the host load and real-time factor of the recorded
 *   tours (review M3: at RTF < 1 the world-side recoveries stretch in wall time); refit when either changes.
 * ⚑ THE TYPE SPLIT IS NOT SUPPORTED: past 1 min the KM survival of WAITING (28 at risk) and NO TARGET (58) agree
 *   (S(120 s) .0091 vs .0109, S(300 s) .0070 vs .0091); NO ROUTE and POLICY HOLD have no stall past 1 min. One pooled h.
 *
 * ★ THE CLOCK READS THE [why] VERDICT, the very signal the hazard was estimated on: motion_verdict.h stays
 *   observability for the DRIVE; this is the one MISSION-level decision that reads it. The driving bit is ignored (the
 *   log flickers MOVING WAITING <-> STOPPED WAITING while a passage holds). A new step label (satisfied, or an on_fail
 *   fallback) restarts the clock, as in the fit; a decision is taken only when the clock's step IS the polled step
 *   (review M1: the clock learns a new step one pass late).
 *
 * Header-only, no Qt, no DSR: tests/test_stall_giveup.cpp compiles it alone.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "motion_verdict.h"

namespace rc::stall
{

/// What a [why] cause means for the stall clock (mirrors STALL/ACTION/CENSOR_CAUSES in tools/stall_hazard.py).
enum class Role : std::uint8_t
{
    Stall,    ///< no eligible action: waiting for the world (or another agent) to change
    Action,   ///< the controller acts: a stall ends in recovery
    Other,    ///< operator / fault / a `wait` step by order: not a stall, and no evidence about one
};

[[nodiscard]] constexpr Role role_of(why::Cause c)
{
    using enum why::Cause;
    switch (c)
    {
        case PassageWaiting: case AnchorWaiting: case AnchorHandBack: case NoWorld: case NoPose: case TargetRejected:
        case NoRoute: case Blockage: case PathShort: case ReturnsHold: case PolicyHold: case NoTarget:
            return Role::Stall;
        case Driving: case RelativeMotion: case Escape: case ReturnsBackoff: case PassageClearing: case Dwell: case LockOn:
        case Orienting: case Arrived: case MissionDone:
            return Role::Action;
        case PresenceDegraded: case LidarStalled: case Halted: case Disarmed: case MissionWaiting: case TrackerZero:
        case Unexplained:
            return Role::Other;
    }
    return Role::Other;
}

/// The rule's domain (review C1): the door steps of a `leg` mission — what the hazard was fitted on.
[[nodiscard]] inline bool in_domain(std::string_view mission_title, std::string_view op)
{
    return mission_title.starts_with("leg ") and (op == "cross" or op == "open" or op == "close");
}

/// One exponential component of the recovery-time mixture.
struct Component
{
    double weight = 0.0;
    double mean_s = 1.0;
};

/// The hazard of a stall resolving into a successful leg: an exponential mixture. Any type with operator()(t) (the
/// hazard, 1/s) and log_survival(t) can stand in for it in decide() — the tests use Weibull and lognormal truths.
struct Hazard
{
    std::array<Component, 4> c{};

    /// ⚑ MEASURED: stall_hazard.py --fit (crossing runs to 12-06; door steps of `leg` missions; event = recovery in a leg
    /// that ended OK; K = 4 by BIC).
    [[nodiscard]] static constexpr Hazard measured()
    {
        return {{{{0.46737261243980516, 0.05557507722440356},
                  {0.11637464117297566, 0.5302317444460554},
                  {0.4050702997087241, 14.987753086596614},
                  {0.011182446678495135, 1831.1892448508943}}}};
    }
    /// Every rate multiplied by k (k = 2: the world recovers twice as fast) — a misspecification for the tests.
    [[nodiscard]] Hazard scaled(double k) const
    {
        Hazard h = *this;
        for (auto &x : h.c) x.mean_s /= k;
        return h;
    }
    [[nodiscard]] double slowest() const
    {
        double s = c[0].mean_s;
        for (const auto &x : c) s = std::max(s, x.mean_s);
        return s;
    }
    /// log S(t), computed relative to the slowest component so a long stall never underflows.
    [[nodiscard]] double log_survival(double t_s) const
    {
        const double m = slowest();
        double s = 0.0;
        for (const auto &x : c) s += x.weight * std::exp(-t_s / x.mean_s + t_s / m);
        return std::log(s) - t_s / m;
    }
    [[nodiscard]] double survival(double t_s) const { return std::exp(log_survival(t_s)); }
    /// Per second.
    [[nodiscard]] double operator()(double t_s) const
    {
        const double m = slowest();
        double num = 0.0, den = 0.0;
        for (const auto &x : c)
        {
            const double e = x.weight * std::exp(-t_s / x.mean_s + t_s / m);
            num += e / x.mean_s;
            den += e;
        }
        return den > 0.0 ? num / den : 1.0 / m;
    }
};

/// ⚑ FLAGGED INTERIM: a leg's worth V, in robot-seconds = the runners' 600 s leg timeout (the caller's own price for a
/// leg). With V > 1/ρ it only makes G positive; the give-up age does not depend on it (header).
inline constexpr double kLegValueS = 600.0;
/// ⚑ MEASURED: 1/ρ — leg-seconds per OK leg over the crossing runs (951 OK legs in 69 510 s, stall_hazard.py).
inline constexpr double kReplanSecondsPerSuccess = 73.09;

/// V − G: the value at stake in waiting, robot-seconds. G = max(0, V − 1/ρ), the value of failing and replanning.
[[nodiscard]] constexpr double at_stake_s(double value_s = kLegValueS, double replan_s = kReplanSecondsPerSuccess)
{
    return std::min(value_s, replan_s);
}

/// The optimal-stopping test at stall age t: is there a later stopping age s with
///   Δ(s) = ∫_t^s S(u)/S(t) · [h(u)·stake − 1] du > 0 ?   (continuing to s beats stopping now)
/// Scans forward in 0.1 s steps (midpoint rule) and stops as soon as the answer is known: Δ > 0 (wait), or Δ plus the
/// most any later success could still add, stake·S(s)/S(t), is ≤ 0 (give up). No horizon constant.
template <class H>
[[nodiscard]] bool worth_waiting(const H &h, double t_s, double stake_s)
{
    constexpr double du = 0.1;
    const double log_st = h.log_survival(t_s);
    if (not std::isfinite(log_st)) return false;
    double delta = 0.0;
    for (double u = t_s; u < t_s + 1e7; u += du)
    {
        const double mid = u + 0.5 * du;
        delta += du * std::exp(h.log_survival(mid) - log_st) * (h(mid) * stake_s - 1.0);
        if (delta > 0.0) return true;
        const double bound = stake_s * std::exp(h.log_survival(u + du) - log_st);
        if (delta + bound <= 0.0) return false;
    }
    return false;
}

/// How long the running mission step has had no eligible action. Control thread only.
class StallClock
{
public:
    /// One [why] verdict. `step` = the running mission step's label ("" = no mission running); a new label restarts it.
    void observe(why::Cause cause, std::string_view step, std::string_view detail, std::uint64_t now_ms)
    {
        if (step != step_)
        {
            reset();
            step_ = std::string(step);
        }
        if (step.empty()) return;
        switch (role_of(cause))
        {
            case Role::Stall:
                if (not since_ms_.has_value())
                {
                    since_ms_ = now_ms;
                    first_ = cause;
                }
                cause_ = cause;
                detail_ = std::string(detail);
                break;
            case Role::Action:
            case Role::Other:
                reset();
                break;
        }
    }
    void reset() { since_ms_.reset(); }

    /// Seconds of no eligible action so far; nullopt = not stalled.
    [[nodiscard]] std::optional<double> age_s(std::uint64_t now_ms) const
    {
        if (not since_ms_.has_value()) return std::nullopt;
        return now_ms >= *since_ms_ ? double(now_ms - *since_ms_) / 1000.0 : 0.0;
    }
    [[nodiscard]] const std::string &step() const { return step_; }
    [[nodiscard]] why::Cause first_cause() const { return first_; }
    [[nodiscard]] why::Cause cause() const { return cause_; }
    [[nodiscard]] const std::string &detail() const { return detail_; }

private:
    std::optional<std::uint64_t> since_ms_;
    std::string step_;
    why::Cause first_ = why::Cause::Unexplained;
    why::Cause cause_ = why::Cause::Unexplained;
    std::string detail_;
};

struct Decision
{
    bool give_up = false;
    double age_s = 0.0;
    double hazard_per_s = 0.0;
    double stake_s = 0.0;
    std::string reason;   ///< "deadlock: …" (no '|': it becomes the mission outcome, which status() joins with '|')
};

/// The decision at stall age `age_s` with hazard h and value at stake V − G = stake_s.
template <class H>
[[nodiscard]] Decision decide(double age_s, const H &h, double stake_s)
{
    Decision d;
    d.age_s = age_s;
    d.hazard_per_s = h(age_s);
    d.stake_s = stake_s;
    d.give_up = not worth_waiting(h, age_s, stake_s);
    return d;
}

/// THE ENTRY POINT the mission host calls on every poll of a leaf. nullopt = carry on. A decision is taken only inside
/// the domain, only while stalled, and only when the clock's step IS the polled step (`step_label`, as progress() names it).
template <class H = Hazard>
[[nodiscard]] std::optional<Decision> check(const StallClock &clock, std::string_view mission_title, std::string_view op,
                                            std::string_view step_label, std::uint64_t now_ms,
                                            const H &h = Hazard::measured(), double stake_s = at_stake_s())
{
    if (not in_domain(mission_title, op) or clock.step() != step_label) return std::nullopt;
    const auto age = clock.age_s(now_ms);
    if (not age.has_value()) return std::nullopt;
    Decision d = decide(*age, h, stake_s);
    if (not d.give_up) return std::nullopt;
    d.reason = std::format("deadlock: no eligible action for {} ({}{}) — the chance of a recovery, {:.2e}/s, times the "
                           "{:.0f} s at stake is below the cost of waiting; failing lets the caller replan",
                           why::format_duration(std::uint64_t(*age * 1000.0)), why::cause_name(clock.cause()),
                           clock.first_cause() != clock.cause()
                               ? std::format(", began as {}", why::cause_name(clock.first_cause()))
                               : std::string{},
                           d.hazard_per_s, stake_s);
    for (auto &ch : d.reason)
        if (ch == '|') ch = '/';
    return d;
}

}   // namespace rc::stall
