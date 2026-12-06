#pragma once
/*
 * stall_giveup.h — WHEN A STALLED MISSION GIVES UP (CD2, 2026-12-06). No fixed timeout: a measured recovery hazard
 * against the value of the mission.
 *
 * THE SITUATION. While the binding [why] cause (motion_verdict.h) says the controller has NO ELIGIBLE ACTION — the door
 * passage waits for an offer, no route, the policy holds, nothing eligible — the robot is waiting for the WORLD to
 * change: a door to open, a blocker to leave, a belief to recover. Only the controller knows this, so it is the one
 * that ends its own mission: "mission 'leg N': failed at step K: deadlock: …". The caller (room's leg runner, the
 * chat) already records a failed mission and replans.
 *
 * THE MODEL. T = time from the start of a stall to a recovery that ends in a successful mission. Its hazard h(t) is
 * estimated from the controller's own [why] log over the recorded tours (controller/tools/stall_hazard.py, 377 runs,
 * 8903 stalls inside `leg` missions, 7122 with a known leg outcome): a censored mixture of exponentials,
 *     S(t) = sum_i w_i exp(-t / m_i),   h(t) = -S'(t) / S(t),
 * the number of components chosen by BIC (K=4 beats 3 by 352 BIC). Kaplan–Meier was used to CHECK the fit and the type
 * split, not as the rule's hazard: KM's hazard is zero between events and undefined past the last one, and the tail the
 * rule lives in (> 1 min) holds a dozen events — a smooth fitted hazard is what one can act on there. The mixture is the
 * generative story too: a stall is a sub-second blip, a short wait (~15 s, an offer re-published, a turn), or a real
 * deadlock (w ≈ 1 %, mean ≈ 30 min) that only the world can end. The longer a stall lasts, the more the posterior says
 * "deadlock", and h(t) falls monotonically to the deadlock rate 1/m_4.
 *   An event is a recovery (an action: driving, orienting, lock-on, arrived, a step satisfied…) IN A LEG THAT ENDED OK
 *   (cause-specific hazard); a recovery into a failed leg, a mission failure/abort/timeout, a halt or a fault end the
 *   observation (censored). Legs cut by the runner's 600 s timeout are censored, not failures of the model.
 *
 * THE DECISION. Waiting dt more is worth h(t)·dt·V (the chance the stall resolves into a success, times the mission's
 * value) and costs c·dt. Give up when
 *     h(t) · V/c < 1.
 * V/c is a TIME: how many seconds of the robot the mission is worth. In controller terms it is the mission's budget —
 * the running step's own budget_s when it carries one (the user's number: "worth at most this long"). Because h is
 * monotone decreasing, the one-step look-ahead is the optimal stopping rule (a monotone problem): once giving up is
 * better it stays better.
 *   ⚑ FLAGGED CONSTANT: kDefaultValueS = 600 s, used when the step carries no budget (no cross/open/close step can carry
 *     one today). It is not new: it is the 600 s leg timeout every tour runner already applies (gold_tour.sh, …), i.e.
 *     the caller's own statement of what a leg is worth. It should arrive on the mission instead (a mission-level
 *     budget_s); then this default goes.
 *   Read it as: give up once the expected wait for a successful recovery, 1/h(t), exceeds what the mission is worth.
 *   The deadlock tail is 1/h(∞) = m_4 ≈ 1826 s, so a mission worth more than that is never given up (h·V ≥ 1 always),
 *   and one worth 600 s is given up after ≈ 110 s of no eligible action.
 *
 * ⚑ THE HAZARD PARAMETERS ARE MEASURED, NOT TUNED (provenance: stall_hazard.py --fit on the crossing runs, 12-06). They
 *   are data, like a calibration; refit them when the controller's stall behaviour changes.
 * ⚑ THE TYPE SPLIT IS NOT SUPPORTED: past 1 min the KM survival of WAITING (n=28 at risk) and NO TARGET (n=58) agree
 *   (S(120 s) = .0091 vs .0086, S(300 s) = .0070 vs .0072), and NO ROUTE / POLICY HOLD have 1 stall each past 1 min.
 *   One pooled hazard; the type is reported in the reason only.
 *
 * ★ THE CLOCK READS THE [why] VERDICT, the very signal the hazard was estimated on (the bench runs the agent's code):
 *   motion_verdict.h stays observability for the DRIVE; this is the one MISSION-level decision that reads it.
 *   The driving bit is ignored (the log flickers MOVING WAITING <-> STOPPED WAITING every few seconds while a passage
 *   holds). A satisfied mission step is progress: the stall restarts.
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

/// One exponential component of the recovery-time mixture.
struct Component
{
    double weight = 0.0;
    double mean_s = 1.0;
};

/// The hazard of a stall resolving into a successful mission, h(t) = -S'(t)/S(t) of an exponential mixture.
struct Hazard
{
    std::array<Component, 4> c{};

    /// ⚑ MEASURED (stall_hazard.py --fit, crossing runs to 12-06, event = recovery in a leg that ended OK, K=4 by BIC).
    [[nodiscard]] static constexpr Hazard measured()
    {
        return {{{{0.5335253853507846, 0.048910364635623614},
                  {0.10169705481518267, 0.5324403451794759},
                  {0.3550024224865331, 14.947509281032234},
                  {0.009775137347499583, 1826.0566441395504}}}};
    }
    /// Every rate multiplied by k (k = 2: the world recovers twice as fast) — for the misspecification tests.
    [[nodiscard]] Hazard scaled(double k) const
    {
        Hazard h = *this;
        for (auto &x : h.c) x.mean_s /= k;
        return h;
    }
    [[nodiscard]] double survival(double t_s) const
    {
        double s = 0.0;
        for (const auto &x : c) s += x.weight * std::exp(-t_s / x.mean_s);
        return s;
    }
    /// Per second. Computed relative to the slowest component so a long stall never underflows to 0/0.
    [[nodiscard]] double operator()(double t_s) const
    {
        double slow = c[0].mean_s;
        for (const auto &x : c) slow = std::max(slow, x.mean_s);
        double num = 0.0, den = 0.0;
        for (const auto &x : c)
        {
            const double e = x.weight * std::exp(-t_s / x.mean_s + t_s / slow);
            num += e / x.mean_s;
            den += e;
        }
        return den > 0.0 ? num / den : 1.0 / slow;
    }
};

/// ⚑ FLAGGED: the value of a mission whose running step carries no budget_s — the tour runners' existing 600 s leg
/// timeout, i.e. the caller's own statement of what a leg is worth (see the header).
inline constexpr double kDefaultValueS = 600.0;

/// How long the controller has had no eligible action, in the running mission step. Control thread only.
class StallClock
{
public:
    /// One [why] verdict. `step` names the running mission step ("" = no mission running); a new step is progress.
    void observe(why::Cause cause, std::string_view step, std::string_view detail, std::uint64_t now_ms)
    {
        if (step.empty())
        {
            reset();
            step_.clear();
            return;
        }
        if (step != step_)
        {
            reset();
            step_ = std::string(step);
        }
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
    double value_s = 0.0;
    std::string reason;   ///< "deadlock: …" (no '|': it becomes the mission outcome, which status() joins with '|')
};

/// Give up iff h(age)·V/c < 1, with V/c = value_s (the step's budget_s, else kDefaultValueS).
[[nodiscard]] inline Decision decide(double age_s, const Hazard &h, double value_s)
{
    Decision d;
    d.age_s = age_s;
    d.hazard_per_s = h(age_s);
    d.value_s = value_s;
    d.give_up = d.hazard_per_s * value_s < 1.0;
    return d;
}

[[nodiscard]] inline Decision decide(const StallClock &clock, const Hazard &h, double value_s, std::uint64_t now_ms)
{
    const auto age = clock.age_s(now_ms);
    if (not age.has_value()) return {};
    Decision d = decide(*age, h, value_s);
    if (d.give_up)
    {
        d.reason = std::format("deadlock: no eligible action for {} ({}{}) — expected wait for a recovery 1/h = {:.0f} s "
                               "exceeds the mission's value {:.0f} s",
                               why::format_duration(std::uint64_t(*age * 1000.0)), why::cause_name(clock.cause()),
                               clock.first_cause() != clock.cause()
                                   ? std::format(", began as {}", why::cause_name(clock.first_cause()))
                                   : std::string{},
                               1.0 / d.hazard_per_s, value_s);
        for (auto &ch : d.reason)
            if (ch == '|') ch = '/';
    }
    return d;
}

}   // namespace rc::stall
