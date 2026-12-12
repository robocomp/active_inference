// door_report.h — the person's report about a door, folded into P(open) (spec 2026-12-08-reported-evidence-design.md).
// Pure, stdlib only. A report ("door_2 is shut") is one noisy observation worth `llr` nats (the speaker's reliability, LTOM
// publishes it on the ltom_report_* node). What it says about the door NOW depends on whether the door can have changed since:
// with survival s = exp(-rate dt) the state is still the reported one, otherwise it is whatever the prior opinion l0 said.
//   P(open | report) = s · σ(l0 ± llr) + (1 − s) · σ(l0)        (+ if the report says open, − if shut)
// so the shift in log-odds is logit(that) − l0. There is no gate: an old report fades continuously (s → 0 gives a zero shift) and
// a fresh perception (|l0| large) outweighs it because σ(l0 ± llr) is already saturated. The rate is the door's own permanence
// hyperprior (door_permanence.h), not a new constant.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <span>

namespace rc::door
{
/// One report about one door, as polled from an ltom_report_<stamp> node. `stamp` is the report's identity (the node-name suffix,
/// LTOM's ReportRecord::stamp, which is what door_report_stamp must echo back), `said_ms` when it was said (epoch ms).
struct DoorReport
{
    std::uint64_t stamp = 0;
    std::uint64_t said_ms = 0;
    bool says_open = false;
    double llr = 0.0;
    bool scored = false;   // LTOM has written report_outcome on this report's node
};

/// P(the door is still as it was) after dt_s seconds at rate_per_s door changes per second.
inline double survival(double dt_s, double change_rate_per_s)
{
    return std::exp(-change_rate_per_s * std::max(0.0, dt_s));
}

namespace detail
{
inline double log_sigmoid(double x) { return -(x < 0 ? -x + std::log1p(std::exp(x)) : std::log1p(std::exp(-x))); }
inline double log_add_exp(double a, double b)
{
    const double ninf = -std::numeric_limits<double>::infinity();
    if (a == ninf) return b;
    if (b == ninf) return a;
    const double m = std::max(a, b);
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}
}   // namespace detail

/// logit(s·σ(l0 ± llr) + (1 − s)·σ(l0)) − l0, in log space so a saturated l0 does not lose the answer to rounding.
inline double report_logit_term(double l0, double llr, bool says_open, double survival)
{
    using namespace detail;
    const double s = std::clamp(survival, 0.0, 1.0);   // a probability by construction; the clamp only guards rounding
    const double a = says_open ? l0 + llr : l0 - llr;
    const double ls = std::log(s), l1s = std::log1p(-s);   // -inf at s = 0 / s = 1: log_add_exp treats it as an absent term
    const double log_open = log_add_exp(ls + log_sigmoid(a), l1s + log_sigmoid(l0));
    const double log_shut = log_add_exp(ls + log_sigmoid(-a), l1s + log_sigmoid(-l0));
    return log_open - log_shut - l0;
}

/// The latest report (by said_ms) among those about one door; duplicates of a stamp are the same report.
inline std::optional<DoorReport> latest_report(std::span<const DoorReport> reports)
{
    std::optional<DoorReport> best;
    for (const auto& r : reports)
        if (not best.has_value() or r.said_ms > best->said_ms) best = r;
    return best;
}

/// Perception's log-odds l0 with the latest report folded in at `now_ms`. Unchanged when there is no report.
inline double folded_logit(double l0, std::span<const DoorReport> reports, std::uint64_t now_ms, double change_rate_per_s)
{
    const auto r = latest_report(reports);
    if (not r.has_value()) return l0;
    const double dt_s = now_ms > r->said_ms ? static_cast<double>(now_ms - r->said_ms) * 1e-3 : 0.0;
    return l0 + report_logit_term(l0, r->llr, r->says_open, survival(dt_s, change_rate_per_s));
}

/// P(the reported state | perception only): what LTOM scores the speaker with. says_open -> σ(l0), shut -> σ(−l0).
inline double report_outcome(double l0_perception, bool says_open)
{
    return 1.0 / (1.0 + std::exp(says_open ? -l0_perception : l0_perception));
}

/// The door node has ONE stamp/outcome slot. Only the LATEST report about the door is ever written (I3, final review: a newer
/// report by the person supersedes the older one, which LTOM closes unscored), and it stays in the slot until LTOM has scored it
/// (its ltom_report_* node carries report_outcome, or is gone). The slot never stalls (M1): the write is committed by written()
/// only after update_node succeeded, and a slot whose stamp is no longer on the door node (`on_node`: the write was lost, or the
/// node was deleted and recreated before LTOM read it) is released and the report offered again.
class ScoreSlot
{
public:
    /// The report to write now, if the slot is free and the latest report is waiting; `now_ms` keeps a report from scoring
    /// before it was said; `on_node` = the door_report_stamp the door node carries now (nullopt = none).
    std::optional<DoorReport> next(std::span<const DoorReport> reports, std::uint64_t now_ms, std::optional<std::uint64_t> on_node)
    {
        if (pending_ != 0)
        {
            const auto it = std::ranges::find(reports, pending_, &DoorReport::stamp);
            const bool waiting = it != reports.end() and not it->scored;
            if (waiting and on_node == pending_) return std::nullopt;   // LTOM has not read it yet
            if (waiting) done_.erase(pending_);                         // lost from the node before LTOM read it: write it again
            pending_ = 0;
        }
        const auto latest = latest_report(reports);
        if (not latest.has_value() or latest->scored or latest->stamp == 0 or latest->said_ms >= now_ms or done_.contains(latest->stamp))
            return std::nullopt;
        return latest;
    }
    /// update_node succeeded with `stamp` on the door node: hold the slot until LTOM has scored it.
    void written(std::uint64_t stamp)
    {
        pending_ = stamp;
        done_.insert(stamp);
    }
private:
    std::uint64_t pending_ = 0;
    std::set<std::uint64_t> done_;
};
}   // namespace rc::door
