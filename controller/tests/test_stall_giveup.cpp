// test_stall_giveup.cpp — the stalled-door-step give-up rule (src/stall_giveup.h, CD2 + rounds 1-2).
// Build + run (from controller/; header-only, no Qt/DSR):
//   g++ -std=c++23 -O2 -Wall -Wextra -Isrc -I../common tests/test_stall_giveup.cpp -o <out> && <out> [stalls.tsv legs.tsv]
// stalls.tsv / legs.tsv = tools/stall_hazard.py <crossing_root> --tsv stalls.tsv --legs legs.tsv (the recorded history;
// optional, IN-SAMPLE replay).
//
// THE STAKE (round 2, N1) is the CALLER's: a mission without `replan` (every caller today: the runners end the tour on a
// failed leg) has G = 0, stake V = 600 s; a mission with `replan 73.09s` (a future replanning runner, replan_s = 1/ρ)
// has stake min(V, replan_s). Sections B and C run the rule at BOTH stakes.
//
// What is checked, and against what:
//  A. the clock, the domain (review C1), the hazard's numerics;
//  B. the rule against an INDEPENDENT ORACLE: the value of "stop at age s", J(s) = stake·P(T < min(s,D)) − E[min(T,s,D)],
//     integrated directly from the truth's survival and maximised over a grid — it never calls decide(). The rule must
//     land on the oracle's age for its own model AND for hazard SHAPES outside the fitted family (a rising Weibull, a
//     lognormal whose hazard rises then falls), where a myopic rule would quit at once;
//  C. misspecified truths (in-family x2 / x1/2, and out-of-family shapes): the rule's regret against the oracle, REPORTED;
//     plus a cycle-by-cycle Monte Carlo through the real StallClock + check() that must agree with the exact value
//     within its own confidence interval (the clock path computes what the integral says);
//  D. the integration path (review I5): the real mission Interpreter + a host whose poll() calls rc::stall::check exactly
//     as MissionHost::poll does — a stalled leg ends "mission 'leg 1': failed at step 1: deadlock: …" (the runners grep
//     the failure and END THE TOUR; none replans), a mission's `replan` sets the stake, a `deadlock:` outcome is NOT
//     retried by retry=2 (round 2, N2) while an ordinary failure still is, and explore / look missions (budget 15 s,
//     90 s, 300 s) never fail by give-up;
//  E. the IN-SAMPLE replay of the recorded history, at both stakes, with the later legs a truncated tour loses (N4).
#include <charconv>
#include <clocale>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <numbers>
#include <print>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../src/stall_giveup.h"
#include "../../common/mission/mission_interpreter.h"
#include "../../common/mission/mission_text.h"

using namespace rc::stall;
using rc::why::Cause;

static int checks = 0, failures = 0;
static void check(bool ok, const std::string &what)
{
    ++checks;
    if (not ok)
    {
        ++failures;
        std::println("FAIL: {}", what);
    }
}

// ── hazards of other SHAPES (type-erased, usable by decide() and by the oracle) ───────────────────────────────────────
struct AnyHazard
{
    std::string name;
    std::function<double(double)> h, log_s;
    double operator()(double t) const { return h(t); }
    double log_survival(double t) const { return log_s(t); }
};
static AnyHazard of(const Hazard &m, std::string name)
{
    return {std::move(name), [m](double t) { return m(t); }, [m](double t) { return m.log_survival(t); }};
}
static AnyHazard proportional(const Hazard &m, double k)   // h_true = k h, S_true = S^k
{
    return {std::format("hazard x{}", k), [m, k](double t) { return k * m(t); },
            [m, k](double t) { return k * m.log_survival(t); }};
}
static AnyHazard weibull(double k, double lam)   // h = (k/lam)(t/lam)^(k-1): k > 1 RISES
{
    return {std::format("Weibull k={} lam={}", k, lam),
            [k, lam](double t)
            { return t <= 0.0 ? (k < 1.0 ? 1e9 : (k == 1.0 ? 1.0 / lam : 0.0)) : k / lam * std::pow(t / lam, k - 1.0); },
            [k, lam](double t) { return t <= 0.0 ? 0.0 : -std::pow(t / lam, k); }};
}
static AnyHazard lognormal(double median_s, double sigma)   // hazard rises, peaks, then falls (not DFR, not IFR)
{
    const double mu = std::log(median_s);
    const auto logS = [mu, sigma](double t)
    {
        if (t <= 0.0) return 0.0;
        const double z = (std::log(t) - mu) / sigma;
        const double s = 0.5 * std::erfc(z / std::numbers::sqrt2);
        if (s > 1e-300) return std::log(s);
        return -0.5 * z * z - std::log(z * std::sqrt(2.0 * std::numbers::pi));   // Mills-ratio tail
    };
    return {std::format("lognormal median={} sigma={}", median_s, sigma),
            [mu, sigma, logS](double t)
            {
                if (t <= 0.0) return 0.0;
                const double z = (std::log(t) - mu) / sigma;
                return std::exp(-0.5 * z * z - std::log(t * sigma * std::sqrt(2.0 * std::numbers::pi)) - logS(t));
            },
            logS};
}

// ── the independent oracle: J(s) from the survival alone ─────────────────────────────────────────────────────────────
struct Oracle
{
    double s_star = 0.0, j_star = 0.0;
    std::vector<double> J;   // J at s = 0, 0.1, …, D
    [[nodiscard]] double at(double s) const
    {
        const auto i = std::size_t(std::clamp(std::lround(s / 0.1), 0L, long(J.size() - 1)));
        return J[i];
    }
};
/// J(s) = stake·(1 − S(min(s,D))) − ∫_0^min(s,D) S(u) du, on a 0.1 s grid (0.01 s integration); s = D means "never"
/// (the runners' timeout ends the leg at D).
static Oracle oracle(const AnyHazard &tr, double stake, double D)
{
    Oracle o;
    double area = 0.0;
    for (int i = 0; i <= int(std::lround(D / 0.1)); ++i)
    {
        const double s = i * 0.1;
        o.J.push_back(stake * (1.0 - std::exp(tr.log_survival(s))) - area);
        for (int j = 0; j < 10; ++j) area += 0.01 * std::exp(tr.log_survival(s + 0.01 * (j + 0.5)));
    }
    o.j_star = *std::ranges::max_element(o.J);
    // The LAST age within round-off of the maximum: once S has decayed to ~0 the curve is a plateau (stopping later
    // changes nothing), and a plateau that never turns down means "never give up".
    for (std::size_t i = 0; i < o.J.size(); ++i)
        if (o.J[i] >= o.j_star - 1e-9 * std::max(1.0, std::abs(o.j_star))) o.s_star = double(i) * 0.1;
    return o;
}

/// The first age (0.1 s grid) at which decide() gives up; +inf = never before `limit_s`.
template <class H>
static double give_up_age(const H &h, double stake, double limit_s)
{
    for (int i = 0; i <= int(std::lround(limit_s / 0.1)); ++i)
        if (decide(i * 0.1, h, stake).give_up) return i * 0.1;
    return INFINITY;
}

static double draw(const AnyHazard &tr, std::mt19937_64 &rng)   // invert log S(T) = log u
{
    const double target = std::log(std::uniform_real_distribution<double>(1e-300, 1.0)(rng));
    double lo = 0.0, hi = 1e7;
    for (int i = 0; i < 200; ++i)
    {
        const double mid = 0.5 * (lo + hi);
        (tr.log_survival(mid) > target ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

/// One synthetic stall cycle by cycle (100 ms) through StallClock + check(), as the worker runs them: the verdict
/// changes cause at 30 s (PassageWaiting -> NoTarget, still one stall). Returns the robot-seconds value of the stall:
/// stake if it recovered before giving up and before D, minus the time spent.
static double run_cycles(double T, double D, double stake)
{
    StallClock clock;
    const std::uint64_t t0 = 1'000'000;
    for (std::uint64_t ms = 0;; ms += 100)
    {
        const double t = double(ms) / 1000.0;
        if (t >= T and T < D) return stake - T;
        if (t >= D) return -D;
        clock.observe(t < 30.0 ? Cause::PassageWaiting : Cause::NoTarget, "2:cross room_2", "waiting", t0 + ms);
        if (check(clock, "leg 1", "cross", "2:cross room_2", t0 + ms, Hazard::measured(), stake).has_value()) return -t;
    }
}

// ── D. the real interpreter with a host that polls like MissionHost::poll ───────────────────────────────────────────
struct LegHost final : rc::mission::Host
{
    rc::mission::Interpreter *interp = nullptr;
    StallClock *clock = nullptr;
    std::uint64_t now = 0;
    double until_after_s = 1e9;   // an explore's `until` holds after this long
    std::uint64_t started_ms = 0;
    std::optional<std::string> ordinary_failure;   // fail the first poll of every attempt with this (not a give-up)
    int starts = 0;
    bool fresh = false;
    std::optional<std::string> start(const rc::mission::Step &) override
    {
        started_ms = now;
        ++starts;
        fresh = true;
        return std::nullopt;
    }
    rc::mission::LeafStatus poll(const rc::mission::Step &leaf) override
    {
        if (ordinary_failure.has_value() and std::exchange(fresh, false))
            return {.state = rc::mission::LeafState::Failed, .detail = *ordinary_failure};
        const std::string prog = interp->progress();   // exactly MissionHost::poll, the caller's stake included
        if (const auto d = check(*clock, interp->title(), leaf.op, prog.substr(0, prog.find('|')), now, Hazard::measured(),
                                 at_stake_s(interp->replan_s()));
            d.has_value())
        {
            clock->reset();
            return {.state = rc::mission::LeafState::Failed, .detail = d->reason};
        }
        return {};   // the door passage waits for ever; an explore runs until its budget / until
    }
    void cancel(const rc::mission::Step &) override {}
    void say(const std::string &) override {}
    void halt() override {}
    std::optional<rc::mission::Pose> pose() override { return rc::mission::Pose{.room = "room_1"}; }
    std::optional<std::string> current_room() override { return "room_1"; }
    std::optional<double> eval(const rc::mission::Pred &) override
    {
        return double(now - started_ms) / 1000.0 >= until_after_s ? 1.0 : 0.0;
    }
};

struct MissionRun
{
    std::vector<std::string> events;
    std::string status;
    double seconds = 0.0;
    int starts = 0;   // leaf starts (a retry starts the leaf again)
};
static MissionRun run_mission(const std::string &text, double until_after_s = 1e9, double max_s = 1200.0,
                              std::optional<std::string> ordinary_failure = std::nullopt)
{
    MissionRun out;
    auto m = rc::mission::parse_text(text);
    if (not m.has_value())
    {
        out.status = "parse error: " + m.error().message();
        return out;
    }
    LegHost host;
    StallClock clock;
    rc::mission::Interpreter in(host);
    host.interp = &in;
    host.clock = &clock;
    host.until_after_s = until_after_s;
    host.ordinary_failure = std::move(ordinary_failure);
    std::uint64_t now = 1'000'000;
    host.now = now;
    host.started_ms = now;   // an `until` is checked before its step starts
    if (const auto e = in.start(std::move(*m), now); e.has_value())
    {
        out.status = "start error: " + e->message();
        return out;
    }
    for (; in.state() == rc::mission::Interpreter::State::Running and now < 1'000'000 + std::uint64_t(max_s * 1000); now += 100)
    {
        host.now = now;
        in.tick(now);   // service_mission, then …
        const bool running = in.state() == rc::mission::Interpreter::State::Running;
        const std::string prog = in.progress();
        const std::string leaf = running ? prog.substr(0, prog.find('|')) : "";
        const bool explore = leaf.find(":explore") != std::string::npos;
        clock.observe(explore ? Cause::NoTarget : Cause::PassageWaiting, leaf, "x", now);   // … finish_why_cycle
        for (auto &e : in.take_events()) out.events.push_back(std::move(e));
    }
    for (auto &e : in.take_events()) out.events.push_back(std::move(e));
    out.status = in.status();
    out.seconds = double(now - 1'000'000) / 1000.0;
    out.starts = host.starts;
    return out;
}
static bool any_has(const std::vector<std::string> &v, const std::string &s)
{
    return std::ranges::any_of(v, [&](const std::string &e) { return e.find(s) != std::string::npos; });
}

int main(int argc, char **argv)
{
    std::setlocale(LC_ALL, "");   // agents run under es_ES: the replay's from_chars must not care
    const Hazard H = Hazard::measured();
    const double stake = at_stake_s();                               // today's callers: no replan, G = 0
    const double stake_r = at_stake_s(kReplanSecondsPerSuccess);     // a replanning caller at replan_s = 1/ρ
    const double D = kLegValueS;   // the runners' leg timeout: the end of every leg that does not end itself

    // ── A. clock, domain, numerics ──────────────────────────────────────────────────────────────────────────────────
    check(role_of(Cause::PassageWaiting) == Role::Stall and role_of(Cause::NoTarget) == Role::Stall and
              role_of(Cause::NoRoute) == Role::Stall and role_of(Cause::PolicyHold) == Role::Stall,
          "waiting / no target / no route / policy hold are stalls");
    check(role_of(Cause::Driving) == Role::Action and role_of(Cause::Orienting) == Role::Action, "driving / orienting are actions");
    check(role_of(Cause::Halted) == Role::Other and role_of(Cause::MissionWaiting) == Role::Other, "halted, `wait` are not stalls");
    check(in_domain("leg 1", "cross") and in_domain("leg 3s4", "open") and in_domain("leg 2", "close"), "door steps of legs are in");
    check(not in_domain("leg 1", "explore") and not in_domain("look1", "cross") and not in_domain("lookround2", "explore") and
              not in_domain("chat", "cross") and not in_domain("leg 1", "go_to") and not in_domain("leg 1", "approach"),
          "explore / look / chat / go_to / approach are out (C1)");
    check(stake == kLegValueS, "no replanning caller: G = 0, the stake is the leg's V (N1)");
    check(stake_r == kReplanSecondsPerSuccess and at_stake_s(5000.0) == kLegValueS,
          "a replanning caller: V - G = min(V, replan_s), G floored at 0");
    {
        double w = 0.0;
        for (const auto &c : H.c) w += c.weight;
        check(std::abs(w - 1.0) < 1e-9, "mixture weights sum to 1");
        bool mono = true;
        for (double t = 0.0; t < 3600.0; t += 0.5) mono = mono and H(t + 0.5) <= H(t) + 1e-15;
        check(mono, "the measured h(t) is non-increasing (DFR)");
        check(std::abs(H(36000.0) - 1.0 / H.slowest()) < 1e-9 and std::isfinite(H.log_survival(1e6)), "no underflow at 10 h");
        double rel = 0.0;   // h = -d log S / dt
        for (double t : {1.0, 20.0, 80.0, 500.0})
            rel = std::max(rel, std::abs(-(H.log_survival(t + 1e-4) - H.log_survival(t - 1e-4)) / 2e-4 - H(t)) / H(t));
        check(rel < 1e-5, "h is -dlogS/dt");
    }
    {
        StallClock k;
        k.observe(Cause::PassageWaiting, "1:open room_2", "a", 1000);
        k.observe(Cause::NoTarget, "1:open room_2", "b", 5000);
        check(k.age_s(6000).value_or(-1) == 5.0 and k.first_cause() == Cause::PassageWaiting and k.cause() == Cause::NoTarget,
              "a stall runs on across stall causes");
        k.observe(Cause::Orienting, "1:open room_2", "", 7000);
        check(not k.age_s(7000).has_value(), "an action ends the stall");
        k.observe(Cause::NoRoute, "1:open room_2", "", 8000);
        k.observe(Cause::NoRoute, "2:cross room_2", "", 20000);
        check(k.age_s(21000).value_or(-1) == 1.0, "a new step label restarts the stall (satisfied, or an on_fail fallback: M2)");
        check(not check(k, "leg 1", "open", "1:open room_2", 999'000).has_value(),
              "M1: a clock still on another step decides nothing");
        k.observe(Cause::NoRoute, "", "", 30000);
        check(not k.age_s(30000).has_value(), "no mission, no stall");
    }

    // ── B. the rule against the independent oracle, at both stakes ─────────────────────────────────────────────────
    const double t_rule = give_up_age(H, stake, D), t_rule_r = give_up_age(H, stake_r, D);
    for (const auto &[stk, tr_age, who] : {std::tuple{stake, t_rule, "no replan (G = 0)"}, std::tuple{stake_r, t_rule_r, "replan_s = 1/rho"}})
    {
        const auto o = oracle(of(H, "measured"), stk, D);
        std::println("rule, {}: V - G = {:.2f} s -> gives up after {:.1f} s of no eligible action; independent oracle: {:.1f} s",
                     who, stk, tr_age, o.s_star);
        check(std::abs(tr_age - o.s_star) <= 0.2, std::format("{}: under its own model the rule stops where the independent oracle does", who));
        bool early = false;   // bite: never give up while the oracle says continuing still pays
        for (double t = 0.0; t < o.s_star - 0.2; t += 0.5) early = early or decide(t, H, stk).give_up;
        check(not early, std::format("{}: the rule never gives up while the fast components still pay (oracle-checked)", who));
        bool same = true;     // the myopic test h·stake < 1 agrees for this DFR model
        for (double t = 0.0; t < 300.0; t += 0.5)
            if (std::abs(H(t) * stk - 1.0) > 0.01) same = same and (decide(t, H, stk).give_up == (H(t) * stk < 1.0));
        check(same, std::format("{}: for a DFR hazard the look-ahead equals the one-step rule", who));
    }
    check(t_rule > t_rule_r, "a caller that replans is less patient than one that does not");
    // Other SHAPES as the rule's own model: the look-ahead must still be the optimal stopping rule, at both stakes.
    for (const double stk : {stake_r, stake})
        for (const auto &[hz, expect_never] : std::vector<std::pair<AnyHazard, bool>>{
                 {weibull(2.0, 60.0), true},      // rising, E[T] = 53 s < both stakes: waiting only gets better
                 {weibull(2.0, 100.0), false},    // rising, E[T] = 89 s: > 73 s (the oracle quits at once), < 600 s
                 {lognormal(120.0, 0.5), false},  // low hazard first, a bump at ~2-3 min, then falling
                 {lognormal(40.0, 0.8), false}})
        {
            const double horizon = 1e4;   // no deadline: the rule's own model has none
            const auto o = oracle(hz, stk, horizon);
            const double g = give_up_age(hz, stk, horizon - 1.0);
            const bool oracle_never = o.s_star >= horizon - 0.05;
            std::println("  stake {:5.1f} s, rule model {:<28}: rule gives up at {:>7.1f} s, oracle {:>7.1f} s; myopic h(0)·stake = {:.3f}",
                         stk, hz.name, g, oracle_never ? INFINITY : o.s_star, hz(0.0) * stk);
            if (expect_never)
                check(std::isinf(g) and oracle_never,
                      std::format("{} @ {:.0f} s: a hazard rising past 1/stake never gives up (the one-step rule would quit at t=0)", hz.name, stk));
            else
            {
                // Same age, or a numerical PLATEAU: once S < 1e-6 the oracle's J is flat to its 1e-9 tie tolerance and
                // its last arg-max runs to the horizon; then the rule must lose nothing (regret against J*).
                const double gg = std::isinf(g) ? horizon : g;
                const bool same_age = std::abs(gg - o.s_star) <= 0.3;
                const bool plateau = std::exp(hz.log_survival(std::min(gg, o.s_star))) < 1e-6 and o.j_star - o.at(gg) <= 1e-6;
                check(same_age or plateau, std::format("{} @ {:.0f} s: the look-ahead stops where the independent oracle does "
                                                       "(or on its flat tail, regret 0)", hz.name, stk));
            }
        }
    {
        const auto w = weibull(2.0, 60.0);
        check(not decide(1.0, w, stake_r).give_up and w(1.0) * stake_r < 1.0,
              "a rising hazard makes the rule WAIT where the one-step rule h·stake < 1 would quit");
    }

    // ── C. misspecified truths: the measured rule (t_rule) against each truth's oracle ─────────────────────────────
    for (const auto &[stake, t_rule, who] : {std::tuple{stake, t_rule, "no replan (G = 0)"}, std::tuple{stake_r, t_rule_r, "replan_s = 1/rho"}})
    {
    std::println("\nmisspecified truths, {} (rule = measured hazard, stops at {:.1f} s); per 1000 stalls; D = {} s:", who, t_rule, D);
    std::println("  {:<30} {:>9} {:>11} {:>13} {:>10} {:>16} {:>12}   MC(clock) vs exact", "truth", "oracle_t*", "regret_s",
                 "rule-never_s", "good_lost", "stalled_s_saved", "P(T>t_rule)");
    for (const auto &tr : {of(H, "measured"), proportional(H, 2.0), proportional(H, 0.5), of(H.scaled(2.0), "time-scale x2"),
                           of(H.scaled(0.5), "time-scale x0.5"), weibull(2.0, 60.0), weibull(1.5, 200.0), weibull(1.0, 300.0),
                           lognormal(120.0, 0.5), lognormal(40.0, 1.2)})
    {
        const auto o = oracle(tr, stake, D);
        const double S_r = std::exp(tr.log_survival(t_rule)), S_D = std::exp(tr.log_survival(D));
        double saved = 0.0;
        for (double u = t_rule; u < D; u += 0.01) saved += 0.01 * std::exp(tr.log_survival(u + 0.005));
        const double regret = o.j_star - o.at(t_rule), vs_never = o.at(t_rule) - o.at(D);
        std::mt19937_64 rng(11);   // Monte Carlo through the real clock + check()
        const int N = 20000;
        double sum = 0.0, sum2 = 0.0;
        for (int i = 0; i < N; ++i)
        {
            const double v = run_cycles(draw(tr, rng), D, stake);
            sum += v;
            sum2 += v * v;
        }
        const double mean = sum / N, se = std::sqrt(std::max(0.0, sum2 / N - mean * mean) / N);
        const double exact = o.at(t_rule);
        std::println("  {:<30} {:>9.1f} {:>11.3f} {:>13.3f} {:>10.1f} {:>16.0f} {:>12.4f}   {:+.3f} vs {:+.3f} (SE {:.3f})", tr.name,
                     o.s_star >= D - 0.05 ? INFINITY : o.s_star, regret, vs_never, 1000.0 * (S_r - S_D), 1000.0 * saved, S_r,
                     mean, exact, se);
        // The clock path (100 ms cycles; the give-up lands on the first cycle at or past t_rule — < 0.1 s late, which
        // costs at most 0.1·P(T > t_rule) per stall) computes what the integral says.
        check(std::abs(mean - exact) <= 4.0 * se + 0.1 * S_r, std::format("{} @ {:.0f} s: the clock path reproduces the exact value", tr.name, stake));
        if (tr.name == "measured") check(regret <= 0.01, "measured truth: the rule's regret is nil (to the 0.1 s grid)");
    }
    }

    // ── D. the integration path, real interpreter (review I5 + C1) ─────────────────────────────────────────────────
    {
        const auto leg = run_mission("mission \"leg 1\"\n  open room_2\n  cross room_2 retry=2\n  close room_1\n");
        std::println("\nleg 1 (open never offered): {} after {:.1f} s; last event: {}", leg.status, leg.seconds,
                     leg.events.empty() ? std::string("-") : leg.events.back());
        check(any_has(leg.events, "mission 'leg 1': failed at step 1: deadlock: no eligible action for ") and
                  leg.status.starts_with("failed|1|deadlock: "),
              "a stalled leg ends \"mission 'leg 1': failed at step 1: deadlock: …\" (what the runners grep)");
        check(std::abs(leg.seconds - t_rule) <= 0.5, "…at the rule's age, through the real interpreter");
        check(leg.status.find('|', std::string("failed|1|").size()) == std::string::npos, "no '|' inside the outcome");
        check(not any_has(leg.events, "replan"), "the outcome claims nothing about what the caller does next (N1)");

        // N1: the caller's stake travels with the mission.
        const auto rep = run_mission("mission \"leg 1\"\nreplan 73.09s\n  open room_2\n  cross room_2\n");
        std::println("leg 1 with `replan 73.09s`: {} after {:.1f} s", rep.status, rep.seconds);
        check(rep.status.starts_with("failed|1|deadlock: ") and std::abs(rep.seconds - t_rule_r) <= 0.5,
              "a mission that says it replans gives up at the replanning age");

        // N7 (round 3): a tiny replan is ACCEPTED and gives up at the first stalled poll — by the model, not by accident.
        // A caller that says "after a failure I get a success 0.01 s later" values waiting at 0.01 s; h(0)·0.01 ≈ 0.09 < 1,
        // so not waiting is the optimal stop. A lower bound on replan_s would be a threshold with no model behind it.
        const auto tiny = run_mission("mission \"leg 1\"\nreplan 0.01s\n  open room_2\n");
        check(tiny.status.starts_with("failed|1|deadlock: ") and tiny.seconds <= 0.5 and H(0.0) * 0.01 < 1.0,
              "replan 0.01s: the stake is below 1/h(0), so the rule gives up on the first stalled poll");

        // N2: a give-up is NOT retried: retry=2 does not triple the wait.
        const auto rt = run_mission("mission \"leg 3\"\n  cross room_2 retry=2\n  close room_1\n");
        std::println("leg 3 (cross retry=2, never offered): {} after {:.1f} s, {} leaf start(s)", rt.status, rt.seconds, rt.starts);
        check(rt.status.starts_with("failed|1|deadlock: ") and std::abs(rt.seconds - t_rule) <= 0.5 and rt.starts == 1 and
                  not any_has(rt.events, "retry"),
              "a deadlock: outcome is not retried: one attempt, failed at the rule's age (N2)");
        const auto sk = run_mission("mission \"leg 4\"\n  open room_2 on_fail=skip\n  cross room_2 retry=2\n");
        std::println("leg 4 (open on_fail=skip, cross retry=2): {} after {:.1f} s", sk.status, sk.seconds);
        check(any_has(sk.events, "step 1:open room_2: skipped after deadlock: ") and sk.status.starts_with("failed|2|deadlock: ") and
                  std::abs(sk.seconds - 2.0 * t_rule) <= 1.0,
              "a step whose on_fail is skip is skipped on a give-up; the next step gets its own clock (N2)");
        const auto ord = run_mission("mission \"leg 5\"\n  cross room_2 retry=2\n", 1e9, 1200.0, "blocked: no passage");
        std::println("leg 5 (cross retry=2, an ORDINARY failure every attempt): {} after {:.1f} s, {} leaf starts", ord.status,
                     ord.seconds, ord.starts);
        check(ord.starts == 3 and any_has(ord.events, "retry 3/3 after blocked") and ord.status.starts_with("failed|1|blocked"),
              "an ordinary failure is still retried (retry=2 = 3 attempts)");

        // gold_tour's leg: explore (until holds after 100 s — longer than t_rule, all of it NO TARGET), then cross.
        const auto gold = run_mission("mission \"leg 2\"\n  explore room_1 until=explored(room_1)>=0.9 budget_s=300s\n"
                                      "  cross room_2 retry=2\n",
                                      100.0);
        std::println("leg 2 (explore 100 s, then a cross never offered): {} after {:.1f} s", gold.status, gold.seconds);
        check(any_has(gold.events, "step 1:explore room_1: until") and
                  any_has(gold.events, "mission 'leg 2': failed at step 2: deadlock: "),
              "in a leg, the explore is never given up; its cross step is");
        for (const auto &[text, name] : std::vector<std::pair<std::string, std::string>>{
                 {"mission \"chat\"\n  explore room_1 budget_s=15s\n", "explore budget 15 s"},
                 {"mission \"chat\"\n  explore room_1 budget_s=300s\n", "explore budget 300 s"},
                 {"mission \"look1\"\n  explore room_1 budget_s=90s\n", "warm_start look, budget 90 s"},
                 {"mission \"lookround1\"\n  explore room_1 budget_s=90s\n", "warm_start look round, budget 90 s"},
                 {"mission \"leg 9\"\n  explore room_1 budget_s=300s\n", "an explore-only leg, budget 300 s"}})
        {
            const auto r = run_mission(text);
            std::println("  {}: {} after {:.1f} s", name, r.status, r.seconds);
            check(r.status == "completed" and not any_has(r.events, "deadlock"), std::format("{}: completes, never a give-up (C1)", name));
        }
    }

    // ── E. IN-SAMPLE replay of the recorded history (the stalls the hazard was fitted on) ─────────────────────────
    if (argc > 1)
    {
        std::ifstream f(argv[1]);
        std::string line;
        std::getline(f, line);   // run mission type dominant cause dur_s event end_reason leg_status step op
        struct S
        {
            double dur;
            bool recovered;
            std::string status;
        };
        std::map<std::string, std::vector<S>> legs;
        std::vector<std::string> order;
        while (std::getline(f, line))
        {
            std::vector<std::string> a;
            for (std::size_t p = 0, q; p <= line.size(); p = q + 1)
            {
                q = line.find('\t', p);
                if (q == std::string::npos) q = line.size();
                a.push_back(line.substr(p, q - p));
            }
            if (a.size() < 11 or not in_domain(a[1], a[10])) continue;
            double d = 0.0;
            if (std::from_chars(a[5].data(), a[5].data() + a[5].size(), d).ec != std::errc{}) continue;
            const std::string key = a[0] + "/" + a[1];
            if (not legs.contains(key)) order.push_back(key);
            legs[key].push_back({d, a[6] == "recovered", a[8]});
        }
        // All legs of every run, in tour order (N4): a good leg lost also cuts off every later leg of its tour.
        std::map<std::string, std::vector<std::pair<std::string, std::string>>> tours;   // run -> (mission, status)
        // Round 3 (N6): without legs.tsv the later legs a truncated tour loses CANNOT be counted — fail, don't print 0.
        if (argc > 2)
        {
            std::ifstream g(argv[2]);
            std::getline(g, line);   // run mission status
            while (std::getline(g, line))
            {
                const auto t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
                if (t1 == std::string::npos or t2 == std::string::npos) continue;
                tours[line.substr(0, t1)].push_back({line.substr(t1 + 1, t2 - t1 - 1), line.substr(t2 + 1)});
            }
        }
        check(not tours.empty(), std::format("the replay has its legs.tsv (argv[2] = '{}'; tools/stall_hazard.py --legs): "
                                             "without it the later legs a truncated tour loses are not measured",
                                             argc > 2 ? argv[2] : "MISSING"));
        if (not tours.empty())
        for (const auto &[stake, t_rule, who] : {std::tuple{stake, t_rule, "no replan (G = 0)"}, std::tuple{stake_r, t_rule_r, "replan_s = 1/rho"}})
        {
            int stalls = 0, given = 0, good_lost = 0, later_ok_lost = 0;
            double stalled = 0.0, saved = 0.0, cut_off = 0.0;
            std::vector<std::string> lost_names;
            std::map<std::string, bool> truncated;   // runs whose tour a lost good leg ended
            for (const auto &key : order)
            {
                const std::string run = key.substr(0, key.find('/'));
                if (truncated[run])   // this leg never runs: counted in later_ok_lost, its stalls are not "saved"
                {
                    for (const auto &s : legs[key]) ++stalls, stalled += s.dur, cut_off += s.dur;
                    continue;
                }
                bool gone = false;
                for (const auto &s : legs[key])
                {
                    ++stalls;
                    stalled += s.dur;
                    if (gone)
                    {
                        saved += s.dur;   // after a give-up the leg's later stalls never happen
                        continue;
                    }
                    if (s.dur > t_rule)
                    {
                        gone = true;
                        ++given;
                        saved += s.dur - t_rule;
                        // A GOOD LEG LOST = this stall would have recovered and the leg ended OK. A stall the mission
                        // ended anyway (a failed close step after a good crossing, a timeout) only ends sooner.
                        if (s.recovered and s.status == "OK")
                        {
                            ++good_lost;
                            // …and the runner then ENDS THE TOUR: every later OK leg of that run is lost too.
                            truncated[run] = true;
                            const std::string mission = key.substr(key.find('/') + 1);
                            int later = 0;
                            check(tours.contains(run), std::format("replay: run {} of a lost leg is in legs.tsv", run));
                            if (const auto it = tours.find(run); it != tours.end())
                            {
                                // after the LAST leg of that name (warm_start re-issues a leg under the same number)
                                const auto &v = it->second;
                                const auto last = std::ranges::find_last_if(v, [&](const auto &e) { return e.first == mission; });
                                if (not last.empty())
                                    later = int(std::ranges::count_if(std::ranges::subrange(std::next(last.begin()), v.end()),
                                                                      [](const auto &e) { return e.second == "OK"; }));
                            }
                            later_ok_lost += later;
                            lost_names.push_back(std::format("{} ({:.0f} s, +{} later OK legs)", key, s.dur, later));
                        }
                    }
                }
            }
            std::println("\nhistory replay (IN-SAMPLE), {}, give-up at {:.1f} s: {} door-step stalls in {} legs; the rule gives up "
                         "{} legs, {} of them legs that ended OK (= tours truncated), +{} later OK legs of those tours never run; "
                         "stalled time saved {:.0f} s of {:.0f} s ({:.1f} %; the cut-off legs' {:.0f} s of stalls not counted)",
                         who, t_rule, stalls, order.size(), given, good_lost, later_ok_lost, saved, stalled,
                         100.0 * saved / std::max(stalled, 1.0), cut_off);
            for (const auto &n : lost_names) std::println("  good leg lost: {}", n);
        }
        check(not order.empty(), "the history file was read");
    }

    std::println("\n{} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
