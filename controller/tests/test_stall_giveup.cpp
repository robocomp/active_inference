// test_stall_giveup.cpp — the stalled-mission give-up rule (src/stall_giveup.h, CD2).
// Build + run (from controller/; header-only, no Qt/DSR):
//   g++ -std=c++23 -O2 -Wall -Wextra -Isrc tests/test_stall_giveup.cpp -o <out> && <out> [stalls.tsv]
// stalls.tsv = tools/stall_hazard.py <crossing_root> --tsv stalls.tsv (the recorded history; optional, IN-SAMPLE replay).
//
// The synthetic stalls are drawn from hazards DIFFERENT from the one the rule uses: the measured mixture with every
// rate x2 (the world recovers twice as fast as measured) and x1/2 (half as fast). Each synthetic stall is driven cycle
// by cycle through StallClock + decide with the [why] flicker the log shows (MOVING/STOPPED WAITING, a cause change).
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "../src/stall_giveup.h"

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

/// The first age (s, 0.1 s grid) at which the rule gives up; +inf = never within `limit_s`.
static double give_up_age(const Hazard &h, double value_s, double limit_s = 1e5)
{
    for (double t = 0.0; t <= limit_s; t += 0.1)
        if (decide(t, h, value_s).give_up) return t;
    return INFINITY;
}

/// A misspecified truth. TimeScale k: every component's rate x k, h_true(t) = k h(k t) (the world as a whole k times
/// faster). Proportional k: h_true(t) = k h(t), S_true = S^k (the literal "hazard x k").
enum class Family { TimeScale, Proportional };
struct Truth
{
    Hazard h;
    Family family = Family::Proportional;
    double k = 1.0;
    [[nodiscard]] double hazard(double t) const { return family == Family::Proportional ? k * h(t) : h.scaled(k)(t); }
    [[nodiscard]] double survival(double t) const
    {
        return family == Family::Proportional ? std::pow(h.survival(t), k) : h.scaled(k).survival(t);
    }
};

/// Draw a recovery time by inverting S_true(T) = u (S is monotone: bisection; the time-scale family is a mixture).
static double draw(const Truth &tr, std::mt19937_64 &rng)
{
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (tr.family == Family::TimeScale)
    {
        const Hazard h = tr.h.scaled(tr.k);
        double r = uni(rng), acc = 0.0;
        for (const auto &c : h.c)
        {
            acc += c.weight;
            if (r <= acc) return std::exponential_distribution<double>(1.0 / c.mean_s)(rng);
        }
        return std::exponential_distribution<double>(1.0 / h.c.back().mean_s)(rng);
    }
    const double target = std::pow(uni(rng), 1.0 / tr.k);   // S(T) = u^(1/k)
    double lo = 0.0, hi = 1e6;
    for (int i = 0; i < 100; ++i)
    {
        const double mid = 0.5 * (lo + hi);
        (tr.h.survival(mid) > target ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

/// The first age at which an oracle that knows the truth gives up.
static double oracle_age(const Truth &tr, double value_s)
{
    for (double t = 0.0; t <= 1e5; t += 0.1)
        if (tr.hazard(t) * value_s < 1.0) return t;
    return INFINITY;
}

struct Outcome
{
    int n = 0, ok_never = 0, ok_rule = 0, gave_up = 0;
    double t_never = 0.0, t_rule = 0.0;   // stalled seconds
    [[nodiscard]] double value(double V, bool rule) const   // successes x V - stalled seconds (seconds-equivalent)
    {
        return rule ? ok_rule * V - t_rule : ok_never * V - t_never;
    }
};

/// One synthetic stall through the real clock: 100 ms cycles; the verdict flickers STOPPED/MOVING WAITING (the driving
/// bit is not part of the verdict's cause) and turns to NO TARGET at 30 s; the mission step stays the same.
/// Returns the age at which the rule gave up, or +inf if the world came back first (or the deadline hit).
static double run_cycles(double T, double deadline_s, double value_s, const Hazard &rule_h)
{
    StallClock clock;
    const std::uint64_t t0 = 1'000'000;
    clock.observe(Cause::Driving, "1:cross room_2", "", t0 - 100);
    for (std::uint64_t ms = 0;; ms += 100)
    {
        const double t = ms / 1000.0;
        if (t >= T or t >= deadline_s) return INFINITY;
        const Cause c = t < 30.0 ? Cause::PassageWaiting : Cause::NoTarget;
        clock.observe(c, "1:cross room_2", "door passage step cross: waiting", t0 + ms);
        if (decide(clock, rule_h, value_s, t0 + ms).give_up) return clock.age_s(t0 + ms).value_or(0.0);
    }
}

static Outcome simulate(const Truth &truth, const Hazard &rule_h, double value_s, double deadline_s, int n, bool cycles,
                        std::uint64_t seed, bool oracle = false)
{
    std::mt19937_64 rng(seed);
    const double tstar = oracle ? oracle_age(truth, value_s) : give_up_age(rule_h, value_s);
    Outcome o;
    for (int i = 0; i < n; ++i)
    {
        const double T = draw(truth, rng);
        ++o.n;
        const bool ok_never = T < deadline_s;
        o.ok_never += ok_never;
        o.t_never += std::min(T, deadline_s);
        const double g = cycles ? run_cycles(T, deadline_s, value_s, rule_h) : (T > tstar and tstar < deadline_s ? tstar : INFINITY);
        if (std::isfinite(g))
        {
            ++o.gave_up;
            o.t_rule += g;
        }
        else
        {
            o.ok_rule += ok_never;
            o.t_rule += std::min(T, deadline_s);
        }
    }
    return o;
}

int main(int argc, char **argv)
{
    const Hazard H = Hazard::measured();
    const double V = kDefaultValueS;

    // 1. Roles mirror tools/stall_hazard.py.
    check(role_of(Cause::PassageWaiting) == Role::Stall and role_of(Cause::NoTarget) == Role::Stall and
              role_of(Cause::NoRoute) == Role::Stall and role_of(Cause::PolicyHold) == Role::Stall,
          "waiting / no target / no route / policy hold are stalls");
    check(role_of(Cause::Driving) == Role::Action and role_of(Cause::Orienting) == Role::Action and
              role_of(Cause::Escape) == Role::Action,
          "driving / orienting / escaping are actions");
    check(role_of(Cause::Halted) == Role::Other and role_of(Cause::MissionWaiting) == Role::Other,
          "halted and a `wait` step are not stalls");

    // 2. The hazard: weights sum to 1, monotone decreasing, tail = the deadlock rate, finite for a 10 h stall.
    {
        double w = 0.0;
        for (const auto &c : H.c) w += c.weight;
        check(std::abs(w - 1.0) < 1e-9, "mixture weights sum to 1");
        bool mono = true;
        for (double t = 0.0; t < 3600.0; t += 0.5) mono = mono and H(t + 0.5) <= H(t) + 1e-15;
        check(mono, "h(t) is non-increasing (the one-step rule is the optimal stopping rule)");
        check(std::abs(H(36000.0) - 1.0 / H.c[3].mean_s) < 1e-9, "h(10 h) is the deadlock rate, no 0/0");
    }

    // 3. The rule: worth 600 s -> gives up after a derived age; worth more than the deadlock mean -> never.
    const double tstar = give_up_age(H, V);
    std::println("rule: value {} s -> give up after {:.1f} s of no eligible action (h = {:.2e}/s)", V, tstar, H(tstar));
    check(tstar > 60.0 and tstar < 180.0, "a 600 s mission gives up between the 1-min and 3-min marks");
    check(not decide(5.0, H, V).give_up, "a 5 s stall never gives up");
    check(std::isinf(give_up_age(H, 1.05 * H.c[3].mean_s)), "a mission worth more than the deadlock mean never gives up");
    check(give_up_age(H, 300.0) < tstar, "a cheaper mission gives up sooner");

    // 4. The clock.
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
        check(k.age_s(21000).value_or(-1) == 1.0, "a new mission step is progress: the stall restarts");
        k.observe(Cause::NoRoute, "", "", 30000);
        check(not k.age_s(30000).has_value(), "no mission, no stall");
        StallClock g;
        g.observe(Cause::PassageWaiting, "1:open room_2", "door passage step approach: …", 0);
        const auto d = decide(g, H, V, std::uint64_t(tstar * 1000.0) + 100);
        check(d.give_up and d.reason.starts_with("deadlock: ") and d.reason.find('|') == std::string::npos and
                  d.reason.find("WAITING") != std::string::npos,
              "the give-up reason names the cause and carries no '|'");
        std::println("reason: {}", d.reason);
    }

    // 5. Synthetic stalls from MISSPECIFIED hazards (x2, x1/2), through the real clock cycle by cycle. The leg deadline is
    //    the runners' 600 s timeout. A "good leg lost" = the rule gave up on a stall that would have recovered in time.
    std::println("\nsynthetic (rule uses the measured hazard; truth differs), 20000 stalls each, 100 ms cycles:");
    std::println("  truth             oracle_t*  rule_t*  gave_up  good_lost  stalled_s_saved  value(rule)-value(never)  value(oracle)-value(rule)");
    for (const auto fam : {Family::Proportional, Family::TimeScale})
        for (const double k : {2.0, 1.0, 0.5})
        {
            const Truth truth{H, fam, k};
            const auto rule = simulate(truth, H, V, 600.0, 20000, true, 7);
            const auto oracle = simulate(truth, H, V, 600.0, 20000, false, 7, true);   // same seed -> same T draws
            const int lost = rule.ok_never - rule.ok_rule;
            const double dv = rule.value(V, true) - rule.value(V, false);
            const double regret = oracle.value(V, true) - rule.value(V, true);
            const std::string name = std::format("{} x{}", fam == Family::Proportional ? "hazard" : "timescale", k);
            std::println("  {:<16}  {:9.1f}  {:7.1f}  {:7}  {:9}  {:15.0f}  {:24.0f}  {:24.0f}", name, oracle_age(truth, V),
                         tstar, rule.gave_up, lost, rule.t_never - rule.t_rule, dv, regret);
            check(rule.t_rule < rule.t_never, std::format("{}: stalled time is saved", name));
            // EXACT (no sampling noise): the expected gain of giving up at the rule's t*, per stall that reaches t*,
            //   G = E[min(T,D) - t* | T > t*] - V P(T < D | T > t*)   (seconds saved minus successes forgone, in seconds).
            const double D = 600.0, S0 = truth.survival(tstar);
            double saved_s = 0.0;
            for (double t = tstar; t < D; t += 0.01) saved_s += 0.01 * truth.survival(t + 0.005);
            const double G = saved_s / S0 - V * (1.0 - truth.survival(D) / S0);
            std::println("  {:<16}  exact gain of giving up at t*, per stall reaching it: {:+.1f} s "
                         "(P(T>t*) = {:.4f}, P(recover before 600 s | T>t*) = {:.3f})", "", G, S0,
                         1.0 - truth.survival(D) / S0);
            // THE MODEL ARGUMENT, checked against truths the rule does not hold: with a non-increasing true hazard, past
            // the truth's own optimal stopping age every further second is worth less than it costs. So whenever the
            // rule stops no earlier than the oracle (the world is SLOWER than measured), giving up beats waiting out
            // the deadline. When the world is FASTER (oracle later than the rule) nothing is claimed: the loss is
            // reported above, not hidden.
            if (oracle_age(truth, V) <= tstar)
                check(G >= 0.0, std::format("{}: the world is slower than measured, so giving up at t* beats waiting", name));
            if (k == 1.0) check(std::abs(oracle_age(truth, V) - tstar) < 0.05 and G > 0.0, std::format("{}: the true model's rule is the oracle", name));
        }

    // 6. IN-SAMPLE replay of the recorded history (the stalls the hazard was fitted on).
    if (argc > 1)
    {
        std::ifstream f(argv[1]);
        std::string line;
        std::getline(f, line);   // header: run mission type dominant cause dur_s event end_reason leg_status
        struct S { double dur; bool recovered; std::string status; };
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
            if (a.size() < 9) continue;
            double d = 0.0;
            if (std::from_chars(a[5].data(), a[5].data() + a[5].size(), d).ec != std::errc{}) continue;
            const std::string key = a[0] + "/" + a[1];
            if (not legs.contains(key)) order.push_back(key);
            legs[key].push_back({d, a[6] == "recovered", a[8]});
        }
        int stalls = 0, given = 0, good_lost = 0;
        double stalled = 0.0, saved = 0.0;
        std::vector<std::string> lost_names;
        for (const auto &key : order)
        {
            bool gone = false;
            for (const auto &s : legs[key])
            {
                ++stalls;
                stalled += s.dur;
                if (gone) { saved += s.dur; continue; }   // after a give-up the leg's later stalls never happen
                if (s.dur > tstar)
                {
                    gone = true;
                    ++given;
                    saved += s.dur - tstar;
                    if (s.status == "OK") { ++good_lost; lost_names.push_back(std::format("{} ({:.0f} s)", key, s.dur)); }
                }
            }
        }
        std::println("\nhistory replay (IN-SAMPLE): {} stalls in {} legs; rule gives up {} legs, {} of them legs that ended OK;"
                     " stalled time saved {:.0f} s of {:.0f} s ({:.1f} %)", stalls, order.size(), given, good_lost, saved,
                     stalled, 100.0 * saved / std::max(stalled, 1.0));
        for (const auto &n : lost_names) std::println("  good leg lost: {}", n);
        check(stalls > 0, "the history file was read");
    }

    std::println("\n{} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
