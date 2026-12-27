// Ask when unsure, step 2 (spec 2026-12-27): what a person's answer does, and how views argue against it. Pure.
#include <cmath>
#include <cstdio>
#include "../../common/ask/answers.h"

static int fails = 0;
static void check(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what); fails += not ok; }

using namespace rc::ask;
namespace
{
constexpr double kNats = 4.59512;                       // Beta(99, 1)
constexpr double kRound = 0.05 * 0.05 / 12.0;           // "to the nearest 5 cm"
BeliefHistory history(int views, int unexplained)       // from `views` standpoints, the first `unexplained` of them not explained
{
    BeliefHistory h;
    for (int v = 0; v < views; ++v) { h.look(v ? 1.f : 0.f, {}); if (v < unexplained) h.merged_birth(); }
    return h;
}
Answer width(double v, std::uint64_t stamp) { return {.yes = true, .value = v, .var = kRound, .nats = kNats, .stamp = stamp}; }
int views_to_contest(Answers& a, double log_bf)
{
    for (int v = 1; v <= 100; ++v) { a.look(Asked::w, v > 1 ? 1.0 : 0.0, log_bf); if (a.contested(Asked::w)) return v; }
    return 101;
}
}

int main()
{
    // the armchair of acceptA1: held at 1.90 with a small sigma, really 1.05
    const auto m = answered_marginal({1.90, 0.065 * 0.065}, {1.95, 0.35 * 0.35}, 0.4, {1.05, kRound});
    check(std::abs(m.mean - 1.05) < 0.005 and std::abs(std::sqrt(m.var) - std::sqrt(kRound)) < 0.002, "a wrong confident width is replaced by the stated one");
    const auto s = answered_marginal({1.90, 0.065 * 0.065}, {1.95, 0.35 * 0.35}, 0.4, {1.90, kRound});
    check(std::abs(s.mean - 1.90) < 0.005 and s.var < kRound, "a right width is sharpened");
    const auto f = answered_marginal({1.90, 1e-8}, {1.95, 0.35 * 0.35}, 0.4, {0.2, kRound});
    check(std::isfinite(f.mean) and std::abs(f.mean - 0.2) < 0.02, "both explanations far away: no underflow");

    { Answers a; a.give(Asked::w, width(1.05, 1), history(3, 1)); check(views_to_contest(a, 50) == 6, "u = 0.40: contested on the 6th contradicting view"); }
    { Answers a; a.give(Asked::w, width(1.05, 1), history(2, 0)); check(views_to_contest(a, 50) == 4, "u = 0.25: contested on the 4th"); }
    {
        Answers a; a.give(Asked::w, width(1.05, 1), history(2, 0));
        for (int i = 0; i < 1000; ++i) a.look(Asked::w, 0.0, 50);
        check(not a.contested(Asked::w) and std::abs(a.get(Asked::w)->log_odds - (kNats + std::log(0.25))) < 1e-6, "a parked robot adds one view, however long it stares");
        for (int i = 0; i < 1000; ++i) a.look(Asked::w, 0.0, -3);
        check(std::abs(a.get(Asked::w)->log_odds - kNats) < 1e-9, "the current view is what it says now, not the sum of its frames");
    }
    {
        Answers a; a.give(Asked::w, width(1.05, 1), history(2, 0));
        for (int i = 0; i < 50; ++i) a.look(Asked::w, 1.0, -3);
        check(views_to_contest(a, 50) <= 5, "agreeing views do not bank up trust: a later change is noticed as fast");
        a.give(Asked::w, width(1.05, 2), history(2, 0));
        check(not a.contested(Asked::w), "answered again: no longer contested");
        const int again = views_to_contest(a, 50);
        check(again > 5, "the same answer again: more views before the next question");
        a.give(Asked::w, width(1.60, 3), history(2, 0));
        check(views_to_contest(a, 50) == 4, "a different answer: the old views were not misleading");
    }
    {
        Answers a; a.give(Asked::existence, {.yes = true, .nats = kNats, .stamp = 1}, history(2, 0));
        for (int i = 0; i < 1000; ++i) a.look_from(Asked::existence, i % 2, 50);
        check(not a.contested(Asked::existence) and std::abs(a.get(Asked::existence)->log_odds - (kNats + 2.0 * std::log(0.25))) < 1e-6, "swaying between two places: two words, not a thousand");
        for (int i = 0; i < 20; ++i) a.look_from(Asked::existence, i, -3);
        int v = 0; for (; v < 20 and not a.contested(Asked::existence); ++v) a.look_from(Asked::existence, v, 50);
        check(v == 4, "gone since: the places visited before say so as fast as new ones");
    }
    {
        Answers a, b;
        a.give(Asked::w, width(1.05, 1), history(2, 0)); a.give(Asked::cls, {.yes = true, .nats = kNats, .stamp = 5}, history(2, 0));
        a.relabel_quarter_turn();
        check(not a.has(Asked::w) and a.has(Asked::d) and a.get(Asked::d)->value == 1.05, "a quarter turn: the width follows its side");
        b.give(Asked::cls, {.yes = false, .nats = kNats, .stamp = 7}, history(2, 0)); b.give(Asked::h, width(0.85, 6), history(2, 0));
        a.absorb(b);
        check(not a.get(Asked::cls)->yes and a.has(Asked::d) and a.has(Asked::h), "a merge keeps every answer, the newer of each kind");
        a.release(Asked::d);
        check(not a.has(Asked::d) and not a.contested(Asked::d) and a.get(Asked::d) == nullptr, "a released answer is gone");
    }
    return fails ? 1 : 0;
}
