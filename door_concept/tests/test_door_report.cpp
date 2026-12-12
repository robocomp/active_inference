// test_door_report — reported evidence in door_concept (spec 2026-12-08-reported-evidence-design.md): the person's door report
// is folded into P(open) as a survival-weighted mixture; perception keeps the last word; each report is scored once.
#include <cmath>
#include <cstdio>
#include <print>
#include <vector>

#include "../src/door_report.h"
#include "../src/door_leaf_channel.h"

namespace
{
int g_fail = 0;
void check(bool ok, const char* what)
{
    if (not ok) { ++g_fail; std::println("  FAIL: {}", what); }
}
double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }
constexpr double kLlr = 1.386294361;   // ln 4: a speaker who is right 80 % of the time
}

int main()
{
    using namespace rc::door;

    // shut_report_lowers_open: no prior opinion, a trusted shut report that has not aged -> P(open) = 0.2
    {
        const double l0 = 0.0, p = sig(l0 + report_logit_term(l0, kLlr, false, 1.0));
        check(std::abs(p - 0.2) < 1e-6, "shut_report_lowers_open: P(open) = 0.2");
        const double po = sig(l0 + report_logit_term(l0, kLlr, true, 1.0));
        check(std::abs(po - 0.8) < 1e-6, "an open report raises it symmetrically to 0.8");
    }
    // report_fades_with_survival: s = 0 -> no term; the survival itself is exp(-rate dt)
    {
        check(report_logit_term(0.7, kLlr, false, 0.0) == 0.0 or std::abs(report_logit_term(0.7, kLlr, false, 0.0)) < 1e-12,
              "report_fades_with_survival: the term is 0 at s = 0");
        check(std::abs(survival(0.0, 1e-3) - 1.0) < 1e-15, "survival at dt = 0 is 1");
        check(std::abs(survival(1000.0, 1e-3) - std::exp(-1.0)) < 1e-12, "survival = exp(-rate dt)");
        check(survival(10.0, 0.0) == 1.0, "a door that never moves keeps the report for ever");
        const double a = report_logit_term(0.0, kLlr, false, 0.8), b = report_logit_term(0.0, kLlr, false, 0.4);
        check(a < b and b < 0.0, "the shift shrinks monotonically as the report ages");
    }
    // fresh_measurement_outweighs_old_report: perception +4, an old shut report at s = 0.3
    {
        const double l0 = 4.0;
        const double p = sig(l0 + report_logit_term(l0, kLlr, false, 0.3));
        check(p > 0.9, "fresh_measurement_outweighs_old_report: P(open) > 0.9");
        check(report_outcome(l0, false) < 0.05, "the shut report scores below 0.05 against perception");
        check(report_outcome(l0, true) > 0.95, "an open report would score above 0.95");
        // no overflow at extreme perception
        const double t = report_logit_term(60.0, kLlr, false, 0.3);
        check(std::isfinite(t) and t <= 0.0, "finite at a saturated perception");
    }
    // report_folded_once_per_stamp: the same stamp polled twice is one term, not two
    {
        const DoorReport r{.stamp = 7, .said_ms = 1000, .says_open = false, .llr = kLlr};
        const std::vector<DoorReport> once{r}, twice{r, r};
        const double rate = 1e-5;
        const double a = folded_logit(0.0, once, 1000 + 10000, rate), b = folded_logit(0.0, twice, 1000 + 10000, rate);
        check(std::abs(a - b) < 1e-15, "report_folded_once_per_stamp: a duplicated stamp changes nothing");
        const DoorReport newer{.stamp = 9, .said_ms = 5000, .says_open = true, .llr = kLlr};
        const std::vector<DoorReport> two{r, newer};
        check(latest_report(two)->stamp == 9, "the latest report per door is the one folded");
        check(folded_logit(0.0, two, 5000, 0.0) > 0.0, "the later, open report wins over the earlier shut one");
        check(not latest_report({}).has_value(), "no report, no term");
        check(folded_logit(1.5, {}, 5000, rate) == 1.5, "no report leaves perception alone");
    }
    // I1: a crossed door reads P(open) through the persistence prior; the same fold applies to it
    {
        const double l0 = std::log(0.9 / 0.1);   // the persistence prior says it is open
        check(sig(l0 + report_logit_term(l0, kLlr, false, 1.0)) < 0.9, "persistence-prior branch: a shut report moves P(open) down");
    }
    // I2: survival from the leaf channel's push hazard (hyperprior 1/600 s) falls with dt
    {
        rc::door::LeafChannel ch;
        const double h = ch.hazard();
        check(std::abs(h - 1.0 / 600.0) < 1e-12, "the leaf hazard starts at its hyperprior, 1/600 s");
        check(survival(60.0, h) > survival(600.0, h) and survival(600.0, h) > survival(6000.0, h), "survival drops as dt grows");
        check(std::abs(survival(600.0, h) - std::exp(-1.0)) < 1e-9, "one run-length gives exp(-1)");
    }
    // I3: two reports about one door are scored one after the other, neither lost
    {
        auto rep = [](std::uint64_t st, std::uint64_t t, bool sc) { return DoorReport{st, t, false, kLlr, sc}; };
        ScoreSlot slot;
        std::vector<DoorReport> rs{rep(5, 1000, false), rep(6, 2000, false)};
        const auto first = slot.next(rs, 9000);
        check(first and first->stamp == 5, "the oldest report is written first");
        check(not slot.next(rs, 9000).has_value(), "the slot is held until LTOM has scored report 5");
        rs[0].scored = true;
        const auto second = slot.next(rs, 9000);
        check(second and second->stamp == 6, "then the next one is written");
        rs.erase(rs.begin());   // LTOM swept node 5; 6 is still pending
        check(not slot.next(rs, 9000).has_value(), "still held while 6 is unscored");
        rs[0].scored = true;
        check(not slot.next(rs, 9000).has_value(), "nothing left to score");
        ScoreSlot early;
        check(not early.next(std::vector<DoorReport>{rep(7, 5000, false)}, 5000).has_value(), "not before it was said");
    }
    std::println("{}", g_fail == 0 ? "test_door_report: PASS" : "test_door_report: FAIL");
    return g_fail == 0 ? 0 : 1;
}
