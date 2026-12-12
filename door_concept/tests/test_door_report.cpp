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
    // I3 (final review): two reports by the person about one door are ONE report (the newer supersedes the older, LTOM closes
    // the older unscored): one fold and one score, both the latest's.
    {
        auto rep = [](std::uint64_t st, std::uint64_t t, bool sc) { return DoorReport{st, t, false, kLlr, sc}; };
        std::vector<DoorReport> rs{rep(5, 1000, false), rep(6, 2000, false)};
        const std::vector<DoorReport> latest_only{rs[1]};
        check(folded_logit(0.0, rs, 9000, 1e-4) == folded_logit(0.0, latest_only, 9000, 1e-4),
              "two_reports_one_target: one fold, the latest's");
        ScoreSlot slot;
        const auto first = slot.next(rs, 9000, std::nullopt);
        check(first and first->stamp == 6, "two_reports_one_target: the slot scores the latest report");
        if (first) slot.written(first->stamp);
        check(not slot.next(rs, 9000, 6).has_value(), "the slot is held until LTOM has scored report 6");
        rs[1].scored = true;
        check(not slot.next(rs, 9000, 6).has_value(), "two_reports_one_target: one score; the superseded report 5 is never written");
        ScoreSlot early;
        check(not early.next(std::vector<DoorReport>{rep(7, 5000, false)}, 5000, std::nullopt).has_value(), "not before it was said");
    }
    // M1 (final review): the slot never stalls. A failed update_node is retried; a door node deleted (and recreated without the
    // stamp) before LTOM read it releases the slot. `on_node` is the stamp the door node carries now.
    {
        auto rep = [](std::uint64_t st, std::uint64_t t, bool sc) { return DoorReport{st, t, true, kLlr, sc}; };
        std::vector<DoorReport> rs{rep(6, 2000, false)};
        ScoreSlot slot;
        const auto a = slot.next(rs, 9000, std::nullopt);
        check(a and a->stamp == 6, "slot_retry: offered");
        // update_node failed: written() is not called, the node carries no stamp
        const auto b = slot.next(rs, 9000, std::nullopt);
        check(b and b->stamp == 6, "slot_retry: a failed write is offered again");
        slot.written(6);
        check(not slot.next(rs, 9000, 6).has_value(), "slot_held: written and on the node, LTOM has not scored it");
        // the door node was deleted and recreated: no stamp on it any more
        const auto c = slot.next(rs, 9000, std::nullopt);
        check(c and c->stamp == 6, "slot_release_on_delete: rewritten on the new node");
        slot.written(6);
        rs[0].scored = true;   // LTOM read it
        rs.push_back(rep(8, 3000, false));
        const auto d = slot.next(rs, 9000, 6);
        check(d and d->stamp == 8, "slot_free_after_score: the next report goes in");
    }
    std::println("{}", g_fail == 0 ? "test_door_report: PASS" : "test_door_report: FAIL");
    return g_fail == 0 ? 0 : 1;
}
