// test_door_report_fold — I1 (final review of reported evidence): the person's door report must never complete a PERCEPTUAL goal.
// The open/close contracts complete on door_open_prob (door_pragmatics.h open_contract / close_contract), which
// write_interaction_state publishes from InteractionState::p_open; a Satisfied open/close also feeds the door's existence
// (Existence.ActuationLlr). So p_open / p_open_logit must stay perception-only after the fold; the folded value is a separate
// field that only the offers read.
#include <cmath>
#include <print>
#include <vector>

#include "../src/door_pragmatics.h"

namespace
{
int g_fail = 0;
void check(bool ok, const char* what)
{
    if (not ok) { ++g_fail; std::println("  FAIL: {}", what); }
}
constexpr double kLlr = 1.386294361;   // ln 4: a speaker right 80 % of the time
}

int main()
{
    using namespace rc::door;
    const std::vector<DoorReport> open_said{{.stamp = 7, .said_ms = 1000, .says_open = true, .llr = kLlr}};
    const std::vector<DoorReport> shut_said{{.stamp = 8, .said_ms = 1000, .says_open = false, .llr = kLlr}};

    // report_never_completes_open: perception alone says P(open) = 0.5; a fresh "it is open" report must not lift what the open
    // contract reads (door_open_prob >= 0.70) — only the offers' value moves.
    {
        InteractionState st;
        st.p_open_logit = 0.0;
        st.p_open = 0.5f;
        fold_door_report(st, open_said, 1000, 0.0);
        check(st.p_open_logit == 0.0 and st.p_open == 0.5f, "report_never_completes_open: published P(open) stays perception's 0.5");
        check(st.p_open < 0.70f, "report_never_completes_open: below the open contract's 0.70");
        check(std::abs(st.p_open_reported - 0.8f) < 1e-5f, "the offers see the report: P(open | report) = 0.8");
        check(st.report_stamp == 7, "the folded report is named");
    }
    // report_never_completes_close: perception 0.5, "it is shut" must not bring door_open_prob to the close contract's 0.30
    {
        InteractionState st;
        st.p_open_logit = 0.0;
        st.p_open = 0.5f;
        fold_door_report(st, shut_said, 1000, 0.0);
        check(st.p_open == 0.5f and st.p_open > 0.30f, "report_never_completes_close: published P(open) stays 0.5");
        check(std::abs(st.p_open_reported - 0.2f) < 1e-5f, "the offers see the shut report: 0.2");
    }
    // no report: the offers' value is perception's
    {
        InteractionState st;
        st.p_open_logit = 1.5;
        st.p_open = static_cast<float>(sigmoid(1.5));
        fold_door_report(st, {}, 1000, 0.0);
        check(st.p_open_logit_reported == 1.5 and st.p_open_reported == st.p_open, "no report: reported == perception");
        check(st.report_stamp == 0, "no report named");
    }
    // the contracts still read door_open_prob (the perception-only value)
    {
        const rc::DoorPragmaticCfg pg{};
        check(open_contract(pg).goal.front().attr == "door_open_prob" and close_contract(pg).goal.front().attr == "door_open_prob",
              "open/close complete on door_open_prob");
    }
    std::println("{}", g_fail == 0 ? "test_door_report_fold: PASS" : "test_door_report_fold: FAIL");
    return g_fail == 0 ? 0 : 1;
}
