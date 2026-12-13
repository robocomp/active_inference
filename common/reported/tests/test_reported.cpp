// Offline test of common/reported/reported.h (pure report model and the speaker's reliability).
#include "../reported.h"

#include <cmath>
#include <print>
#include <vector>

using namespace rc::reported;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

static void generic_prior_llr()
{
    CHECK(std::abs(report_llr(reliability({})) - 1.386) < 1e-3);
}
static void reliability_learns_both_ways()
{
    const std::vector<double> good(10, 1.0), bad(10, 0.0);
    CHECK(report_llr(reliability(good)) > 2.3);
    CHECK(report_llr(reliability(bad)) < 0.0);
}
static void soft_count()
{
    Reliability r;
    r.score(0.25);
    CHECK(std::abs(r.a - 4.25) < 1e-12 and std::abs(r.b - 1.75) < 1e-12);
}
static void claim_round_trip()
{
    for (const Report& x : {Report{Predicate::door_shut, "door_2"}, Report{Predicate::gone, "mem:41"},
                            Report{Predicate::door_open, "door_1"}, Report{Predicate::moved, "mem:7"}})
    {
        const auto d = decode_claim(encode_claim(x));
        CHECK(d.has_value() and d->predicate == x.predicate and d->target == x.target);
    }
    CHECK(encode_claim(Report{Predicate::door_shut, "door_2"}) == "door_shut|door_2");
    CHECK(encode_claim(Report{Predicate::gone, "mem:41"}) == "gone|mem:41");
    CHECK(family_of(Predicate::door_open) == Family::door and family_of(Predicate::gone) == Family::object);
}
static void unknown_predicate_rejected()
{
    CHECK(not decode_claim("colour|mem:3").has_value());
    CHECK(not decode_claim("gone").has_value());
    CHECK(not decode_claim("gone|").has_value());
    CHECK(not decode_claim("").has_value());
}

int main()
{
    generic_prior_llr();
    reliability_learns_both_ways();
    soft_count();
    claim_round_trip();
    unknown_predicate_rejected();
    if (failures == 0) std::println("test_reported: all passed");
    return failures == 0 ? 0 : 1;
}
