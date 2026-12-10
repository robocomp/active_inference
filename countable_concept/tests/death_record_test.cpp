// FM1: what an in-room death leaves behind (rc::death_log_prior, common/recall_match/own_deaths.h).
// Tour5 stored 5 false memories (bed_29, chair_326/327, hood_30/31): merged-away, absence-killed and never-measured nodes were all
// kept, at the time-average of their published p (hood_31 died at p 0.05 and was stored at 0.400).
#include <cmath>
#include <cstdio>
#include "../../common/recall_match/own_deaths.h"

static int g_fail = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main()
{
    // a merged-away node is the SAME object as the survivor: no memory of its own, whatever it was worth
    CHECK(not rc::death_log_prior(true, 40.f, 0.95f).has_value());
    // an absence-killed node carries its FINAL posterior (hood_31: p 0.05), not the average of its life (0.400)
    const auto a = rc::death_log_prior(false, 12.f, 0.05f);
    CHECK(a.has_value() and std::abs(std::exp(*a) - 0.05f) < 1e-6f);
    const double life_mean = 0.400;
    CHECK(a.has_value() and std::exp(*a) < 0.5 * life_mean);
    // a real object that died believed keeps its high belief
    const auto b = rc::death_log_prior(false, 30.f, 0.93f);
    CHECK(b.has_value() and std::abs(std::exp(*b) - 0.93f) < 1e-6f);
    // never measured (no look ever updated the belief): the prior alone is not a memory of a seen object
    CHECK(not rc::death_log_prior(false, 0.f, 0.4f).has_value());
    // an undefined belief stores nothing rather than a made-up worth
    CHECK(not rc::death_log_prior(false, 5.f, std::nanf("")).has_value());
    // wired through the owner's record: a stored death offers exactly the stored candidates
    rc::OwnDeaths own;
    rc::RecallCand c; c.cand.uid = 7; c.cand.log_prior = *b;
    own.record(1, c);
    CHECK(own.size() == 1);
    if (g_fail == 0) std::printf("death_record_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
