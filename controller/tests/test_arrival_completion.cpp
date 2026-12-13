// The close-step loop (2026-12-13, tourDN/DNw): after a crossing `close` is claimed with the robot already at its standpoint
// (door_concept puts the standpoint where the robot stands once it is clear of the swing). The instant-arrival rule completed
// it on the first cycle — before door_concept had seen the claim, so no close request went out — and the outcome was
// "completed without success (attempt 0)"; the controller took it again and only then held the claim and waited for the
// leaf. Arriving completes an affordance on the spot only when arriving IS its goal.
//   g++ -std=c++23 -O0 -fPIC -I/usr/include/eigen3 -I../../common -I../../door_concept/src $(pkg-config --cflags Qt6Core) \
//       -o /tmp/tac test_arrival_completion.cpp -ldsr_api -ldsr_core -lfastcdr -lfastdds $(pkg-config --libs Qt6Core) && /tmp/tac
#include "../src/arrival_completion.h"
#include "door_pragmatics.h"
#include <cstdio>
static int fails = 0;
#define CHECK(name, cond) do { const bool ok_ = (cond); std::printf("%s %s\n", ok_ ? "PASS" : "FAIL", name); if (not ok_) ++fails; } while (0)
int main()
{
    using rc::controller::arrival_alone_completes;
    const rc::DoorPragmaticCfg pg{};
    CHECK("close (the leaf seen shut is the goal): arriving does not complete it", not arrival_alone_completes(rc::door::close_contract(pg)));
    CHECK("cross (crossing progress is the goal): arriving does not complete it", not arrival_alone_completes(rc::door::cross_contract(pg)));
    CHECK("a Reach whose goal is arriving (no goal clause): arriving completes it", arrival_alone_completes(rc::affordance::Contract::reach()));
    CHECK("no contract read (a click, a contract-less producer): arriving completes it", arrival_alone_completes(rc::affordance::Contract{}));
    std::printf(fails ? "test_arrival_completion: %d FAILURE(S)\n" : "test_arrival_completion: ALL PASS\n", fails);
    return fails ? 1 : 0;
}
