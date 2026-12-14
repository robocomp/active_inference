// open_attempt_llr: one `open` claim's evidence for the door's existence.
// g++ -std=c++23 -O1 -I/usr/include/eigen3 -Isrc tests/test_open_attempt_llr.cpp -o /tmp/toal && /tmp/toal   (run from door_concept/)
#include "../src/core/existence_update.h"
#include <cmath>
#include <cstdlib>
#include <print>
using rc::door::core::open_attempt_llr;
static int failures = 0;
#define CHECK(x) do { if (not (x)) { ++failures; std::println("FAIL line {}: {}", __LINE__, #x); } } while (false)
int main()
{
    const float l = 3.0f;
    CHECK(open_attempt_llr(true, false, true, l) == l);       // asked, seen open: it exists
    CHECK(open_attempt_llr(true, false, false, l) == -l);     // asked, never seen open
    CHECK(open_attempt_llr(false, true, false, l) == -l);     // nothing that opens is here (clean5's door_4)
    CHECK(open_attempt_llr(false, false, false, l) == 0.0f);  // no request made (unreachable, infeasible): says nothing
    // ★tourDH_p1 door_3 (owner 12-14): open requested at t=0, the swing due at 4.2 s (2.09 rad at 0.5 rad/s). The loop starves: the
    //   leaf's last observation is at 4.4 s (interval 2.4 s, the measured period), the controller's step times out at 12 s with
    //   the belief's p_open 0.0, and the belief reads it open (1.0) at 14 s, its next observations arriving at 13.5 s and 14 s.
    {
        using rc::door::core::OpenAttemptTerm;
        OpenAttemptTerm t;
        double total = t.start(4.2, 0.0f, 4.4, 2.4f, l);                     // judged at the timeout
        std::println("door_3 replay: at the timeout {:+.3f}", total);
        CHECK(std::abs(total) < 0.25f);                                       // the belief has hardly had a look at the swung leaf
        total += t.update(0.0f, 13.5, 2.4f, l);                               // a look, still shut in the belief (it lags)
        std::println("    a look at 13.5 s, belief still shut: {:+.3f}", total);
        total += t.update(1.0f, 14.0, 0.5f, l);                               // seen open
        std::println("    seen open at 14 s: {:+.3f}", total);
        CHECK(total >= 0.0f);                                                 // no penalty in the end (the door opened: +l, as a satisfied open)
        CHECK(std::abs(total - l) < 1e-4f);
        t.freeze();                                                           // the close that follows ends the window...
        CHECK(t.update(0.0f, 30.0, 0.1f, l) == 0.0f);                         // ...the leaf shut again later is not this attempt's evidence
    }
    // a door that truly stays shut, observed fresh at the normal rate (10 looks after the swing was due): penalised as today
    {
        rc::door::core::OpenAttemptTerm t;
        double total = t.start(4.2, 0.0f, 5.4, 0.12f, l);
        std::println("truly shut, 10 fresh looks: {:+.3f}", total);
        CHECK(std::abs(total + l) < 1e-3f);
    }
    std::println("{}", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
