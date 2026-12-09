// test_tracker_identity.cpp — CH1a: the why-Tracker's identity is the CAUSE alone (src/motion_verdict.h).
// Build + run (from controller/; header-only, no Qt/DSR), through mem_make:
//   see tools/cd2_build/tests/Makefile, target test_tracker_identity.
//
// THE FAULT (task-CH1-report.md): with the control loop CPU-starved at ~9.3 Hz, Policy.MinControlHz=10 chops the policy on
// and off every other cycle, so `driving` ("last command non-zero") flips each cycle while the BINDING CAUSE stays
// PassageWaiting for 115 s. Tracker::update counted a `driving` flip as a change: since-time restarted 463 times, the
// toolbar showed "STOPPED - waiting (0.2 s)" for a 115 s stall, and the heartbeat never fired.
//
// BANDS, stated before the first run (cycle period 91..111 ms, i.e. 9..11 Hz, from a fixed LCG; `driving` flips every cycle
// or at random; cause fixed = PassageWaiting; leg "leg 1" op "cross", the CD2 default hazard and stake):
//   B1  give-up age with `driving` toggling == give-up age with `driving` held false, within ONE cycle (<= 0.12 s).
//       (The StallClock already keys on cause only; this pins that it stays so, with the same stream the Tracker sees.)
//   B2  the Tracker reports exactly 1 `changed` (the first verdict) over the whole stall, however `driving` flips.
//   B3  at give-up, view().duration_ms equals the stall age within ONE cycle (<= 0.12 s), and since_ms() == the first cycle.
//   B4  heartbeat lines: exactly floor(age / 10 s) "still" lines (the user's once-every-10-s), flips or not.
//   B5  a CHANGE OF CAUSE still restarts everything: PassageWaiting -> NoTarget gives changed, a "was" line, since reset.
#include <cmath>
#include <cstdint>
#include <print>
#include <string>
#include <vector>

#include "../src/motion_verdict.h"
#include "../src/stall_giveup.h"

using namespace rc::why;

static int checks = 0, failures = 0;
static void check_(bool ok, const std::string &what)
{
    ++checks;
    if (not ok)
    {
        ++failures;
        std::println("FAIL: {}", what);
    }
}

struct Run
{
    double giveup_age_s = -1;       // StallClock age at the first give-up
    std::uint64_t giveup_ms = 0;
    int changed = 0;
    int heartbeats = 0;
    std::uint64_t view_duration_ms = 0;
    std::uint64_t since_ms = 0;
    std::uint64_t first_ms = 0;
};

enum class Flip { Never, EveryCycle, Random };

static Run run(Flip flip, std::uint64_t seed)
{
    Tracker tracker;
    rc::stall::StallClock clock;
    Run r;
    std::uint64_t now = 5000, lcg = seed;
    for (int i = 0; i < 200000; ++i)
    {
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::uint64_t period = 91 + (lcg >> 33) % 21;   // 91..111 ms
        now += period;
        const bool drv = flip == Flip::Never ? false : flip == Flip::EveryCycle ? (i % 2 == 1) : ((lcg >> 20) & 1);
        Verdict v{.driving = drv, .cause = Cause::PassageWaiting, .detail = "holding at the vantage"};
        if (i == 0) r.first_ms = now;
        const auto e = tracker.update(v, now);
        if (e.changed) ++r.changed;
        if (e.log_line.find("[why] still") != std::string::npos) ++r.heartbeats;
        clock.observe(v.cause, "2:cross room_2", v.detail, now);
        if (r.giveup_age_s < 0 and rc::stall::check(clock, "leg 1", "cross", "2:cross room_2", now).has_value())
        {
            r.giveup_age_s = *clock.age_s(now);
            r.giveup_ms = now;
            r.view_duration_ms = tracker.view(now).duration_ms;
            r.since_ms = tracker.since_ms();
            break;
        }
    }
    return r;
}

int main()
{
    const Run base = run(Flip::Never, 7);
    check_(base.giveup_age_s > 0, "baseline reaches the give-up");
    std::println("baseline: give-up at age {:.2f} s", base.giveup_age_s);
    for (const auto &[flip, name] : {std::pair{Flip::EveryCycle, "every-cycle"}, std::pair{Flip::Random, "random"}})
    {
        const Run r = run(flip, 7);   // same seed => same period stream as the baseline
        std::println("{}: give-up age {:.2f} s, changed {}, heartbeats {}, view {} ms, since {} ms", name, r.giveup_age_s,
                     r.changed, r.heartbeats, r.view_duration_ms, r.since_ms);
        check_(r.giveup_age_s > 0 and std::abs(r.giveup_age_s - base.giveup_age_s) <= 0.12, std::string(name) + " B1: give-up age");
        check_(r.changed == 1, std::string(name) + " B2: exactly one change");
        check_(r.since_ms == r.first_ms and
                   std::abs(double(r.view_duration_ms) / 1000.0 - r.giveup_age_s) <= 0.12,
               std::string(name) + " B3: duration == stall age");
        check_(r.heartbeats == int(r.giveup_age_s / 10.0) or r.heartbeats == int(r.giveup_age_s / 10.0) - 1,
               std::string(name) + " B4: heartbeats once per 10 s");
    }
    // B5: a change of cause still restarts the clock and says what it was.
    {
        Tracker t;
        t.update({.driving = true, .cause = Cause::PassageWaiting, .detail = "a"}, 1000);
        auto e = t.update({.driving = false, .cause = Cause::PassageWaiting, .detail = "a"}, 2000);
        check_(not e.changed and t.since_ms() == 1000, "B5: a driving flip keeps since-time");
        e = t.update({.driving = false, .cause = Cause::NoTarget, .detail = "b"}, 3000);
        check_(e.changed and t.since_ms() == 3000 and e.log_line.find("was WAITING for 2.0 s") != std::string::npos,
               "B5: a cause change restarts and reports the old one");
    }
    std::println("test_tracker_identity: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
