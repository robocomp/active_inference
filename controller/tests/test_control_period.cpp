// test_control_period.cpp — the control rate is PRICED, never GATED (owner ruling 2026-12-17, tourEDw_p2).
// Build + run (from controller/; header-only, no Qt/DSR), through mem_make: tools/cd2_build/tests/Makefile, target
// test_control_period.
//
// THE FAULT (tourEDw_p2 controller.log): the look-round left the robot in a kitchen corner where a policy tick cost
// 200-290 ms. The control-period EMA fell below Policy.MinControlHz = 10 and the rate gate in policy_tick held the base on
// 650 ticks over 1m55s until the stall clock gave up — and, held, the robot could never leave the spot that made it slow.
// The period already enters every rollout as latency (C9), so the gate duplicated a model term. It is retired; what makes
// that safe is that the latency carries the MEASURED period, including the slowest cycles.
//
// BANDS, stated before the first run:
//   P1  ControllerParams carries no rate floor at all (the gate's only input is gone).
//   P2  the rollout latency is pose age + command latency + the measured period, exactly.
//   P3  a steady 250 ms loop drives the EMA to 0.25 s within 1e-4 s (so the latency carries the kitchen-corner rate).
//   P4  a single cycle longer than the tick gate's kMaxTickGapS (0.6 s) RESTARTS the EMA at that cycle, never at 0: the
//       slowest cycle must not make the rollouts the least cautious.
//   P5  the first cycle (no previous stamp) leaves the period at 0 (not yet measured).
#include <cmath>
#include <print>
#include <string>

#include "controller_runtime_types.h"
#include "local_policy/control_period.h"
#include "local_policy/policy_tick_gate.h"

static int checks = 0, failures = 0;
static void check(bool ok, const std::string &what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL: {}", what); }
}

template <class P> constexpr bool has_rate_floor = requires(P p) { p.policy_min_control_hz; };

int main()
{
    // P1
    check(not has_rate_floor<ControllerParams>, "P1 ControllerParams has no policy_min_control_hz (the rate gate is gone)");

    // P2
    check(rc::policy::rollout_latency_s(0.03f, 0.06f, 0.27f) == 0.03f + 0.06f + 0.27f, "P2 latency = age + cmd + period");

    // P3 — the kitchen-corner loop
    {
        float ema = 0.f;
        double prev = -1.0, t = 100.0;
        for (int i = 0; i < 200; ++i, t += 0.25) { ema = rc::policy::control_period_ema(ema, prev, t); prev = t; }
        check(std::abs(ema - 0.25f) < 1e-4f, std::format("P3 a 250 ms loop reads 0.25 s (got {:.4f})", ema));
        const float lat = rc::policy::rollout_latency_s(0.f, 0.06f, ema);
        check(std::abs(lat - 0.31f) < 1e-4f, std::format("P3 its rollout latency carries the period (got {:.4f})", lat));
    }
    // P4 — one cycle beyond the tick gate's longest legitimate interval
    {
        const double gap = rc::policy::PolicyTickGate::kMaxTickGapS + 0.1;
        const float ema = rc::policy::control_period_ema(0.05f, 10.0, 10.0 + gap);
        check(std::abs(ema - static_cast<float>(gap)) < 1e-5f,
              std::format("P4 a {:.2f} s cycle restarts the period at itself (got {:.4f}, old code: 0)", gap, ema));
    }
    // P5
    check(rc::policy::control_period_ema(0.f, -1.0, 5.0) == 0.f, "P5 the first cycle leaves the period unmeasured");

    std::println("test_control_period: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
