// control_period.h — C9: the CONTROL PERIOD the policy's rollouts are priced with. Pure (std only).
// The session measures it once per control cycle (ControllerSession::sync_world_state) as an EMA of the cycle-to-cycle
// interval; policy_tick adds it to the rollout latency (the command decided now stays in force one period beyond the data
// it was decided on), so a slower loop is more cautious THROUGH the contact probability itself.
// tests/test_control_period.cpp.
#pragma once

#include "policy_tick_gate.h"

namespace rc::policy
{
/// The EMA after one more control cycle stamped now_s (steady seconds); prev_s < 0 = the first cycle.
[[nodiscard]] inline float control_period_ema(float ema_s, double prev_s, double now_s)
{
    if (prev_s < 0.0) return 0.f;               // the first cycle: not yet measured
    const double dt = now_s - prev_s;
    if (dt <= 0.0) return ema_s;
    // A cycle longer than the tick gate's longest legitimate interval RESTARTS the average at that cycle. It used to restart
    // at 0, which priced the slowest cycle as no period at all; harmless while Policy.MinControlHz held the base below 10 Hz,
    // a hole once that gate was retired (owner ruling 2026-12-17): the slowest cycle must be the most cautious one.
    if (dt > PolicyTickGate::kMaxTickGapS or ema_s <= 0.f) return static_cast<float>(dt);
    return 0.8f * ema_s + 0.2f * static_cast<float>(dt);
}

/// The rollout latency: how old the pose is + send-to-wheels + the control period the command stays in force.
[[nodiscard]] inline float rollout_latency_s(float pose_age_s, float cmd_latency_s, float control_period_s)
{
    return pose_age_s + cmd_latency_s + control_period_s;
}
}   // namespace rc::policy
