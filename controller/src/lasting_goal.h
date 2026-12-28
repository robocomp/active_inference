#pragma once
/*
 * lasting_goal.h — THE GOAL OF A LASTING ORIENT (2026-12-27, docs/superpowers/plans/2026-12-27-track-person.md).
 *
 * An ordinary Orient looks at a place and ends. A lasting one (Contract::lasting) keeps the robot facing a thing that
 * MOVES until the affordance is preempted, stopped or lost. Its producer estimates the thing on the affordance's
 * feedback node: a state (x, y, vx, vy, … in the room), the time that state is for, and a probability that the thing
 * is still there. This turns them into a heading; the robot's position is never part of the goal.
 *
 * It knows nothing of what is being faced: the attributes' names come in the contract. Pure; no DSR, no Qt.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include <Eigen/Core>

namespace rc
{

struct LastingInput            ///< as read from the feedback node
{
    std::vector<float> state;  ///< x, y, vx, vy (m, m/s, room), then the covariance (xx, xy, yy)
    std::uint64_t stamp_ms = 0;
    float valid = 0.f;         ///< the producer's probability that the thing is still there
};

struct LastingGoal
{
    enum class Verdict { Turn, Hold, Lost };
    Verdict verdict = Verdict::Lost;
    float yaw = 0.f;           ///< the FORWARD heading asked for; the present one unless Turn
};

/// `delay_s`: from the command to the motion. `min_range_m`: nearer than this the bearing says nothing, so Hold.
[[nodiscard]] inline LastingGoal lasting_goal(const std::optional<LastingInput>& in, const Eigen::Vector2f& robot,
                                              float robot_yaw, std::uint64_t now_ms, float delay_s, float min_range_m)
{
    using V = LastingGoal::Verdict;
    // A DEAD PRODUCER, not an absent person: it writes its state every 50 ms cycle whether it sees anything or not, so
    // twenty missed cycles mean the process stopped and nothing on the node will ever change again. Whether the thing is
    // still there is `valid`'s to say, and that is a probability.
    constexpr std::uint64_t kDeadProducerMs = 1000;
    constexpr std::size_t kStateSize = 7;
    if (not in.has_value() or in->state.size() != kStateSize
        or not std::ranges::all_of(in->state, [](float v) { return std::isfinite(v); })
        or not (in->valid >= 0.5f)                       // NaN is not >= either
        or in->stamp_ms + kDeadProducerMs < now_ms)
        return {.verdict = V::Lost, .yaw = robot_yaw};

    const float age_s = now_ms > in->stamp_ms ? float(now_ms - in->stamp_ms) * 1e-3f : 0.f;
    const Eigen::Vector2f at{in->state[0], in->state[1]}, v{in->state[2], in->state[3]};
    const Eigen::Vector2f to = at + v * (age_s + delay_s) - robot;
    if (to.norm() < min_range_m) return {.verdict = V::Hold, .yaw = robot_yaw};
    return {.verdict = V::Turn, .yaw = std::atan2(to.y(), to.x())};
}

}   // namespace rc
