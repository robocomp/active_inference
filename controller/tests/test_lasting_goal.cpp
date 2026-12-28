// The goal of a lasting Orient (src/lasting_goal.h): from what its producer says about a moving thing to a heading.
// Build+run (from controller/):
//   g++ -std=c++23 -O1 -Wall -Wextra -I/usr/include/eigen3 tests/test_lasting_goal.cpp -o /tmp/tlg && /tmp/tlg
#include "../src/lasting_goal.h"

#include <limits>
#include <numbers>
#include <print>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); }
}
#define CHECK(x) check((x), __LINE__, #x)

constexpr std::uint64_t kNow = 1'798'411'120'984;
constexpr float kPi = std::numbers::pi_v<float>;
using V = rc::LastingGoal::Verdict;

rc::LastingInput thing(float x, float y, float vx = 0.f, float vy = 0.f, std::uint64_t age_ms = 0, float valid = 1.f)
{
    return {.state = {x, y, vx, vy, 0.01f, 0.f, 0.01f}, .stamp_ms = kNow - age_ms, .valid = valid};
}
rc::LastingGoal goal(const std::optional<rc::LastingInput>& in, float robot_yaw = 0.f, float delay_s = 0.f,
                     Eigen::Vector2f robot = {0.f, 0.f})
{
    return rc::lasting_goal(in, robot, robot_yaw, kNow, delay_s, 0.3f);
}
bool near(float a, float b, float tol = 1e-3f) { return std::abs(std::remainder(a - b, 2.f * kPi)) < tol; }
}   // namespace

int main()
{
    // the FORWARD heading, no quarter turn
    CHECK(goal(thing(2, 0)).verdict == V::Turn and near(goal(thing(2, 0)).yaw, 0.f));
    CHECK(near(goal(thing(0, 2)).yaw, kPi / 2.f));
    CHECK(near(goal(thing(3, 1), 0.f, 0.f, {3.f, -1.f}).yaw, kPi / 2.f));   // from where the robot is

    // where it will be when the wheels turn: 0.2 s old + 0.1 s of delay, at 1 m/s
    CHECK(near(goal(thing(2, 0, 0, 1, 200), 0.f, 0.1f).yaw, std::atan2(0.3f, 2.f)));
    // a stamp slightly ahead of this clock does not predict backwards
    CHECK(near(goal({{.state = {2, 0, 0, 1, 0, 0, 0}, .stamp_ms = kNow + 50, .valid = 1.f}}).yaw, 0.f));

    // it passes behind the robot, +179 to -179 deg: the turn asked for changes by 2 deg, not by 358
    const float a = 179.f * kPi / 180.f;
    const auto g1 = goal(thing(2 * std::cos(a), 2 * std::sin(a)), 0.9f * kPi), g2 = goal(thing(2 * std::cos(a), -2 * std::sin(a)), 0.9f * kPi);
    CHECK(std::abs(std::remainder(g2.yaw - 0.9f * kPi, 2.f * kPi) - std::remainder(g1.yaw - 0.9f * kPi, 2.f * kPi)) < 0.05f);

    // against the body the bearing says nothing: the heading stays
    CHECK(goal(thing(0.2f, 0.f), 1.f).verdict == V::Hold and near(goal(thing(0.2f, 0.f), 1.f).yaw, 1.f));
    CHECK(goal(thing(0.31f, 0.f)).verdict == V::Turn);

    // the producer's own probability ends it
    CHECK(goal(thing(2, 0, 0, 0, 0, 0.49f)).verdict == V::Lost);
    CHECK(goal(thing(2, 0, 0, 0, 0, 0.5f)).verdict == V::Turn);
    // a producer that stopped writing, or never wrote, or writes nonsense
    CHECK(goal(thing(2, 0, 0, 0, 900)).verdict == V::Turn);
    CHECK(goal(thing(2, 0, 0, 0, 1001)).verdict == V::Lost);
    CHECK(goal(std::nullopt).verdict == V::Lost);
    CHECK(goal({{.state = {2, 0, 0, 0, 0, 0}, .stamp_ms = kNow, .valid = 1.f}}).verdict == V::Lost);
    CHECK(goal(thing(std::numeric_limits<float>::quiet_NaN(), 0)).verdict == V::Lost);
    CHECK(goal(thing(2, 0, 0, 0, 0, std::numeric_limits<float>::quiet_NaN())).verdict == V::Lost);
    // ending keeps the heading: nobody turns towards a lost thing
    CHECK(near(goal(std::nullopt, 1.f).yaw, 1.f));

    std::println("test_lasting_goal: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
