// vantage_action + reaim_on_anchor (controller_anchor_servo.h; door-passable spec step 2, 2026-11-05): at the vantage of an
// open door the passage always has an action. warm61 leg 3 stood 9 min: the anchor put the opening 0.46 m to the side
// (within ±0.44 failed), the servo would not start, the route had arrived — nothing was commanded.
// Build+run (from controller/; relative_pose.h pulls dsr_api.h, hence Qt/fastdds — as test_anchor_servo.cpp):
//   Q=/usr/include/x86_64-linux-gnu/qt5; g++ -std=c++23 -O1 -I/usr/include/eigen3 -I../common -Isrc
//     -I$Q -I$Q/QtCore -I$Q/QtGui -I$Q/QtWidgets -fPIC tests/test_vantage_action.cpp -o /tmp/tva
//     -lfastdds -lfastcdr -lQt5Core && /tmp/tva          (one line)
#include "../src/controller_anchor_servo.h"
#include "../src/local_policy/goal_adapter.h"   // route_goal_step: the REAL goal sequencer the door route is driven with

#include <cmath>
#include <numbers>
#include <print>
#include <string_view>
#include <vector>
#include <algorithm>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); }
}
#define CHECK(x) check((x), __LINE__, #x)

rc::interaction::RelPose anchor(float x, float y, float yaw)
{
    rc::interaction::RelPose r;
    r.x = {x, y, yaw};
    r.P = Eigen::Matrix3f::Identity() * 1e-4f;
    return r;
}
}  // namespace

int main()
{
    using rc::VantageAction;
    // warm61_reaims: open, seen, before the plane, 0.46 m off a 0.88 m opening, route arrived
    {
        const auto g = rc::anchor_cross_geometry(anchor(0.46f, 1.58f, 0.0f));
        const bool within = std::abs(g.e) < 0.5f * 0.88f;
        CHECK(not within);
        CHECK(rc::vantage_action(false, true, true, g.s < 0.f, within, true, true, true) == VantageAction::ReAim);
        const auto goal = rc::reaim_on_anchor(g);
        CHECK(std::abs(goal.p_robot.x() - 0.46f) < 1e-5f and std::abs(goal.p_robot.y()) < 1e-5f);
        CHECK(std::abs(goal.yaw_robot) < 1e-6f);
        // standing at the goal (the anchor seen from there) puts the robot on the axis
        const auto g2 = rc::anchor_cross_geometry(anchor(0.46f - goal.p_robot.x(), 1.58f - goal.p_robot.y(), 0.0f));
        CHECK(std::abs(g2.e) < 1e-5f);
    }
    // a rotated anchor: the goal heading is the normal's, the goal point is on the axis at the current progress
    {
        const auto g = rc::anchor_cross_geometry(anchor(0.3f, 1.5f, 0.2f));
        const auto goal = rc::reaim_on_anchor(g);
        CHECK(std::abs(goal.yaw_robot - 0.2f) < 1e-6f);
        const Eigen::Vector2f A(0.3f, 1.5f);
        CHECK(std::abs(g.a.dot(goal.p_robot - A)) < 1e-5f);          // on the normal line through the opening
        CHECK(std::abs(g.n.dot(goal.p_robot - A) - g.s) < 1e-5f);    // at the same progress s
    }
    // no_mouth_holds_only_when_placed (clean50, 2026-11-11): placed in front of the opening (near side, within, facing) the
    // robot holds for the mouth; off-axis or misfaced it re-aims first — holding where no view through the door is possible
    // waited 8m47s for a mouth that could not appear
    CHECK(rc::vantage_action(false, true, false, true, true, true, true, true) == VantageAction::HoldNoMouth);
    CHECK(rc::vantage_action(false, false, true, true, true, true, true, true) == VantageAction::HoldNoMouth);
    CHECK(rc::vantage_action(false, true, false, true, false, true, true, true) == VantageAction::ReAim);    // off-axis: re-aim
    CHECK(rc::vantage_action(false, true, false, true, false, false, true, true) == VantageAction::ReAim);   // clean50: e -0.56, 117 deg
    CHECK(rc::vantage_action(false, true, false, true, true, false, true, true) == VantageAction::ReAim);    // misfaced: re-aim
    CHECK(rc::vantage_action(false, true, false, true, false, true, true, false) == VantageAction::RouteDrives);   // stale anchor: no re-aim
    // past_plane_never_reaims
    CHECK(rc::vantage_action(false, true, true, false, false, true, true, true) == VantageAction::RouteDrives);
    // engaged_servo_wins
    CHECK(rc::vantage_action(true, false, false, false, false, false, true, true) == VantageAction::Servo);
    CHECK(rc::vantage_action(false, true, true, true, true, true, false, true) == VantageAction::Servo);
    // route_not_arrived_drives
    CHECK(rc::vantage_action(false, true, true, true, false, true, false, true) == VantageAction::RouteDrives);
    // stale_anchor_never_reaims (final review I2): a stale robot-frame anchor composed with the CURRENT pose drags the goal
    // with the robot — no re-aim until the anchor is fresh again
    CHECK(rc::vantage_action(false, true, true, true, false, true, true, false) != VantageAction::ReAim);
    // facing alone failing also re-aims once the route has arrived
    CHECK(rc::vantage_action(false, true, true, true, true, false, true, true) == VantageAction::ReAim);

    // ── FACE THE DOOR (2026-11-15; chat_e2e20 `cross door_25`: robot 1.45 m in front, heading -176 deg, 50+ s idle) ──────────
    // At the vantage with the route arrived, the robot faces AWAY: the anchor is stale, so vantage_action says RouteDrives and nothing
    // drove. face_decision is the passage's own turn: the goal is the DOOR's heading (robot forward + the anchor's heading_err), the
    // turn runs until the servo's start condition (|heading_err| < 90) holds, and a blocked arc is a REPORT, never a wait.
    using rc::FaceKind;
    constexpr float kPi = std::numbers::pi_v<float>;
    constexpr float kD = kPi / 180.f;
    const float door_yaw = -kPi / 2.f;                      // the door normal's forward heading
    const auto route_drives_stale = rc::vantage_action(false, true, false, true, true, false, true, false);   // the e2e20 verdict
    CHECK(route_drives_stale == VantageAction::RouteDrives);
    // start at -176 deg off the door: Turn, commanded to the door's heading
    {
        const float yaw = door_yaw + 176.f * kD;                       // the body's forward heading
        const float err = rc::interaction::wrap_pi(door_yaw - yaw);   // the anchor's heading_err (CCW from forward to the normal)
        const auto d = rc::face_decision(route_drives_stale, true, yaw, err, false, false);
        CHECK(d.kind == FaceKind::Turn);
        CHECK(std::abs(rc::interaction::wrap_pi(d.yaw - door_yaw)) < 1e-4f);
    }
    // the first cycle turned it to 80 deg off with the anchor still stale: STILL turning (the 90 deg boundary no longer stops it)
    {
        const float yaw = door_yaw + 80.f * kD, err = rc::interaction::wrap_pi(door_yaw - yaw);
        const auto d = rc::face_decision(route_drives_stale, true, yaw, err, true, false);
        CHECK(d.kind == FaceKind::Turn);
        CHECK(std::abs(rc::interaction::wrap_pi(d.yaw - door_yaw)) < 1e-4f);
        // ...but a turn that has not begun is not started for an error the servo already accepts
        CHECK(rc::face_decision(route_drives_stale, true, yaw, err, false, false).kind == FaceKind::Proceed);
    }
    // facing it with a fresh anchor: the servo / re-aim own the decision
    CHECK(rc::face_decision(VantageAction::Servo, true, 0.f, 0.1f, true, false).kind == FaceKind::Proceed);
    CHECK(rc::face_decision(VantageAction::ReAim, true, 0.f, 3.f, true, false).kind == FaceKind::Proceed);
    CHECK(rc::face_decision(VantageAction::HoldNoMouth, true, 0.f, 0.1f, true, false).kind == FaceKind::Proceed);
    // route not arrived: it drives
    CHECK(rc::face_decision(VantageAction::RouteDrives, false, 0.f, 3.f, false, false).kind == FaceKind::Proceed);
    // the arc is blocked: a REPORT toward the door's heading, not a wait (and not a turn), whether or not the turn had begun
    CHECK(rc::face_decision(VantageAction::RouteDrives, true, 0.f, 3.f, false, true).kind == FaceKind::Report);
    CHECK(rc::face_decision(VantageAction::RouteDrives, true, 0.f, 1.7f, true, true).kind == FaceKind::Report);

    // CD1 (bedpilot2_P03): the route's progress says "arrived at the vantage" for ever, even after the passage handed the cross back and
    // the body backed 5 m away: the servo (not in front of the opening), the route (index past its vantage) and the policy ("at the
    // vantage - waiting") all waited. Whether the body still HOLDS the vantage is geometry: its distance ALONG the door's axis.
    {
        const Eigen::Vector2f door(0.f, 0.f), vantage(0.f, 1.75f);
        const float tol = 0.25f;
        CHECK(rc::vantage_held(Eigen::Vector2f(0.f, 1.80f), door, vantage, tol));        // standing on it
        CHECK(rc::vantage_held(Eigen::Vector2f(0.2f, 1.75f), door, vantage, tol));       // 0.2 m off to the side
        CHECK(rc::vantage_held(Eigen::Vector2f(1.2f, 1.75f), door, vantage, tol));       // re-aim slide along the wall: s unchanged
        CHECK(rc::vantage_held(Eigen::Vector2f(0.f, 0.9f), door, vantage, tol));         // nearer than the vantage: held (as before)
        CHECK(not rc::vantage_held(Eigen::Vector2f(-0.19f, 5.05f), door, vantage, tol)); // the logged state: s 5.05 m, e -2.24 m
        CHECK(not rc::vantage_held(Eigen::Vector2f(0.f, 2.1f), door, vantage, tol));
    }

    // CD1 round 1 (1+2): the latch -> rewind -> drive -> arrive path of drive_door_route, run on the real decisions (vantage_rewind_index,
    // vantage_held, route_goal_step) with a kinematic body standing in for the policy: it moves toward the goal and the policy reports
    // Arrived only inside tol_xy of it (local_policy.cpp goal_reached). Truth is geometry: door at the origin, vantage 1.75 m out
    // (inside door_concept's 1.47-2.0 band), body left 5.05 m out (bedpilot2_P03).
    {
        const Eigen::Vector2f door(0.f, 0.f), vantage(0.f, 1.75f);
        const float tol = 0.25f;                            // goal_threshold: the Place goal's tol_xy AND the held test's tolerance
        std::vector<rc::policy::RouteWaypoint> goals;
        for (float y = 3.5f; y > 1.75f; y -= 0.5f) goals.push_back({Eigen::Vector2f(0.f, y), std::nullopt});
        goals.push_back({vantage, 1.5f});
        const int vg = static_cast<int>(goals.size());
        goals.push_back({Eigen::Vector2f(0.f, 0.f), std::nullopt});   // through leg: the aperture and beyond
        const auto run = [&](bool fixed) -> std::pair<bool, Eigen::Vector2f>
        {
            Eigen::Vector2f body(-0.19f, 5.05f);            // backed off after the hand-back
            int index = vg;                                  // the latch: the route had arrived before the passage repositioned
            for (int cycle = 0; cycle < 400; ++cycle)
            {
                const bool held = rc::vantage_held(body, door, vantage, tol);
                if (fixed) index = rc::vantage_rewind_index(index, vg, false, held);
                const bool at_vantage = index >= vg;        // route_reached_vantage
                if (at_vantage) { if (cycle > 0 and held) return {true, body}; continue; }   // at the vantage: the servo/policy take it from here
                auto st = rc::policy::route_goal_step(goals, 1, index, false, tol, 0.1f);
                if (not st.goal.has_value()) break;
                const Eigen::Vector2f to = st.goal->goal.p - body;
                if (to.norm() <= tol) st = rc::policy::route_goal_step(goals, 1, index, true, tol, 0.1f), index = st.index;   // Arrived
                else body += to.normalized() * std::min(0.1f, to.norm());
            }
            return {false, body};
        };
        const auto before = run(false);   // dc2d06d7: the latch says "at the vantage" and nothing ever drives
        CHECK(not before.first and (before.second - Eigen::Vector2f(-0.19f, 5.05f)).norm() < 1e-6f);
        const auto after = run(true);
        CHECK(after.first);
        CHECK(rc::vantage_held(after.second, door, vantage, tol));        // termination: arrival (<= tol_xy) implies held, even at 1 tol
        CHECK((after.second - vantage).norm() <= tol + 1e-4f);
        // at exactly tol (r = tol) included; strictly beyond rewinds:
        CHECK(not rc::vantage_held(Eigen::Vector2f(0.f, 1.75f + 1.001f * tol), door, vantage, tol));
        // the implication for ANY pose inside the arrival disc, centre and axis arbitrary (Cauchy-Schwarz): sweep the disc
        for (const Eigen::Vector2f c : {Eigen::Vector2f(0.f, 0.f), Eigen::Vector2f(0.45f, -0.3f)})
            for (int k = 0; k < 360; ++k)
                for (float r : {0.f, 0.5f * tol, tol})
                {
                    const Eigen::Vector2f p = vantage + r * Eigen::Vector2f(std::cos(k * 0.0174533f), std::sin(k * 0.0174533f));
                    CHECK(rc::vantage_held(p, c, vantage, tol));
                }
        // no rewind when held, when the route has no vantage, or before it arrived
        CHECK(rc::vantage_rewind_index(vg, vg, false, true) == vg);
        CHECK(rc::vantage_rewind_index(vg, vg, true, false) == vg);
        CHECK(rc::vantage_rewind_index(vg - 2, vg, false, false) == vg - 2);
        CHECK(rc::vantage_rewind_index(vg + 1, vg, false, false) == vg - 1);
    }

    std::println("{}/{} checks passed", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
