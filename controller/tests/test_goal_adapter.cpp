// Task 8 (local-motion policy): the controller ↔ policy adapter (src/local_policy/goal_adapter.h).
// Build+run (from controller/; relative_pose.h pulls rt_twist.h → dsr_api.h, hence Qt/fastdds on the line):
//   Q=/usr/include/x86_64-linux-gnu/qt5; g++ -std=c++23 -O1 -Wall -Wextra -I/usr/include/eigen3 -I../common -Isrc
//     -I$Q -I$Q/QtCore -I$Q/QtGui -I$Q/QtWidgets -fPIC tests/test_goal_adapter.cpp src/local_policy/cost_to_go.cpp -o /tmp/tga
//     -lfastdds -lfastcdr -lQt5Core && /tmp/tga          (one line)
#include "../src/local_policy/goal_adapter.h"
#include "../src/controller_relative_motion.h"
#include "../src/controller_anchor_servo.h"
#include "../src/local_policy/cost_to_go.h"

#include <cmath>
#include <random>
#include <format>
#include <string>
#include <cstdio>
#include <numbers>

using namespace rc::policy;
constexpr float kPi = std::numbers::pi_v<float>;

static int fails = 0;
#define CHECK(name, cond) do { const bool ok_ = (cond); std::printf("%s %s\n", ok_ ? "PASS" : "FAIL", name); if (not ok_) ++fails; } while (0)
static bool near(float a, float b, float tol = 1e-4f) { return std::abs(a - b) <= tol; }
static float wrapf(float a) { return std::remainder(a, 2.f * kPi); }

int main()
{
    // ---- 1. the ONE pose conversion: the controller's theta faces theta + pi/2 (GridPlanner / RelativeMotion)
    {
        const ControllerRobotPose r{.pos = {1.5f, -2.f}, .theta = 0.f};
        const Pose2 p = to_policy_pose(r);
        CHECK("pose: theta 0 -> yaw pi/2", near(p.yaw, kPi / 2.f));
        CHECK("pose: position copied", near(p.p.x(), 1.5f) and near(p.p.y(), -2.f));
        // the policy's forward (cos yaw, sin yaw) is the controller's forward (-sin theta, cos theta)
        const ControllerRobotPose r2{.pos = {0.f, 0.f}, .theta = 0.7f};
        const Pose2 p2 = to_policy_pose(r2);
        const Eigen::Vector2f f_pol(std::cos(p2.yaw), std::sin(p2.yaw));
        const Eigen::Vector2f f_ctl = rc::RelativeMotion::forward(r2.theta);
        CHECK("pose: the policy's forward == RelativeMotion::forward(theta)", (f_pol - f_ctl).norm() < 1e-5f);
    }

    // ---- 2. ROT SIGN: a CCW policy w turns the robot CCW in the session's command convention.
    //   The session's send_speed_command(adv, side, rot) is CCW-positive (theta increases): RelativeMotion's "turn +90"
    //   (left, CCW) sends rot > 0, step_orient sends k*(target - theta), and trajectory_controller.cpp's align branch states
    //   it. (The tracker's own out.rot is the opposite, hence the session's `rot = -control_output.rot`; that negation is
    //   the tracker's, not the base's.)
    {
        const auto cmd = to_session_command(0.2f, +0.5f);
        CHECK("sign: policy w +0.5 (CCW) -> session rot > 0", cmd.rot > 0.f);
        CHECK("sign: adv = v, side = 0 (differential)", near(cmd.adv, 0.2f) and cmd.side == 0.f);
        // cross-check against code that drives the live base: RelativeMotion's CCW (left) turn
        rc::RelativeMotion rm;
        const auto steps = rc::RelativeMotion::parse("turn 90");
        const auto free = [](const Eigen::Vector2f&, float) { return true; };
        const auto inside = [](const Eigen::Vector2f&) { return true; };
        CHECK("sign: RelativeMotion accepts 'turn 90'", steps.has_value() and not rm.start(*steps, {0.f, 0.f}, 0.f, 0, free, inside).has_value());
        const auto rcmd = rm.step({0.f, 0.f}, 0.f, 10, free);
        CHECK("sign: RelativeMotion's left (CCW) turn sends rot > 0, same sign as the policy's CCW w", rcmd.rot > 0.f and cmd.rot * rcmd.rot > 0.f);
        // kinematic closure: integrate the session convention (theta += rot dt) and read the policy yaw back
        const float dt = 0.1f;
        ControllerRobotPose r{.pos = {0.f, 0.f}, .theta = 0.3f};
        const float yaw0 = to_policy_pose(r).yaw;
        r.theta += cmd.rot * dt;
        CHECK("sign: the policy yaw advances by +w dt", near(wrapf(to_policy_pose(r).yaw - yaw0), 0.5f * dt, 1e-5f));
        CHECK("sign: a CW policy w gives session rot < 0", to_session_command(0.f, -0.3f).rot < 0.f);
    }

    // ---- 3. Doorway goal from the MEASURED gap (robot frame RelPose) -> room frame, goal points past_m beyond the centre
    {
        const ControllerRobotPose robot{.pos = {1.f, 2.f}, .theta = 0.3f};
        rc::interaction::RelPose gap;
        gap.x = Eigen::Vector3f(0.1f, 1.0f, 0.2f);        // centre 0.1 right, 1.0 ahead; wall yaw 0.2 rad
        const float width = 0.90f, r_ins = 0.23f;
        const RoomGap g = gap_in_room(gap, width, robot);
        // the gap centre in the room: robot.pos + R(theta) (x, y)
        const Eigen::Vector2f c_exp = robot.pos + Eigen::Rotation2Df(robot.theta) * Eigen::Vector2f(0.1f, 1.0f);
        CHECK("doorway: centre in the room frame", (g.centre - c_exp).norm() < 1e-5f);
        const Eigen::Vector2f n_robot(-std::sin(0.2f), std::cos(0.2f));
        CHECK("doorway: normal = R(theta) n_robot (unit)", (g.normal - Eigen::Rotation2Df(robot.theta) * n_robot).norm() < 1e-5f and near(g.normal.norm(), 1.f));
        GoalAdapterParams prm; prm.past_m = 2.0f; prm.inscribed_radius_m = r_ins;
        ControllerTargetInfo t; t.node_name = "aff_door_2_cross"; t.from_affordance = true; t.room_pos = {9.f, 9.f};
        const auto spec = goal_for_target(t, robot, g, GoalMode::Cross, false, prm);
        CHECK("doorway: a cross with a gap gives a goal", spec.has_value());
        if (spec)
        {
            CHECK("doorway: kind Doorway, p = gap centre, normal, width", spec->goal.kind == Goal::Kind::Doorway
                  and (spec->goal.p - g.centre).norm() < 1e-5f and (spec->goal.normal - g.normal).norm() < 1e-5f and near(spec->goal.width, width));
            bool all_past = not spec->points.empty(), lateral_ok = true;
            const Eigen::Vector2f a(g.normal.y(), -g.normal.x());
            for (const auto& q : spec->points)
            {
                all_past = all_past and near((q - g.centre).dot(g.normal), 2.0f, 1e-4f);
                lateral_ok = lateral_ok and std::abs((q - g.centre).dot(a)) <= 0.5f * width - r_ins + 1e-4f;
            }
            CHECK("doorway: every goal point lies 2 m past the gap centre along its normal", all_past);
            CHECK("doorway: goal points span the lateral room the body's centre has (half width - inscribed)", lateral_ok and spec->points.size() > 1);
        }
        // the corridor the doorway field may cross: the far side is NOT in the planner's room map (the door passage corridor
        // ends 2.0 m past the aperture), so the goal line 2.25 m past it would be unreachable without it
        const Eigen::Vector2f a_dir(g.normal.y(), -g.normal.x());
        CHECK("corridor: the goal line is inside it", in_doorway_corridor(g, g.centre + 2.25f * g.normal, 1.0f, 2.3f, r_ins));
        CHECK("corridor: the gap centre is inside it", in_doorway_corridor(g, g.centre, 1.0f, 2.3f, r_ins));
        CHECK("corridor: a point where the body's centre cannot pass (beside a jamb) is not",
              not in_doorway_corridor(g, g.centre + 0.30f * a_dir, 1.0f, 2.3f, r_ins));
        CHECK("corridor: beyond its far end is not", not in_doorway_corridor(g, g.centre + 2.5f * g.normal, 1.0f, 2.3f, r_ins));
        const RoomGap narrow{g.centre, g.normal, 0.40f};   // narrower than the body: no corridor at all
        CHECK("corridor: an opening narrower than the body has none", not in_doorway_corridor(narrow, g.centre, 1.0f, 2.3f, r_ins));
        // identity: a re-measured gap (centre 2 cm off, width 3 cm wider — a different number of seed points) is the same goal
        const RoomGap g2{g.centre + Eigen::Vector2f(0.02f, 0.f), g.normal, width + 0.03f};
        const auto spec2 = goal_for_target(t, robot, g2, GoalMode::Cross, false, prm);
        CHECK("identity: a re-measured gap is the same doorway goal", spec and spec2 and same_goal(*spec, *spec2));
        // I3: the controller places the line at standoff + 2 tol_xy — real slack beyond the protocol's through (s >= standoff):
        // a gap estimate drifting FORWARD by tol_xy/2 moves the line with it, and through still comes first (no deadlock)
        {
            const float standoff = 2.0f, tol = 0.25f;
            GoalAdapterParams q = prm; q.tol_xy = tol; q.past_m = standoff + 2.f * tol;
            const auto s0 = doorway_goal(g, q);
            const RoomGap drifted{g.centre + 0.5f * tol * g.normal, g.normal, g.width};
            const auto s1 = doorway_goal(drifted, q);
            const Eigen::Vector2f through_pt = drifted.centre + standoff * drifted.normal;   // where the protocol completes
            const float line_ahead = (s1.points.front() - through_pt).dot(g.normal);
            CHECK("I3: after a tol/2 forward drift the goal line is still >= 1.5 tol beyond the protocol's through point", line_ahead >= 1.5f * tol - 1e-4f);
            CHECK("I3: a tol/2 drift is the same goal (no rebuild)", same_goal(s0, s1));
        }
        CHECK("doorway: a cross with no measured gap gives no goal", not goal_for_target(t, robot, std::nullopt, GoalMode::Cross, false, prm).has_value());
    }

    // ---- 4. Heading goal for an orient target; Place goals for a reach (with / without facing)
    {
        const ControllerRobotPose robot{.pos = {2.9f, 1.05f}, .theta = 0.f};   // at the standpoint (Live fix 4: orient turns there)
        ControllerTargetInfo t; t.room_pos = {3.f, 1.f}; t.yaw_rad = 0.4f;
        GoalAdapterParams prm;
        const auto o = goal_for_target(t, robot, std::nullopt, GoalMode::Orient, false, prm);
        CHECK("orient: Heading goal", o.has_value() and o->goal.kind == Goal::Kind::Heading);
        // ONE convention (Task 8 ruling 2): target.yaw_rad is the FORWARD heading for orient and reach alike
        CHECK("orient: yaw = target.yaw_rad (the forward heading, as the contract writers fill it)", o and o->goal.yaw and near(wrapf(*o->goal.yaw - 0.4f), 0.f));
        CHECK("orient: holds the robot's position", o and (o->goal.p - robot.pos).norm() < 1e-6f and o->points.size() == 1);
        const auto pf = goal_for_target(t, robot, std::nullopt, GoalMode::Place, true, prm);
        // a REACH standpoint's yaw_rad is a FACING yaw (GridPlanner: forward = +x at 0): no quarter turn
        CHECK("place: facing yaw = target.yaw_rad", pf and pf->goal.kind == Goal::Kind::Place and pf->goal.yaw and near(*pf->goal.yaw, 0.4f));
        CHECK("place: p = standpoint", pf and (pf->goal.p - t.room_pos).norm() < 1e-6f);
        const auto pn = goal_for_target(t, robot, std::nullopt, GoalMode::Place, false, prm);
        CHECK("place: no facing -> no yaw", pn and not pn->goal.yaw.has_value());
        const auto lk = lockon_heading_goal(t, robot, prm);
        CHECK("lock-on: Heading toward the object (the standpoint's facing yaw)", lk.goal.kind == Goal::Kind::Heading and lk.goal.yaw and near(*lk.goal.yaw, 0.4f));
    }

    // ---- 4b. ONE YAW CONVENTION, pinned on the contract writers' own formula: a "face the door" yaw is
    //   atan2(door - standpoint) (common/nbv/viewpoint_score.h:787/821, door_concept's NBV reach) or the room bearing of the
    //   ray toward the door (door_fitter.cpp:203/212, the Orient hypothesis azimuth). Either way the policy goal must point
    //   AT the door, and a robot whose controller theta faces the door (forward = RelativeMotion::forward(theta)) satisfies it.
    {
        const Eigen::Vector2f stand(1.f, -0.5f), door(3.f, 2.5f);
        const float contract_yaw = std::atan2(door.y() - stand.y(), door.x() - stand.x());
        ControllerTargetInfo t; t.room_pos = stand; t.yaw_rad = contract_yaw;
        const ControllerRobotPose robot{.pos = stand, .theta = 0.f};
        GoalAdapterParams prm;
        const Eigen::Vector2f to_door = (door - stand).normalized();
        for (const GoalMode m : {GoalMode::Orient, GoalMode::Place})
        {
            const auto g = goal_for_target(t, robot, std::nullopt, m, true, prm);
            const bool ok = g and g->goal.yaw and (Eigen::Vector2f(std::cos(*g->goal.yaw), std::sin(*g->goal.yaw)) - to_door).norm() < 1e-5f;
            CHECK(m == GoalMode::Orient ? "one yaw: an orient contract yaw for 'face the door' points the policy AT the door"
                                        : "one yaw: a reach facing yaw for 'face the door' points the policy AT the door", ok);
        }
        // the controller's theta that faces the door, through the ONE conversion, is the goal heading
        const float theta = facing_yaw_to_theta(contract_yaw);
        CHECK("one yaw: facing_yaw_to_theta -> RelativeMotion::forward(theta) points at the door",
              (rc::RelativeMotion::forward(theta) - to_door).norm() < 1e-5f);
        CHECK("one yaw: to_policy_pose(theta) recovers the contract yaw", near(wrapf(to_policy_pose({stand, theta}).yaw - contract_yaw), 0.f));
    }

    // ---- 4c. a continuous ROUTE through the policy: waypoints as successive Place goals (Task 8 ruling 1)
    {
        const std::vector<RouteWaypoint> wps{{{0.f, 0.f}, std::nullopt}, {{2.f, 0.f}, 0.7f}, {{2.f, 2.f}, 1.2f}};
        auto r = route_goal_step(wps, 1, 0, false, 0.25f, 0.06f);
        CHECK("route: index 0, not finished, a Place goal at waypoint 0", not r.finished and r.index == 0 and r.goal
              and r.goal->goal.kind == Goal::Kind::Place and (r.goal->goal.p - wps[0].pos).norm() < 1e-6f and near(r.goal->goal.tol_xy, 0.25f));
        CHECK("route: an intermediate waypoint holds no heading (even if it has one)", r.goal and not r.goal->goal.yaw);
        r = route_goal_step(wps, 1, 0, true, 0.25f, 0.06f);
        CHECK("route: Arrived advances to the next waypoint", r.index == 1 and r.goal and (r.goal->goal.p - wps[1].pos).norm() < 1e-6f
              and not r.goal->goal.yaw);
        r = route_goal_step(wps, 1, 1, true, 0.25f, 0.06f);
        CHECK("route: the FINAL waypoint keeps the route's end heading", r.index == 2 and r.goal and r.goal->goal.yaw and near(*r.goal->goal.yaw, 1.2f));
        r = route_goal_step(wps, 1, 2, true, 0.25f, 0.06f);
        CHECK("route: Arrived on the last one finishes the route (no goal)", r.finished and not r.goal);
        r = route_goal_step(wps, 2, 2, true, 0.25f, 0.06f);
        CHECK("route: with 2 laps the tour starts again at waypoint 0", not r.finished and r.index == 3 and r.goal
              and (r.goal->goal.p - wps[0].pos).norm() < 1e-6f);
        r = route_goal_step(wps, 2, 4, true, 0.25f, 0.06f);
        CHECK("route: the last waypoint of the LAST lap keeps the end heading", r.index == 5 and r.goal and r.goal->goal.yaw and near(*r.goal->goal.yaw, 1.2f));
        CHECK("route: an empty tour is finished at once", route_goal_step({}, 1, 0, false, 0.25f, 0.06f).finished);
    }

    // ---- 4d. Task 3d (rtD1e leg 5) + fix round 1: the odometry turn sign is a BELIEF about a PERSISTENT FAULT, not a latch.
    //      sigmas: odometry relative heading over the interval sy; the pose's own heading std st (published by room_concept —
    //      rtD1e: p50 0.0086 rad, rising to 0.16-0.18 rad at the relocalisation jumps); odometry displacement sp; correction size sc.
    {
        const float dt = 0.1f, w = 0.4f, sy = 0.013f * std::sqrt(dt), st = 0.0086f, sp = 0.006f, sc = 0.064f;
        std::mt19937 rng(7); std::normal_distribution<float> nz(0.f, 1.f);
        const float sn = std::sqrt(sy * sy + 2.f * st * st);
        // (review C-1) a LONG stretch with no turning evidence — straight driving / parked, 2000 noisy intervals — never Blinds
        {
            TurnSignBelief c; bool ever = false;
            for (int k = 0; k < 2000; ++k)
            {
                const float th = 0.001f * nz(rng);                       // odometry turn noise, straight
                c.update(th, k % 2 ? 0.03f : 0.f, th + sn * nz(rng), k % 2 ? 0.03f : 0.f, sy, st, sp, sc);
                ever = ever or c.flipped();
            }
            std::printf("   3d r1: 2000 straight/parked intervals: P(flipped) %.2e, ever Blind: %d\n", c.p_flipped(), int(ever));
            CHECK("3d r1: >= 1000 straight/parked intervals never Blind (no drift toward 1/2)", not ever and c.p_flipped() < 0.02f);
        }
        TurnSignBelief c;
        for (int k = 0; k < 10; ++k) c.update(w * dt, 0.f, w * dt + sn * nz(rng), 0.f, sy, st, sp, sc);
        CHECK("3d: consistent turning is never 'flipped'", not c.flipped());
        // rtD1e 439.98-440.17 (xy variant): odometry turning right, the pose's yaw RISING, x/y jumping ~0.08 m per interval, the
        // published heading std at the jump 0.16 rad
        { TurnSignBelief r; for (int k = 0; k < 3; ++k) r.update(-0.02f, 0.f, +0.048f, 0.083f, sy, 0.16f, sp, sc);   // from the PRIOR
          std::printf("   3d: rtD1e correction, xy variant: P(flipped) %.4f\n", r.p_flipped());
          CHECK("3d: the rtD1e relocaliser correction (xy variant) does not Blind", not r.flipped()); }
        // yaw-only variant: no translation residual; the published heading std rises as room_concept doubts (0.05 rad between jumps)
        { TurnSignBelief r; for (int k = 0; k < 3; ++k) r.update(-0.02f, 0.f, +0.048f, 0.f, sy, 0.05f, sp, sc);   // from the PRIOR
          std::printf("   3d: rtD1e correction, yaw-only variant: P(flipped) %.4f\n", r.p_flipped());
          CHECK("3d: the rtD1e correction (yaw-only variant) does not Blind", not r.flipped()); }
        // a genuine sustained flip under turning is caught within the stated time (1 interval at w 0.4 rad/s, normal pose noise)
        TurnSignBelief f = c; int trip = -1;
        for (int k = 0; k < 6; ++k) { f.update(w * dt, 0.f, -w * dt + sn * nz(rng), 0.f, sy, st, sp, sc); if (f.flipped() and trip < 0) trip = k + 1; }
        std::printf("   3d: true flip caught after %d interval(s)\n", trip);
        CHECK("3d: a sustained true flip under turning is caught within 3 intervals", trip > 0 and trip <= 3);
        // a TRUE flip followed by HELD intervals (no turning evidence) stays Blind — a persistent fault is not repaired by waiting
        TurnSignBelief held = f;
        for (int k = 0; k < 100000; ++k) held.update(0.f, 0.f, sn * nz(rng), 0.f, sy, st, sp, sc);
        CHECK("3d r1: a true flip stays Blind through 100000 held intervals (no repair by waiting)", held.flipped());
        // ... and the PROBE turn settles it the other way for a FALSE Blind: agreeing turning intervals end it
        TurnSignBelief fb;                                                 // at the prior: a contradicting burst Blinds
        for (int k = 0; k < 2; ++k) fb.update(w * dt, 0.f, -w * dt, 0.f, sy, st, sp, sc);
        for (int k = 0; k < 500; ++k) fb.update(0.f, 0.f, sn * nz(rng), 0.f, sy, st, sp, sc);   // held
        const bool blind_before = fb.flipped();
        int probe = 0;
        while (fb.flipped() and probe < 40) { const float tp = 0.1f * dt; fb.update(tp, 0.f, tp + sn * nz(rng), 0.f, sy, st, sp, sc); ++probe; }
        std::printf("   3d r1: a false Blind ended by the probe (w 0.1 rad/s) after %d intervals\n", probe);
        CHECK("3d r1: a false Blind ... stays Blind while held", blind_before);
        CHECK("3d r1: ... and the probe turn (w_min_eff 0.1 rad/s) ends it within one plan horizon (10 intervals)", not fb.flipped() and probe <= 10);
        // while the belief is certain the probe stops (it would buy nothing): confirmed at P(S) >= 1 - prior
        // (ruling) a TRUE flip must not probe for ever: once the probe's OWN evidence reaches what one probe horizon is built to give
        // (E = sum 2 theta^2 / sigma_n^2 over the probe intervals, scaled to one horizon) the probe has answered "flipped" —
        // EMERGENCY. Stated time: one probe horizon (1 s = 10 intervals here) plus noise.
        {
            const float h = 1.0f; TurnSignBelief tf = held; tf.set_probing(true); int k = 0;
            for (; k < 100 and not tf.probe_decisive(h); ++k)
            { const float th = (k / 10 % 2 ? -1.f : 1.f) * 0.1f * dt; tf.update(th, 0.f, -th + sn * nz(rng), 0.f, sy, st, sp, sc, dt); }
            std::printf("   3d ruling: a true flip's probe is decisive after %d intervals (%.1f s)\n", k, k * dt);
            // stated time (fix round 2, measured over 200 seeds in the reviewer's harness: worst 24 intervals = 2.4 s): <= 3 horizons
            CHECK("3d ruling: a true flip — the probe becomes decisive (EMERGENCY) within 3 horizons", tf.probe_decisive(h) and k <= 30);
            TurnSignBelief ff;                                        // a false Blind from a burst, then probed
            for (int j = 0; j < 2; ++j) ff.update(w * dt, 0.f, -w * dt, 0.f, sy, st, sp, sc, dt);
            ff.set_probing(true); bool ever = false;
            for (int j = 0; j < 40 and ff.flipped(); ++j)
            { const float th = (j / 10 % 2 ? -1.f : 1.f) * 0.1f * dt; ff.update(th, 0.f, th + sn * nz(rng), 0.f, sy, st, sp, sc, dt); ever = ever or ff.probe_decisive(h); }
            CHECK("3d ruling: a false Blind is never declared an emergency, and the probe still ends it", not ever and not ff.flipped());
        }
        // a TRUE flip under the same probe stays Blind: the probe's turns contradict the odometry again (alternating directions)
        TurnSignBelief tp = held;
        for (int k = 0; k < 40; ++k) { const float th = (k / 10 % 2 ? -1.f : 1.f) * 0.1f * dt; tp.update(th, 0.f, -th + sn * nz(rng), 0.f, sy, st, sp, sc); }
        CHECK("3d r1: a TRUE flip under alternating probe turns stays Blind", tp.flipped());
    }

    // ---- 4e. Task 3d fix round 2 (re-review): CRITICAL-1 float saturation; M-2 parked jitter diffusion
    {
        const float dt = 0.1f, sy = 0.013f * std::sqrt(dt), sp = 0.006f, sc = 0.064f;
        std::mt19937 rng(3); std::normal_distribution<float> nz(0.f, 1.f);
        // CRITICAL-1: the rtD1e yaw-only correction at an UN-inflated heading std (0.0086) Blinds (the probe's job); the state
        // must not saturate — the probe under a SOUND sign must end it, however many contradicting intervals came first
        for (int n : {4, 20})
        {
            const float st = 0.0086f, sn = std::sqrt(sy * sy + 2.f * st * st);
            TurnSignBelief r; for (int k = 0; k < n; ++k) r.update(-0.02f, 0.f, +0.048f, 0.f, sy, st, sp, sc, dt);
            r.set_probing(true); int j = 0; bool dec = false;
            for (; j < 5000 and r.flipped(); ++j) { const float th = (j / 10 % 2 ? -1.f : 1.f) * 0.1f * dt; r.update(th, 0.f, th + sn * nz(rng), 0.f, sy, st, sp, sc, dt); dec = dec or r.probe_decisive(1.f); }
            std::printf("   3d r2: yaw-only x%d ended by the sound-sign probe after %d intervals\n", n, j);
            CHECK("3d r2 C-1: no saturation — the sound-sign probe ends a deep false Blind", not r.flipped() and j < 5000);
            CHECK("3d r2 C-1: ... and never declares it an emergency", not dec);
        }
        // M-2: parked, sound sign — odometry turn jitter (uncorrelated with the pose) must not diffuse the belief up to Blind
        for (float wn : {0.002f, 0.01f})
        {
            int hits = 0;
            for (int s = 0; s < 20; ++s)
            {
                std::mt19937 r2(100 + s); TurnSignBelief c; const float st = 0.0086f, sn = std::sqrt(sy * sy + 2.f * st * st);
                for (long k = 0; k < 100000 and not c.flipped(); ++k) c.update(wn * dt * nz(r2), 0.f, sn * nz(r2), 0.f, sy, st, sp, sc, dt);
                hits += c.flipped();
            }
            std::printf("   3d r2 M-2: parked jitter %.3f rad/s: %d/20 runs Blind within 100000 intervals (2.8 h)\n", wn, hits);
            CHECK("3d r2 M-2: parked jitter never diffuses to Blind (2.8 h x 20 runs)", hits == 0);
        }
        // I-1: a TRUE flip, then held (exact zero turn, and parked jitter): stays Blind BY THE MODEL
        {
            const float st = 0.0086f, sn = std::sqrt(sy * sy + 2.f * st * st);
            TurnSignBelief f; for (int k = 0; k < 3; ++k) f.update(0.04f, 0.f, -0.04f + sn * nz(rng), 0.f, sy, st, sp, sc, dt);
            TurnSignBelief a = f, b = f;
            for (long k = 0; k < 200000; ++k) { a.update(0.f, 0.f, sn * nz(rng), 0.f, sy, st, sp, sc, dt); b.update(0.001f * nz(rng), 0.f, sn * nz(rng), 0.f, sy, st, sp, sc, dt); }
            CHECK("3d r2 I-1: a true flip stays Blind through 200000 held intervals (zero turn)", a.flipped());
            CHECK("3d r2 I-1: ... and through 200000 parked-jitter intervals", b.flipped());
        }
    }

    // ---- 4d'. TIME-ALIGNED (review fix 2.2, kept): the pose's heading change over [t_a, t_b] (its own time base) against the
    //   odometry integrated over the SAME interval. A turn REVERSAL with a 250 ms pose lag must not trip; a true sign inversion
    //   must trip within 3 turning intervals.
    {
        const double tick = 0.05, lag = 0.25; const float a_rot = 0.5f / 0.259f, w0 = 0.5f;
        auto run = [&](float odo_sign, int* trip_after) {
            TurnSignBelief c; std::vector<OdoSample> hist; double yaw_true = 0.0; float w = w0; double prev_pose_t = -1.0; float prev_pose_yaw = 0.f;
            std::vector<std::pair<double, double>> yaw_hist;
            int turning_intervals = 0; *trip_after = -1; bool ever = false;
            for (int k = 0; k < 120; ++k)
            {
                const double t = k * tick;
                const float target = t < 2.0 ? w0 : -w0;
                const float step = a_rot * float(tick);
                w = w < target ? std::min(target, w + step) : std::max(target, w - step);
                yaw_true += w * tick;
                yaw_hist.push_back({t, yaw_true});
                hist.push_back({t, odo_sign * w, 0.f});
                const double tp = t - lag;
                if (tp < 0.0) continue;
                float yp = 0.f;
                for (const auto& [ts, y] : yaw_hist) if (ts <= tp + 1e-9) yp = float(y);
                if (prev_pose_t >= 0.0)
                {
                    const float dtp = float(tp - prev_pose_t);
                    c.update_interval(hist, prev_pose_t, tp, yp - prev_pose_yaw, 0.f, 0.013f * std::sqrt(dtp), 0.0086f, 0.006f, 0.064f);
                    ++turning_intervals;
                    ever = ever or c.flipped();
                    if (c.flipped() and *trip_after < 0) *trip_after = turning_intervals;
                }
                prev_pose_t = tp; prev_pose_yaw = yp;
            }
            return ever;
        };
        int trip = -1;
        CHECK("3d aligned: a reversal under a 250 ms pose lag never reads as flipped", not run(+1.f, &trip));
        CHECK("3d aligned: a true sign inversion is detected", run(-1.f, &trip));
        CHECK("3d aligned: ...within 3 turning intervals", trip > 0 and trip <= 3);
    }

    // ---- 4f. review fix 2, item 1: a policy-tick HOLD is an interruption (PolicyTickGate)
    {
        PolicyTickGate gate;
        CHECK("gate: the first tick restarts", gate.on_tick(10.0));
        CHECK("gate: a tick 50 ms later continues", not gate.on_tick(10.05));
        gate.on_hold();                                               // a 0.1 s odometry-stale hold
        CHECK("gate: the tick after a 0.1 s hold interrupts (well under the 0.5 s gap rule)", gate.on_tick(10.15));
        CHECK("gate: and the next one continues", not gate.on_tick(10.2));
        CHECK("gate: a 0.6 s gap with no hold noted still interrupts", gate.on_tick(10.8));
    }

    // ---- 4h. Live fix 2 ruling 2: does a trap disc meet the measured doorway's corridor? (only an opening the body fits)
    {
        const RoomGap g{{0.f, 0.f}, {0.f, 1.f}, 0.80f};
        CHECK("trap/corridor: a disc in the doorway mouth meets it", disc_meets_doorway_corridor(g, {0.f, -0.3f}, 0.32f, 1.0f, 2.55f, 0.23f, 0.568f));
        CHECK("trap/corridor: a disc 1 m to the side does not", not disc_meets_doorway_corridor(g, {1.2f, -0.3f}, 0.32f, 1.0f, 2.55f, 0.23f, 0.568f));
        CHECK("trap/corridor: a disc touching the corridor's edge does", disc_meets_doorway_corridor(g, {0.17f + 0.30f, 0.5f}, 0.32f, 1.0f, 2.55f, 0.23f, 0.568f));
        const RoomGap narrow{{0.f, 0.f}, {0.f, 1.f}, 0.50f};   // narrower than the body: no evidence that it fits
        CHECK("trap/corridor: an opening narrower than the body vetoes nothing", not disc_meets_doorway_corridor(narrow, {0.f, -0.3f}, 0.32f, 1.0f, 2.55f, 0.23f, 0.568f));
    }

    // ---- 4i. Live fix 4 ruling 1: an ORIENT with a standpoint goes TO it first (Place WITH the contract's yaw) when the robot is
    //   farther than the arrival tolerance; only there does it turn in place (Heading). tourP8: aff_door_2_open at (0.51,
    //   0.86) yaw +1.57 was turned to at (-0.64, 1.89), 58 deg off the door normal.
    {
        ControllerTargetInfo t; t.room_pos = {0.51f, 0.86f}; t.yaw_rad = 1.5708f;
        GoalAdapterParams prm; prm.tol_xy = 0.25f;
        const ControllerRobotPose far{.pos = {-0.64f, 1.89f}, .theta = 0.f};
        const auto g1 = goal_for_target(t, far, std::nullopt, GoalMode::Orient, false, prm);
        CHECK("orient far: a Place goal at the standpoint WITH the contract's yaw", g1 and g1->goal.kind == Goal::Kind::Place
              and (g1->goal.p - t.room_pos).norm() < 1e-6f and g1->goal.yaw and near(*g1->goal.yaw, 1.5708f));
        const ControllerRobotPose there{.pos = {0.55f, 0.80f}, .theta = 0.f};
        const auto g2 = goal_for_target(t, there, std::nullopt, GoalMode::Orient, false, prm);
        CHECK("orient there: a Heading goal, turning in place", g2 and g2->goal.kind == Goal::Kind::Heading and near(*g2->goal.yaw, 1.5708f)
              and (g2->goal.p - there.pos).norm() < 1e-6f);
    }
    // ---- 4i'. Task O (gold9 leg 1): the orient completes on the AFFORDANCE's precondition probability, not on a place tolerance.
    //   The robot 0.18 m short of the open target (inside tol_xy), facing 0 deg; door_reach_prob (P(in band) x P(facing)) = 0.75
    //   < the approach contract's 0.90 => the goal keeps pulling to the target pose (Place WITH yaw, tolerance shrunk
    //   continuously by P/complete_at); at P >= complete_at => Heading (turn in place); at the target with P high => immediately.
    {
        ControllerTargetInfo t; t.room_pos = {-0.57f, 2.86f}; t.yaw_rad = 1.56f;
        GoalAdapterParams prm; prm.tol_xy = 0.25f;
        const ControllerRobotPose shy{.pos = {-0.58f, 2.68f}, .theta = 0.f};
        const OrientPrecondition low{.p = 0.75f, .complete_at = 0.90f}, high{.p = 0.95f, .complete_at = 0.90f};
        const auto g1 = goal_for_target(t, shy, std::nullopt, GoalMode::Orient, false, prm, low);
        CHECK("orient O: 0.18 m short, P 0.75 < 0.90 -> Place goal at the target pose with its yaw",
              g1 and g1->goal.kind == Goal::Kind::Place and (g1->goal.p - t.room_pos).norm() < 1e-6f and g1->goal.yaw and near(*g1->goal.yaw, 1.56f));
        CHECK("orient O: the arrival tolerance shrinks with P (the pull survives being inside tol_xy)",
              g1 and g1->goal.tol_xy < 0.18f and g1->goal.tol_xy > 0.f);
        const auto g2 = goal_for_target(t, shy, std::nullopt, GoalMode::Orient, false, prm, high);
        CHECK("orient O: P >= completion -> Heading, turning in place", g2 and g2->goal.kind == Goal::Kind::Heading);
        const ControllerRobotPose on{.pos = t.room_pos, .theta = 0.f};
        const auto g3 = goal_for_target(t, on, std::nullopt, GoalMode::Orient, false, prm, high);
        CHECK("orient O: at the target with P high -> Heading immediately", g3 and g3->goal.kind == Goal::Kind::Heading);
        CHECK("orient O: settled predicate", orient_settled(shy, t, prm, high) and not orient_settled(shy, t, prm, low)
              and orient_settled(shy, t, prm, std::nullopt) and not orient_settled({.pos = {0.f, 0.f}, .theta = 0.f}, t, prm, std::nullopt));
    }
    // ---- 4i'b. 2026-12-27: the turn of an orient is asked about only at its standpoint (tours ES/ET/EU gave up a sofa approach
    //   metres short of it). Tour EU: robot at (1.31,-0.11), sofa_5's standpoint (2.43,-2.74); no precondition clause.
    {
        ControllerTargetInfo t; t.from_affordance = true; t.room_pos = {2.43f, -2.74f}; t.yaw_rad = -kPi;
        GoalAdapterParams prm; prm.tol_xy = 0.25f;
        const ControllerRobotPose passing{.pos = {1.31f, -0.11f}, .theta = -0.5f * kPi}, there{.pos = {2.35f, -2.60f}, .theta = 0.f};
        CHECK("orient EU: 2.9 m from the standpoint -> not settled, the turn is not judged there", not orient_settled(passing, t, prm, std::nullopt));
        const auto g = goal_for_target(t, passing, std::nullopt, GoalMode::Orient, false, prm, std::nullopt);
        CHECK("orient EU: ...and it is driven to the standpoint", g and g->goal.kind == Goal::Kind::Place and (g->goal.p - t.room_pos).norm() < 1e-6f);
        CHECK("orient EU: at the standpoint -> settled, the turn is judged", orient_settled(there, t, prm, std::nullopt));
    }
    // ---- 4i''. Task O fix round 1: the precondition comes from the active contract's OWN clause; the goal is toward the PUBLISHED
    //   target with the repair as an admissible substitute only; Place completes on the same probability.
    {
        using rc::affordance::GoalClause; using rc::affordance::CompareOp;
        const std::vector<GoalClause> open_c{{"door_reach_prob", CompareOp::GE, 0.90f}, {"door_open_prob", CompareOp::GE, 0.70f}};
        const auto rd = [](float v) { return [v](const std::string& a) -> std::optional<float> { return a == "door_reach_prob" ? std::optional<float>(v) : std::nullopt; }; };
        const auto pre = precondition_from_clauses(open_c, rd(0.75f));
        CHECK("clauses: p from the feedback attr, level from the contract's own clause", pre and near(pre->p, 0.75f) and near(pre->complete_at, 0.90f));
        CHECK("clauses: a sentinel (-1 = not measured) is no evidence", not precondition_from_clauses(open_c, rd(-1.f)));
        CHECK("clauses: a contract with no reach clause has no precondition", not precondition_from_clauses(std::vector<GoalClause>{{"door_open_prob", CompareOp::GE, 0.7f}}, rd(0.8f)));
        {
            std::optional<std::uint64_t> en; std::uint64_t en_node = 0;
            CHECK("entry bound: not expired at entry", not step_entry_expired(en, en_node, 7, 1000, 10000.f));
            CHECK("entry bound: not expired inside the timeout", not step_entry_expired(en, en_node, 7, 10500, 10000.f));
            CHECK("entry bound: expired from ENTRY (hover with p plateaued ends)", step_entry_expired(en, en_node, 7, 11100, 10000.f));
            CHECK("entry bound: a new node restarts the clock", not step_entry_expired(en, en_node, 8, 11200, 10000.f));
        }
        const Eigen::Vector2f pub{1.f, 2.f}, rep{1.f, 1.8f};
        CHECK("target: published when admissible", (goal_target_pos(pub, rep, true) - pub).norm() < 1e-6f);
        CHECK("target: the repair substitutes when the published point is blocked", (goal_target_pos(pub, rep, false) - rep).norm() < 1e-6f);
        CHECK("target: no published point (sentinel/click) -> the repaired one", (goal_target_pos(std::nullopt, rep, true) - rep).norm() < 1e-6f);
        ControllerTargetInfo t; t.room_pos = pub; t.yaw_rad = 0.f;
        GoalAdapterParams prm; prm.tol_xy = 0.25f;
        const ControllerRobotPose shy{.pos = {1.f, 1.82f}, .theta = 0.f};
        const auto g = goal_for_target(t, shy, std::nullopt, GoalMode::Place, true, prm, pre);
        CHECK("place: 0.18 m short with P 0.75 < 0.90 keeps a tight tolerance (no arrival)", g and g->goal.tol_xy < 0.18f);
    }
    // ---- 4j. Live fix 4 ruling 4: a stale-anchor wait that has ARRIVED (facing where the anchor was published) and stays
    //   unpublished for one plan duration hands the cross back so the passage repositions (back to approach).
    {
        StaleAnchorWait w;
        CHECK("stale wait: not arrived -> no hand back", not w.on_tick(false, 100.0, 2.0));
        CHECK("stale wait: arrived just now -> waits", not w.on_tick(true, 101.0, 2.0));
        CHECK("stale wait: arrived 1.5 s -> still waits (plan 2.0 s)", not w.on_tick(true, 102.5, 2.0));
        CHECK("stale wait: arrived for a plan duration -> hand back", w.on_tick(true, 103.05, 2.0));
        w.reset();
        CHECK("stale wait: a turn in between restarts the clock", not w.on_tick(true, 200.0, 2.0) and not w.on_tick(false, 201.0, 2.0)
              and not w.on_tick(true, 202.5, 2.0));
    }

    // ---- 4g. Live fix 2 (tourP3 retry): a ROOM-FRAME CHANGE (room_concept moved the robot's RT into the next room's frame,
    //   pose (0.60,2.57) -> (-3.64,0.41) in one cycle) resets the policy, and it drives again only on returns registered
    //   in the NEW frame — the contact buffer still held sweeps registered in the old one ("9 returns inside the body").
    {
        RoomFrameGuard g;
        CHECK("frame: the first room latches without a reset", not g.on_room("room_1", 1000));
        CHECK("frame: ready once a scan exists", g.ready(900));
        CHECK("frame: the same room is no change", not g.on_room("room_1", 1050));
        CHECK("frame: a new room is a change (reset)", g.on_room("room_2", 1100));
        CHECK("frame: a scan accepted BEFORE the switch is not ready (old-frame registration)", not g.ready(1080));
        CHECK("frame: ...nor one accepted at the switch instant", not g.ready(1100));
        CHECK("frame: a scan accepted after the switch is", g.ready(1150));
        CHECK("frame: an empty room name (not yet known) is no change", not g.on_room("", 1200));
    }

    // ---- 4e. C1: the relative-motion path on a pose that MOVES between ticks (the session passes the fresh pose)
    {
        rc::RelativeMotion rm;
        const auto free = [](const Eigen::Vector2f&, float) { return true; };
        const auto inside = [](const Eigen::Vector2f&) { return true; };
        Eigen::Vector2f pos(1.f, 1.f); float theta = 0.3f;
        CHECK("C1: move 0.5 accepted", not rm.start(*rc::RelativeMotion::parse("move 0.5"), pos, theta, 0, free, inside).has_value());
        const auto g0 = rm.policy_goal();
        const Eigen::Vector2f fwd = rc::RelativeMotion::forward(theta);
        CHECK("C1: the move's goal is 0.5 m ahead, facing the start heading (to_policy_pose of it)", g0 and not g0->turn
              and (g0->pos - (pos + 0.5f * fwd)).norm() < 1e-5f
              and near(wrapf(to_policy_pose({g0->pos, g0->theta}).yaw - to_policy_pose({pos, theta}).yaw), 0.f));
        int ticks = 0;
        for (; ticks < 40 and rm.active(); ++ticks)
        {
            pos += 0.05f * fwd;                                       // the robot moves between ticks
            rm.policy_step(pos, theta, static_cast<std::uint64_t>(100 * (ticks + 1)), std::nullopt);
            if (rm.active()) CHECK("C1: the goal stays where it was set while the robot moves", (rm.policy_goal()->pos - g0->pos).norm() < 1e-5f);
        }
        CHECK("C1: the step completes on the MOVED pose (within the move's 3 cm)", rm.view().phase == rc::RelativeMotion::Phase::Done and ticks <= 10);
        // a 270-degree left turn on a turning pose: quarter-turn marks, never the short way round
        rc::RelativeMotion rt; theta = 0.f;
        CHECK("C1: turn 270 accepted", not rt.start(*rc::RelativeMotion::parse("turn 270"), pos, theta, 0, free, inside).has_value());
        float last_goal = theta; bool monotone = true;
        for (int k = 0; k < 200 and rt.active(); ++k)
        {
            const auto g = rt.policy_goal();
            monotone = monotone and g->theta >= last_goal - 1e-4f; last_goal = g->theta;
            theta += 0.05f;                                           // turning CCW as asked
            rt.policy_step(pos, std::remainder(theta, 2.f * kPi), static_cast<std::uint64_t>(100 * (k + 1)), std::nullopt);
        }
        CHECK("C1: a 270 deg turn completes with goals that only advance CCW", rt.view().phase == rc::RelativeMotion::Phase::Done and monotone);
    }

    // ---- 5. goal identity: a goal that moved less than its own tolerance is the same goal (no rebuild)
    {
        const auto a = place_goal({1.f, 1.f}, std::nullopt, 0.25f, 0.06f);
        auto b = place_goal({1.1f, 1.f}, std::nullopt, 0.25f, 0.06f);
        CHECK("identity: 0.10 m inside a 0.25 m tolerance is the same goal", same_goal(a, b));
        b = place_goal({1.3f, 1.f}, std::nullopt, 0.25f, 0.06f);
        CHECK("identity: 0.30 m is a different goal", not same_goal(a, b));
        const auto h1 = heading_goal({0.f, 0.f}, 1.0f, 0.06f), h2 = heading_goal({0.f, 0.f}, 1.2f, 0.06f);
        CHECK("identity: a heading change beyond tol_yaw is a different goal", not same_goal(h1, h2));
        CHECK("identity: a different kind is a different goal", not same_goal(a, h1));
    }

    // ---- 6. the commands IN FORCE over a tick, from the send history shifted by the command latency
    {
        // sent: t=0.00 (0.1, 0), t=0.05 (0.2, 0.3), t=0.12 (0, 0)  ; latency 0.06 ; tick [0.05, 0.15]
        const std::vector<SentCommand> sent{{0.00, 0.1f, 0.f}, {0.05, 0.2f, 0.3f}, {0.12, 0.f, 0.f}};
        const auto segs = commands_in_force(sent, 0.15, 0.10f, 0.06f);
        float total = 0.f; for (const auto& s : segs) total += s.dt;
        CHECK("in force: segments sum to dt", near(total, 0.10f, 1e-5f));
        // at the wheels (sent + 0.06): [0.05,0.06) nothing yet (zero); [0.06,0.11) the 0.00 command; [0.11,0.15) the 0.05
        // one; the 0.12 one arrives at 0.18, after the tick
        CHECK("in force: 3 segments", segs.size() == 3);
        if (segs.size() == 3)
        {
            CHECK("in force: first = zero until the first command lands (0.01 s)", near(segs[0].dt, 0.01f, 1e-5f) and segs[0].v == 0.f and segs[0].w == 0.f);
            CHECK("in force: second = the command sent at t 0.00, for 0.05 s", near(segs[1].dt, 0.05f, 1e-5f) and near(segs[1].v, 0.1f) and near(segs[1].w, 0.f));
            CHECK("in force: third = the one sent at t 0.05, for 0.04 s", near(segs[2].dt, 0.04f, 1e-5f) and near(segs[2].v, 0.2f) and near(segs[2].w, 0.3f));
        }
        const auto none = commands_in_force({}, 1.0, 0.1f, 0.06f);
        CHECK("in force: no history -> one zero command for the whole tick", none.size() == 1 and near(none[0].dt, 0.1f) and none[0].v == 0.f);
    }

    // ---- 7. base limits from the capability (deadband from capability, else the provisional config)
    {
        rc::policy::BaseLimitsInputs in;
        in.v_max_policy = 0.5f; in.w_max_policy = 0.8f;
        in.cap_v_max = 1.0f; in.cap_w_max = 2.0f; in.cap_a_lin = 0.5f; in.cap_d_lin = 1.0f; in.axes_length_m = 0.518f;
        in.cap_v_min = std::nullopt; in.cap_w_min = 0.12f; in.cfg_v_min = 0.04f; in.cfg_w_min = 0.10f;
        const BaseLimits b = base_limits(in);
        CHECK("limits: v_max = min(policy, capability)", near(b.v_max, 0.5f) and near(b.w_max, 0.8f));
        CHECK("limits: a_rot = a_lin / (axes/2) (the wheels' acceleration bound)", near(b.a_rot, 0.5f / 0.259f, 1e-4f) and near(b.d_rot, 1.0f / 0.259f, 1e-4f));
        CHECK("limits: deadband — capability when published, the provisional config otherwise", near(b.v_min_eff, 0.04f) and near(b.w_min_eff, 0.12f));
        CHECK("limits: the axle length for the wheel-coupled rollout (Live fix 2)", near(b.track_m, 0.518f));
        in.measured_wheel_decel = 0.5f;
        const BaseLimits bm = base_limits(in);
        CHECK("limits: the measured wheel decel overrides the capability's (d_lin 0.5, d_rot 0.5/0.259)",
              near(bm.d_lin, 0.5f) and near(bm.d_rot, 0.5f / 0.259f, 1e-4f));
    }

    // ---- 8. Task 3b (rtD1c leg 5) + fix round 1 (I-2): the cross's GOAL LINE is the ANCHOR's line; the TRAP VETO is the union
    //         of the two hypotheses' corridors (doorway_corridor.h disc_meets_doorway_risk_corridor). A phantom gap locked on
    //         the leaf — 0.5 m from the door's centre, its normal 120 deg off the door's, 0.62 m wide — at scores 0.03 / 0.3 / 0.5.
    {
        GoalAdapterParams gp; gp.past_m = 2.5f; gp.inscribed_radius_m = 0.23f;
        const RoomGap anchor{Eigen::Vector2f(0.f, 0.f), Eigen::Vector2f(0.f, 1.f), 0.87f};
        const Eigen::Vector2f ng(-std::sin(2.f * kPi / 3.f), std::cos(2.f * kPi / 3.f));
        const RoomGap phantom{Eigen::Vector2f(-0.5f, 0.f), ng, 0.62f};
        const float back = 1.0f, ahead = gp.past_m + 0.05f, body_w = 0.568f;
        auto strip = [&](const RoomGap& g) { DoorwayJambs j; j.gap = g; j.corridor_back_m = back; j.corridor_ahead_m = ahead; j.inscribed_radius_m = 0.23f; return j; };
        // the near room: y < 0 minus the wall's band (the body's centre an inscribed radius off the wall face at y = -0.2)
        const auto map_free = [](const Eigen::Vector2f& q) { return q.y() < -0.43f and q.y() > -3.f and std::abs(q.x()) < 2.5f; };
        const rc::policy::CostToGo::Grid G{Eigen::Vector2f(-3.f, -3.2f), 0.05f, 120, 130};
        const Eigen::Vector2f start(0.f, -1.5f);
        for (const float score : {0.03f, 0.3f, 0.5f})
        {
            const DoorwayRisk risk{strip(anchor), strip(phantom), score};
            const auto free = [&](const Eigen::Vector2f& q) { return map_free(q) or in_doorway_risk_corridor(risk, q); };
            // the PRE-fix goal line: the mean of the bimodal mixture (centre, normal in the anchor's sense, width)
            const float pp = score;
            Eigen::Vector2f nm = (1.f - pp) * anchor.normal + pp * (-ng); nm.normalize();
            const RoomGap mean{(1.f - pp) * anchor.centre + pp * phantom.centre, nm, (1.f - pp) * anchor.width + pp * phantom.width};
            const GoalSpec g_mean = doorway_goal(mean, gp), g_anchor = doorway_goal(anchor, gp);
            rc::policy::CostToGo f_mean, f_anchor;
            f_mean.build(G, free, [](const Eigen::Vector2f&) { return 0.f; }, g_mean.points);
            f_anchor.build(G, free, [](const Eigen::Vector2f&) { return 0.f; }, g_anchor.points);
            float off = 0.f; for (const auto& q : g_mean.points) off = std::max(off, std::abs(q.x()));
            std::printf("   score %.2f: the mean line lies up to %.2f m off the door's axis, field at the robot %.2f; the anchor's line %.2f\n",
                        score, off, f_mean.at(start), f_anchor.at(start));
            const std::string sc = std::format("{:.2f}", score);
            if (score >= 0.3f)
                CHECK(("3b I-2 (baseline) score " + sc + ": the mixture's MEAN line is outside both corridors - infinite field").c_str(),
                      std::isinf(f_mean.at(start)));
            CHECK(("3b I-2 score " + sc + ": the anchor's goal line is reachable - finite field").c_str(), std::isfinite(f_anchor.at(start)));
            // the veto: either hypothesis's corridor
            const Eigen::Vector2f in_phantom = phantom.centre + 0.5f * phantom.normal, in_door(0.f, -0.3f), elsewhere(1.5f, -1.5f);
            CHECK(("3b I-2 veto score " + sc + ": a trap in the phantom's strip is vetoed (the union)").c_str(),
                  disc_meets_doorway_risk_corridor(risk, in_phantom, 0.2f, body_w));
            CHECK(("3b I-2 veto score " + sc + ": a trap in the door's corridor is vetoed").c_str(),
                  disc_meets_doorway_risk_corridor(risk, in_door, 0.2f, body_w));
            CHECK(("3b I-2 veto score " + sc + ": a trap away from both is not").c_str(),
                  not disc_meets_doorway_risk_corridor(risk, elsewhere, 0.2f, body_w));
        }
        const DoorwayRisk no_gap{strip(anchor), strip(phantom), 0.f};
        CHECK("3b I-2 veto: a gap of score 0 adds nothing (the anchor's corridor alone)",
              not disc_meets_doorway_risk_corridor(no_gap, phantom.centre + 0.5f * phantom.normal, 0.2f, body_w));
    }

    // ---- 9. Task 3b: the leaf hypotheses in the ROOM frame — the same points and covariances anchor_leaf_points gives in the
    //         robot frame, rotated by the robot's pose
    {
        const ControllerRobotPose robot{.pos = {1.0f, 2.0f}, .theta = 0.3f};
        rc::interaction::RelPose a;
        a.x = Eigen::Vector3f(0.2f, 1.5f, 0.1f);
        a.P = Eigen::Matrix3f::Zero(); a.P(0, 0) = 0.01f; a.P(1, 1) = 0.02f; a.P(0, 1) = a.P(1, 0) = 0.004f; a.P(2, 2) = 0.003f;
        auto l = rc::interaction::make_anchor_leaf(-0.435f, -0.06f, 1.f, -1.f, 0.82f, 1.4f, 0.12f);
        l.p = 0.7f;
        const std::vector<rc::interaction::AnchorLeaf> ls{l};
        const DoorLeaf dl = door_leaf_in_room(a, ls, robot);
        const auto pts = rc::anchor_leaf_points(a, l);
        const Eigen::Matrix2f R = Eigen::Rotation2Df(robot.theta).toRotationMatrix();
        bool same = dl.hyps.size() == 1 and not pts.empty();
        float worst_p = 0.f, worst_c = 0.f;
        for (std::size_t i = 0; same and i < pts.size(); ++i)
        {
            const float r = dl.hyps[0].length * float(i) / float(pts.size() - 1);
            const Eigen::Vector2f q_room = dl.hyps[0].hinge + r * dl.hyps[0].dir, q_ref = robot.pos + R * pts[i].mean;
            const Eigen::Matrix2f c_ref = R * pts[i].cov * R.transpose();
            worst_p = std::max(worst_p, (q_room - q_ref).norm());
            worst_c = std::max(worst_c, (dl.hyps[0].point_cov(r) - c_ref).cwiseAbs().maxCoeff());
        }
        std::printf("   leaf in the room frame vs anchor_leaf_points: worst point %.2e m, worst covariance entry %.2e m^2\n", worst_p, worst_c);
        CHECK("3b leaf: the room-frame centre line = anchor_leaf_points' means (rotated by the robot pose)", same and worst_p < 1e-5f);
        CHECK("3b leaf: and its covariance = theirs (P_xy + sigma_psi^2 g g^T + r^2 sigma_phi^2 t t^T)", same and worst_c < 1e-6f);
        CHECK("3b leaf: probability and half-thickness carried", same and near(dl.hyps[0].p, 0.7f) and near(dl.hyps[0].half_thick, l.half_thick));
        CHECK("3b leaf: no leaves -> empty", door_leaf_in_room(a, {}, robot).empty());
    }

    // ---- Task 13: a manual goal (panel click / mission go_to) reaches the policy as a Place (vlm_live1: "no target (the policy
    //      has no goal)" — select_target clears last_target_info_ for a manual target, and the policy read only that)
    {
        const ControllerRobotPose robot{.pos = {0.f, 0.f}, .theta = 0.f};
        GoalAdapterParams p;
        p.tol_xy = 0.2f;
        const Eigen::Vector2f click(-1.81f, -1.61f);
        const auto t = policy_place_target(std::nullopt, click);
        CHECK("13 manual: a manual goal with no claimed affordance is a target", t.has_value());
        CHECK("13 manual: at the clicked point, not an affordance, no node", t.has_value() and near(t->room_pos.x(), click.x())
              and near(t->room_pos.y(), click.y()) and not t->from_affordance and t->node_id == 0 and t->parent_node_id == 0);
        const auto spec = t.has_value() ? goal_for_target(*t, robot, std::nullopt, GoalMode::Place, false, p) : std::nullopt;
        CHECK("13 manual: it builds a Place goal at the click, with no facing", spec.has_value() and spec->goal.kind == Goal::Kind::Place
              and near(spec->goal.p.x(), click.x()) and near(spec->goal.p.y(), click.y()) and not spec->goal.yaw.has_value());
        ControllerTargetInfo aff;
        aff.node_id = 42; aff.node_name = "aff_x"; aff.room_pos = {3.f, 1.f}; aff.from_affordance = true;
        const auto c = policy_place_target(aff, click);
        CHECK("13 manual: a claimed affordance wins (a manual target clears it upstream; never both)",
              c.has_value() and c->node_id == 42 and c->from_affordance);
        CHECK("13 manual: neither -> no target", not policy_place_target(std::nullopt, std::nullopt).has_value());
    }

    // ---- 14. the vantage RE-AIM (door-passable spec step 2; final review C1): a robot-frame axis point + a turn by heading_err
    //          become a room-frame Place goal whose yaw is the policy's FORWARD heading — facing the opening's normal
    {
        const ControllerRobotPose r{.pos = {1.f, 2.f}, .theta = 0.3f};
        rc::interaction::RelPose a; a.x = {0.46f, 1.58f, 0.2f}; a.P = Eigen::Matrix3f::Identity() * 1e-4f;
        const auto g = rc::anchor_cross_geometry(a);
        const auto ra = rc::reaim_on_anchor(g);
        const GoalSpec s = reaim_place_goal(r, ra.p_robot, ra.yaw_robot, 0.25f, 0.06f);
        const Eigen::Vector2f n_room = Eigen::Rotation2Df(r.theta) * g.n;           // the opening's normal, room frame
        const Eigen::Vector2f p_room = r.pos + Eigen::Rotation2Df(r.theta) * ra.p_robot;
        CHECK("14 re-aim: a Place goal at the axis point", s.goal.kind == Goal::Kind::Place
              and near(s.goal.p.x(), p_room.x()) and near(s.goal.p.y(), p_room.y()));
        CHECK("14 re-aim: its yaw is the forward heading along the normal",
              s.goal.yaw.has_value() and near(wrapf(*s.goal.yaw - std::atan2(n_room.y(), n_room.x())), 0.f));
        // an anchor dead ahead (ψ = 0): the re-aim keeps the heading the robot already faces
        rc::interaction::RelPose a0; a0.x = {0.46f, 1.58f, 0.f}; a0.P = a.P;
        const auto r0 = rc::reaim_on_anchor(rc::anchor_cross_geometry(a0));
        const GoalSpec s0 = reaim_place_goal(r, r0.p_robot, r0.yaw_robot, 0.25f, 0.06f);
        CHECK("14 re-aim: psi 0 keeps the current forward heading",
              s0.goal.yaw.has_value() and near(wrapf(*s0.goal.yaw - to_policy_pose(r).yaw), 0.f));
    }

    std::printf(fails == 0 ? "ALL PASS\n" : "FAILURES (%d failing)\n", fails);
    return fails == 0 ? 0 : 1;
}
