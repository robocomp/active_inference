// door_route.h — the door route's waypoints from door_concept's published targets (controller_door_passage.h ROUTE MODE).
//   1. a free axis: [P_pre] for a shut door; [P_pre, P_ap, P_post] in that order, on the axis, on the right sides, for an open one
//   2. a BED in front of the door (live 2026-10-24): P_pre stays ON THE AXIS and SHORTENS to the largest free standoff
//   3. nothing free on the axis down to the body's reach ⇒ no plan (why says so) — never a sideways pose, unless:
//   6. given the opening's half-width (Params::opening_half_m), a vantage may shift sideways WITHIN the opening's span
//   4. the leaf standing on the published cross target ⇒ P_post slides OUTWARD along the axis
//   5. the robot already at the vantage (after an open-wait) ⇒ P_pre is dropped, the route starts at the aperture
//   8. C1: a SHUT door — door_concept already rates the robot in reach (its approach contract's own level) ⇒ no drive; with
//      its band published ⇒ the nearest free cell INSIDE the band from the robot's distance outward (onto the axis when off it);
//      nothing free in the band, or an empty band ⇒ an honest failure; no band ⇒ CD1's rule
// Build + run:
//   g++ -std=c++23 -O1 -I/usr/include/eigen3 test_door_route.cpp -o /tmp/test_door_route && /tmp/test_door_route
#include "../src/door_route.h"

#include <cmath>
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
namespace dr = rc::door_route;
// The door: aperture centre (2, 0) in a wall along x; the current room is y > 0; door_concept's approach vantage 1.6 m out,
// facing the door (yaw -pi/2); its cross target 0.8 m past (y = -0.8), travel heading -pi/2.
const Eigen::Vector2f kCentre(2.f, 0.f);
const dr::Target kAppr{{2.f, 1.6f}, -std::numbers::pi_v<float> / 2.f};
const dr::Target kCross{{2.f, -0.8f}, -std::numbers::pi_v<float> / 2.f};
bool on_axis(const Eigen::Vector2f& p) { return std::abs(p.x() - 2.f) < 1e-4f; }
}   // namespace

int main()
{
    dr::Params prm;
    prm.body_reach_m = 0.33f; prm.step_m = 0.05f; prm.post_slide_m = 0.8f;
    const auto free_all = [](const Eigen::Vector2f&, float) { return true; };
    const Eigen::Vector2f robot_far(4.f, 3.f);

    std::println("1. a free axis");
    {
        const auto shut = dr::plan(kAppr, std::nullopt, kCentre, robot_far, false, prm, free_all);
        CHECK(shut.why.empty() and shut.waypoints.size() == 1 and (shut.waypoints[0] - kAppr.p).norm() < 1e-4f);
        CHECK(not shut.through and not shut.pre_moved);
        const auto open = dr::plan(kAppr, kCross, kCentre, robot_far, true, prm, free_all);
        std::println("    open: {} waypoints, pre ({:.2f},{:.2f}) s={:.2f}, ap ({:.2f},{:.2f}), post ({:.2f},{:.2f}) s={:.2f}",
                     open.waypoints.size(), open.pre.x(), open.pre.y(), open.s_pre, open.ap.x(), open.ap.y(), open.post.x(),
                     open.post.y(), open.s_post);
        CHECK(open.why.empty() and open.waypoints.size() == 3);
        CHECK((open.waypoints[0] - kAppr.p).norm() < 1e-4f);              // P_pre first, in the current room (y > 0)
        CHECK((open.waypoints[1] - kCentre).norm() < 1e-4f);              // then the aperture
        CHECK((open.waypoints[2] - kCross.p).norm() < 1e-4f);             // then just past the door (y < 0)
        CHECK(open.waypoints[0].y() > 0.f and open.waypoints[2].y() < 0.f);
        for (const auto& w : open.waypoints) CHECK(on_axis(w));
        CHECK(std::abs(open.s_pre - 1.6f) < 1e-4f and std::abs(open.s_post - 0.8f) < 1e-4f);
        CHECK(std::abs(open.post_yaw - kCross.yaw) < 1e-4f);            // travel heading through the door
    }

    std::println("1b. lead-in: the last segment of the approach is the door's normal");
    {
        dr::Params lp = prm; lp.lead_m = 0.4f;
        const auto a = dr::plan(kAppr, std::nullopt, kCentre, robot_far, false, lp, free_all);
        CHECK(a.why.empty() and a.has_lead and a.waypoints.size() == 2);
        CHECK(a.waypoints.size() == 2 and (a.waypoints[1] - kAppr.p).norm() < 1e-4f and on_axis(a.waypoints[0]));
        CHECK(a.has_lead and std::abs((a.lead - kCentre).norm() - (a.s_pre + 0.4f)) < 1e-3f);   // 0.4 m further out on the axis
        const auto near_robot = dr::plan(kAppr, std::nullopt, kCentre, kCentre + (kAppr.p - kCentre).normalized() * 1.5f, false, lp, free_all);
        CHECK(not near_robot.has_lead);   // the robot is nearer the hole than the lead would be: no lead behind it
    }

    std::println("2. a bed foot in front of the door: everything farther than 0.9 m out is occupied");
    {
        const auto bed = [](const Eigen::Vector2f& p, float) { return not (p.y() > 0.9f and p.y() < 3.f and std::abs(p.x() - 2.f) < 1.f); };
        const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot_far, false, prm, bed);
        std::println("    pre ({:.2f},{:.2f}) s={:.2f} moved {}", pl.pre.x(), pl.pre.y(), pl.s_pre, pl.pre_moved);
        CHECK(pl.why.empty() and pl.pre_moved);
        CHECK(on_axis(pl.pre));                                           // never sideways
        CHECK(pl.s_pre <= 0.9f + 1e-4f and pl.s_pre > 0.85f - 1e-4f);    // the LARGEST free standoff (the grid's step)
        CHECK(pl.s_pre >= prm.body_reach_m);
    }

    std::println("3. the whole axis blocked down to the body's reach");
    {
        const auto wall = [](const Eigen::Vector2f& p, float) { return not (p.y() > 0.f and p.y() < 3.f); };
        const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot_far, false, prm, wall);
        std::println("    why: {}", pl.why);
        CHECK(not pl.why.empty() and pl.waypoints.empty());
    }

    std::println("4. the point beyond the door is the DOOR's (Lucas Bonilla's TFM): never searched in this room's grid");
    {
        // the far side blocked in THIS room's grid (it is the next room): P_post is still the published cross target, unmoved
        const auto leaf = [](const Eigen::Vector2f& p, float) { return not (p.y() < -0.5f and p.y() > -1.05f); };
        const auto pl = dr::plan(kAppr, kCross, kCentre, robot_far, true, prm, leaf);
        std::println("    post ({:.2f},{:.2f}) s={:.2f} moved {}", pl.post.x(), pl.post.y(), pl.s_post, pl.post_moved);
        CHECK(pl.why.empty() and not pl.post_moved and on_axis(pl.post));
        CHECK(std::abs(pl.s_post - (kCross.p - kCentre).norm()) < 1e-3f);
        const auto all_leaf = [](const Eigen::Vector2f& p, float) { return not (p.y() < -0.5f); };
        CHECK(dr::plan(kAppr, kCross, kCentre, robot_far, true, prm, all_leaf).why.empty());   // no "no free point past"
    }

    std::println("5b. CD1 (bedpilot_P01): a SHUT door's vantage is door_concept's standpoint, even when the robot stands nearer");
    {
        // door_concept offers `open` only in the actuation band, 1.47-2.0 m from the aperture (its geometry, not this agent's):
        // the robot 0.74 m out used to get P_pre at ITS OWN distance (0.74 m) -> 'at the vantage' outside the band -> open_not_offered
        constexpr float kBandNear = 1.47f, kBandFar = 2.0f;
        const Eigen::Vector2f close_out(2.f, 0.74f);
        const auto shut = dr::plan(kAppr, std::nullopt, kCentre, close_out, false, prm, free_all);
        std::println("    shut door, robot 0.74 m out: pre s={:.2f}", shut.s_pre);
        CHECK(shut.why.empty() and not shut.pre_omitted and shut.waypoints.size() == 1);
        CHECK(shut.s_pre >= kBandNear and shut.s_pre <= kBandFar and on_axis(shut.pre));
        // a bed foot inside the band is still moved along the axis by the grid, never by the robot's position
        const auto bed = [](const Eigen::Vector2f& p, float) { return p.y() < 1.5f or p.y() > 1.75f; };
        const auto plan_s = [&](const dr::Target& t, const dr::Params& pp, const Eigen::Vector2f& r)
        { return dr::plan(t, std::nullopt, kCentre, r, false, pp, free_all, dr::Axis{kCentre, Eigen::Vector2f(0.f, 1.f)}).s_pre; };
        const auto sb = dr::plan(kAppr, std::nullopt, kCentre, close_out, false, prm, bed);
        CHECK(sb.why.empty() and sb.pre_moved and sb.s_pre < 1.5f);
        // off-axis shut-door case: 0.9 m beside the door's axis and 0.74 m out; the vantage is still ON the axis, in the band
        const auto oa = dr::plan(kAppr, std::nullopt, kCentre, Eigen::Vector2f(2.9f, 0.74f), false, prm, free_all);
        CHECK(oa.why.empty() and on_axis(oa.pre) and oa.s_pre >= kBandNear and oa.s_pre <= kBandFar);
        // ABSENT standpoint (door_concept's approach node withdrawn: the leg holds only the cached one): the previous capped vantage
        auto prm_absent = prm; prm_absent.standpoint_live = false;
        const auto ab = dr::plan(kAppr, std::nullopt, kCentre, close_out, false, prm_absent, free_all);
        CHECK(ab.why.empty() and std::abs(ab.s_pre - 0.74f) < 1e-4f);
        // STALE standpoint (belongs to the door's previous pose): behind the hole, or beside the opening beyond its half-width
        auto prm_w = prm; prm_w.opening_half_m = 0.45f;
        const dr::Target behind{{2.f, -1.6f}, 0.f}, aside{{3.5f, 1.6f}, -std::numbers::pi_v<float> / 2.f};
        const dr::Axis seen{kCentre, Eigen::Vector2f(0.f, 1.f)};   // the perceived opening: the door as it is NOW
        const auto st1 = dr::plan(behind, std::nullopt, kCentre, close_out, false, prm_w, free_all, seen);
        const auto st2 = dr::plan(aside, std::nullopt, kCentre, close_out, false, prm_w, free_all, seen);
        CHECK(std::abs(st1.s_pre - 0.74f) < 1e-4f and std::abs(st2.s_pre - 0.74f) < 1e-4f);
        // ...while a live standpoint inside the opening's span is trusted
        const dr::Target near_axis{{2.3f, 1.6f}, -std::numbers::pi_v<float> / 2.f};
        CHECK(plan_s(near_axis, prm_w, close_out) >= kBandNear);
    }

    std::println("5. P_pre is never farther from the hole than the robot (no corridor gate)");
    {
        // at the vantage (an open-wait there): P_pre is where it stands, the route goes on through
        const auto at = dr::plan(kAppr, kCross, kCentre, Eigen::Vector2f(2.03f, 1.58f), true, prm, free_all);
        CHECK(at.why.empty() and at.waypoints.size() == 3);
        CHECK(at.s_pre <= (Eigen::Vector2f(2.03f, 1.58f) - kCentre).norm() + 1e-4f);
        // recog_proto12 leg 2: on the axis 1.1 m out, facing the door — the published 1.6 m vantage is BEHIND it; now P_pre
        // is at its own distance (no way back), whatever its lateral offset
        const Eigen::Vector2f in_front(2.f, 1.1f);
        const auto pl = dr::plan(kAppr, kCross, kCentre, in_front, true, prm, free_all);
        std::println("    robot 1.1 m out: pre s={:.2f}", pl.s_pre);
        CHECK(pl.why.empty() and std::abs(pl.s_pre - 1.1f) < 1e-4f and on_axis(pl.pre));
        // farther than the vantage: the published vantage
        const auto far = dr::plan(kAppr, kCross, kCentre, Eigen::Vector2f(2.5f, 2.4f), true, prm, free_all);
        CHECK(far.waypoints.size() == 3 and std::abs(far.s_pre - 1.6f) < 1e-4f);
        // beside the doorway (recog_try16): the axis comes BEFORE the jambs, at the robot's distance from the hole
        const Eigen::Vector2f beside(3.f, 0.2f);
        const auto bs = dr::plan(kAppr, kCross, kCentre, beside, true, prm, free_all);
        std::println("    beside the door: pre ({:.2f},{:.2f}) s={:.2f}", bs.pre.x(), bs.pre.y(), bs.s_pre);
        CHECK(bs.waypoints.size() == 3 and on_axis(bs.pre) and std::abs(bs.s_pre - (beside - kCentre).norm()) < 1e-4f);
        // already in the doorway (nearer than the body's reach): P_pre is where the robot stands when the grid admits that
        // pose — never behind it; where it does not, it slides OUT along the axis to the first free pose, at most the reach
        const auto close = dr::plan(kAppr, kCross, kCentre, Eigen::Vector2f(2.f, 0.15f), true, prm, free_all);
        CHECK(close.why.empty() and std::abs(close.s_pre - 0.15f) < 1e-4f);
        const auto jambs = [](const Eigen::Vector2f& p, float) { return std::abs(p.y()) > 0.3f; };   // the footprint clears them 0.3 m out
        const auto cj = dr::plan(kAppr, kCross, kCentre, Eigen::Vector2f(2.f, 0.15f), true, prm, jambs);
        CHECK(cj.why.empty() and cj.s_pre > 0.3f and cj.s_pre <= prm.body_reach_m + 1e-4f);
        // recog_proto13 leg 2: IN the doorway (0.21 m), no footprint free between it and the reach: no vantage, the route
        // starts at the aperture — while a robot FARTHER than the published vantage with nothing free still fails (case 3)
        const auto doorway = [](const Eigen::Vector2f& p, float) { return std::abs(p.y()) > 0.4f; };
        const auto dw = dr::plan(kAppr, kCross, kCentre, Eigen::Vector2f(2.f, 0.21f), true, prm, doorway);
        CHECK(dw.why.empty() and dw.pre_omitted and dw.waypoints.size() == 2);
        CHECK(dw.waypoints.size() == 2 and (dw.waypoints[0] - kCentre).norm() < 1e-4f);
        const auto dws = dr::plan(kAppr, std::nullopt, kCentre, Eigen::Vector2f(2.f, 0.21f), false, prm, doorway);
        // recog_proto14 leg 2: an APPROACH leg from the doorway — already past every vantage: no waypoints, and no failure
        CHECK(dws.why.empty() and dws.pre_omitted and dws.waypoints.empty());
    }

    std::println("7. the PERCEIVED hole (interaction anchor) is the axis; the room-frame door 0.45 m off is ignored");
    {
        // the room-frame door says x = 2.45; the anchor's opening says x = 2.0, normal +y into this room
        const dr::Target appr_off{{2.45f, 1.6f}, -std::numbers::pi_v<float> / 2.f};
        const dr::Target cross_off{{2.45f, -0.8f}, -std::numbers::pi_v<float> / 2.f};
        const dr::Axis seen{kCentre, Eigen::Vector2f(0.f, 1.f)};
        const auto pl = dr::plan(appr_off, cross_off, Eigen::Vector2f(2.45f, 0.f), Eigen::Vector2f(2.f, 1.1f), true, prm, free_all, seen);
        std::println("    pre ({:.2f},{:.2f}) ap ({:.2f},{:.2f}) post ({:.2f},{:.2f})", pl.pre.x(), pl.pre.y(), pl.ap.x(), pl.ap.y(),
                     pl.post.x(), pl.post.y());
        CHECK(pl.why.empty() and pl.perceived and pl.waypoints.size() == 3);
        for (const auto& w : pl.waypoints) CHECK(on_axis(w));
        CHECK((pl.ap - kCentre).norm() < 1e-4f and std::abs(pl.s_pre - 1.1f) < 1e-4f and std::abs(pl.s_post - 0.8f) < 1e-4f);
        const auto room = dr::plan(appr_off, cross_off, Eigen::Vector2f(2.45f, 0.f), Eigen::Vector2f(2.f, 1.1f), true, prm, free_all);
        CHECK(not room.perceived and std::abs(room.ap.x() - 2.45f) < 1e-4f);   // without the anchor: the room-frame door
    }

    std::println("6. a lateral door-node offset is projected onto the published axis");
    {
        const auto pl = dr::plan(kAppr, kCross, Eigen::Vector2f(2.3f, 0.05f), robot_far, true, prm, free_all);
        CHECK(on_axis(pl.ap) and std::abs(pl.ap.y() - 0.05f) < 1e-4f);
    }
    std::println("6. a wall ALONG the axis, the door near a corner (warm11 door_23: centre 0.1 m from the side wall)");
    {
        // free only where the body (half-width 0.3) clears a side wall at x = 1.6 (0.4 m left of the axis x = 2):
        // on the axis (x = 2) the body reaches x = 1.7 — clear; put the wall at x = 1.8 so the axis is NOT free
        const auto side_wall = [](const Eigen::Vector2f& q, float) { return q.x() - 0.3f >= 1.8f and q.y() > 0.f; };
        dr::Params p6 = prm;
        const auto none = dr::plan(kAppr, std::nullopt, kCentre, robot_far, false, p6, side_wall);
        CHECK(not none.why.empty());                                  // no width given: on the axis only, as before (3.)
        p6.opening_half_m = 0.5f;                                     // a 1 m door: a vantage may sit anywhere in front of it
        const auto pl = dr::plan(kAppr, kCross, kCentre, robot_far, true, p6, side_wall);
        CHECK(pl.why.empty());
        CHECK(pl.pre.x() >= 2.1f - 1e-4f and pl.pre.x() <= 2.5f + 1e-4f);   // shifted sideways, within the opening's span
        CHECK(pl.pre.y() > 0.33f - 1e-4f);                            // still in front of the door, in the current room
        CHECK(pl.waypoints.size() == 3 and (pl.waypoints[1] - kCentre).norm() < 1e-4f);   // then the aperture, then past
        // the nearest offset wins: with the wall at x = 1.8, the first free x is 2.1 (0.1 m off the axis)
        CHECK(std::abs(pl.pre.x() - 2.1f) < 0.051f);
    }
    // 7. an approach leg already at its vantage (rose_chair1 door_24: one waypoint of 0.00 m, RouteFollower refused it twice, cross_unreachable): the approach is done
    {
        const Eigen::Vector2f robot(1.0f, 2.0f);
        rc::door_route::Plan at;
        at.waypoints = {robot + Eigen::Vector2f(0.01f, 0.0f)};
        CHECK(rc::door_route::approach_already_done(at, robot, 0.05f));
        rc::door_route::Plan far = at;
        far.waypoints = {robot + Eigen::Vector2f(0.50f, 0.0f)};
        CHECK(not rc::door_route::approach_already_done(far, robot, 0.05f));      // there is a route to drive
        rc::door_route::Plan through = at;
        through.through = true;
        CHECK(not rc::door_route::approach_already_done(through, robot, 0.05f));  // a through leg still has the door to cross
        rc::door_route::Plan failed = at;
        failed.why = "no free pose";
        CHECK(not rc::door_route::approach_already_done(failed, robot, 0.05f));   // a plan that failed is not an arrival
        CHECK(not rc::door_route::approach_already_done(rc::door_route::Plan{}, robot, 0.05f));
    }
    // 8. C1 (bedpilot4_P01 leg 2, task-NAV1-report §4): a SHUT door's vantage is where door_concept's APPROACH CONTRACT holds.
    //    BANDS, STATED BEFORE THE RUN: door_concept's actuation band for the shut door is [1.47, 2.00] m from the aperture
    //    (CD1, bedpilot_P01); its published standpoint 1.60 m (kAppr) or 1.72 m (P01); the contract's level is the one on the
    //    wire, 0.90 (door_approach_pose.h kApproachCompleteProb, carried by aff_door_N_approach's `pre:door_reach_prob` clause).
    //    door_reach_prob below is a synthetic stand-in for door_concept's own (band x facing under sigma, door_approach_pose.h
    //    reach_prob_at), with sigma 0.05 m and the robot on the axis (facing = 1).
    std::println("8. C1: the shut door's vantage is where door_concept's approach contract already holds");
    {
        constexpr float kBandNear = 1.47f, kBandFar = 2.0f, kLevel = 0.90f, kSigma = 0.05f;
        const auto Phi = [](float z) { return 0.5f * std::erfc(-z / std::numbers::sqrt2_v<float>); };
        const auto reach_at = [&](float r) { return Phi((r - kBandNear) / kSigma) - Phi((r - kBandFar) / kSigma); };
        const dr::Axis ax{kCentre, Eigen::Vector2f(0.f, 1.f)};

        std::println("  8a. the contract's verdict: door_reach_prob against the level the contract states");
        CHECK(dr::in_reach(1.00f, kLevel) == std::optional<bool>(true));
        CHECK(dr::in_reach(0.90f, kLevel) == std::optional<bool>(true));    // GE: the level itself holds
        CHECK(dr::in_reach(0.89f, kLevel) == std::optional<bool>(false));
        CHECK(not dr::in_reach(-1.f, kLevel).has_value());                  // door_concept's kUnmeasured sentinel: no verdict
        CHECK(not dr::in_reach(std::nullopt, kLevel).has_value());          // no door node / no attribute
        CHECK(not dr::in_reach(0.95f, std::nullopt).has_value());           // no contract states a level: no verdict

        std::println("  8b. P01 geometry: the 1.72 m standpoint and its turn inside the bed's inflation, robot at 1.55 m in reach");
        {
            const dr::Target appr_p01{{2.f, 1.72f}, -std::numbers::pi_v<float> / 2.f};
            // the bed foot's inflated footprint: everything from 1.50 m out (the robot's own cell included, P01's free_at_robot 0)
            const auto bed = [](const Eigen::Vector2f& p, float) { return p.y() < 1.50f; };
            const Eigen::Vector2f robot(2.f, 1.55f);
            auto pr = prm; pr.robot_in_reach = dr::in_reach(reach_at(1.55f), kLevel);
            std::println("    door_reach_prob at 1.55 m = {:.3f}", reach_at(1.55f));
            CHECK(pr.robot_in_reach == std::optional<bool>(true));
            const auto pl = dr::plan(appr_p01, std::nullopt, kCentre, robot, false, pr, bed, ax);
            std::println("    in_reach {} waypoints {} why '{}'", pl.in_reach, pl.waypoints.size(), pl.why);
            CHECK(pl.why.empty() and pl.in_reach and pl.waypoints.empty());   // no drive: `open` proceeds from here
            CHECK(dr::shut_approach_done(false, pr.robot_in_reach));
            // the regression it removes: without door_concept's verdict (CD1 round 2) the vantage is moved off the robot
            const auto old = dr::plan(appr_p01, std::nullopt, kCentre, robot, false, prm, bed, ax);
            CHECK(not old.in_reach and not old.waypoints.empty());
            // an OPEN door is not affected: its through leg is unchanged by the approach contract's verdict
            const auto thr = dr::plan(appr_p01, kCross, kCentre, robot, true, pr, free_all, ax);
            CHECK(thr.why.empty() and not thr.in_reach and thr.waypoints.size() == 3);
            CHECK(not dr::shut_approach_done(true, pr.robot_in_reach));
        }

        // 8c-8f, FIX ROUND 1 (task-C1-review I2): door_concept PUBLISHES its band (Params::band = aff_view_standoff_min/max on
        //   aff_<door>_approach: the axis standoffs where its contract completes). Band stated before the run: [1.47, 2.00] m.
        const std::pair<float, float> kBand{kBandNear, kBandFar};
        const auto in_band = [&](float s) { return s >= kBandNear - 1e-4f and s <= kBandFar + 1e-4f; };

        std::println("  8c. CD1's case: robot 0.74 m out, below the band [1.47, 2.00]: its vantage is INSIDE the band");
        {
            const Eigen::Vector2f robot(2.f, 0.74f);
            auto pr = prm; pr.robot_in_reach = dr::in_reach(reach_at(0.74f), kLevel); pr.band = kBand;
            CHECK(pr.robot_in_reach == std::optional<bool>(false));
            const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, free_all, ax);
            std::println("    pre s={:.2f}, {} waypoint(s)", pl.s_pre, pl.waypoints.size());
            CHECK(pl.why.empty() and not pl.in_reach and not pl.pre_omitted and pl.waypoints.size() == 1);
            CHECK(in_band(pl.s_pre) and on_axis(pl.pre));
            CHECK(std::abs(pl.s_pre - kBandNear) < 1e-3f);   // the band's NEAREST cell from the robot's distance outward
            // a bed foot over the band's near part [1.45, 1.80]: the nearest FREE cell inside the band, outward, on the 0.05 m grid
            // from 1.47: 1.47 + 7 x 0.05 = 1.82 m
            const auto bed = [](const Eigen::Vector2f& p, float) { return p.y() < 1.45f or p.y() > 1.80f; };
            const auto sb = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, bed, ax);
            std::println("    bed over [1.45, 1.80]: pre s={:.2f}", sb.s_pre);
            CHECK(sb.why.empty() and in_band(sb.s_pre) and std::abs(sb.s_pre - 1.82f) < 1e-3f);
            // ...where CD1's rule (no band published) slid it to 1.40 m, BELOW the band
            auto p_old = prm; p_old.robot_in_reach = pr.robot_in_reach;
            const auto ob = dr::plan(kAppr, std::nullopt, kCentre, robot, false, p_old, bed, ax);
            CHECK(ob.why.empty() and not in_band(ob.s_pre));
        }

        std::println("  8d. the band fully blocked, or empty: an honest failure, not a vantage outside the band");
        {
            const Eigen::Vector2f robot(2.f, 0.74f);
            const auto blocked = [](const Eigen::Vector2f& p, float) { return p.y() < 0.76f; };   // free only up to 0.76 m out
            auto pr = prm; pr.robot_in_reach = dr::in_reach(reach_at(0.74f), kLevel); pr.band = kBand;
            const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, blocked, ax);
            std::println("    why: {}", pl.why);
            CHECK(not pl.why.empty() and pl.waypoints.empty() and not pl.in_reach and not pl.pre_omitted);
            auto pw = pr; pw.opening_half_m = 0.5f;                     // sideways within the opening: the strip spans it too
            CHECK(not dr::plan(kAppr, std::nullopt, kCentre, robot, false, pw, blocked, ax).why.empty());
            auto pe = pr; pe.band = std::make_pair(1.f, 0.f);          // door_concept: the contract completes nowhere on the axis
            const auto em = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pe, free_all, ax);
            CHECK(not em.why.empty() and em.waypoints.empty());
        }

        std::println("  8e. in band by DISTANCE but off the axis (door_reach_prob's P(facing) is the viewing angle): onto the axis");
        {
            // 1.84 m from the hole, 0.9 m beside the axis: in [1.47, 2.0] by range, but 29 deg off the normal => out of reach
            const Eigen::Vector2f robot(2.9f, 1.6f);
            const float s_r = (robot - kCentre).norm();
            auto pr = prm; pr.robot_in_reach = false; pr.band = kBand;
            const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, free_all, ax);
            std::println("    robot {:.2f} m off-axis -> pre ({:.2f},{:.2f}) s={:.2f}", s_r, pl.pre.x(), pl.pre.y(), pl.s_pre);
            CHECK(pl.why.empty() and on_axis(pl.pre) and std::abs(pl.s_pre - s_r) < 1e-3f and pl.waypoints.size() == 1);
            // the axis point at its own range occupied (a chair): the nearest free in-band cell, never a failure while one exists
            const auto chair = [&](const Eigen::Vector2f& p, float) { return std::abs(p.y() - s_r) > 0.12f; };
            const auto pc = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, chair, ax);
            CHECK(pc.why.empty() and in_band(pc.s_pre) and on_axis(pc.pre) and std::abs(pc.s_pre - s_r) <= 0.2f);
        }

        std::println("  8f. no band published (an older door_concept): CD1's rule, unchanged");
        {
            const Eigen::Vector2f robot(2.f, 0.74f);
            auto pr = prm; pr.robot_in_reach = false;   // the verdict alone does not change the vantage
            const auto pl = dr::plan(kAppr, std::nullopt, kCentre, robot, false, pr, free_all, ax);
            const auto cd1 = dr::plan(kAppr, std::nullopt, kCentre, robot, false, prm, free_all, ax);
            CHECK(pl.why.empty() and std::abs(pl.s_pre - cd1.s_pre) < 1e-4f and std::abs(pl.s_pre - 1.6f) < 1e-4f);
        }
    }
    std::println("test_door_route: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
