#pragma once
/*
 * door_route.h — THE WAYPOINTS OF A DOOR ROUTE (2026-10-24, user: "we need a path that goes to a point in front of the door
 * and then into the other room, so the robot can follow it instead of wandering").
 *
 * door_concept owns the geometry: aff_<door>_approach publishes a vantage ON the door axis in front of the door
 * (door_approach_pose.h), aff_<door>_cross a point just past the aperture (DoorAffordance.CrossTargetM). The controller only
 * plans and follows: RouteFollower::build plans every hop with the grid planner and fits one curve. This header turns the
 * two published targets (+ the door's aperture centre, its RT translation) into that waypoint list:
 *
 *   approach leg (door shut, or no cross target yet):   [P_pre]
 *   through leg  (door open):                           [P_pre]?  →  P_ap  →  P_post
 *
 * P_ap (the aperture centre, projected onto the axis) keeps the through-segment straight on the axis.
 *
 * ★THE HOLE THE ROBOT PERCEIVES (2026-10-30, user: "the hole is already in robot (local) coordinates so the hole that is
 *  perceived has to be the right one"). When door_concept's interaction anchor (door_N@robot) is up, its opening — measured in
 *  the robot frame, composed with the robot's pose — IS the axis: the room-frame door (recog_proto11/12: re-fitted 0.45 m along
 *  the wall seconds after the crossing) only places the route before an anchor exists.
 * ★P_pre NEVER LIES FARTHER FROM THE HOLE THAN THE ROBOT (a THROUGH leg only; a shut door's vantage is door_concept's standpoint, CD1). Its standoff is min(the published one, the robot's distance to the
 *  aperture centre): from far away it is the published vantage; from close by it is the point of the axis at the robot's own
 *  distance — reached by turning onto the axis, never by driving away from the door. This replaced a corridor gate (drop P_pre
 *  when |lateral| ≤ the body's reach), which with the door 0.45 m off sent the robot back to a vantage behind it, where it spun
 *  in place for minutes (recog_proto12 leg 2).
 *
 * ★A SHUT DOOR'S VANTAGE IS WHERE door_concept's APPROACH CONTRACT HOLDS (C1, bedpilot4_P01). door_concept rates the robot in reach
 *  (door_reach_prob ≥ the contract's own level) ⇒ no drive at all. Otherwise, with door_concept's band published, the nearest free
 *  standoff inside it, searched outward from the robot's distance; without it (an older door_concept), CD1's standpoint rule.
 * ★THE AXIS IS THE ONLY FREEDOM. A published target whose footprint is NOT free on the controller's grid (door_concept does
 *  not see the controller's occupancy — a bed foot) is moved ALONG THE AXIS, never sideways: P_pre toward the door, down to
 *  the body's reach (closer and the footprint enters the doorway); P_post outward, by at most the corridor's forward extent
 *  (past that the planner has no free space anyway). This is a FREE-SPACE SEARCH over a 1-D parameter on the grid, at the
 *  grid's own cell step, taking the first free pose from the published one — not a threshold: no distance decides anything,
 *  the grid's own occupancy does. No free pose on the axis ⇒ nullopt, and the caller reports the route unbuildable.
 *
 * Pure Eigen/STL — no DSR, no Qt (tests/test_door_route.cpp).
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace rc::door_route
{

struct Target { Eigen::Vector2f p = Eigen::Vector2f::Zero(); float yaw = 0.f; };   ///< a published affordance target

struct Axis
{
    Eigen::Vector2f c = Eigen::Vector2f::Zero();   ///< the aperture centre, on the axis
    Eigen::Vector2f n = Eigen::Vector2f::UnitX();  ///< unit normal INTO the current room (the approach side)
};

/// The door axis from the approach target (its yaw faces the aperture: door_concept front_pose) and the aperture centre,
/// projected onto the approach target's line so the axis passes through the published standpoint. No centre: the cross
/// target's projection is the far end and the centre is unknown — nullopt (the caller drives the targets as published).
[[nodiscard]] inline std::optional<Axis> axis_from(const Target& approach, const std::optional<Eigen::Vector2f>& door_centre)
{
    if (not door_centre.has_value() or not door_centre->allFinite() or not approach.p.allFinite() or not std::isfinite(approach.yaw))
        return std::nullopt;
    const Eigen::Vector2f to_door(std::cos(approach.yaw), std::sin(approach.yaw));
    Axis a;
    a.n = -to_door;
    a.c = approach.p + to_door * (*door_centre - approach.p).dot(to_door);
    return a;
}

/// First standoff s (from s_from toward s_to, one `step` at a time, both ends included) whose pose c + s·n at `heading` is free.
[[nodiscard]] inline std::optional<float> first_free_standoff(const Axis& ax, float s_from, float s_to, float step, float heading,
                                                              const std::function<bool(const Eigen::Vector2f&, float)>& is_free)
{
    const float st = std::max(step, 1e-3f);
    const float dir = s_to >= s_from ? 1.f : -1.f;
    const int n = static_cast<int>(std::floor(std::abs(s_to - s_from) / st + 1e-4f));
    for (int k = 0; k <= n; ++k)
    {
        const float s = s_from + dir * st * static_cast<float>(k);
        if (is_free(ax.c + s * ax.n, heading)) return s;
    }
    if (is_free(ax.c + s_to * ax.n, heading)) return s_to;   // the end itself when the step does not land on it
    return std::nullopt;
}

/// The vantage nearest the axis: for each sideways offset u (0, then ±step, ±2·step, … up to `lat_max`), the first free standoff
/// from `s_from` toward `s_to` — the smallest offset that has any free standoff wins. Returns (s, u), u along t = the wall.
[[nodiscard]] inline std::optional<std::pair<float, float>> first_free_vantage(const Axis& ax, float s_from, float s_to, float lat_max,
                                                                                float step, float heading,
                                                                                const std::function<bool(const Eigen::Vector2f&, float)>& is_free)
{
    const float st = std::max(step, 1e-3f);
    const Eigen::Vector2f t(-ax.n.y(), ax.n.x());
    const int nu = static_cast<int>(std::floor(std::max(0.f, lat_max) / st + 1e-4f));
    for (int k = 0; k <= nu; ++k)
        for (const float sgn : {1.f, -1.f})
        {
            if (k == 0 and sgn < 0.f) continue;
            const float u = sgn * st * static_cast<float>(k);
            const Axis shifted{ax.c + u * t, ax.n};
            if (const auto s = first_free_standoff(shifted, s_from, s_to, st, heading, is_free); s.has_value())
                return std::make_pair(*s, u);
        }
    return std::nullopt;
}

/// C1 fix round 1: the free vantage NEAREST `s0` inside [lo, hi]: on the axis first (s0, s0 ± step, s0 ± 2·step, …, within the band),
/// then for each sideways offset u (±step, ±2·step, … up to `lat_max`) the same. Returns (s, u). nullopt = nothing free in the band.
[[nodiscard]] inline std::optional<std::pair<float, float>> nearest_free_in_band(const Axis& ax, float s0, float lo, float hi, float lat_max,
                                                                                  float step, float heading,
                                                                                  const std::function<bool(const Eigen::Vector2f&, float)>& is_free)
{
    const float st = std::max(step, 1e-3f);
    const Eigen::Vector2f t(-ax.n.y(), ax.n.x());
    const int nu = static_cast<int>(std::floor(std::max(0.f, lat_max) / st + 1e-4f));
    for (int ku = 0; ku <= nu; ++ku)
        for (const float su : {1.f, -1.f})
        {
            if (ku == 0 and su < 0.f) continue;
            const float u = su * st * static_cast<float>(ku);
            for (int k = 0;; ++k)
            {
                bool inside = false;
                for (const float d : {1.f, -1.f})
                {
                    if (k == 0 and d < 0.f) continue;
                    const float s = s0 + d * st * static_cast<float>(k);
                    if (s < lo - 1e-4f or s > hi + 1e-4f) continue;
                    inside = true;
                    if (is_free(ax.c + u * t + s * ax.n, heading)) return std::make_pair(s, u);
                }
                if (not inside) break;
            }
        }
    return std::nullopt;
}

struct Plan
{
    std::vector<Eigen::Vector2f> waypoints;   ///< what RouteFollower::build is given, in order
    Eigen::Vector2f lead = Eigen::Vector2f::Zero();   ///< the lead-in on the vantage line (has_lead)
    bool has_lead = false;
    Eigen::Vector2f pre = Eigen::Vector2f::Zero(), ap = Eigen::Vector2f::Zero(), post = Eigen::Vector2f::Zero();
    float s_pre = 0.f, s_post = 0.f;          ///< standoffs along the axis (s_post measured PAST the aperture)
    float pre_yaw = 0.f, post_yaw = 0.f;      ///< the final headings: facing the door at P_pre, the travel direction at P_post
    bool through = false, pre_moved = false, post_moved = false, has_axis = false;
    bool pre_omitted = false;                 ///< the robot stands in the doorway: no free vantage between it and the hole
    bool perceived = false;                   ///< the axis is the interaction anchor's opening (else the published targets')
    bool in_reach = false;                    ///< C1: a shut door whose approach contract already holds at the robot: no drive
    std::string why;                          ///< non-empty on failure
};

/// An approach leg whose every waypoint is already inside the robot's arrival disc has no route to drive: the approach is done. It is
/// reported as the route's arrival, as an approach from the doorway is, and never handed to RouteFollower, which cannot fit a curve to
/// zero length (rose_chair1 door_24: at its vantage, 0.00 m refused twice, cross_unreachable). `arrival_tol_m` is the controller's own goal disc.
[[nodiscard]] inline bool approach_already_done(const Plan& p, const Eigen::Vector2f& robot, float arrival_tol_m)
{
    return not p.through and p.why.empty() and not p.waypoints.empty()
           and std::ranges::all_of(p.waypoints, [&](const Eigen::Vector2f& w) { return (w - robot).norm() <= arrival_tol_m; });
}

struct Params
{
    float body_reach_m = 0.33f;   ///< nearest P_pre may come to the aperture plane (the body's reach toward the door)
    float step_m = 0.05f;         ///< the grid's cell
    float post_slide_m = 0.8f;    ///< how far past the published cross target P_post may move (the corridor's forward extent)
    /// Half the opening's width (m). > 0: when nothing is free ON the axis, a vantage may shift sideways (along the wall) as
    /// far as this — still in front of the opening and facing through it (user 2026-11-01, warm11 door_23: mapped 0.1 m from
    /// a side wall, every on-axis pose clipped it; "it has to be a spot in front of the door, which is free"). 0 = on the
    /// axis only (the pre-2026-11-01 rule).
    float opening_half_m = 0.f;
    /// LEAD-IN (2026-11-02, thermostat approach): a point further out on the vantage line, this far from P_pre, so the route's
    /// LAST segment is the door's normal and the robot ARRIVES facing the door instead of turning beside the walls. Set to the
    /// route's smoothing length (the scale over which the curve bends). Never farther from the hole than the robot; the first
    /// free pose toward P_pre; 0 = none.
    float lead_m = 0.f;
    /// CD1 round 1: is door_concept's approach standpoint currently PUBLISHED (its affordance node is in the graph)? false = withdrawn /
    /// never seen: the leg's `approach` is only the last cached one, and a shut door's vantage falls back to the capped one (never
    /// farther from the hole than the robot), as before CD1.
    bool standpoint_live = true;
    /// C1 (bedpilot4_P01): door_concept's own verdict on where the robot stands NOW — its door_reach_prob against the level its
    /// APPROACH CONTRACT states (in_reach below). true = the contract already holds; false = measured, and it does not; nullopt
    /// = no verdict (unmeasured, no contract on the wire): CD1's rule unchanged.
    std::optional<bool> robot_in_reach;
    /// C1 fix round 1: door_concept's published band for a SHUT door — [lo, hi], the standoffs from the aperture centre ON THE AXIS
    /// where its approach contract completes (aff_<door>_approach aff_view_standoff_min/max). lo > hi = it completes nowhere.
    /// nullopt = not published (an older door_concept): CD1's rule.
    std::optional<std::pair<float, float>> band;
};

/// door_concept's verdict, from what it publishes: its door_reach_prob (on the door node) against the level its approach contract
/// declares for that attribute (`pre:door_reach_prob` GE level on aff_<door>_approach — door_approach_pose.h kApproachCompleteProb,
/// 0.90). No verdict when either is missing, or when the probability is door_concept's kUnmeasured sentinel (-1, outside [0, 1]):
/// the range of a probability, not a threshold of ours.
[[nodiscard]] inline std::optional<bool> in_reach(std::optional<float> p_reach, std::optional<float> level)
{
    if (not p_reach.has_value() or not level.has_value() or not std::isfinite(*p_reach) or not std::isfinite(*level)
        or *p_reach < 0.f or *p_reach > 1.f)
        return std::nullopt;
    return *p_reach >= *level;
}

/// A SHUT door's approach is done when door_concept rates the robot in reach — at the build (plan() returns no waypoints) and at
/// every cycle of the drive (the session ends the route there). So the drive from the robot toward the vantage stops at the first
/// pose where the contract holds: the band's nearest pose from the robot's own distance outward, measured by the band's owner
/// (the controller does not know the band's edges — door_concept does not publish them). An open door's leg is not an approach.
[[nodiscard]] inline bool shut_approach_done(bool through, std::optional<bool> robot_in_reach)
{
    return not through and robot_in_reach == std::optional<bool>(true);
}

/// The door route's waypoints. through = the door is open and a cross target is published.
/// `perceived`: the axis of the opening the robot measures (the interaction anchor, in the room frame) — preferred over the
/// one built from the published targets.
[[nodiscard]] inline Plan plan(const Target& approach, const std::optional<Target>& cross, const std::optional<Eigen::Vector2f>& door_centre,
                               const Eigen::Vector2f& robot, bool through, const Params& prm,
                               const std::function<bool(const Eigen::Vector2f&, float)>& is_free,
                               const std::optional<Axis>& perceived = std::nullopt)
{
    Plan out;
    out.through = through and cross.has_value();
    const auto ax = perceived.has_value() ? perceived : axis_from(approach, door_centre);
    out.perceived = perceived.has_value();
    out.has_axis = ax.has_value();
    out.pre = approach.p;
    out.pre_yaw = approach.yaw;
    // ★ C1 (bedpilot4_P01 leg 2): a SHUT door's vantage is where door_concept's APPROACH CONTRACT holds — and door_concept already
    //   says whether it holds where the robot stands. P01: P(reach) 1.00 at 1.55 m, `open` on offer, while CD1 sent the robot to the
    //   1.72 m standpoint inside the bed's inflation (cross_unreachable). In reach ⇒ nothing to drive: `open` proceeds from here (its
    //   orient turn does the facing). Not a distance of ours: the producer's own measure at the producer's own level.
    if (shut_approach_done(out.through, prm.robot_in_reach))
    {
        out.in_reach = true;
        out.pre = robot;
        if (ax.has_value())
        {
            out.s_pre = (robot - ax->c).norm();
            out.pre_yaw = std::atan2(-ax->n.y(), -ax->n.x());
            out.ap = ax->c;
        }
        return out;
    }
    if (ax.has_value())
    {
        const float face = std::atan2(-ax->n.y(), -ax->n.x());   // facing the door = the travel direction through it
        // the published standoff (along this axis), capped by the robot's own distance to the hole
        const float s_robot = (robot - ax->c).norm();
        const float s_pub_raw = (approach.p - ax->c).dot(ax->n);
        const float lat_pub = (approach.p - ax->c).dot(Eigen::Vector2f(-ax->n.y(), ax->n.x()));
        const bool pub_belongs = s_pub_raw > 0.f and (prm.opening_half_m <= 0.f or std::abs(lat_pub) <= prm.opening_half_m);
        // a standpoint that does not belong to this door's pose is no vantage at all: the robot's own distance stands in for it
        const float s_pub = (out.through or pub_belongs) ? s_pub_raw : s_robot;   // (through legs: unchanged)
        // ★ CD1 (bedpilot_P01): the cap serves a door that reads OPEN (its `cross` needs only the body within reach of the hole). A
        //   SHUT door is waited on for `open`, which door_concept offers only inside its actuation band (1.47-2.0 m): a robot nearer
        //   than the band had its vantage at its own 0.74 m, "was at the vantage", and open_not_offered failed the leg. For a shut door
        //   the vantage is door_concept's published standpoint, the one place that owns the band (single source); the free-space
        //   search below still slides it along the axis for the grid's own occupancy.
        // ★ C1 fix round 1 (task-C1-review I2): door_concept PUBLISHES its band (Params::band: the standoffs on the axis where its
        //   approach contract completes for a shut door). With it the vantage is the nearest FREE standoff INSIDE the band, searched
        //   outward from the robot's own distance (clamped into the band) — on the axis first, then sideways within the opening.
        //   A robot in band by distance but off the axis (door_reach_prob's P(facing) is the VIEWING ANGLE from the robot's position,
        //   not its heading) gets the axis point at its own distance: a short move onto the axis, not a turn, which cannot change it.
        //   Nothing free inside the band, or a band that is empty (the contract completes nowhere) ⇒ why: an honest failure.
        //   No band published (an older door_concept) ⇒ CD1's rule below, unchanged.
        std::optional<float> s;
        float lateral = 0.f;   // the vantage's sideways offset along the wall (0 = on the axis)
        if (not out.through and prm.band.has_value())
        {
            const float lo = std::max(prm.band->first, prm.body_reach_m), hi = prm.band->second;
            if (not (hi >= lo))
            {
                out.why = std::format("door_concept's approach contract completes nowhere on the door axis (band [{:.2f}, {:.2f}] m, "
                                      "the body's reach {:.2f} m)", prm.band->first, prm.band->second, prm.body_reach_m);
                return out;
            }
            out.s_pre = std::clamp(s_robot, lo, hi);
            if (const auto v = nearest_free_in_band(*ax, out.s_pre, lo, hi, std::max(0.f, prm.opening_half_m), prm.step_m, face, is_free);
                v.has_value())
            { s = v->first; lateral = v->second; }
            else
            {
                out.why = std::format("no free standpoint inside door_concept's reach band [{:.2f}, {:.2f}] m (searched outward from the "
                                      "robot's {:.2f} m)", lo, hi, s_robot);
                return out;
            }
        }
        else
        {
            out.s_pre = std::min(s_pub, s_robot);
            s = first_free_standoff(*ax, out.s_pre, prm.body_reach_m, prm.step_m, face, is_free);
            // (a robot standing IN the doorway - no free pose between it and the body's reach - has no vantage in front of it, as before)
            // The published standpoint is trusted for a shut door only if it is live AND belongs to this door's current pose: in front of the
            // hole (s > 0) and within the opening's own half-width of the axis (the same span a sideways vantage may take; unknown width =
            // cannot judge, accepted). A standpoint of the door's previous pose (re-sited / re-fitted since) fails and the capped vantage stands.
            if (not out.through and prm.standpoint_live and pub_belongs and s.has_value() and s_pub > out.s_pre)
                if (const auto sp = first_free_standoff(*ax, s_pub, out.s_pre, prm.step_m, face, is_free); sp.has_value())
                    { s = sp; out.s_pre = s_pub; }   // a shut door: from the published standpoint, not from the robot's own distance
            if (not s.has_value() and prm.opening_half_m > 0.f)
                if (const auto v = first_free_vantage(*ax, out.s_pre, prm.body_reach_m, prm.opening_half_m, prm.step_m, face, is_free);
                    v.has_value())
                { s = v->first; lateral = v->second; }
        }
        // No free pose between the robot and the body's reach, the robot being NEARER the hole than the published vantage: it
        // stands in the doorway, and no vantage lies in front of it — a through-leg starts at the aperture (recog_proto13 leg 2:
        // 0.21 m from the hole, the jambs inside every footprint), an approach leg has nothing left to approach: no waypoints,
        // no failure (recog_proto14 leg 2). Not a tolerance: the grid says no such pose exists.
        out.pre_omitted = not s.has_value() and s_robot < s_pub;
        if (not s.has_value() and not out.pre_omitted)
        {
            out.why = std::format("no free standpoint on the door axis between {:.2f} m (published) and {:.2f} m (the body's reach)",
                                  out.s_pre, prm.body_reach_m);
            return out;
        }
        if (s.has_value())
        {
            out.pre_moved = std::abs(*s - out.s_pre) > 1e-4f;
            out.s_pre = *s;
        }
        out.pre = ax->c + out.s_pre * ax->n + lateral * Eigen::Vector2f(-ax->n.y(), ax->n.x());
        out.pre_yaw = face;
        out.ap = ax->c;
        if (not out.pre_omitted and prm.lead_m > 0.f)
        {
            const float s_lead = std::min(out.s_pre + prm.lead_m, s_robot);
            if (s_lead > out.s_pre + prm.step_m)
                if (const auto sl = first_free_standoff(Axis{ax->c + lateral * Eigen::Vector2f(-ax->n.y(), ax->n.x()), ax->n}, s_lead,
                                                        out.s_pre + prm.step_m, prm.step_m, face, is_free);
                    sl.has_value())
                {
                    out.has_lead = true;
                    out.lead = ax->c + *sl * ax->n + lateral * Eigen::Vector2f(-ax->n.y(), ax->n.x());
                }
        }
        if (out.through)
        {
            // ★ THE POINT BEYOND THE DOOR IS THE DOOR'S, AS IN LUCAS BONILLA'S TFM (§5.1, §6.4.3; user 2026-10-31): the cross
            //   target is fixed in the door's frame (door_concept's, on this axis) and driven to; it is NOT searched for in the
            //   current room's grid. Beyond the door is the NEXT room, which this room's map does not hold: the old search for
            //   "a free point past the door on its axis" failed passages that were physically clear (pingpong6/8/10/19/23 —
            //   and succeeded only where a free-space outline happened to leak through the door). The live-returns guard
            //   still protects the body on the way.
            out.s_post = (cross->p - ax->c).dot(-ax->n);
            out.post_moved = false;
            out.post = ax->c - out.s_post * ax->n;
            out.post_yaw = face;
            // P_pre always: at most as far from the hole as the robot (above), so it is never behind the robot; a robot beside
            // the doorway still gets the axis before the jambs (recog_try16).
            if (out.has_lead) out.waypoints.push_back(out.lead);
            if (not out.pre_omitted) out.waypoints.push_back(out.pre);
            out.waypoints.push_back(out.ap);
            out.waypoints.push_back(out.post);
            return out;
        }
        if (out.has_lead) out.waypoints.push_back(out.lead);
        if (not out.pre_omitted) out.waypoints.push_back(out.pre);
        return out;
    }
    // no aperture centre: the targets as published (logged by the caller)
    out.waypoints.push_back(approach.p);
    if (out.through)
    {
        out.post = cross->p;
        out.post_yaw = cross->yaw;
        out.waypoints.push_back(cross->p);
    }
    return out;
}

}   // namespace rc::door_route
