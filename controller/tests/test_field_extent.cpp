// Task 3f (tour3A leg 1): the doorway's cost-to-go past a shallow newborn room, `through` as a posterior, and a bounded clearing.
// Build+run (from controller/; one line):
//   g++ -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 tests/test_field_extent.cpp src/local_policy/cost_to_go.cpp
//     -o /tmp/tfe && /tmp/tfe
//
// The fixture is tour3A's field dump (controller/policy_field_dump_1792613629022.txt), straightened: room_2 just born as a
// 2.1-m-deep rectangle, the planner raster ending 0.54 m past its far edge, the robot 0.12 m past the door plane, and the doorway
// goal line 2.84 m past the door — beyond the raster.
#include "../src/local_policy/cost_to_go.h"
#include "../src/local_policy/cross_through.h"
#include "../src/local_policy/door_leaf.h"
#include "../src/local_policy/field_extent.h"
#include "../src/local_policy/policy_tick_gate.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace rc::policy;
using V = Eigen::Vector2f;
static int fails = 0;
#define CHECK(name, cond) do { const bool ok_ = (cond); std::printf("%s %s\n", ok_ ? "PASS" : "FAIL", name); if (not ok_) ++fails; } while (0)

namespace
{
// the newborn room's outline (room frame) and the planner's raster around it (its outside-room margin is occupied)
constexpr float kRx0 = -1.0f, kRx1 = 3.5f, kRy0 = 0.06f, kRy1 = 2.17f;
const PlannerExtent kExt{{-1.212f, -0.414f}, {3.708f, 2.706f}};
constexpr float kPlannerCell = 0.10f, kRins = 0.20f, kFieldCell = 0.05f, kCirc = 0.3183f;
// the planner's EDT: distance to the nearest occupied cell — everything outside the outline is occupied (0)
float planner_distance(const V& p)
{
    if (p.x() < kRx0 or p.x() > kRx1 or p.y() < kRy0 or p.y() > kRy1) return 0.f;
    return std::min({p.x() - kRx0, kRx1 - p.x(), p.y() - kRy0, kRy1 - p.y()});
}
// the door is at (-0.2, 0.06), normal +y; the measured opening's corridor: 1 m back into the room left, one cell past the line
constexpr float kDoorY = 0.06f, kPast = 2.84f;
bool corridor(const V& p) { return p.x() >= -0.65f and p.x() <= 0.25f and p.y() >= kDoorY - 1.0f and p.y() <= kDoorY + kPast + 0.05f; }
std::vector<V> goal_line()
{
    std::vector<V> g;
    for (float x = -0.6f; x <= 0.2001f; x += 0.08f) g.emplace_back(x, kDoorY + kPast);
    return g;
}
bool free_of(float d) { return d - 0.5f * kPlannerCell > kRins; }   // goal_adapter.h field_free_from_distance
}  // namespace

int main()
{
    const auto goals = goal_line();
    const V robot{-0.22f, 0.18f};   // the centre 0.12 m past the plane: switched, the body not yet wholly through
    const float unseen = unseen_prior_density(0.2446f, kPlannerCell, 1.f);   // Shadow's hull area

    // ── (b) BEFORE: the field over the planner's extent only (controller_policy_drive.cpp until Task 3f) ⇒ inf everywhere
    {
        const V o = kExt.lo;
        const V span = kExt.hi - kExt.lo;
        const CostToGo::Grid g{o, kFieldCell, int(std::ceil(span.x() / kFieldCell)) + 1, int(std::ceil(span.y() / kFieldCell)) + 1};
        auto free = [](const V& p) { return free_of(planner_distance(p)) or corridor(p); };
        CostToGo c;
        c.build(g, free, [](const V&) { return 0.f; }, goals);
        CHECK("before_3f_goal_off_the_planner_grid_field_inf_at_robot", c.seeded_goal_cells() == 0 and std::isinf(c.at(robot)));
    }
    // ── (b) AFTER: the field's grid covers extent ∪ goal points ∪ robot; off-extent cells are unseen (priced, not walls)
    CostToGo c;
    {
        const CostToGo::Grid g = field_grid(kExt, goals, robot, kCirc + kFieldCell, kFieldCell);
        auto dist = [](const V& p) { return extended_distance(kExt, p, planner_distance); };
        auto free = [&](const V& p) { return free_of(dist(p)) or corridor(p); };
        auto extra = [&](const V& p) { return kExt.contains(p) ? 0.f : unseen; };
        c.build(g, free, extra, goals);
        const float f = c.at(robot);
        CHECK("goal_points_on_the_field_grid", c.seeded_goal_cells() > 0);
        CHECK("field_finite_at_robot_past_the_door", std::isfinite(f));
        // the route length is the straight way down the corridor; the price adds the unseen strip's toll, finite
        const float straight = kDoorY + kPast - robot.y();
        CHECK("route_metres_close_to_straight", std::abs(c.at_length(robot) - straight) < 0.15f);
        std::printf("   field %.2f m (route %.2f m, unseen density %.2f m/m)\n", f, c.at_length(robot), unseen);
        CHECK("price_includes_the_unseen_toll", f > c.at_length(robot) + 0.5f * unseen * (kDoorY + kPast - kExt.hi.y()));
        // a cell just past the raster's edge, outside the corridor, is next to the raster's occupied margin: not free
        CHECK("unseen_cell_beside_the_margin_not_free", not free(V(2.0f, kExt.hi.y() + 0.10f)));
        // ... one well away from the raster is free (unseen space is not a wall) and priced at the prior
        CHECK("unseen_cell_far_from_the_margin_free_and_priced", free(V(2.0f, kExt.hi.y() + 0.40f)) and extra(V(2.0f, kExt.hi.y() + 0.40f)) == unseen);
        CHECK("unseen_prior_is_ln2_per_planner_cell", std::abs(unseen - 0.2446f / 0.01f * std::log(2.f)) < 1e-3f);
    }

    // ── (a) THROUGH AS A POSTERIOR: the robot just past the door, room_concept has switched it into room_2. Walk it down the
    //    field (5 cm steps toward the cheapest neighbour) until P(through | s, switch) > 1/2 — and that comes well before the
    //    old 2.0-m line, and inside the newborn outline.
    {
        const float h = 0.2840f;   // Shadow's |x|max: the body's farthest point from its centre (a stated bound on its rear)
        const double sigma_s = 0.05, sigma_r = 0.06;
        V p = robot;
        int steps = 0;
        double pt = p_through_given_switch(p.y() - kDoorY, sigma_s, h, sigma_r);
        while (pt <= 0.5 and steps < 200)
        {
            V best = p;
            float fb = c.at(p);
            for (int k = 0; k < 16; ++k)
            {
                const float a = k * 2.f * float(M_PI) / 16.f;
                const V q = p + 0.05f * V(std::cos(a), std::sin(a));
                if (const float fq = c.at(q); fq < fb) { fb = fq; best = q; }
            }
            if (best == p) break;
            p = best;
            ++steps;
            pt = p_through_given_switch(p.y() - kDoorY, sigma_s, h, sigma_r);
        }
        std::printf("   through at s %.2f m after %d steps (P %.3f)\n", p.y() - kDoorY, steps, pt);
        CHECK("through_reached_on_the_finite_field", pt > 0.5);
        CHECK("through_well_before_the_2m_standoff", p.y() - kDoorY < 1.0f and p.y() < kRy1);
    }
    {
        // the posterior's shape: monotone in s; a switch on a vague pose says less; the switch alone does not make a body
        // whose centre is on the plane wholly past it; deep past the plane it is ~1
        const double h = 0.284;
        CHECK("p_monotone_in_s", p_through_given_switch(0.2, 0.05, h, 0.05) < p_through_given_switch(0.3, 0.05, h, 0.05)
                                     and p_through_given_switch(0.3, 0.05, h, 0.05) < p_through_given_switch(0.4, 0.05, h, 0.05));
        CHECK("p_centre_on_plane_not_through", p_through_given_switch(0.0, 0.05, h, 0.05) < 0.01);
        CHECK("p_deep_past_through", p_through_given_switch(1.0, 0.05, h, 0.05) > 0.999);
        // the pose says s ~ 0.2 ± 0.3 (vague): a precise switch (σ_r small) cuts away s < 0 and RAISES P; a vague one barely
        const double p_none = 0.5 * std::erfc(-(0.2 - h) / (0.3 * std::sqrt(2.0)));
        const double p_sharp = p_through_given_switch(0.2, 0.3, h, 0.01), p_vague = p_through_given_switch(0.2, 0.3, h, 3.0);
        std::printf("   vague pose s 0.2 +- 0.3: no switch %.3f, vague switch %.3f, sharp switch %.3f\n", p_none, p_vague, p_sharp);
        CHECK("switch_is_evidence_weighted_by_its_sigma", p_sharp > p_vague and p_vague >= p_none - 1e-9 and p_vague - p_none < 0.05);
        CHECK("p_nonfinite_s_judges_nothing", p_through_given_switch(std::numeric_limits<double>::quiet_NaN(), 0.05, h, 0.05) == 0.0);
    }

    // ── fix round 1 (I-1): THROUGH = CLEAR OF THE LEAF'S SWEEP. A leaf 0.85 m long swung 90° INTO the entered room reaches
    //    0.87 m past the plane (+ half thickness): `through` must wait until the body's rear is past it; a leaf opening into
    //    the room LEFT reaches nothing past the plane and leaves the event at the body's own extent.
    {
        const double h = 0.284, ss = 0.05, sr = 0.06;
        const LeafReach into_entered[] = {{0.85 * std::sin(1.57) + 0.02, 1.0}};
        const LeafReach into_left[] = {{0.0, 1.0}};
        CHECK("leaf_into_entered_room: not through at s 0.32 (where the bare body was)",
              p_through_past_leaf(0.32, ss, h, sr, into_entered) < 0.5 and p_through_given_switch(0.32, ss, h, sr) > 0.5);
        CHECK("leaf_into_entered_room: not through just short of h + d", p_through_past_leaf(h + 0.87 - 0.05, ss, h, sr, into_entered) < 0.5);
        CHECK("leaf_into_entered_room: through once past h + d", p_through_past_leaf(h + 0.87 + 0.05, ss, h, sr, into_entered) > 0.5);
        CHECK("leaf_into_room_left: the body's own extent decides",
              std::abs(p_through_past_leaf(0.32, ss, h, sr, into_left) - p_through_given_switch(0.32, ss, h, sr)) < 1e-12);
        // a mixture: 70 % the leaf swings into the entered room, 30 % into the room left — at s past h but inside the sweep,
        // P = 0.3 · P(past h) ≈ 0.3 < 1/2: still not through
        const LeafReach mix[] = {{0.87, 0.7}, {0.0, 0.3}};
        const double pm = p_through_past_leaf(0.5, ss, h, sr, mix);
        std::printf("   mixture 70/30 at s 0.50: P(through) %.3f\n", pm);
        CHECK("leaf_mixture_marginalised_by_P", std::abs(pm - 0.3 * p_through_given_switch(0.5, ss, h, sr)
                                                         - 0.7 * p_through_given_switch(0.5, ss, h + 0.87, sr)) < 1e-9 and pm < 0.5);
        CHECK("no_leaf_hypotheses: the bare event", std::abs(p_through_past_leaf(0.32, ss, h, sr, {}) - p_through_given_switch(0.32, ss, h, sr)) < 1e-12);
    }
    // ── fix round 1 (I-1): THE NEXT GOAL'S FIELD STILL CONTAINS THE LEAF while the body is within its reach. The passage has
    //    ended; the next goal (an explore standpoint 1.5 m to the robot's right, beyond the leaf) is priced with the held leaf.
    {
        LeafHypothesis lh;
        lh.hinge = V(0.25f, kDoorY);          // hinge on the right jamb, swung 90° into room_2
        lh.dir = V(0.f, 1.f);
        lh.length = 0.85f;
        lh.p = 1.f;
        lh.pivot = V(-0.2f, kDoorY);
        DoorLeaf leaf;
        leaf.hyps.push_back(lh);
        std::vector<float> no_risk;
        const DoorLeafEvidence ev = explain_residual_by_leaf(leaf, {}, 0.05f, no_risk, kRins);
        const V robot_in(-0.2f, kDoorY + 0.45f), robot_far(-0.2f, kDoorY + 1.60f + kCirc);
        CHECK("held_leaf_zone: a body 0.45 m past the plane is within the leaf's reach",
              body_within_door_zone(robot_in, kCirc, V(-0.2f, kDoorY), 0.45f, leaf));
        CHECK("held_leaf_zone: released once outside the sweep and the opening",
              not body_within_door_zone(robot_far, kCirc, V(-0.2f, kDoorY), 0.45f, leaf));
        const V next_goal(1.3f, kDoorY + 0.45f);
        const CostToGo::Grid g = field_grid(kExt, std::span<const V>(&next_goal, 1), robot_in, kCirc + kFieldCell, kFieldCell);
        auto free = [](const V& p) { return free_of(extended_distance(kExt, p, planner_distance)) or corridor(p); };
        CostToGo bare, with_leaf;
        bare.build(g, free, [](const V&) { return 0.f; }, std::span<const V>(&next_goal, 1));
        with_leaf.build(g, free, [&](const V& p) { return door_leaf_density(ev, p); }, std::span<const V>(&next_goal, 1));
        std::printf("   next goal from inside the sweep: field %.2f m without the leaf, %.2f m with it\n", bare.at(robot_in), with_leaf.at(robot_in));
        CHECK("next_goal_field_contains_the_leaf", with_leaf.at(robot_in) > bare.at(robot_in) + 0.5f);
    }

    // ── (c) A CLEARING THE POLICY CANNOT SERVE IS GIVEN UP — bounded, never for ever
    {
        ClearingNoRoute clk;
        UnreachLatch latch;
        std::uint64_t t = 1000, gave_up_at = 0;
        for (int i = 0; i < 2000 and gave_up_at == 0; ++i, t += 50)
            if (clk.on_tick(t, NoRouteObs::Infinite, false, false, latch)) gave_up_at = t;
        CHECK("infinite_field_gives_clearing_up", gave_up_at != 0 and gave_up_at - 1000 <= kNoRouteReportMs + 100);
        ClearingNoRoute c2;
        t = 1000;
        bool any = false;
        for (int i = 0; i < 2000; ++i, t += 50)   // Blind / frame-wait ticks evaluate no field: no evidence, never given up
            any = c2.on_tick(t, i == 0 ? NoRouteObs::Infinite : NoRouteObs::NotEvaluated, false, false, latch) or any;
        CHECK("unevaluated_ticks_never_give_up", not any);
        ClearingNoRoute c3;
        t = 1000;
        any = false;
        for (int i = 0; i < 2000; ++i, t += 50)   // a finite field now and then: the clock restarts
            any = c3.on_tick(t, i % 50 == 49 ? NoRouteObs::Finite : NoRouteObs::Infinite, false, false, latch) or any;
        CHECK("finite_field_resets_the_clock", not any);
    }

    // clean18: the leaf of the door just crossed is a known obstacle for the PLANNER (a route built while residual is still empty)
    {
        LeafHypothesis h;
        h.hinge = V(1.f, 2.f); h.dir = V(0.f, 1.f); h.length = 0.9f; h.half_thick = 0.02f; h.p = 0.7f;
        LeafHypothesis h2 = h; h2.dir = V(1.f, 0.f); h2.p = 0.3f;
        DoorLeaf one; one.hyps.push_back(h);
        DoorLeaf two; two.hyps = {h, h2};
        CHECK("leaf_polygons_empty_leaf", door_leaf_polygons(DoorLeaf{}, 0.05f).empty());
        const auto poly = door_leaf_polygons(one, 0.05f);
        CHECK("leaf_polygons_one_rectangle", poly.size() == 1 and poly.front().size() == 4);
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (const V& q : poly.front()) { x0 = std::min(x0, q.x()); x1 = std::max(x1, q.x()); y0 = std::min(y0, q.y()); y1 = std::max(y1, q.y()); }
        CHECK("leaf_polygons_span_hinge_to_tip", std::abs(y0 - 2.f) < 1e-4f and std::abs(y1 - 2.9f) < 1e-4f);
        CHECK("leaf_polygons_at_least_one_cell_wide", x1 - x0 >= 0.05f - 1e-4f);
        CHECK("leaf_polygons_every_hypothesis", door_leaf_polygons(two, 0.05f).size() == 2);   // geometry only
        // what the planner gets: one guess is certain (hard), two are one leaf whose price is the OTHER guess's probability
        const auto w1 = door_leaf_weighted_polygons(one, 0.05f), w2 = door_leaf_weighted_polygons(two, 0.05f);
        CHECK("leaf_weighted_one_is_certain", w1.size() == 1 and std::isinf(w1[0].risk_nats));
        CHECK("leaf_weighted_two_exclude_each_other", w2.size() == 2 and std::abs(w2[0].risk_nats + std::log(0.3f)) < 1e-4f and std::abs(w2[1].risk_nats + std::log(0.7f)) < 1e-4f);
    }

    std::printf("%s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILURES", fails);
    return fails == 0 ? 0 : 1;
}
