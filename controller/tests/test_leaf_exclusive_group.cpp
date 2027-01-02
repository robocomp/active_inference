// The remembered door leaf as ONE obstacle with mutually exclusive guesses (live: lwwAB2 leg 2, 2027-01-01).
// The controller held two guesses of one leaf, p = 0.99966 and 0.00034. Both were drawn as solid walls, one on each side of
// the robot: the field was infinite and the leg failed. Only one of the guesses can be true, so a body placement B costs
//   -log( sum of p_k over the guesses B does NOT touch / sum of all p_k ).
// The expected values below come from that line, not from the code.
// Pins (what would break each):
//   1. one certain guess is the hard polygon of before, bit for bit (clean18)          <- pricing p = 1 as soft
//   2. the mixture: one guess, the other, both, none                                   <- summing the guesses as independent
//   3. independent objects keep their old price; two groups do not mix                 <- a group id ignored or shared
//   4. extreme and unnormalised weights: no NaN, no wall from an unlikely guess        <- 1 - p instead of the others' sum
//   5. a live return hardens its own cell only                                         <- live hits skipped for a group
//   6. standing inside the wrong guess: a way out                                      <- any hard stamp of a guess < 1
//   7. the failure, with its numbers                                                   <- the old hard polygons
//   8. a nearly certain TRUE leaf with an unlikely alternative is still driven around  <- the mixture priced too low
//   9. body_risk_at without the group; ordinary worlds read exactly as before          <- the +inf that is no longer 0
// Build+run (from controller/; one line):
//   g++ -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -fPIC -Isrc -I../common $(pkg-config --cflags Qt6Core) tests/test_leaf_exclusive_group.cpp
//       src/grid_planner.cpp src/local_policy/cost_to_go.cpp ../common/robot_footprint/robot_footprint.cpp ../common/robot_footprint/mesh_hull.cpp
//       -o /tmp/tleg -ldsr_api -ldsr_core -lfastcdr -lfastdds $(pkg-config --libs Qt6Core) && /tmp/tleg   (one line; goal_adapter.h pulls DSR/Qt)

#include "door_leaf_obstacles.h"
#include "grid_planner.h"
#include "local_policy/cost_to_go.h"
#include "local_policy/goal_adapter.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace
{
using V = Eigen::Vector2f;
using Poly = std::vector<V>;
int failures = 0;
void check(bool ok, const char* what) { std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what); if (not ok) ++failures; }
bool near(float a, double b, double tol = 1e-3) { return std::isfinite(a) and std::abs(double(a) - b) <= tol; }
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kCell = 0.06f, kInscribed = 0.23f;   // the planner's cell and the bare body's radius in the dump

Poly box(float x0, float y0, float x1, float y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }
rc::GridPlanner planner() { rc::GridPlanner p; p.params.cell_size_m = kCell; p.params.safety_margin_m = 0.05f; return p; }
rc::policy::LeafHypothesis guess(const V& hinge, const V& tip, float p)
{
    rc::policy::LeafHypothesis h;
    h.hinge = hinge; h.length = (tip - hinge).norm(); h.dir = (tip - hinge) / h.length; h.p = p;
    return h;
}
rc::policy::DoorLeaf leaf(std::vector<rc::policy::LeafHypothesis> h) { return {.hyps = std::move(h)}; }

// the field as controller_policy_drive.cpp builds it: free test on the hard distance, density = weight x body_risk_at
rc::policy::CostToGo field(const rc::GridPlanner& g, const V& goal)
{
    const V origin = g.grid_origin() - 0.5f * V::Constant(g.cell_size());
    const float c = 0.05f;
    const rc::policy::CostToGo::Grid grid{origin, c, int(std::ceil(g.width() * g.cell_size() / c)) + 1, int(std::ceil(g.height() * g.cell_size() / c)) + 1};
    const std::vector<V> goals{goal};
    rc::policy::CostToGo f;
    f.build(grid, [&](const V& p) { return rc::policy::field_free_from_distance(g.distance_at(p), g.cell_size(), kInscribed); },
            [&](const V& p) { return g.params.residual_risk_weight * g.body_risk_at(p); }, goals);
    return f;
}
template <class Fn> void over_room(const Poly& r, Fn&& fn)
{ for (float x = r[0].x() - 0.3f; x < r[2].x() + 0.3f; x += 0.11f) for (float y = r[0].y() - 0.3f; y < r[2].y() + 0.3f; y += 0.11f) fn(V(x, y)); }
}  // namespace

int main()
{
    const Poly room = box(0.f, 0.f, 8.f, 6.f);
    // two guesses 3 m apart (no placement touches both) and, for "both", two that cross
    const auto A = guess({2.f, 3.f}, {2.9f, 3.f}, 1.f), B = guess({5.f, 3.f}, {5.9f, 3.f}, 1.f);
    const V onA{2.45f, 3.f}, onB{5.45f, 3.f}, away{4.f, 1.f};
    auto with = [](rc::policy::LeafHypothesis h, float p) { h.p = p; return h; };

    std::printf("1. one certain guess = the hard polygon of before\n");
    for (const auto& one : {leaf({A}), leaf({with(A, 0.7f)}), leaf({A, with(B, 0.f)})})
    {
        auto now = planner(), before = planner();
        now.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(one, kCell));
        before.set_world(room, rc::policy::door_leaf_polygons(leaf({A}), kCell));
        bool same = true;
        over_room(room, [&](const V& p)
        {
            same = same and now.distance_at(p) == before.distance_at(p) and now.body_risk_at(p) == before.body_risk_at(p);
            for (float th = 0.f; th < 6.f; th += 0.7f) same = same and now.pose_free(p, th) == before.pose_free(p, th);
        });
        check(now.world_hash() == before.world_hash() and same, "same hash, distance, free test and risk everywhere");
        // distance_at interpolates between cell centres: on an occupied cell it reads less than one cell, not exactly 0.
        check(now.distance_at(onA) < kCell, "its cells are hard");
        check(not now.plan({1.f, 1.f}, onA).has_value(), "no route ends on it");
    }
    check(rc::policy::door_leaf_obstacles(leaf({}), kCell).empty(), "no leaf, no obstacle");

    std::printf("2. the mixture\n");
    for (const auto& [pa, pb] : {std::pair{0.5f, 0.5f}, std::pair{0.9f, 0.1f}, std::pair{0.99966f, 0.00034f}})
    {
        auto g = planner();
        g.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, pa), with(B, pb)}), kCell));
        std::printf("    p = (%.5f, %.5f): on A %.5f, on B %.5f nats\n", pa, pb, g.body_risk_at(onA), g.body_risk_at(onB));
        check(near(g.body_risk_at(onA), -std::log(double(pb) / (double(pa) + pb)), 5e-3), "touching A costs -log(p_B)");
        check(near(g.body_risk_at(onB), -std::log(double(pa) / (double(pa) + pb)), 1e-4), "touching B costs -log(p_A)");
        check(g.body_risk_at(away) == 0.f and g.distance_at(onA) > 0.f and g.distance_at(onB) > 0.f, "touching none is free; neither is a wall");
    }
    {
        const auto C = guess({2.45f, 2.55f}, {2.45f, 3.45f}, 1.f);   // crosses A at onA
        auto g = planner();
        g.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, 0.5f), with(C, 0.5f)}), kCell));
        check(g.body_risk_at(onA) == kInf, "touching every guess at once is impossible (the leaf is in one of them)");
        check(std::isfinite(field(g, {1.f, 1.f}).at({4.f, 5.f})), "and the field around it stays finite");
        auto three = planner();
        three.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, 0.5f), with(C, 0.3f), with(B, 0.2f)}), kCell));
        check(near(three.body_risk_at(onA), -std::log(0.2), 5e-3), "touching two of three costs -log(p of the third)");
    }

    std::printf("3. independent objects, and two groups\n");
    {
        auto obst = rc::policy::door_leaf_obstacles(leaf({with(A, 0.5f), with(guess({2.45f, 2.55f}, {2.45f, 3.45f}, 1.f), 0.5f)}), kCell);
        auto ind = obst;
        for (auto& o : ind) o.exclusive_group = 0;
        auto g = planner();
        g.set_world(room, {}, {}, ind);
        check(near(g.body_risk_at(onA), 2.0 * std::log(2.0), 5e-3), "group 0: two independent objects cost 2 log 2, as before");
        auto other = obst;
        for (auto& o : other) o.exclusive_group = 7;
        other.erase(other.begin());                                   // a group of its own with one member, over the same place
        auto two = rc::policy::door_leaf_obstacles(leaf({with(A, 0.5f), with(B, 0.5f)}), kCell);
        auto far = rc::policy::door_leaf_obstacles(leaf({with(guess({2.45f, 2.55f}, {2.45f, 3.45f}, 1.f), 0.9f), with(guess({7.f, 5.f}, {7.6f, 5.f}, 1.f), 0.1f)}), kCell, 7);
        two.insert(two.end(), far.begin(), far.end());
        auto h = planner();
        h.set_world(room, {}, {}, two);
        check(near(h.body_risk_at(onA), std::log(2.0) - std::log(0.1), 5e-3), "two groups: each priced alone, then added");
    }

    std::printf("4. extreme and unnormalised weights\n");
    {
        auto g = planner();
        g.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, 1.f), with(B, 1e-8f)}), kCell));
        std::printf("    p = (1, 1e-8): on A %.3f, on B %.3g\n", g.body_risk_at(onA), g.body_risk_at(onB));
        check(near(g.body_risk_at(onA), -std::log(1e-8), 0.1), "the likely guess costs about 18.4 nats");
        check(g.body_risk_at(onB) >= 0.f and g.body_risk_at(onB) < 1e-6f and g.distance_at(onB) > 0.f, "the unlikely one costs nothing and is no wall");
        auto u = planner();
        u.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, 0.2f), with(B, 0.6f)}), kCell));
        check(near(u.body_risk_at(onA), -std::log(0.75), 5e-3) and near(u.body_risk_at(onB), -std::log(0.25), 5e-3), "weights that sum to 0.8 are normalised");
        bool finite = true;
        over_room(room, [&](const V& p) { finite = finite and not std::isnan(g.body_risk_at(p)) and not std::isnan(u.body_risk_at(p)); });
        check(finite, "no NaN anywhere");
    }

    std::printf("5. a live LiDAR return inside a guess\n");
    {
        auto obst = rc::policy::door_leaf_obstacles(leaf({with(A, 0.5f), with(B, 0.5f)}), kCell);
        obst[0].live_hits = {onA};
        auto g = planner();
        g.set_world(room, {}, {}, obst);
        check(g.distance_at(onA) < kCell, "the cell with the return is hard");
        check(g.distance_at({2.85f, 3.f}) > 0.2f and g.distance_at(onB) > 1.f, "the rest of that guess and the other guess are not");
    }

    std::printf("6. the robot inside the wrong guess\n");
    for (const float pa : {0.9f, 0.5f})
    {
        auto g = planner();
        g.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({with(A, pa), with(B, 1.f - pa)}), kCell));
        const V goal{5.45f, 5.f};
        const auto f = field(g, goal);
        check(g.pose_free(onB, 0.f) and g.plan(onB, goal).has_value(), "the planner finds a way out");
        check(std::isfinite(f.at(onB)) and f.at(onB) > f.at({5.45f, 3.6f}), "the field is finite and falls towards the goal");
    }

    std::printf("7. lwwAB2, leg 2\n");
    {
        const Poly r2 = box(-4.f, -2.5f, 3.04f, 4.6f);
        // the tilted rectangles whose boxes the dump gives: (1.991..2.865, 1.461..1.707) and (2.005..2.883, 0.807..1.013)
        const auto N = guess({2.858f, 1.678f}, {1.998f, 1.490f}, 0.99966f), S = guess({2.877f, 0.836f}, {2.011f, 0.984f}, 0.00034f);
        const V robot{2.61327f, 1.20356f}, goal{2.61097f, 1.70353f};
        auto before = planner(), now = planner();
        before.set_world(r2, rc::policy::door_leaf_polygons(leaf({N, S}), kCell));
        now.set_world(r2, {}, {}, rc::policy::door_leaf_obstacles(leaf({N, S}), kCell));
        const V open{0.f, 1.2f};
        std::printf("    field at the robot: to the goal %.2f -> %.2f, to the open room %.2f -> %.2f\n", field(before, goal).at(robot),
                    field(now, goal).at(robot), field(before, open).at(robot), field(now, open).at(robot));
        check(not std::isfinite(field(before, goal).at(robot)), "before: infinite (the failure is reproduced)");
        check(std::isfinite(field(now, goal).at(robot)), "now: finite");
        check(std::isfinite(field(now, open).at(robot)) and now.plan(robot, open).has_value(), "now: the robot can leave");
        check(now.body_risk_at({2.45f, 0.5f}) < 1e-3f and now.body_risk_at({2.44f, 0.91f}) < 1e-3f, "the wrong guess costs nearly nothing");
    }

    std::printf("8. a true leaf at 0.9997, with an unlikely alternative: still driven around (clean18 with two guesses)\n");
    {
        // the leaf stands across the straight line; the way round its free end is short
        const auto T = guess({4.f, 6.f - 0.05f}, {4.f, 3.2f}, 0.9997f), W = guess({6.5f, 1.f}, {7.4f, 1.f}, 0.0003f);
        auto g = planner();
        g.set_world(room, {}, {}, rc::policy::door_leaf_obstacles(leaf({T, W}), kCell));
        const auto path = g.plan({3.f, 4.f}, {5.f, 4.f});
        check(path.has_value(), "a route exists");
        bool through = not path.has_value();
        if (path.has_value())
            for (std::size_t i = 1; i < path->size(); ++i)
                for (float s = 0.f; s <= 1.f; s += 0.01f)
                {
                    const V q = (*path)[i - 1] + s * ((*path)[i] - (*path)[i - 1]);
                    through = through or (std::abs(q.x() - 4.f) < 0.05f and q.y() > 3.2f);
                }
        check(not through, "and it goes round the leaf, not through it");
        check(g.last_route_risk_nats() < 0.1f, "without touching the likely guess");
        check(g.fit_nats_some_heading({4.2f, 4.f}) > 5.f, "a standpoint against the leaf is refused: P(fits) < 1 %");
    }

    std::printf("9. leaving the group out, and worlds without one\n");
    {
        auto obst = rc::policy::door_leaf_obstacles(leaf({with(A, 0.9f), with(B, 0.1f)}), kCell);
        rc::ObjectObstacle ghost{.polygon = box(2.2f, 2.8f, 2.7f, 3.2f), .risk_nats = rc::object_existence_nats(0.02f)};
        obst.push_back(ghost);
        auto g = planner();
        g.set_world(room, {}, {}, obst);
        check(near(g.body_risk_at(onA, false), rc::object_existence_nats(0.02f), 1e-5), "without the group: the other soft object alone");
        check(near(g.body_risk_at(onA), rc::object_existence_nats(0.02f) - std::log(0.1), 5e-3), "with it: both");
        // the value that was clamped (+inf -> 0) cannot arise in a world that existed before
        const std::vector<V> cells{{3.f, 2.f}, {3.05f, 2.f}, {6.f, 4.f}};
        const std::vector<float> risk{0.8f, 12.f, kInf};
        const std::vector<rc::ObjectObstacle> old{ghost, {.polygon = box(6.f, 1.f, 7.f, 2.f), .risk_nats = kInf}};
        auto w = planner();
        w.set_world(room, {box(1.f, 4.f, 1.5f, 5.f)}, rc::OccupiedCells{.centres = cells, .cell_size_m = 0.05f, .risk_nats = risk}, old);
        bool finite = true;
        over_room(room, [&](const V& p) { finite = finite and std::isfinite(w.body_risk_at(p)) and w.body_risk_at(p) == w.body_risk_at(p, false); });
        check(finite, "soft cells, hard cells, walls, outside: finite, and the same with and without the flag");
        check(w.body_risk_at({100.f, 100.f}) == 0.f and planner().body_risk_at(onA) == 0.f, "outside the grid and with no world: 0");
    }

    std::printf("\n%s (%d failures)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
