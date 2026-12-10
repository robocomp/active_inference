// OX1 (2026-12-09): a modelled object is an obstacle WEIGHTED BY ITS EXISTENCE BELIEF, not a wall.
// Live case (tour 12-09, bed_30): a phantom bed at obj_exist_prob 0.02 — a 1.75 x 2.10 m box inflated from a TV-stand sliver —
// was rasterised as a hard polygon and held the robot for over two minutes ("HOLDING — no route").
// The model (docs/superpowers/specs/2026-12-09-ox1-existence-weighted-obstacles.md):
//   P(cell c blocked by object k) = P(k exists) · P(c ⊂ footprint_k | k exists);  the body overlapping k's footprint touches k
//   iff k exists, ONE Bernoulli for all the cells it covers (common mode), so the planner's soft layer charges
//   -log(1 - p_k) once per object under the body. p = 1 (or no stated belief) = +inf = the hard polygon of today.
// Pins:
//   1. object_existence_nats: the pricing function (unknown -> hard, p=1 -> hard, p=0 -> free, else -log(1-p));
//   2. a p=0.02 object across the ONLY corridor: a route exists and P(contact) along it is p (small);
//   3. the same object at p=1 (and with no stated p): no route, and the planner's world is bit-identical to today's polygon;
//      a near-certain object the LiDAR sees (live returns in the body band inside it) also leaves no route;
//   4. intermediate p: route cost and P(contact) monotone in p; with a detour available a confirmed object is still avoided;
//   5. the bed_30 shape: a phantom with a REAL thing (live returns) inside it — the thing is hard, the rest of the box a toll;
//   6. the standpoint check (standpoint_fit.h) with a low-p object under the standpoint serves, at p=1 hands back;
//   7. what the local policy reads (body_risk_at = the soft density, distance_at = the hard field) and the shared oracle agree.
// Truth != prior: the p values are not any producer's prior or clamp (0.5, the 0.982 log-odds clamp, a class prior).
// Build+run (from controller/; pure Eigen + std):
//   g++ -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -Isrc tests/test_existence_weighted_obstacles.cpp src/grid_planner.cpp
//       src/local_policy/cost_to_go.cpp ../common/robot_footprint/robot_footprint.cpp ../common/robot_footprint/mesh_hull.cpp
//       -o /tmp/tewo && /tmp/tewo   (one line)

#include "grid_planner.h"
#include "standpoint_fit.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <vector>

namespace
{
int failures = 0;
void check(bool ok, const char *what)
{
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (not ok) ++failures;
}
constexpr float kInf = std::numeric_limits<float>::infinity();

using Poly = std::vector<Eigen::Vector2f>;
Poly box(float x0, float y0, float x1, float y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }

rc::GridPlanner planner() { rc::GridPlanner p; p.params.cell_size_m = 0.10f; p.params.safety_margin_m = 0.05f; return p; }

rc::ObjectObstacle object(const Poly &poly, std::optional<float> p, std::vector<Eigen::Vector2f> hits = {})
{ return {.polygon = poly, .risk_nats = rc::object_existence_nats(p), .live_hits = std::move(hits)}; }

// The corridor: 8 x 1.2 m, the ONLY way from x=1 to x=7. The object spans it (and a little past both walls).
const Poly kCorridor = box(0.f, 0.f, 8.f, 1.2f);
const Poly kAcross = box(3.5f, -0.1f, 4.5f, 1.3f);
const Eigen::Vector2f kStart{1.f, 0.6f}, kGoal{7.f, 0.6f};
}  // namespace

int main()
{
    std::printf("1. the price of an object, from its existence belief\n");
    {
        check(std::isinf(rc::object_existence_nats(std::nullopt)), "no stated P(exists): +inf (hard, the conservative no-belief rule)");
        check(std::isinf(rc::object_existence_nats(1.f)), "P = 1: +inf (hard)");
        check(rc::object_existence_nats(0.f) == 0.f, "P = 0: no price");
        check(std::isinf(rc::object_existence_nats(std::numeric_limits<float>::quiet_NaN())), "P = NaN: unusable -> hard");
        check(std::isinf(rc::object_existence_nats(1.3f)) and std::isinf(rc::object_existence_nats(-0.2f)), "P out of [0,1]: unusable -> hard");
        check(std::abs(rc::object_existence_nats(0.02f) - static_cast<float>(-std::log1p(-0.02))) < 1e-6f, "P = 0.02: -log(1-p)");
    }

    std::printf("\n2. a p=0.02 phantom across the ONLY corridor\n");
    {
        auto g = planner();
        const std::vector<rc::ObjectObstacle> objs{object(kAcross, 0.02f)};
        g.set_world(kCorridor, {}, {}, objs);
        const auto path = g.plan(kStart, kGoal);
        check(path.has_value(), "a route exists through the phantom");
        const float pc = 1.f - std::exp(-g.last_route_risk_nats());
        std::printf("    worst pose: %.4f nats -> P(contact) %.4f, route cost %.2f m\n", g.last_route_risk_nats(), pc, g.last_route_cost_m());
        check(path.has_value() and std::abs(pc - 0.02f) < 1e-4f, "P(contact) at the worst pose = P(exists) = 0.02 (counted once, not per cell)");
    }

    std::printf("\n3. the same object CERTAIN: no route, exactly as today\n");
    {
        auto today = planner();
        today.set_world(kCorridor, {kAcross});
        const bool today_none = not today.plan(kStart, kGoal).has_value();
        check(today_none, "(today: the hard polygon seals the corridor)");
        for (const std::optional<float> p : {std::optional<float>{1.f}, std::optional<float>{}})
        {
            auto g = planner();
            const std::vector<rc::ObjectObstacle> objs{object(kAcross, p)};
            g.set_world(kCorridor, {}, {}, objs);
            const bool none = not g.plan(kStart, kGoal).has_value();
            std::printf("    p=%s: %s (%s)\n", p ? "1" : "unknown", none ? "no route" : "ROUTE", g.last_failure().c_str());
            check(none, p ? "p = 1: no route" : "no stated p: no route");
            check(g.world_hash() == today.world_hash() and g.last_failure() == today.last_failure(),
                  "...and the occupancy and the refusal are bit-identical to today's hard polygon");
            bool same = true;
            for (float x = 0.05f; x < 8.f; x += 0.1f)
                for (float y = 0.05f; y < 1.2f; y += 0.1f)
                    same = same and g.pose_free({x, y}, 0.f) == today.pose_free({x, y}, 0.f)
                                and g.body_risk_at({x, y}) == today.body_risk_at({x, y});
            check(same, "...pose_free and the soft density agree with today at every probe");
        }
        // A near-certain object the LiDAR SEES: its near face's returns in the body band are measurements, hard this cycle.
        std::vector<Eigen::Vector2f> face;
        for (float y = -0.05f; y <= 1.25f; y += 0.03f) face.emplace_back(3.52f, y);
        auto g = planner();
        const std::vector<rc::ObjectObstacle> objs{object(kAcross, 0.999f, face)};
        g.set_world(kCorridor, {}, {}, objs);
        check(not g.plan(kStart, kGoal).has_value(), "p = 0.999 with its face seen live: no route (refusal as today)");
    }

    std::printf("\n4. intermediate p: cost and risk monotone in p\n");
    {
        float last_cost = 0.f, last_risk = -1.f;
        bool mono = true, all_routes = true, pc_is_p = true;
        for (const float p : {0.02f, 0.11f, 0.37f, 0.63f, 0.87f, 0.96f, 0.999f})
        {
            auto g = planner();
            const std::vector<rc::ObjectObstacle> objs{object(kAcross, p)};
            g.set_world(kCorridor, {}, {}, objs);
            const auto path = g.plan(kStart, kGoal);
            all_routes = all_routes and path.has_value();
            const float cost = g.last_route_cost_m(), risk = g.last_route_risk_nats();
            std::printf("    p=%.3f: cost %.2f m, worst %.3f nats, P(contact) %.3f\n", p, cost, risk, 1.f - std::exp(-risk));
            mono = mono and cost > last_cost and risk > last_risk;
            pc_is_p = pc_is_p and std::abs((1.f - std::exp(-risk)) - p) < 1e-3f;
            last_cost = cost; last_risk = risk;
        }
        check(all_routes, "every p < 1 is a toll in the corridor, never a wall (connectivity is hard occupancy alone)");
        check(mono, "route cost and worst-pose risk strictly increase with p");
        check(pc_is_p, "P(contact) at the worst pose equals p throughout");

        // A detour exists: an 8 x 4 room, the box against the bottom wall, the gap above it.
        const Poly room = box(0.f, 0.f, 8.f, 4.f), blocker = box(3.5f, -0.1f, 4.5f, 2.0f);
        const auto max_y = [](const std::vector<Eigen::Vector2f> &path) { float m = -kInf; for (const auto &q : path) m = std::max(m, q.y()); return m; };
        float y_low = kInf, y_high = -kInf;
        for (const float p : {0.02f, 0.98f})
        {
            auto g = planner();
            const std::vector<rc::ObjectObstacle> objs{object(blocker, p)};
            g.set_world(room, {}, {}, objs);
            const auto path = g.plan({1.f, 1.f}, {7.f, 1.f});
            if (not path) { check(false, "a route exists in the open room"); continue; }
            std::printf("    detour room, p=%.2f: max y %.2f, cost %.2f m\n", p, max_y(*path), g.last_route_cost_m());
            (p < 0.5f ? y_low : y_high) = max_y(*path);
        }
        check(y_low < 2.0f, "p = 0.02: the route crosses the phantom (it does not detour around a belief of 2 %)");
        check(y_high > 2.0f, "p = 0.98: the route goes AROUND the object while a detour exists");
    }

    std::printf("\n5. bed_30: a phantom box with a REAL thing inside it\n");
    {
        // The phantom (p=0.02) spans the corridor; a TV stand 0.3 x 0.3 m sits against the top wall inside it, seen live.
        std::vector<Eigen::Vector2f> stand;
        for (float x = 3.85f; x <= 4.15f; x += 0.03f)
            for (float y = 0.9f; y <= 1.2f; y += 0.03f) stand.emplace_back(x, y);
        auto g = planner();
        const std::vector<rc::ObjectObstacle> objs{object(kAcross, 0.02f, stand)};
        g.set_world(kCorridor, {}, {}, objs);
        const auto path = g.plan(kStart, kGoal);
        check(path.has_value(), "a route exists past the stand, through the rest of the phantom");
        // A body pose overlapping the stand (heading +x, its side reaching y ~ 1.08) but inside the corridor.
        const Eigen::Vector2f over_stand{4.f, 0.8f};
        auto unseen = planner();
        const std::vector<rc::ObjectObstacle> bare{object(kAcross, 0.02f)};
        unseen.set_world(kCorridor, {}, {}, bare);
        check(unseen.pose_free(over_stand, 0.f) and not g.pose_free(over_stand, 0.f),
              "the live-seen stand itself is occupied (a measurement, not the phantom's belief)");
        check(g.fit_nats_some_heading(over_stand, /*persistent_only=*/true) < kInf,
              "...but only for this cycle: the persistent occupancy does not keep it (it comes and goes like a live residual cell)");
    }

    std::printf("\n6. the standpoint check with an object under the standpoint\n");
    {
        using rc::standpoint::Action;
        using rc::standpoint::Stage;
        const Poly room = box(0.f, 0.f, 6.f, 6.f), under = box(2.7f, 2.7f, 3.3f, 3.3f);
        const Eigen::Vector2f sp{3.f, 3.f};
        const auto decide = [&](const rc::GridPlanner &g, Stage s)
        { return rc::standpoint::decide_standpoint(g, sp, /*rotate=*/true, /*policy_on=*/true, /*contract_known=*/true, /*is_reach=*/false, s); };

        auto low = planner();
        const std::vector<rc::ObjectObstacle> lo{object(under, 0.03f)};
        low.set_world(room, {}, {}, lo);
        const auto d = decide(low, Stage::Planning);
        std::printf("    p=0.03 under the body: P(fits through the turn) %.4f -> %s\n", d.fit.p(), rc::standpoint::action_name(d.action));
        check(d.action == Action::ServeAsPublished, "a low-p object under the standpoint: served as published");
        check(std::abs(d.fit.p() - 0.97f) < 1e-4f, "P(fits) = 1 - p (the object counted once through the whole turn)");

        auto today = planner();
        today.set_world(room, {under});
        auto certain = planner();
        const std::vector<rc::ObjectObstacle> hi{object(under, 1.f)};
        certain.set_world(room, {}, {}, hi);
        check(decide(certain, Stage::Planning).action == Action::HandBack and decide(today, Stage::Planning).action == Action::HandBack,
              "p = 1: handed back, as today's polygon is");

        auto seen = planner();
        const std::vector<rc::ObjectObstacle> sn{object(under, 0.03f, {sp + Eigen::Vector2f(0.1f, 0.f)})};
        seen.set_world(room, {}, {}, sn);
        check(decide(seen, Stage::Planning).action == Action::ServeAsPublished,
              "low p + a live return under the body: the planning stage leaves it to the window (it comes and goes)");
        check(decide(seen, Stage::ApproachWindow).action == Action::HandBack,
              "...and the approach window, where the LiDAR measures the spot, hands it back");

        // Two soft objects overlapping under the body: independent existences, each counted once.
        auto two = planner();
        const std::vector<rc::ObjectObstacle> tw{object(under, 0.03f), object(box(2.9f, 2.9f, 3.5f, 3.5f), 0.07f)};
        two.set_world(room, {}, {}, tw);
        const auto d2 = decide(two, Stage::Planning);
        check(std::abs(d2.fit.p() - 0.97f * 0.93f) < 1e-4f, "two overlapping objects: P(fits) = (1-p1)(1-p2)");
    }

    std::printf("\n7. what the local policy reads, and the shared oracle\n");
    {
        const Poly room = box(0.f, 0.f, 6.f, 6.f), obj = box(2.5f, 2.5f, 3.5f, 3.5f);
        auto soft = planner(), hard = planner();
        const std::vector<rc::ObjectObstacle> so{object(obj, 0.02f)}, ho{object(obj, 1.f)};
        soft.set_world(room, {}, {}, so);
        hard.set_world(room, {}, {}, ho);
        const Eigen::Vector2f c{3.f, 3.f};
        std::printf("    centre of the object: soft density %.4f, hard-field distance soft %.2f / hard %.2f m\n",
                    soft.body_risk_at(c), soft.distance_at(c), hard.distance_at(c));
        check(std::abs(soft.body_risk_at(c) - rc::object_existence_nats(0.02f)) < 1e-6f,
              "the policy's soft cost density inside a p=0.02 object is -log(1-p), small");
        check(soft.distance_at(c) > 0.4f and hard.distance_at(c) == 0.f,
              "the policy's hard field sees the certain object, not the phantom");

        rc::standpoint::Oracle o(rc::RobotFootprint::shadow(), 0.10f, 0.05f);
        const std::vector<std::vector<Eigen::Vector2f>> none;
        o.set_world(room, none, none, {}, so);
        check(std::abs(o.p_stand_and_turn(c, false) - 0.98) < 1e-4 and std::abs(std::exp(-soft.fit_nats_turning(c)) - 0.98f) < 1e-4f,
              "the shared standpoint oracle and the controller's planner both give P(stand and turn) = 1 - p");
    }

    std::printf("\n9. CS1: the object's POSITION uncertainty enters the occupancy (footprint convolved with the pose Gaussian)\n");
    {
        const Poly room = box(0.f, 0.f, 6.f, 6.f), obj = box(2.5f, 2.5f, 3.5f, 3.5f);
        const Eigen::Vector2f beside{3.f, 1.6f}, centre{3.f, 3.f};
        const auto unc = [&](float p, float sigma) {
            rc::ObjectObstacle o = object(obj, p);
            o.pos_cov = Eigen::Matrix2f::Identity() * sigma * sigma;
            return o;
        };
        auto g0 = planner(), gs = planner(), g1 = planner();
        g0.set_world(room, {}, {}, std::vector<rc::ObjectObstacle>{object(obj, 0.9f)});
        g1.set_world(room, {}, {}, std::vector<rc::ObjectObstacle>{unc(0.9f, 1e-6f)});
        gs.set_world(room, {}, {}, std::vector<rc::ObjectObstacle>{unc(0.9f, 0.3f)});
        check(std::abs(g0.fit_nats_turning(beside) - g1.fit_nats_turning(beside)) < 1e-4f
              and std::abs(g0.fit_nats_turning(centre) - g1.fit_nats_turning(centre)) < 1e-4f,
              "sigma -> 0: the planner prices exactly what it priced without a covariance");
        std::printf("    beside the object: nats sharp %.3f, sigma 0.3 m %.3f   (-log(1-p) = %.3f)\n", g0.fit_nats_turning(beside),
                    gs.fit_nats_turning(beside), rc::object_existence_nats(0.9f));
        check(gs.fit_nats_turning(beside) > g0.fit_nats_turning(beside) and std::isfinite(gs.fit_nats_turning(centre))
              and gs.fit_nats_turning(centre) <= rc::object_existence_nats(0.9f) + 1e-5f,
              "a sigma of 0.3 m reaches a body beside the object, and nothing is dearer than the sharp price (soft, uncapped)");
        // a corridor blocked by a CERTAIN object at p = 0.98 but with a wide sigma is not a wall: a route exists and its price is below the sharp one
        auto a = planner(), b = planner();
        const std::vector<rc::ObjectObstacle> sharp{object(kAcross, 0.98f)};
        auto wide = object(kAcross, 0.98f); wide.pos_cov = Eigen::Matrix2f::Identity() * 0.6f * 0.6f;
        a.set_world(kCorridor, {}, {}, sharp);
        b.set_world(kCorridor, {}, {}, std::vector<rc::ObjectObstacle>{wide});
        const auto ra = a.plan(kStart, kGoal), rb = b.plan(kStart, kGoal);
        check(ra.has_value() and rb.has_value(), "p = 0.98 across the only corridor: a route exists, sharp or smeared (a toll, never a wall)");
        std::printf("    route risk: sharp %.3f nats, sigma 0.6 m %.3f nats\n", a.last_route_risk_nats(), b.last_route_risk_nats());
        check(b.last_route_risk_nats() <= a.last_route_risk_nats() + 1e-4f, "...and spreading the object thin does not make crossing dearer");
    }

    std::printf("\n10. CS1: cost of the soft occupancy per rebuild (a 9 x 7 m room, cell 0.06 as Planner.CellSize, K uncertain objects)\n");
    {
        const Poly room = box(0.f, 0.f, 9.f, 7.f);
        for (const int K : {0, 6, 12})
        {
            std::vector<rc::ObjectObstacle> objs;
            for (int k = 0; k < K; ++k)
            {
                const float x = 1.f + 1.2f * static_cast<float>(k % 6), y = 1.5f + 2.5f * static_cast<float>(k / 6);
                rc::ObjectObstacle o = object(box(x, y, x + 0.9f, y + 0.8f), 0.9f);
                o.pos_cov << 0.04f, 0.015f, 0.015f, 0.09f;      // sigma 0.2 / 0.3 m, correlated
                objs.push_back(o);
            }
            rc::GridPlanner g; g.params.cell_size_m = 0.06f; g.params.safety_margin_m = 0.05f;
            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kReps = 20;
            for (int r = 0; r < kReps; ++r)
            {
                for (auto &o : objs) o.pos_cov(0, 0) += 1e-6f;   // a changing sigma: defeat the world-key skip, as a live covariance update does
                g.set_world(room, {}, {}, objs);
            }
            const auto t1 = std::chrono::steady_clock::now();
            volatile float sink = 0.f;
            constexpr int kQ = 20000;
            for (int q = 0; q < kQ; ++q)
                sink = sink + g.fit_nats_turning({1.f + 7.f * static_cast<float>(q % 97) / 97.f, 1.f + 5.f * static_cast<float>(q % 89) / 89.f});
            const auto t2 = std::chrono::steady_clock::now();
            std::printf("    K=%2d: rebuild (only when sigma changes) %.2f ms; fit_nats_turning %.2f us/query\n", K,
                        std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps,
                        std::chrono::duration<double, std::micro>(t2 - t1).count() / kQ);
            // a whole A* across the room through them, with the pose covariance and without (same objects, same p): the planner is what
            // a replan pays, and the controller replans well below the control rate
            auto sharp = objs;
            for (auto &o : sharp) o.pos_cov.setZero();
            rc::GridPlanner gs; gs.params.cell_size_m = 0.06f; gs.params.safety_margin_m = 0.05f;
            gs.set_world(room, {}, {}, sharp);
            double ms_unc = 0.0, ms_sharp = 0.0;
            constexpr int kPlans = 5;
            for (int r = 0; r < kPlans; ++r)
            {
                const auto a0 = std::chrono::steady_clock::now();
                const auto pu = g.plan({0.4f, 0.4f}, {8.6f, 6.6f});
                const auto a1 = std::chrono::steady_clock::now();
                const auto ps = gs.plan({0.4f, 0.4f}, {8.6f, 6.6f});
                const auto a2 = std::chrono::steady_clock::now();
                ms_unc += std::chrono::duration<double, std::milli>(a1 - a0).count() / kPlans;
                ms_sharp += std::chrono::duration<double, std::milli>(a2 - a1).count() / kPlans;
                if (r == 0) check(pu.has_value() and ps.has_value(), "...both plans find the route");
            }
            std::printf("          plan() across the room: sharp %.2f ms, pose-uncertain %.2f ms\n", ms_sharp, ms_unc);
        }
    }

    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
