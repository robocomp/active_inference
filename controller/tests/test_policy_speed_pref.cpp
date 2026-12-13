// Motion preferences in the local policy (2026-12-11): speed / slow_near are COSTS IN NATS beside the progress credit, not caps.
//   open_floor_speed_follows_preference, never_is_tighter_than_rather, slow_near_policy_slows_beside_chair,
//   clearance_never_blocks_the_only_passage (closed loop, sim2d), clearance_absent_object_costs_nothing (a preference with no object resolves to nothing).
// Build+run (from controller/): g++ -std=c++23 -O2 -I/usr/include/eigen3 -I../common tests/test_policy_speed_pref.cpp
//   src/local_policy/local_policy.cpp src/local_policy/contact.cpp src/local_policy/cost_to_go.cpp
//   ../common/robot_footprint/robot_footprint.cpp ../common/robot_footprint/mesh_hull.cpp -o /tmp/tpsp && /tmp/tpsp   (tests/sim2d/sim2d.h is header-only)
#include "../src/local_policy/local_policy.h"
#include "sim2d/sim2d.h"
#include <cmath>
#include <cstdio>
#include <vector>
using namespace rc::policy;
using V = Eigen::Vector2f;
static int fails = 0;
#define CHECK(name, cond) do { const bool ok_ = (cond); std::printf("%s %s\n", ok_ ? "PASS" : "FAIL", name); if (not ok_) ++fails; } while (0)
static constexpr float kHalfPi = 1.57079633f;
static BaseLimits limits()
{ BaseLimits b; b.v_max = 0.6f; b.w_max = 1.5f; b.a_lin = 1.f; b.d_lin = 1.f; b.a_rot = 2.f; b.d_rot = 2.f;
  b.v_min_eff = 0.03f; b.w_min_eff = 0.08f; return b; }
static rc::RobotFootprint body() { auto f = rc::RobotFootprint::shadow(); f.set_safety_margin(0.05f); return f; }
static const CostToGo::Grid kGrid{{-4.f, -4.f}, 0.05f, 160, 160};
static constexpr float kBodyR = 0.38f;   // Shadow's circumscribed radius, about
static const auto no_extra = [](const V&) { return 0.f; };

struct Scene
{
    rc::RobotFootprint b = body();
    std::vector<Return> ret;
    Goal goal{.kind = Goal::Kind::Place, .yaw = {}};
    CostToGo field;
    PolicyInput in;
    PolicyParams pp;
    void finish(V from = {0.f, 0.f})
    {
        V g = goal.p;
        field.build(kGrid, [](const V&) { return true; }, no_extra, std::span<const V>(&g, 1));
        in.pose = {from, kHalfPi};            // forward = +y
        in.sigma_rel_xy = 0.005f; in.sigma_rel_yaw = 0.005f;
        in.returns = ret; in.body_radius_m = kBodyR; in.body = &b; in.base = limits(); in.goal = &goal; in.field = &field;
    }
};
static Decision run(Scene& s) { return decide(s.in, s.pp); }
static void say(const char* n, const Decision& d) { std::printf("  [%s] mode=%s v=%+.3f w=%+.3f\n", n, mode_name(d.mode), d.v, d.w); }

int main()
{
    using rc::pref::Level;
    float v_rather = 0.f, v_never = 0.f;
    { // open floor, goal 4 m straight ahead
        Scene s; s.goal.p = {0.f, 4.f}; s.finish();
        const auto d0 = run(s); say("none", d0);
        Scene t; t.goal.p = {0.f, 4.f}; t.finish(); t.in.v_pref = 0.3f; t.in.v_level = Level::dont;
        const auto d1 = run(t); say("dont 0.3", d1);
        CHECK("open floor, no preference: v > 0.5", d0.mode == Decision::Mode::Drive and d0.v > 0.5f);
        CHECK("open floor, v_pref 0.3 dont: v in [0.30, 0.36]", d1.mode == Decision::Mode::Drive and d1.v >= 0.30f - 1e-4f and d1.v <= 0.36f);
        Scene r; r.goal.p = {0.f, 4.f}; r.finish(); r.in.v_pref = 0.3f; r.in.v_level = Level::rather;  v_rather = run(r).v;
        Scene n; n.goal.p = {0.f, 4.f}; n.finish(); n.in.v_pref = 0.3f; n.in.v_level = Level::never;   v_never = run(n).v;
        std::printf("  rather v=%.3f never v=%.3f\n", v_rather, v_never);
        CHECK("never is tighter than rather", v_never < v_rather);
    }
    { // slow_near: a chair 0.3 m to the right of the robot's path
        const PrefFootprint chair{.c = {0.35f, 0.5f}, .yaw = 0.f, .half = {0.15f, 0.15f}};
        Scene s; s.goal.p = {0.f, 4.f}; s.finish();
        s.in.slow_near.push_back({rc::pref::SlowNear{.object = "chair_1", .v = 0.3f, .radius = 1.f, .level = Level::dont}, chair});
        const auto d = run(s); say("beside chair", d);
        CHECK("slow_near: beside the chair, v in [0.30, 0.36]", d.mode == Decision::Mode::Drive and d.v >= 0.30f - 1e-4f and d.v <= 0.36f);
        Scene f; f.goal.p = {0.f, 4.f}; f.finish();
        const PrefFootprint far_chair{.c = {4.f, 0.5f}, .yaw = 0.f, .half = {0.15f, 0.15f}};
        f.in.slow_near.push_back({rc::pref::SlowNear{.object = "chair_1", .v = 0.3f, .radius = 1.f, .level = Level::dont}, far_chair});
        const auto df = run(f); say("4 m from chair", df);
        CHECK("slow_near: 4 m from the chair, v > 0.5", df.mode == Decision::Mode::Drive and df.v > 0.5f);
    }
    { // a preference whose object is absent costs nothing
        const FootprintLookup none = [](const std::string&) { return std::optional<PrefFootprint>{}; };
        const std::vector<rc::pref::Clearance> cl{{.object = "", .d = 1.f, .level = Level::dont}, {.object = "ghost", .d = 1.f, .level = Level::dont}};
        const auto r = resolve_clearances(cl, none);
        float sum = 0.f; for (float x = -2.f; x <= 2.f; x += 0.1f) sum += clearance_density_at(r, {x, 0.f}, 0.3f);
        CHECK("clearance, absent object: density == 0 everywhere", r.empty() and sum == 0.f);
    }
    { // clearance_never_blocks_the_only_passage: a 1.2 m corridor, a table jutting 0.3 m into it, clearance 1.0 m never. The cost is
      // soft: the robot still goes through the 0.9 m it has left, closed loop on the sim2d plant.
        sim2d::World w;
        w.boxes.push_back({-1.8f, -3.9f, -0.6f, 3.9f});        // left wall
        w.boxes.push_back({0.6f, -3.9f, 1.8f, 3.9f});          // right wall
        w.boxes.push_back({0.3f, 0.f, 0.6f, 1.f});           // the table's edge, in the corridor
        const PrefFootprint table{.c = {0.45f, 0.5f}, .yaw = 0.f, .half = {0.15f, 0.5f}};
        const rc::pref::Clearance cl{.object = "table_1", .d = 1.0f, .level = Level::never};
        Scene s; s.goal.p = {0.f, 3.f}; s.goal.tol_xy = 0.25f;
        const float ps = s.pp.progress_scale_m;
        const auto free_fn = [&](const V& p) { return w.clearance(p, true) > 0.30f; };
        const auto extra_fn = [&](const V& p) { return ps * rc::pref::clearance_density_nats_per_m(body_distance(table, p, kBodyR), cl); };
        V g = s.goal.p;
        s.field.build(kGrid, free_fn, extra_fn, std::span<const V>(&g, 1));
        const auto surface = w.surface_points(0.05f);
        sim2d::Base base; base.lim = limits();
        Pose2 pose{{0.f, -2.5f}, kHalfPi};
        float t = 0.f; bool reached = false; ProgressMonitor mon;
        const float dt = 0.05f;
        for (int k = 0; k < 2400 and not reached; ++k, t += dt)
        {
            if (k % 2 == 0)
            {
                std::vector<Return> ret;
                for (const auto& q : surface) if ((q - pose.p).norm() < 3.f) ret.push_back({q, 0.01f, 1.f});
                PolicyInput in = s.in;
                in.pose = pose; in.v_now = base.v; in.w_now = base.w; in.sigma_rel_xy = 0.005f; in.sigma_rel_yaw = 0.005f;
                in.returns = ret; in.body = &s.b; in.base = limits(); in.goal = &s.goal; in.field = &s.field; in.now_s = t; in.latency_s = 0.06f;
                const auto d = decide(in, s.pp, &mon);
                if (d.mode == Decision::Mode::Drive or d.mode == Decision::Mode::Release) base.send(t, d.v, d.w); else base.send(t, 0.f, 0.f);
                if (d.mode == Decision::Mode::Arrived) reached = true;
            }
            base.step_velocity(t, dt);
            pose.p += base.v * dt * V(std::cos(pose.yaw), std::sin(pose.yaw)); pose.yaw += base.w * dt;
            if ((pose.p - s.goal.p).norm() <= s.goal.tol_xy) reached = true;
        }
        std::printf("  corridor: reached=%d at t=%.1f s, pose (%.2f, %.2f)\n", int(reached), t, pose.p.x(), pose.p.y());
        CHECK("clearance never does not block the only passage: the goal is reached", reached);
    }
    { // the field's signature: clearance entries only, quantised at the field's cell
        const float cell = 0.05f;
        const rc::pref::Clearance cl{.object = "table_1", .d = 1.0f, .level = Level::dont};
        const PrefFootprint t0{.c = {2.f, 1.f}, .yaw = 0.f, .half = {0.4f, 0.2f}};
        PrefFootprint t1 = t0; t1.c += V(0.01f, -0.01f);   // sub-cell jitter of the object's pose
        PrefFootprint t2 = t0; t2.c += V(0.20f, 0.f);      // a real move
        const auto s0 = clearance_field_signature({{cl, t0}}, cell);
        CHECK("field signature: unchanged under sub-cell jitter", s0 == clearance_field_signature({{cl, t1}}, cell));
        CHECK("field signature: changes when the object really moves", s0 != clearance_field_signature({{cl, t2}}, cell));
        // a slow_near / max_speed preference is not in it: the signature is a function of the clearance entries alone
        const rc::pref::SlowNear sn{.object = "chair_1", .v = 0.3f, .radius = 1.f, .level = Level::dont};
        (void)sn;
        CHECK("field signature: no clearance entries -> empty (speed / slow_near preferences never reach it)", clearance_field_signature({}, cell).empty());
    }
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
