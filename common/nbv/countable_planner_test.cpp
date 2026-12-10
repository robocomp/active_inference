// countable_planner_test.cpp — the shared countable NBV core (common/nbv/countable_planner.h). Standalone:
//   g++ -std=c++23 -O1 -I/usr/include/eigen3 countable_planner_test.cpp -o t && ./t
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "countable_planner.h"

static int fails = 0;
#define CHECK(cond, msg) do { const bool ok_ = (cond); std::printf("  %-60s %s\n", msg, ok_ ? "ok" : "FAIL"); if (not ok_) ++fails; } while (0)

namespace
{
rc::nbv::Target unit_box()
{
    rc::nbv::Target t;                 // 1×1 m box at the origin, 1 m tall
    t.w = 1.0f; t.h = 1.0f; t.z0 = 0.0f; t.z1 = 1.0f;
    return t;
}
rc::nbv::Sensor camera()
{
    rc::nbv::Sensor s;                 // a complete model: hfov 70°, vfov 55°, 1.2 m above the floor
    s.vfov_rad = 55.0f * std::numbers::pi_v<float> / 180.0f;
    s.height_m = 1.2f;
    return s;
}
std::vector<Eigen::Vector2f> rect(float x0, float x1, float y0, float y1)
{
    return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
}
bool inside(const std::vector<Eigen::Vector2f>& poly, float x, float y)
{
    return rc::nbv::detail::point_in_polygon(Eigen::Vector2f(x, y), poly);
}
const auto kConst = [](int, float) { return 1.0f; };
const auto kOne   = [](float) { return 1.0f; };
}

int main()
{
    std::printf("countable_planner_test\n");
    const std::vector<rc::nbv::Obstacle> no_obstacles;

    {   // refuses_when_every_face_outside_room: the room is the box's own footprint — no viewpoint fits.
        const auto room = rect(-0.5f, 0.5f, -0.5f, 0.5f);
        const rc::nbv::CountableInputs in{camera(), 0.3f, no_obstacles, room};
        const auto r = rc::nbv::plan_countable(unit_box(), in, kConst, kOne);
        CHECK(r.plan.valid, "refuses_when_every_face_outside_room: plan itself is valid");
        CHECK(r.refused_no_usable_face, "refuses_when_every_face_outside_room: refused");
        CHECK(not r.proposal.valid, "refuses_when_every_face_outside_room: no proposal");
    }
    {   // wall_object_viewed_from_room_side: a 1.2 m wide corridor whose top wall the box touches ⇒ only -y is open.
        const auto room = rect(-0.6f, 0.6f, -8.0f, 0.5f);
        const rc::nbv::CountableInputs in{camera(), 0.3f, no_obstacles, room};
        const auto r = rc::nbv::plan_countable(unit_box(), in, kConst, kOne);
        int reachable = 0;
        for (const bool b : r.plan.face_reachable) reachable += b ? 1 : 0;
        CHECK(reachable == 1, "wall_object_viewed_from_room_side: 3 faces unreachable");
        CHECK(r.proposal.valid, "wall_object_viewed_from_room_side: valid proposal");
        CHECK(inside(room, r.proposal.epistemic_target_x_m, r.proposal.epistemic_target_y_m),
              "wall_object_viewed_from_room_side: viewpoint inside the room");
        CHECK(r.proposal.epistemic_target_y_m < -0.5f, "wall_object_viewed_from_room_side: on the open (-y) side");
    }
    {   // useful_fraction_unbounded_without_sigma_star
        const std::array<rc::DofSpec, 2> dofs{{{"cx", "m", -1.0f}, {"cy", "m", -1.0f}}};
        CHECK(rc::nbv::useful_fraction(dofs, [](std::size_t) { return 0.04f; }, 2.0f) == 1.0f,
              "useful_fraction_unbounded_without_sigma_star");
        // with a demand: var 0.04 (σ 0.2) vs σ* 0.1 ⇒ gap ½ln4 = 0.693 per DOF on one DOF ⇒ min(2, .693)/2
        const std::array<rc::DofSpec, 2> dem{{{"cx", "m", 0.1f}, {"cy", "m", -1.0f}}};
        const float f = rc::nbv::useful_fraction(dem, [](std::size_t) { return 0.04f; }, 2.0f);
        CHECK(std::abs(f - 0.5f * std::log(4.0f) / 2.0f) < 1e-5f, "useful_fraction with a sigma* = gap/raw");
    }
    {   // d_optimal_matches_formula: S = diag(1,4), dI = diag(3,0.5) ⇒ ½ ln((1+3)(1+2)) = ½ ln 12
        Eigen::Matrix2f S = Eigen::Matrix2f::Zero();  S(0, 0) = 1.0f; S(1, 1) = 4.0f;
        Eigen::Matrix2f dI = Eigen::Matrix2f::Zero(); dI(0, 0) = 3.0f; dI(1, 1) = 0.5f;
        CHECK(std::abs(rc::nbv::d_optimal_gain<2>(S, dI) - 0.5f * std::log(12.0f)) < 1e-5f, "d_optimal_matches_formula");
    }
    {   // non_finite_gain_refused
        const auto room = rect(-8.0f, 8.0f, -8.0f, 8.0f);
        const rc::nbv::CountableInputs in{camera(), 0.3f, no_obstacles, room};
        // A NaN from `useful` (e.g. a NaN variance in the adequacy gap) makes the gain non-finite ⇒ refused.
        const auto nan_useful = [](float) { return std::numeric_limits<float>::quiet_NaN(); };
        const auto r = rc::nbv::plan_countable(unit_box(), in, kConst, nan_useful);
        CHECK(not r.proposal.valid, "non_finite_gain_refused");
        // A NaN RAW gain never gets that far: plan_faces scores p_detect·max(0, raw) = 0 (pinned, not changed here).
        const auto nan_gain = [](int, float) { return std::numeric_limits<float>::quiet_NaN(); };
        const auto z = rc::nbv::plan_countable(unit_box(), in, nan_gain, kOne);
        CHECK(not z.proposal.valid or z.proposal.epistemic_gain == 0.0f, "NaN raw gain: never a positive bid");
        const auto ok = rc::nbv::plan_countable(unit_box(), in, kConst, kOne);
        CHECK(ok.proposal.valid and ok.proposal.epistemic_gain > 0.0f, "control: finite gain in an open room is valid");
    }

    {   // standpoint_gain_is_scored_at_the_published_pose (shared-engine G5): raw_gain_from_standpoints evaluates the
        // agent's gain AT the pose plan_faces publishes for that face. A gain that rewards one spot (+y side, 3 m out)
        // must make that face win, and the winner's raw gain must be gain_at(best_pos, best_yaw) exactly.
        const auto room = rect(-8.0f, 8.0f, -8.0f, 8.0f);
        const rc::nbv::CountableInputs in{camera(), 0.3f, no_obstacles, room};
        const auto gain_at = [](const Eigen::Vector2f& p, float yaw)
        { return std::exp(-(p - Eigen::Vector2f(0.0f, 3.0f)).squaredNorm()) + 0.0f * yaw; };
        const auto r = rc::nbv::plan_countable(unit_box(), in, rc::nbv::raw_gain_from_standpoints(unit_box(), gain_at), kOne);
        CHECK(r.proposal.valid and r.plan.best_face == 2, "standpoint gain: the rewarded (+y) face wins");
        CHECK(r.plan.face_raw_gains[2] == static_cast<float>(gain_at(r.plan.best_pos, r.plan.best_yaw)),
              "standpoint gain: scored at the published pose");
        const auto fv = rc::nbv::face_viewpoint(unit_box(), 2, r.plan.best_standoff_m);
        CHECK(fv.pos == r.plan.best_pos and fv.yaw == r.plan.best_yaw, "face_viewpoint is plan_faces' pose");
    }

    {   // G6 (K3: the shared standpoint oracle): an offer's standpoint the body cannot stand at loses the ranking; all blocked ⇒ the best
        // face, p_stand 0; a soft (priced) residual cell scales the offer by exp(−nats); no world ⇒ nothing.
        const auto room = rect(-8.0f, 8.0f, -8.0f, 8.0f);
        const auto prefer_plus_y = [](int face, float) { return face == 2 ? 2.0f : 1.0f; };
        const rc::RobotFootprint shadow = rc::RobotFootprint::shadow();
        rc::nbv::CountableInputs in{camera(), 0.3f, no_obstacles, room};
        const auto base = rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        CHECK(base.proposal.valid and base.plan.best_face == 2 and base.p_stand == 1.0f, "G6: without a world the +y face wins, p_stand 1");

        const auto latch = [&](const std::vector<int>& faces) {   // one residual cell under each listed face's standpoint
            std::vector<float> f;
            for (const int face : faces)
            {
                const auto v = rc::nbv::face_viewpoint(unit_box(), face, face == 2 ? base.plan.best_standoff_m : base.plan.face_standoff_m[face]);
                f.insert(f.end(), {v.pos.x(), v.pos.y(), 0.02f});
            }
            return f;
        };
        const std::vector<std::vector<Eigen::Vector2f>> none;
        const auto world = [&](const rc::OccupiedCells& c) { rc::standpoint::Oracle o(shadow, 0.05f, 0.0f); o.set_world(room, none, none, c); return o; };
        const auto clear = world(rc::OccupiedCells{});
        in.stand = &clear;
        const auto free = rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        CHECK(free.proposal.epistemic_gain == base.proposal.epistemic_gain and free.p_stand == 1.0f, "G6: an empty world changes nothing");

        const auto w = world(rc::standpoint::cells_from_xyz(latch({2}), 0.05f, rc::residual_risk::BeliefField{}));   // no field: hard
        in.stand = &w;
        const auto blocked = rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        CHECK(blocked.proposal.valid and blocked.plan.best_face != 2 and blocked.p_stand == 1.0f, "G6: a blocked standpoint loses to a free one");
        CHECK(blocked.plan.face_raw_gains[2] == 2.0f, "G6: face_raw_gains stays the belief's UNSCALED gain");

        const auto wa = world(rc::standpoint::cells_from_xyz(latch({0, 1, 2, 3}), 0.05f, rc::residual_risk::BeliefField{}));
        in.stand = &wa;
        const auto none_free = rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        CHECK(none_free.proposal.valid and not none_free.refused_no_usable_face, "G6: every standpoint blocked: the best face is still proposed");
        // the proposed face is the BELIEF's best (argmax of its raw gain), not the first usable one
        const auto best_raw = std::max_element(none_free.plan.face_raw_gains.begin(), none_free.plan.face_raw_gains.end());
        CHECK(none_free.plan.best_face == static_cast<int>(best_raw - none_free.plan.face_raw_gains.begin()) and none_free.plan.best_face == 2,
              "G6: ... and it is the belief's raw-best face (+y here)");
        CHECK(none_free.p_stand == 0.0f and none_free.proposal.epistemic_gain == base.proposal.epistemic_gain,
              "G6: ... with p_stand 0 beside the belief's gain (the step publishes gain x p_stand = 0: no offer value, not a skip)");

        // a SOFT cell (priced 0.4 nats, as residual's field would) under the +y standpoint: still the winner (2·e^−0.4 > 1), offered at
        // e^−0.4 of its value — the controller would serve it and price it, so the offer is neither vetoed nor at full value.
        rc::OccupiedCells soft;
        soft.cell_size_m = 0.05f;
        { const auto f = latch({2}); soft.centres.emplace_back(f[0], f[1]); soft.risk_nats = {0.4f}; }
        const auto ws = world(soft);
        in.stand = &ws;
        const auto priced = rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        CHECK(priced.plan.best_face == 2 and std::abs(priced.p_stand - std::exp(-0.4f)) < 1e-6f, "G6: a soft cell: p_stand = exp(-nats), continuous");
        CHECK(priced.proposal.epistemic_gain == base.proposal.epistemic_gain, "G6: ... carried BESIDE the gain, not folded in (applied once, by the step)");
        CHECK(std::abs(priced.plan.face_gains[2] - base.plan.face_gains[2] * priced.p_stand) < 1e-6f, "G6: ... while the face ranking carries it once");
    }

    {   // CS1(c): the agents' own standpoint/visibility planner takes obstacles AS THEIR PRODUCERS BELIEVE THEM (OX1): a standpoint inside a
        // low-existence phantom is a toll (the controller would serve it at -log(1-p) nats), inside a certain object a wall; a phantom dims a
        // sightline by (1 - p) instead of cutting it. Same facts, with the shared oracle and without one (an agent that holds no occupied grid).
        const auto room = rect(-8.0f, 8.0f, -8.0f, 8.0f);
        const auto prefer_plus_y = [](int face, float) { return face == 2 ? 2.0f : 1.0f; };
        const rc::RobotFootprint shadow = rc::RobotFootprint::shadow();
        rc::nbv::CountableInputs in0{camera(), 0.3f, no_obstacles, room};
        const auto base = rc::nbv::plan_countable(unit_box(), in0, prefer_plus_y, kOne);
        const auto vp = rc::nbv::face_viewpoint(unit_box(), 2, base.plan.best_standoff_m);
        const auto at_vp = [&](float p, float sigma) {
            rc::nbv::Obstacle o{vp.pos.x(), vp.pos.y(), 0.8f, 0.8f, 0.0f};   // a box 0.8 m across right on the +y standpoint
            o.p_exists = p; o.cov_xx = o.cov_yy = sigma * sigma;
            return std::vector<rc::nbv::Obstacle>{o};
        };
        const auto plan_with = [&](const std::vector<rc::nbv::Obstacle>& obs, bool oracle) {
            rc::nbv::CountableInputs in{camera(), 0.3f, obs, room};
            rc::standpoint::Oracle o(shadow, 0.05f, 0.0f);
            const auto split = rc::nbv::oracle_obstacles(obs);
            const std::vector<std::vector<Eigen::Vector2f>> none;
            if (oracle) { o.set_world(room, none, split.hard, rc::OccupiedCells{}, split.soft); in.stand = &o; }
            return rc::nbv::plan_countable(unit_box(), in, prefer_plus_y, kOne);
        };
        for (const bool oracle : {false, true})
        {
            const char* how = oracle ? "with the oracle" : "without an oracle";
            const auto certain = plan_with(at_vp(1.0f, 0.0f), oracle);
            const auto phantom = plan_with(at_vp(0.02f, 0.0f), oracle);
            const auto smeared = plan_with(at_vp(0.02f, 0.4f), oracle);
            std::printf("      %s: certain best_face %d, phantom best_face %d, face_gains[2] base %.4f phantom %.4f smeared %.4f\n", how,
                        certain.plan.best_face, phantom.plan.best_face, base.plan.face_gains[2], phantom.plan.face_gains[2], smeared.plan.face_gains[2]);
            CHECK(certain.proposal.valid and certain.plan.best_face != 2, oracle ? "certain object on the +y standpoint: the face loses (oracle)" : "certain object on the +y standpoint: the face loses");
            CHECK(phantom.proposal.valid and phantom.plan.best_face == 2, oracle ? "a p = 0.02 phantom there: the face STILL wins (oracle)" : "a p = 0.02 phantom there: the face STILL wins");
            const float want = std::exp(-static_cast<float>(-std::log1p(-0.02)));   // 1 - p at a point inside the footprint
            CHECK(std::abs(phantom.plan.face_gains[2] / base.plan.face_gains[2] - want) < 0.03f, "...ranked at about (1 - p) of its free value, not 0 and not full");
            CHECK(smeared.plan.face_gains[2] >= phantom.plan.face_gains[2] - 1e-6f, "a position-uncertain phantom is no worse than the sharp one (risk spread, not added)");
            CHECK(phantom.plan.face_usable[2], "...the phantom does not make the standpoint unusable");
        }
        // the sightline: an obstacle halfway between the +y standpoint and the box
        const Eigen::Vector2f mid = 0.5f * (vp.pos + unit_box().centre());
        const auto sight = [&](float p) {
            rc::nbv::Obstacle o{mid.x(), mid.y(), 2.0f, 0.2f, 0.0f}; o.p_exists = p;
            return rc::nbv::visible_fraction(unit_box(), vp.pos, vp.yaw, camera(), std::vector<rc::nbv::Obstacle>{o});
        };
        const float v_free = rc::nbv::visible_fraction(unit_box(), vp.pos, vp.yaw, camera(), no_obstacles);
        std::printf("      visible fraction: free %.3f  certain occluder %.3f  p=0.02 %.3f  p=0.5 %.3f\n", v_free, sight(1.0f), sight(0.02f), sight(0.5f));
        CHECK(sight(1.0f) < 0.5f * v_free, "a certain occluder across the sightline cuts the view");
        CHECK(sight(0.02f) > 0.95f * v_free, "a p = 0.02 phantom barely dims it");
        CHECK(sight(0.5f) > sight(1.0f) and sight(0.5f) < sight(0.02f), "visibility is continuous and monotone in p");
    }

    std::printf(fails == 0 ? "countable_planner_test: PASS\n" : "countable_planner_test: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
