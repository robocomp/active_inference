// approach_affordance_test — the generic approach every countable class publishes (AP1, owner 2026-12-08: the robot acts on an
// object only through an affordance its own agent publishes). Pure: the options a class offers for a fitted object
// (rc::pragmatic::approach_options, the very function ObjectApproach::update calls), TRUTH != PRIOR throughout: the objects
// below are not the size the class prior says, nor axis-aligned, nor at the prior's place.
//   (a) a fronted object is offered first from its FRONT, at truth half-extent + the body clearance, facing it — not at the
//       prior's half-extent;
//   (b) a stand-point the room cannot hold (a wall behind it) is NOT offered, and none offered is within the turn radius of a
//       wall; an object that fits nowhere offers nothing;
//   (c) a c2v-symmetric class (no front) is offered its four box faces, the one facing the robot first;
//   (d) no fitted pose, or no room, is not an offer (the caller passes known = false: see ObjectApproach::update).
// (The node's withdrawal on removal is the graph side: common/pragmatic_affordance/tests/test_object_approach.cpp.)
// Run: ./approach_affordance_test
#include <cmath>
#include <cstdio>
#include <numbers>

#include "../../common/pragmatic_affordance/object_approach_options.h"
#include "../src/countable_vertical_span.h"

namespace
{
int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
bool near(float a, float b, float tol = 2e-3f) { return std::abs(a - b) < tol; }

using namespace rc::pragmatic;
using V = Eigen::Vector2f;
constexpr float pi = std::numbers::pi_v<float>;

const std::vector<V> kRoom{{0, 0}, {6, 0}, {6, 5}, {0, 5}};

ApproachInputs bed_truth()
{
    ApproachInputs in;
    in.known = true;
    in.centre = V{3.0f, 2.5f};
    in.yaw = 0.3f;                                  // the room axes are NOT the bed's
    in.yaw_sigma = 0.02f;
    in.half_extent = V{0.55f, 1.05f};               // the TRUTH: 1.10 x 2.10 m (the class prior is 0.9 x 1.9)
    in.front_yaw = in.yaw - pi / 2;                 // the countable front: the -y face
    in.robot = V{1.0f, 0.8f};
    in.room_polygon = kRoom;
    return in;
}
}   // namespace

int main()
{
    const ApproachCfg cfg{};   // clearance 0.398 (half the 0.46 x 0.65 m body diagonal), turn radius 0.398, k = 2

    // (a) the front first, at the TRUE half-extent along it + the clearance, facing the object
    {
        rc::pragmatic::approach::FaceFrame faces;
        const auto in = bed_truth();
        const auto o = approach_options(ApproachSides::Fronted, faces, in, cfg);
        CHECK(o.size() == 4 and o.front().name == "front");
        const V dir{std::cos(in.front_yaw.value()), std::sin(in.front_yaw.value())};
        const float D = in.half_extent.y() + cfg.stand.clearance_m;   // the front is along the object's own -y
        CHECK(near(o.front().pose.x, in.centre.x() + D * dir.x()) and near(o.front().pose.y, in.centre.y() + D * dir.y()));
        const float dist = (V{o.front().pose.x, o.front().pose.y} - in.centre).norm();
        CHECK(near(dist, 1.05f + 0.398f));                            // not the prior's 0.95 + 0.398
        CHECK(near(std::remainder(o.front().pose.yaw - std::atan2(-dir.y(), -dir.x()), 2 * pi), 0.0f));   // facing the object
        // the robot is not on the front side, and still the front leads: the object proposes, not the robot's side
        CHECK(dir.dot((in.robot - in.centre).normalized()) < 0.9f);
    }

    // (b) a stand-point the wall takes is not offered; what is offered clears every wall
    {
        rc::pragmatic::approach::FaceFrame faces;
        auto in = bed_truth();
        in.yaw = 0.0f;
        in.front_yaw = -pi / 2;                       // front towards -y, the south wall
        in.centre = V{3.0f, 1.2f};                    // 1.2 - 1.05 = 0.15 m from the wall: the front stand is at y = -0.25
        const auto o = approach_options(ApproachSides::Fronted, faces, in, cfg);
        const auto has = [&](const char* n) { return std::ranges::any_of(o, [&](const auto& x) { return x.name == n; }); };
        CHECK(not has("front"));
        CHECK(has("back") and not o.empty() and o.front().name != "front");
        for (const auto& x : o)
            CHECK(rc::nbv::is_reachable(V{x.pose.x, x.pose.y}, kRoom, cfg.turn_radius_m));
        // a room too small to turn in: nothing is offered (p = 0 in the node), not a pose in a wall
        auto tiny = bed_truth();
        tiny.room_polygon = std::vector<V>{{2.0f, 1.5f}, {4.0f, 1.5f}, {4.0f, 3.5f}, {2.0f, 3.5f}};
        rc::pragmatic::approach::FaceFrame f2;
        CHECK(approach_options(ApproachSides::Fronted, f2, tiny, cfg).empty());
    }

    // (b2) a neighbouring object covering one side: that stand-point is inside it, so it is not offered
    {
        rc::pragmatic::approach::FaceFrame faces;
        auto in = bed_truth();
        in.yaw = 0.0f;
        in.front_yaw = -pi / 2;                       // front towards -y: stand at (3, 2.5 - 1.05 - 0.398) = (3, 1.05)
        const auto base = approach_options(ApproachSides::Fronted, faces, in, cfg);
        CHECK(base.size() == 4 and base.front().name == "front");
        // a 1.0 x 0.6 m cabinet (not the bed's size) whose footprint covers that stand-point
        in.others.push_back(rc::nbv::Obstacle{.cx = 3.0f, .cy = 1.0f, .w = 1.0f, .h = 0.6f, .yaw = 0.0f});
        rc::pragmatic::approach::FaceFrame f2;
        const auto o = approach_options(ApproachSides::Fronted, f2, in, cfg);
        const auto has = [&](const char* n) { return std::ranges::any_of(o, [&](const auto& x) { return x.name == n; }); };
        CHECK(not has("front") and has("back") and has("left") and has("right"));
        for (const auto& x : o)
            CHECK(not rc::nbv::stands_inside(V{x.pose.x, x.pose.y}, in.others, cfg.turn_radius_m));
        // the same cabinet far from every stand-point changes nothing
        in.others.front().cx = 5.5f; in.others.front().cy = 0.4f;
        rc::pragmatic::approach::FaceFrame f3;
        CHECK(approach_options(ApproachSides::Fronted, f3, in, cfg).size() == 4);
    }

    // (c) a symmetric class has no front: four box faces by room axis, the robot's side first (a table, truth 1.6 x 0.9 at 0.3 rad)
    {
        rc::pragmatic::approach::FaceFrame faces;
        ApproachInputs in;
        in.known = true;
        in.centre = V{3.0f, 2.5f};
        in.yaw = 0.0f;
        in.yaw_sigma = 0.02f;
        in.half_extent = V{0.8f, 0.45f};
        in.robot = V{0.8f, 2.5f};                     // west of it
        in.room_polygon = kRoom;
        const auto o = approach_options(ApproachSides::Frontless, faces, in, cfg);
        CHECK(o.size() == 4 and o.front().name == "xn");
        CHECK(near(o.front().pose.x, 3.0f - 0.8f - 0.398f) and near(o.front().pose.y, 2.5f) and near(o.front().pose.yaw, 0.0f));
        // the prior-sized default (square 1.45 m) would stand elsewhere: the offer follows the fitted object
        in.half_extent = V{0.725f, 0.725f};
        rc::pragmatic::approach::FaceFrame f2;
        CHECK(not near(approach_options(ApproachSides::Frontless, f2, in, cfg).front().pose.x, o.front().pose.x));
    }

    // (d) AP1 round 2: the leading side is the highest expected value — P(front) plus nearness weighted by the doubt. The robot
    // is on the object's BACK side here, so a tight yaw leads with the front anyway; a flat yaw leads with the nearest (back);
    // and between the two the leader changes ONCE, with the offered pose of each side continuous in σ (no switch).
    {
        auto in = bed_truth();
        in.yaw = 0.0f;
        in.front_yaw = -pi / 2;                       // front towards -y
        in.robot = V{3.0f, 4.4f};                     // on the back (+y) side
        const auto lead = [&](float sigma)
        {
            rc::pragmatic::approach::FaceFrame f;
            in.yaw_sigma = sigma;
            const auto o = approach_options(ApproachSides::Fronted, f, in, cfg);
            CHECK(o.size() == 4);                      // all four sides stay offered
            return o.front().name;
        };
        CHECK(lead(0.02f) == "front");                // tight yaw: the clearance face leads even with the robot behind
        CHECK(lead(50.0f) == "back");                 // flat yaw: nothing says which is the front, the nearest leads
        int changes = 0;
        std::string prev = lead(0.01f);
        for (float s = 0.02f; s < 3.0f; s += 0.01f)
        {
            const std::string now = lead(s);
            if (now != prev) ++changes;
            prev = now;
        }
        CHECK(changes == 1);                           // one crossover, not flicker
        // the leader's pose does not depend on σ except through WHICH side leads: the same side, the same pose
        rc::pragmatic::approach::FaceFrame fa, fb;
        in.yaw_sigma = 0.02f;
        const auto a = approach_options(ApproachSides::Fronted, fa, in, cfg);
        in.yaw_sigma = 0.05f;
        const auto b = approach_options(ApproachSides::Fronted, fb, in, cfg);
        CHECK(a.front().name == b.front().name and near(a.front().pose.x, b.front().pose.x) and near(a.front().pose.y, b.front().pose.y));
    }
    // (d2) no front given at all (a class with no clearance face is Frontless; a fronted one with no yaw yet): the box faces
    {
        rc::pragmatic::approach::FaceFrame faces;
        auto in = bed_truth();
        in.front_yaw.reset();
        const auto o = approach_options(ApproachSides::Fronted, faces, in, cfg);
        CHECK(o.size() == 4 and o.front().name != "front");
    }

    // (e) OF1: a cup on a table. 0.08 x 0.08 cup at 0.1 m off the centre of a 1.8 x 0.8 table at 0.2 rad (truth != the priors),
    // robot 2 m off the long side. The cup's own box + clearance would stand INSIDE the table (its footprint is under the
    // cup): the approach goes to the table's nearest edge instead, the body clearance off it, facing the cup. The view
    // distance is the cup's own height (H - base = 0.10), not H = 0.85.
    {
        const rc::countable::VerticalSpan span{.extent_m = -1.0f, .rests = true, .base_m = 0.75f, .base_var = 1e-4f};
        CHECK(near(span.height(0.85f), 0.10f, 1e-5f));
        const float tyaw = 0.2f;
        const V tdir{std::cos(tyaw), std::sin(tyaw)}, tnorm{-std::sin(tyaw), std::cos(tyaw)};
        const V tcentre{3.0f, 2.5f};
        ApproachInputs in;
        in.known = true;
        in.centre = tcentre + 0.1f * tdir;
        in.yaw = tyaw;
        in.yaw_sigma = 0.02f;
        in.half_extent = V{0.04f, 0.04f};
        in.pos_cov = Eigen::Matrix2f::Identity() * 4e-4f;       // 2 cm
        in.robot_pos_sigma_m = 0.02f;
        in.robot = tcentre - 2.0f * tnorm;                      // 2 m off the long (-n) side
        in.room_polygon = kRoom;
        const rc::nbv::Obstacle table{.cx = tcentre.x(), .cy = tcentre.y(), .w = 1.8f, .h = 0.8f, .yaw = tyaw};
        in.others.push_back(table);
        in.supports.push_back({table, 1.0f});                   // r_table = 1: staged responsibility (floor/unmodelled: no footprint)
        rc::pragmatic::approach::FaceFrame faces;
        const auto o = approach_options(ApproachSides::Frontless, faces, in, cfg);
        CHECK(not o.empty());
        if (not o.empty())
        {
            const V s{o.front().pose.x, o.front().pose.y};
            const float along = (s - tcentre).dot(tnorm), lateral = (s - tcentre).dot(tdir);
            const float sigma = std::sqrt(4e-4f + 4e-4f);
            CHECK(along < 0.0f and std::abs(along) > 0.4f);                         // on the robot's side, outside the table
            CHECK(std::abs(std::abs(along) - 0.4f - cfg.stand.clearance_m - cfg.stand.sigma_k * sigma) < 2e-3f);   // clearance + k sigma off the edge (2 sigma short fails)
            CHECK(near(lateral, 0.1f, 0.05f));                                      // abreast of the cup
            CHECK(not rc::nbv::stands_inside(s, in.others, cfg.turn_radius_m));
            CHECK(near(std::remainder(o.front().pose.yaw - std::atan2(-(s.y() - in.centre.y()), -(s.x() - in.centre.x())), 2 * pi), 0.0f));
        }
        for (const auto& x : o) CHECK(not rc::nbv::stands_inside(V{x.pose.x, x.pose.y}, in.others, cfg.turn_radius_m));
    }


    // (f) OF1 review I2: a FLOOR object whose centre overlaps another footprint (a chair under a table) has no supports, so its
    // offers are exactly those it would get with no footprint knowledge of that kind: bit-identical standpoints.
    {
        auto in = bed_truth();
        in.others.push_back(rc::nbv::Obstacle{.cx = 3.0f, .cy = 2.5f, .w = 0.6f, .h = 0.6f, .yaw = 0.1f});   // covers the bed centre
        auto in0 = in;
        in0.others.clear();
        rc::pragmatic::approach::FaceFrame fa, fb;
        const auto a = approach_options(ApproachSides::Fronted, fa, in, cfg);
        const auto b = approach_options(ApproachSides::Fronted, fb, in0, cfg);
        CHECK(a.size() == 4 and b.size() == 4);
        // the pose of each side that is offered in both is bit-equal
        for (const auto& x : a)
            for (const auto& y : b)
                if (x.name == y.name) CHECK(x.pose.x == y.pose.x and x.pose.y == y.pose.y and x.pose.yaw == y.pose.yaw);
    }

    // (g) split responsibility: ONE option per support hypothesis, each with its own standoff and the hypothesis' weight r_k (the
    // share with no footprint, floor / unmodelled surface, is a hypothesis too). The table is not in `others` here, so the
    // feasibility filter does not hide the pose.
    {
        const float tyaw = 0.2f;
        const V tdir{std::cos(tyaw), std::sin(tyaw)}, tnorm{-std::sin(tyaw), std::cos(tyaw)};
        const V tcentre{3.0f, 2.5f};
        const rc::nbv::Obstacle table{.cx = tcentre.x(), .cy = tcentre.y(), .w = 1.8f, .h = 0.8f, .yaw = tyaw};
        const auto cup = [&](float r)
        {
            ApproachInputs in;
            in.known = true;
            in.centre = tcentre + 0.1f * tdir;
            in.yaw = tyaw; in.yaw_sigma = 0.02f;
            in.half_extent = V{0.04f, 0.04f};
            in.pos_cov = Eigen::Matrix2f::Identity() * 4e-4f;
            in.robot_pos_sigma_m = 0.02f;
            in.robot = tcentre - 2.0f * tnorm;
            in.room_polygon = kRoom;
            in.supports.push_back({table, r});
            return in;
        };
        const float sigma = std::sqrt(4e-4f + 4e-4f);
        const float d_table = 0.4f + cfg.stand.clearance_m + cfg.stand.sigma_k * sigma;                       // the table's edge, own clearance
        const float d_floor = std::max(cfg.stand.min_standoff_m, 0.04f + cfg.stand.clearance_m + cfg.stand.sigma_k * sigma);   // the cup's own
        const auto dist = [&](const ApproachInputs& in, const ApproachOption& o) { return (V{o.pose.x, o.pose.y} - in.centre).norm(); };
        // the options on the robot's side (the first face): the leading direction's hypotheses are the first ones listed
        const auto lead = [&](const ApproachInputs& in)
        {
            rc::pragmatic::approach::FaceFrame f;
            const auto o = approach_options(ApproachSides::Frontless, f, in, cfg);
            std::vector<ApproachOption> r;
            for (const auto& x : o)
                if (x.name.substr(0, x.name.find('@')) == o.front().name.substr(0, o.front().name.find('@'))) r.push_back(x);
            return r;
        };

        // (g1) a cup 50/50 table / floor: two options, ~0.5 each, each standoff correct for ITS hypothesis
        {
            const auto in = cup(0.5f);
            const auto o = lead(in);
            CHECK(o.size() == 2);
            if (o.size() == 2)
            {
                CHECK(near(o[0].weight, 0.5f, 1e-5f) and near(o[1].weight, 0.5f, 1e-5f));
                CHECK(o[0].name != o[1].name);
                const auto& far = dist(in, o[0]) > dist(in, o[1]) ? o[0] : o[1];
                const auto& nearo = dist(in, o[0]) > dist(in, o[1]) ? o[1] : o[0];
                CHECK(near(dist(in, far), d_table) and near(dist(in, nearo), d_floor));
                CHECK(d_table > d_floor + 0.05f);   // the two hypotheses really want different places
            }
        }
        // (g2) a cup CERTAIN on the table: one option, weight 1, the pre-split standpoint
        {
            const auto in = cup(1.0f);
            const auto o = lead(in);
            CHECK(o.size() == 1);
            if (o.size() == 1)
            {
                CHECK(o[0].weight == 1.0f and o[0].name.find('@') == std::string::npos);
                CHECK(near(dist(in, o[0]), d_table));
            }
        }
        // (g3) a LOW-r hypothesis is still an option, carrying its small weight (no cut-off); the heavy one keeps the plain name
        {
            const auto in = cup(0.03f);
            const auto o = lead(in);
            CHECK(o.size() == 2);
            if (o.size() == 2)
            {
                CHECK(near(o[0].weight, 0.97f, 1e-5f) and near(o[1].weight, 0.03f, 1e-5f));
                CHECK(o[0].name.find('@') == std::string::npos and o[1].name.find('@') != std::string::npos);
                CHECK(near(dist(in, o[0]), d_floor) and near(dist(in, o[1]), d_table));
            }
        }
        // (g4) r = 0 on the table is no hypothesis: one floor option of weight 1 (the old r = 0 behaviour)
        {
            const auto in = cup(0.0f);
            const auto o = lead(in);
            CHECK(o.size() == 1 and o[0].weight == 1.0f and near(dist(in, o[0]), d_floor));
        }
    }

    std::printf(bad == 0 ? "approach_affordance_test: OK\n" : "approach_affordance_test: %d FAILURES\n", bad);
    return bad == 0 ? 0 : 1;
}
