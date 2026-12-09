/*
 * object_approach_options.h — which sides an object offers its approach from, and where each stands. PURE (Eigen only),
 * split out of object_approach.h so a concept agent's tests can pin the geometry without a DSR graph
 * (countable_concept/tests/approach_affordance_test.cpp). The graph side (the node, the claim, the lifecycle) stays in
 * object_approach.h.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <string>
#include <vector>

#include "object_approach_geometry.h"

namespace rc::pragmatic
{

enum class ApproachSides : std::uint8_t { Fronted, Frontless, DefaultOnly };

struct ApproachOption
{
    std::string    name;
    approach::Pose pose;
};

struct ApproachInputs
{
    bool known = false;                    ///< a fitted pose this cycle AND a robot pose
    Eigen::Vector2f centre{0, 0};          ///< object centre, room frame
    float yaw = 0.0f;                      ///< the footprint's orientation, room frame
    float yaw_sigma = 0.0f;                ///< its σ: keeps face names from flipping near 45°
    Eigen::Vector2f half_extent{0, 0};     ///< footprint half sizes along the object's own x, y
    std::optional<float> front_yaw{};      ///< the object's front, room frame; nullopt = none, or not known yet
    Eigen::Matrix2f pos_cov = Eigen::Matrix2f::Zero();   ///< object position Σ, room frame
    Eigen::Vector2f robot{0, 0};           ///< robot, room frame
    float robot_pos_sigma_m = 0.0f;
    std::optional<std::vector<Eigen::Vector2f>> room_polygon{};   ///< nullopt = unknown → the offer holds
    /// A rests_on instance's support hypotheses with a footprint: the footprint (room frame) and its staged responsibility r_k.
    /// Empty for every floor-anchored / hanging class (the approach is then exactly the pre-OF1 one).
    std::vector<std::pair<rc::nbv::Obstacle, float>> supports{};
    std::vector<rc::nbv::Obstacle> others{};   ///< the OTHER known objects' true footprints (not this one): no standpoint inside one
};

// ★These defaults are the LEGACY chair_concept's literals, kept so that agent is unchanged. countable_concept overrides every
// field from the robot's own footprint (rc::RobotFootprint::circumscribed_radius) and from [Concept] keys with a why
// (specificworker_consumers.cpp step_approach): no constant of its approach is a hidden default.
struct ApproachCfg
{
    approach::StandCfg stand{};   ///< clearance (half the body diagonal; a person's social distance) and k
    float turn_radius_m = 0.398f; ///< an option's standpoint must be this far from every wall: half the body diagonal
    float value = 0.3f;           ///< what the consumer ranks on before the robot arrives
    float arrival_m = 0.25f;      ///< the controller's goal_threshold (trajectory_controller), where value halves
};


/// The options for these inputs, the default first; only those whose standpoint the robot can BE at (rc::nbv::is_reachable
/// through approach::fits_in_room: inside the room, `cfg.turn_radius_m` clear of every wall). `faces` carries the box-face
/// naming across calls (a frontless object's names must not flip on noise). Needs `in.room_polygon`.
[[nodiscard]] inline std::vector<ApproachOption> approach_options(ApproachSides sides, approach::FaceFrame& faces,
                                                                  const ApproachInputs& in, const ApproachCfg& cfg)
{
    using namespace approach;
    std::vector<Dir> dirs;
    std::size_t first = 0;   // the default's index in dirs
    if (sides == ApproachSides::DefaultOnly)
    {
        const Vec2 to_robot = in.robot - in.centre;
        const Vec2 d = in.front_yaw.has_value() ? Vec2{std::cos(*in.front_yaw), std::sin(*in.front_yaw)}
                       : to_robot.norm() > 1e-6f ? Vec2(to_robot.normalized()) : Vec2{1, 0};
        dirs.push_back({"default", d});
    }
    else if (sides == ApproachSides::Fronted and in.front_yaw.has_value())
    {
        // ★The class's clearance face is its front. Under the yaw posterior N(front_yaw, yaw_sigma²) side k is that front with
        // probability P_k (front_probabilities). Leading with side k is worth, in expectation,
        //     E_k = P_k · 1  +  (1 − P_max) · n_k,   n_k = (1 + cos θ_k) / 2   (θ_k: the side's angle off the robot's bearing)
        // i.e. the front preference where the front is the clearance face, and the robot-nearness term only for the share of
        // belief that the leading candidate is NOT the front (1 − P_max). Tight yaw: P_max → 1 and the front leads; flat yaw:
        // P_k → ¼ each, so the nearest side leads. Continuous in σ; no known/unknown switch. All four sides stay offered, in
        // descending E_k (the room/body filter below then keeps the best that fits).
        dirs = fronted_sides(*in.front_yaw);
        const auto p = front_probabilities(in.yaw_sigma);
        const float p_max = *std::ranges::max_element(p);
        const Vec2 to_robot = in.robot - in.centre;
        const Vec2 u = to_robot.norm() > 1e-6f ? Vec2(to_robot.normalized()) : Vec2{0, 0};
        std::array<float, 4> e{};
        for (std::size_t k = 0; k < 4; ++k) e[k] = p[k] + (1.0f - p_max) * 0.5f * (1.0f + dirs[k].dir.dot(u));
        std::array<std::size_t, 4> order{0, 1, 2, 3};
        std::ranges::stable_sort(order, std::greater{}, [&](std::size_t k) { return e[k]; });
        std::vector<Dir> sorted;
        for (const auto k : order) sorted.push_back(dirs[k]);
        dirs = std::move(sorted);   // dirs[0] now leads; the loop below keeps the order
    }
    else
    {
        dirs = faces.update(in.yaw, in.yaw_sigma);
        const Dir& f = facing(dirs, in.centre, in.robot);
        first = static_cast<std::size_t>(&f - dirs.data());
    }

    std::vector<ApproachOption> out;
    const auto add = [&](const Dir& d)
    {
        // ★A RESTING object (a cup on a table) is held up by a support whose footprint is under its own, so the body must stand
        // off the SUPPORT's edge, not the cup's. Which support is a posterior (in.supports: the instance's staged responsibilities
        // r_k over the footprint-bearing candidates; floor and unmodelled surface carry no footprint and impose nothing). The
        // standoff is taken in EXPECTATION over the hypotheses: D = Σ_k r_k · max(b, exit_k(d) + clearance + k·σ) + (1 − Σ r_k) · b,
        // with b the object's own standoff (max of its own D and min_standoff_m; what the floor / unmodelled share needs). Each
        // term is the farthest-requirement rule the standoff already uses. Continuous in r; r_k → 1 is the full support-edge
        // standoff, all r_k → 0 the old one. An instance with no supports (every floor / hanging class) is
        // untouched. (Feasibility, "not inside another footprint", stays the deterministic stands_inside below.)
        StandCfg stand = cfg.stand;
        const float sig = sigma_along(in.pos_cov, d.dir, in.robot_pos_sigma_m);
        const float own = std::max(cfg.stand.min_standoff_m, support(in.half_extent, in.yaw, d.dir) + cfg.stand.clearance_m + cfg.stand.sigma_k * sig);
        float required = 0.0f, mass = 0.0f;
        for (const auto& [o, r] : in.supports)
        {
            const float c = std::cos(-o.yaw), s = std::sin(-o.yaw);
            const float cx = in.centre.x() - o.cx, cy = in.centre.y() - o.cy;
            const float lx = c * cx - s * cy, ly = s * cx + c * cy;   // the centre, in the support's own axes
            const float dx = c * d.dir.x() - s * d.dir.y(), dy = s * d.dir.x() + c * d.dir.y();
            const float tx = std::abs(dx) > 0.0f ? (0.5f * o.w - std::copysign(lx, dx)) / std::abs(dx) : std::numeric_limits<float>::infinity();
            const float ty = std::abs(dy) > 0.0f ? (0.5f * o.h - std::copysign(ly, dy)) / std::abs(dy) : std::numeric_limits<float>::infinity();
            required += r * std::max(own, std::min(tx, ty) + cfg.stand.clearance_m + cfg.stand.sigma_k * sig);
            mass += r;
        }
        if (not in.supports.empty()) stand.min_standoff_m = required + (1.0f - mass) * own;
        const Pose p = standpoint(in.centre, in.yaw, in.half_extent, d.dir, in.pos_cov, in.robot_pos_sigma_m, stand);
        // Can the robot BE there: in the room clear of its walls (rc::nbv::is_reachable) and not inside another object, with
        // room to turn (rc::nbv::stands_inside, the same body radius).
        if (fits_in_room(Vec2{p.x, p.y}, *in.room_polygon, cfg.turn_radius_m)
            and not rc::nbv::stands_inside(Vec2{p.x, p.y}, in.others, cfg.turn_radius_m))
            out.push_back({d.kind, p});
    };
    add(dirs[first]);
    for (std::size_t i = 0; i < dirs.size(); ++i)
        if (i != first) add(dirs[i]);
    return out;
}

}   // namespace rc::pragmatic
