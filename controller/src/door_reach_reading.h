#pragma once
/*
 * door_reach_reading.h — C1 (bedpilot4_P01; fix round 1, task-C1-review I1/I2/M1): what the controller reads from door_concept
 * about a SHUT door's approach, and the per-cycle decision that ends the approach drive. Used by ControllerSession
 * (build_door_route, drive_door_route) and exercised on a real DSR graph by tests/test_door_reach_session.cpp.
 *
 *  · the LEVEL is the approach contract's own `pre:door_reach_prob` GE clause on aff_<door>_approach (door_concept
 *    door_approach_pose.h kApproachCompleteProb, 0.90); `open` declares the same clause and stands in when the approach is absent.
 *    It is a constant on the wire, so it is read once per route leg and cached (M1: no contract parse per cycle).
 *  · the VERDICT is door_concept's door_reach_prob (door node) against that level (door_route.h in_reach).
 *  · the BAND is aff_<door>_approach's aff_view_standoff_min/max: the standoffs on the door axis where the contract completes for a
 *    shut door (door_concept publishes it next to the standpoint). Absent ⇒ nullopt (an older door_concept).
 */
#include <optional>
#include <string>
#include <utility>

#include "door_route.h"
#include "../../common/affordance_protocol/affordance_protocol.h"

namespace rc::door_route
{

[[nodiscard]] inline std::optional<float> contract_reach_level(DSR::DSRGraph& G, const std::string& door)
{
    for (const char* kind : {"approach", "open"})
    {
        const auto an = G.get_node("aff_" + door + "_" + kind);
        if (not an.has_value()) continue;
        for (const auto& cl : rc::affordance::read_contract(an.value()).pre)
            if (cl.attr == "door_reach_prob" and cl.op == rc::affordance::CompareOp::GE) return cl.value;
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<bool> read_in_reach(DSR::DSRGraph& G, const std::string& door, std::optional<float> level)
{
    std::optional<float> p;
    if (const auto dn = G.get_node(door); dn.has_value()) p = G.get_attrib_by_name<door_reach_prob_att>(dn.value());
    return in_reach(p, level);
}

[[nodiscard]] inline std::optional<std::pair<float, float>> read_band(DSR::DSRGraph& G, const std::string& door)
{
    const auto an = G.get_node("aff_" + door + "_approach");
    if (not an.has_value()) return std::nullopt;
    const auto lo = G.get_attrib_by_name<aff_view_standoff_min_att>(an.value());
    const auto hi = G.get_attrib_by_name<aff_view_standoff_max_att>(an.value());
    if (not lo.has_value() or not hi.has_value()) return std::nullopt;
    return std::make_pair(lo.value(), hi.value());
}

/// The approach of ONE route leg: the level cached for the leg (key), the verdict and band read fresh.
class ShutApproach
{
public:
    /// At the route's build: (re)read the level for this leg, then door_concept's verdict and band.
    struct AtBuild { std::optional<bool> in_reach; std::optional<std::pair<float, float>> band; };
    AtBuild at_build(DSR::DSRGraph& G, const std::string& leg_key, const std::string& door, bool through)
    {
        key_ = leg_key;
        level_ = through ? std::nullopt : contract_reach_level(G, door);
        if (through) return {};
        return {read_in_reach(G, door, level_), read_band(G, door)};
    }
    /// Each cycle of an ACTIVE route of this leg: true ⇒ the approach is done here (report Arrived, stop the route). A leg the
    /// level was not read for (another key), an open door's leg, or no verdict ⇒ false.
    [[nodiscard]] bool done_this_cycle(DSR::DSRGraph& G, const std::string& leg_key, const std::string& door, bool through,
                                       bool route_active) const
    {
        if (not route_active or through or leg_key != key_ or not level_.has_value()) return false;
        return shut_approach_done(through, read_in_reach(G, door, level_));
    }
    [[nodiscard]] std::optional<float> level() const { return level_; }
private:
    std::string key_;
    std::optional<float> level_;
};

}   // namespace rc::door_route
