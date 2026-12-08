// C1 fix round 1 (task-C1-review I1): the SESSION's reading of door_concept for a shut door's approach, on a REAL DSR graph.
// ControllerSession::build_door_route calls ShutApproach::at_build and feeds its verdict and band into door_route::plan;
// drive_door_route ends the route on ShutApproach::done_this_cycle (door_reach_reading.h). The contracts on the graph are
// door_concept's own (door_pragmatics.h approach_contract / open_contract), so the level is the one it really publishes.
// Bands stated before the run: door_concept's level 0.90; its band [1.47, 2.00] m; door_reach_prob over the cycles of one leg
// -1 (unmeasured), 0.10, 0.40, 0.85, 0.93 — the approach ends on the 0.93 cycle and on no earlier one.
// Build: build-c1/tests/Makefile (test_door_reach_session), through mem_make.
#include "../src/door_reach_reading.h"
#include "door_pragmatics.h"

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

std::shared_ptr<DSR::DSRGraph> make_graph(int k)
{
    return std::make_shared<DSR::DSRGraph>("door_reach_session_test_" + std::to_string(k), 930 + k,
                                           std::string(SHADOW_JSON), true, static_cast<int8_t>(40 + k), DSR::Queue);
}
DSR::Node ensure(DSR::DSRGraph& G, const std::string& name, bool affordance)
{
    if (auto n = G.get_node(name); n.has_value()) return *n;
    DSR::Node m = affordance ? DSR::Node::create<affordance_node_type>(name) : DSR::Node::create<object_node_type>(name);
    G.insert_node(m);
    return *G.get_node(name);
}
void put_contract(DSR::DSRGraph& G, const std::string& name, const rc::affordance::Contract& c)
{
    auto n = ensure(G, name, true);
    rc::affordance::write_contract(G, n, c);
    G.update_node(n);
}
void set_reach(DSR::DSRGraph& G, const std::string& door, float p)
{
    auto n = ensure(G, door, false);
    G.add_or_modify_attrib_local<door_reach_prob_att>(n, p);
    G.update_node(n);
}
void set_band(DSR::DSRGraph& G, const std::string& aff, float lo, float hi)
{
    auto n = *G.get_node(aff);
    G.add_or_modify_attrib_local<aff_view_standoff_min_att>(n, lo);
    G.add_or_modify_attrib_local<aff_view_standoff_max_att>(n, hi);
    G.update_node(n);
}
}   // namespace

int main()
{
    const auto G = make_graph(1);
    const rc::DoorPragmaticCfg cfg{};
    const std::string door = "door_7", appr = "aff_door_7_approach", open = "aff_door_7_open", key = "door_7|room_2";

    std::println("1. the contract's level is the one door_concept publishes on aff_<door>_approach (else `open`'s)");
    CHECK(not dr::contract_reach_level(*G, door).has_value());                       // no affordance: no level
    put_contract(*G, open, rc::door::open_contract(cfg));
    CHECK(dr::contract_reach_level(*G, door) == std::optional<float>(rc::door::kApproachCompleteProb));   // `open` stands in
    put_contract(*G, appr, rc::door::approach_contract(cfg));
    CHECK(dr::contract_reach_level(*G, door) == std::optional<float>(rc::door::kApproachCompleteProb));
    CHECK(std::abs(*dr::contract_reach_level(*G, door) - 0.90f) < 1e-6f);

    std::println("2. the band: absent on an older door_concept, read when published");
    CHECK(not dr::read_band(*G, door).has_value());
    set_band(*G, appr, 1.47f, 2.0f);
    const auto band = dr::read_band(*G, door);
    CHECK(band.has_value() and std::abs(band->first - 1.47f) < 1e-6f and std::abs(band->second - 2.0f) < 1e-6f);

    std::println("3. one leg, door_reach_prob over its cycles: the approach ends on the first cycle the contract holds");
    {
        dr::ShutApproach sa;
        set_reach(*G, door, 0.10f);
        const auto b = sa.at_build(*G, key, door, false);
        CHECK(b.in_reach == std::optional<bool>(false) and b.band.has_value());
        const std::vector<float> cycles{-1.f, 0.10f, 0.40f, 0.85f, 0.93f};
        int stopped_at = -1;
        for (std::size_t i = 0; i < cycles.size(); ++i)
        {
            set_reach(*G, door, cycles[i]);
            if (sa.done_this_cycle(*G, key, door, false, true)) { stopped_at = static_cast<int>(i); break; }
        }
        std::println("    stopped on cycle {} (p = {:.2f})", stopped_at, stopped_at >= 0 ? cycles[stopped_at] : -9.f);
        CHECK(stopped_at == 4);
        // not while the route is inactive, not for an open door's leg, not for another leg's key
        CHECK(not sa.done_this_cycle(*G, key, door, false, false));
        CHECK(not sa.done_this_cycle(*G, key, door, true, true));
        CHECK(not sa.done_this_cycle(*G, "door_7|room_1", door, false, true));
        // the level is CACHED for the leg (M1): the approach withdrawn mid-leg does not change the verdict path
        G->delete_node(appr);
        G->delete_node(open);
        CHECK(sa.done_this_cycle(*G, key, door, false, true));
        put_contract(*G, appr, rc::door::approach_contract(cfg));
        put_contract(*G, open, rc::door::open_contract(cfg));
        set_band(*G, appr, 1.47f, 2.0f);
    }

    std::println("4. no contract on the graph at the build: no verdict, never an early stop (CD1's behaviour)");
    {
        const auto G2 = make_graph(2);
        set_reach(*G2, door, 1.0f);
        dr::ShutApproach sa;
        const auto b = sa.at_build(*G2, key, door, false);
        CHECK(not b.in_reach.has_value() and not b.band.has_value());
        CHECK(not sa.done_this_cycle(*G2, key, door, false, true));
    }

    std::println("5. the build path end to end: P01 (in reach at 1.55 m) => no drive; CD1's 0.74 m => a vantage inside the band");
    {
        const Eigen::Vector2f c(2.f, 0.f);
        const dr::Axis ax{c, Eigen::Vector2f(0.f, 1.f)};
        dr::Params prm;
        prm.body_reach_m = 0.33f; prm.step_m = 0.05f;
        const dr::Target p01{{2.f, 1.72f}, -std::numbers::pi_v<float> / 2.f};
        dr::ShutApproach sa;
        set_reach(*G, door, 1.0f);
        auto b = sa.at_build(*G, key, door, false);
        prm.robot_in_reach = b.in_reach; prm.band = b.band;
        const auto bed = [](const Eigen::Vector2f& p, float) { return p.y() < 1.50f; };
        const auto pl = dr::plan(p01, std::nullopt, c, Eigen::Vector2f(2.f, 1.55f), false, prm, bed, ax);
        CHECK(pl.why.empty() and pl.in_reach and pl.waypoints.empty());
        set_reach(*G, door, 0.0f);
        b = sa.at_build(*G, key, door, false);
        prm.robot_in_reach = b.in_reach; prm.band = b.band;
        const auto pc = dr::plan(p01, std::nullopt, c, Eigen::Vector2f(2.f, 0.74f), false, prm,
                                 [](const Eigen::Vector2f&, float) { return true; }, ax);
        std::println("    0.74 m: pre s={:.2f}", pc.s_pre);
        CHECK(b.band.has_value() and pc.why.empty() and std::abs(pc.s_pre - 1.47f) < 1e-3f and pc.waypoints.size() == 1);   // the band's nearest cell, not door_concept's 1.72 m standpoint
    }

    std::println("test_door_reach_session: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
