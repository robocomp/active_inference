// NI1 v3 final review I3 (+ M1): rc::exclusion::foreign_claims — the claims EVERY concept agent's recursion reads (door, cabinet,
// bottle, countable, …) — takes a neighbour's DATA-ONLY solid (node attribute data_solid) instead of its NI-projected RT + extents,
// and leaves planners/NBV (collect_graph_obstacles: the RT) untouched. A standalone DSRGraph on a private DDS domain.
//   (a) a node hung from the current room with a data_solid claims the data solid, field for field (exact: no arithmetic);
//   (b) a node without one claims its RT + extents, as before;
//   (c) collect_graph_obstacles still returns the RT for both (the planners' view);
//   (d) M1: a node hung from ANOTHER room states its data_solid in that room's frame; its claim is the data solid carried through
//       room_1 ← room_2, exactly the transform the RT walk applies to the published pose (checked against it: the same node's RT
//       pose, carried by the same chain, is what collect_graph_obstacles returns).
#include "../../common/exclusion/exclusion.h"
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — test fixtures write fresh edges: the result cannot matter

#include <cmath>
#include <numbers>
#include <print>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, const char* what) { ++checks; if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); } }
#define CHECK(x) check((x), __LINE__, #x)
}

int main()
{
    DSR::DSRGraph G("foreign_claims_data_solid_test", 988, std::string(SHADOW_JSON), true, int8_t(88), DSR::Queue);
    auto rt = G.get_rt_api();
    const auto add = [&](DSR::Node n)
    {
        if (not G.get_attrib_by_name<level_att>(n).has_value()) G.add_or_modify_attrib_local<level_att>(n, 1);
        return G.insert_node(n).value_or(0);
    };
    const auto root = G.get_node("root");
    CHECK(root.has_value());
    if (not root.has_value()) return 1;
    auto r1 = DSR::Node::create<room_node_type>("room_1");
    G.add_or_modify_attrib_local<parent_att>(r1, root->id());
    auto r2 = DSR::Node::create<room_node_type>("room_2");
    G.add_or_modify_attrib_local<parent_att>(r2, root->id());
    const auto room = add(r1), room2 = add(r2);
    CHECK(room != 0 and room2 != 0);
    // room_1 at the root's origin; room_2 5 m along x, 1 m along y, turned a quarter turn
    {
        auto rn = G.get_node("root").value();
        rc::rt::discard(rt->insert_or_assign_edge_RT(rn, room, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}));
        rn = G.get_node("root").value();
        rc::rt::discard(rt->insert_or_assign_edge_RT(rn, room2, {5.f, 1.f, 0.f}, {0.f, 0.f, float(std::numbers::pi / 2.0)}));
    }
    const auto robots = G.get_nodes_by_type("robot");
    CHECK(not robots.empty());
    if (not robots.empty()) G.insert_or_assign_edge(DSR::Edge::create<current_edge_type>(robots.front().id(), room));
    CHECK(rc::room::current_room(G) == std::optional<std::uint64_t>{room});
    auto ie = G.get_inner_eigen_api();

    const auto object = [&](const char* name, std::uint64_t parent, std::array<float, 3> t, float yaw, const std::vector<float>* ds)
    {
        auto n = DSR::Node::create<object_node_type>(name);
        G.add_or_modify_attrib_local<width_m_att>(n, 0.50f);
        G.add_or_modify_attrib_local<depth_m_att>(n, 0.45f);
        G.add_or_modify_attrib_local<height_m_att>(n, 0.90f);
        G.add_or_modify_attrib_local<parent_att>(n, parent);
        if (ds) G.add_or_modify_attrib_local<data_solid_att>(n, *ds);
        const auto id = add(n);
        auto pn = G.get_node(parent).value();
        rc::rt::discard(rt->insert_or_assign_edge_RT(pn, id, {t[0], t[1], t[2]}, {0.f, 0.f, yaw}));
        return id;
    };
    const std::vector<float> ds1{1.03f, 2.04f, 0.0f, 0.12f, 0.48f, 0.47f, 0.88f};
    const std::vector<float> ds2{0.60f, 0.25f, 0.0f, 0.05f, 0.52f, 0.44f, 0.91f};
    const auto chair = object("chair_1", room, {1.0f, 2.0f, 0.0f}, 0.10f, &ds1);
    const auto table = object("table_1", room, {3.0f, 1.0f, 0.0f}, 0.20f, nullptr);
    const auto other = object("chair_2", room2, {0.5f, 0.2f, 0.0f}, 0.0f, &ds2);

    const auto claims = rc::exclusion::foreign_claims(G, ie.get(), "door");
    const auto find = [&](std::uint64_t id) -> const rc::exclusion::Claim*
    {
        for (const auto& c : claims) if (c.id == id) return &c;
        return nullptr;
    };
    const auto obstacles = rc::nbv::collect_graph_obstacles_identified(G, ie.get(), 0);
    const auto find_o = [&](std::uint64_t id) -> const rc::nbv::IdentifiedObstacle*
    {
        for (const auto& o : obstacles) if (o.id == id) return &o;
        return nullptr;
    };
    // (a)
    if (const auto* c = find(chair); c)
    {
        std::println("(a) chair_1 claim cx {} cy {} yaw {} w {} h {} z {}..{}", c->fp.cx, c->fp.cy, c->fp.yaw, c->fp.w, c->fp.h, c->z0, c->z1);
        CHECK(c->fp.cx == ds1[0] and c->fp.cy == ds1[1] and c->fp.yaw == ds1[3] and c->fp.w == ds1[4] and c->fp.h == ds1[5]);
        CHECK(c->z0 == ds1[2] and c->z1 == ds1[2] + ds1[6]);
    }
    else CHECK(false);
    // (b)
    if (const auto* c = find(table); c)
    {
        std::println("(b) table_1 claim cx {} cy {} w {} h {}", c->fp.cx, c->fp.cy, c->fp.w, c->fp.h);
        CHECK(std::abs(c->fp.cx - 3.0f) < 1e-5f and std::abs(c->fp.cy - 1.0f) < 1e-5f and c->fp.w == 0.50f and c->fp.h == 0.45f);
    }
    else CHECK(false);
    // (c) the planners' view is the RT
    if (const auto* o = find_o(chair); o)
    {
        std::println("(c) chair_1 obstacle cx {} cy {} w {}", o->fp.cx, o->fp.cy, o->fp.w);
        CHECK(std::abs(o->fp.cx - 1.0f) < 1e-5f and std::abs(o->fp.cy - 2.0f) < 1e-5f and o->fp.w == 0.50f);
    }
    else CHECK(false);
    // (d) M1: chair_2 hangs from room_2. Its RT pose (0.5, 0.2) in room_2 is (5 − 0.2, 1 + 0.5) = (4.8, 1.5) in room_1 (the
    //     quarter turn), which collect_graph_obstacles reports; its data solid (0.60, 0.25, yaw 0.05) must arrive as
    //     (5 − 0.25, 1 + 0.60) = (4.75, 1.60), yaw 0.05 + π/2.
    if (const auto* o = find_o(other); o)
    {
        std::println("(d) chair_2 obstacle (RT) cx {} cy {} yaw {}", o->fp.cx, o->fp.cy, o->fp.yaw);
        CHECK(std::abs(o->fp.cx - 4.8f) < 1e-5f and std::abs(o->fp.cy - 1.5f) < 1e-5f);
    }
    else CHECK(false);
    if (const auto* c = find(other); c)
    {
        const float want_yaw = float(std::remainder(0.05 + std::numbers::pi / 2.0, 2.0 * std::numbers::pi));
        std::println("(d) chair_2 claim cx {} cy {} yaw {} (want 4.75, 1.60, {}) w {} h {}", c->fp.cx, c->fp.cy, c->fp.yaw, want_yaw, c->fp.w, c->fp.h);
        CHECK(std::abs(c->fp.cx - 4.75f) < 1e-5f and std::abs(c->fp.cy - 1.60f) < 1e-5f and std::abs(c->fp.yaw - want_yaw) < 1e-5f);
        CHECK(c->fp.w == ds2[4] and c->fp.h == ds2[5]);
    }
    else CHECK(false);

    std::println("{} / {} checks passed", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
