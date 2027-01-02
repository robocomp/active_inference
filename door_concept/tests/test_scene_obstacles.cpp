// PF2: the cycle's ONE obstacle walk, filtered per door, equals the per-door walk it replaced; and what the walk costs against
// the number of object/box nodes in the graph (a standalone DSRGraph on a private DDS domain, N = 2..20).
// The equality is exact (every field, same order): collect_graph_obstacles(G, ie, X) must equal
// obstacles_excluding(collect_graph_obstacles_identified(G, ie, 0), X) for every X, with and without the vertical band.
// The timing prints ms/call and is NOT asserted (no fitted bound): per-door x sites (old) vs once per cycle (new).
#include "../../common/nbv/graph_obstacles.h"
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — test fixtures write fresh edges: the result cannot matter

#include <chrono>
#include <print>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, const char* what) { ++checks; if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); } }
#define CHECK(x) check((x), __LINE__, #x)
bool same(const rc::nbv::Obstacle& a, const rc::nbv::Obstacle& b)
{ return a.cx == b.cx and a.cy == b.cy and a.w == b.w and a.h == b.h and a.yaw == b.yaw and a.z0 == b.z0 and a.z1 == b.z1; }
bool same(const std::vector<rc::nbv::Obstacle>& a, const std::vector<rc::nbv::Obstacle>& b)
{
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (not same(a[i], b[i])) return false;
    return true;
}
}

int main()
{
    using Clock = std::chrono::steady_clock;
    DSR::DSRGraph G("scene_obstacles_test", 987, std::string(SHADOW_JSON), true, int8_t(87), DSR::Queue);
    auto rt = G.get_rt_api();
    const auto add = [&](DSR::Node n)
    {
        if (not G.get_attrib_by_name<level_att>(n).has_value()) G.add_or_modify_attrib_local<level_att>(n, 1);
        return G.insert_node(n).value_or(0);
    };
    const auto room = add(DSR::Node::create<room_node_type>("room_1"));
    const auto room2 = add(DSR::Node::create<room_node_type>("room_2"));
    CHECK(room != 0 and room2 != 0);
    const auto robots = G.get_nodes_by_type("robot");
    CHECK(not robots.empty());
    if (not robots.empty()) G.insert_or_assign_edge(DSR::Edge::create<current_edge_type>(robots.front().id(), room));   // "the current room"
    CHECK(rc::room::current_room(G) == std::optional<std::uint64_t>{room});
    auto ie = G.get_inner_eigen_api();
    std::vector<std::uint64_t> ids;
    const auto grow_to = [&](int n_total)
    {
        for (int i = int(ids.size()); i < n_total; ++i)
        {
            const bool box = (i % 3 == 2);
            auto n = box ? DSR::Node::create<box_node_type>(std::format("box_{}", i)) : DSR::Node::create<object_node_type>(std::format("obj_{}", i));
            G.add_or_modify_attrib_local<width_m_att>(n, 0.4f + 0.05f * float(i % 7));
            G.add_or_modify_attrib_local<depth_m_att>(n, 0.3f + 0.04f * float(i % 5));
            if (i % 4 != 3) G.add_or_modify_attrib_local<height_m_att>(n, 0.5f + 0.1f * float(i % 6));   // some with no band
            G.add_or_modify_attrib_local<parent_att>(n, room);
            const auto id = add(n);
            if (auto p = G.get_node(room); p.has_value())
                rc::rt::discard(rt->insert_or_assign_edge_RT(p.value(), id, {0.3f * float(i), -0.2f * float(i % 5), 0.f}, {0.f, 0.f, 0.1f * float(i)}));
            ids.push_back(id);
        }
    };

    std::println("{:>4} {:>10} {:>12} {:>12} {:>14}", "N", "walk(ms)", "old(4d+2l)", "new(1 walk)", "rooms_RT(ms)");
    for (const int N : {2, 4, 6, 8, 12, 16, 20})
    {
        grow_to(N);
        // ── equality, every door id (and 0 = the look steps' "nobody")
        const auto all = rc::nbv::collect_graph_obstacles_identified(G, ie.get(), 0);
        CHECK(all.size() == std::size_t(N));
        for (const auto self : [&] { auto v = ids; v.push_back(0); v.push_back(99999999); return v; }())
            for (const bool band : {false, true})
                CHECK(same(rc::nbv::collect_graph_obstacles(G, ie.get(), self, band), rc::nbv::obstacles_excluding(all, self, band)));
        // ── cost of the walk, and the old per-cycle pattern (4 doors' epistemic hooks + 2 look steps = 6 walks) vs 1
        constexpr int reps = 30;
        double walk = 0, old_c = 0, new_c = 0, rt_ms = 0;
        for (int r = 0; r < reps; ++r)
        {
            auto t0 = Clock::now();
            { volatile auto s = rc::nbv::collect_graph_obstacles_identified(G, ie.get(), 0).size(); (void)s; }
            walk += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            for (int k = 0; k < 6; ++k) { volatile auto s = rc::nbv::collect_graph_obstacles(G, ie.get(), ids[k % ids.size()]).size(); (void)s; }
            old_c += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            { const auto a = rc::nbv::collect_graph_obstacles_identified(G, ie.get(), 0);
              for (int k = 0; k < 6; ++k) { volatile auto s = rc::nbv::obstacles_excluding(a, ids[k % ids.size()]).size(); (void)s; } }
            new_c += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();   // remember_door's other-room walks, for 4 doors x 1 other room (room_2 is unparented: nullopt, still a walk)
            for (int k = 0; k < 4; ++k) { volatile bool h = ie->get_transformation_matrix("room_2", std::format("obj_{}", 0), 0).has_value(); (void)h; }
            rt_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        std::println("{:>4} {:>10.3f} {:>12.3f} {:>12.3f} {:>14.3f}", N, walk / reps, old_c / reps, new_c / reps, rt_ms / reps);
    }
    std::println("{}: {} checks, {} failures", failures == 0 ? "test_scene_obstacles PASS" : "test_scene_obstacles FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
