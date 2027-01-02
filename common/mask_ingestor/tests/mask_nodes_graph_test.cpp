// What find_mask_nodes() and ltom_alive()/recall_state_known() answer on a real graph, and what they cost. The same file passes on the
// versions that copied whole nodes: the answers may not change, only the time.
// Opens a DSR graph: run it ONLY in a container without network (docker --network none --ipc private), never beside a live fleet.
//   g++ -std=c++23 -O2 -fPIC -I common/mask_ingestor -I common/recall_match -I /usr/local/include $(Qt6, Eigen) … -ldsr_api -ldsr_core
#include "mask_nodes.h"
#include "recall_resolved.h"
#include <QCoreApplication>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
static int bad = 0;
#define CHECK(c) do { if (not (c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)
template <class T> std::uint64_t add(DSR::DSRGraph& G, const std::string& name, auto&& fill)
{
    auto n = DSR::Node::create<T>(name); fill(n); return G.insert_node(n).value();
}
static void hang(DSR::DSRGraph& G, std::uint64_t from, std::uint64_t to)
{
    auto e = DSR::Edge::create<RT_edge_type>(from, to); G.insert_or_assign_edge(e);
}
int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    const auto cfg = std::filesystem::temp_directory_path() / "mask_nodes_graph_test.json";
    std::ofstream(cfg) << R"({"DSRModel":{"symbols":{"100":{"attribute":{},"id":"100","links":[],"name":"root","type":"root"}}}})";
    DSR::DSRGraph G("mask_nodes_test", 77, cfg.string());
    const auto none = [](auto&) {};
    CHECK(rc::masks::find_mask_nodes(G).empty());
    const auto zed = add<rgbd_node_type>(G, "zed", none), ricoh = add<rgbd_node_type>(G, "ricoh", none);
    const auto mask = [&](const char* name, int fid) { return add<semantic_grid_node_type>(G, name, [&](auto& n) {
        G.add_or_modify_attrib_local<mask_frame_id_att>(n, fid);
        G.add_or_modify_attrib_local<candidate_pts_att>(n, std::vector<float>(60000, 1.5f)); }); };
    const auto mz = mask("masks_zed", 7), mr = mask("masks_ricoh", 9), sem = add<semantic_grid_node_type>(G, "semantic", none);
    const auto stray = mask("masks_stray", 1);   // under no camera
    hang(G, zed, mz); hang(G, zed, sem); hang(G, ricoh, mr); hang(G, 100, stray);
    auto refs = rc::masks::find_mask_nodes(G);
    std::ranges::sort(refs, {}, &rc::masks::MaskNodeRef::name);
    CHECK(refs.size() == 2);
    if (refs.size() == 2)
    {
        CHECK(refs[0].id == mr and refs[0].name == "masks_ricoh" and refs[0].camera == "ricoh" and refs[0].camera_id == ricoh);
        CHECK(refs[1].id == mz and refs[1].name == "masks_zed" and refs[1].camera == "zed" and refs[1].camera_id == zed);
    }
    G.delete_node(mr);
    CHECK(rc::masks::find_mask_nodes(G).size() == 1);

    // ltom: alive = any ltom_agent node whose state is neither Degraded nor Waiting
    const auto set = [&](std::uint64_t id, const char* st) { auto n = G.get_node(id); G.add_or_modify_attrib_local<agent_presence_state_att>(*n, std::string(st)); G.update_node(*n); };
    for (int i = 0; i < 25; ++i) add<agent_node_type>(G, "other_agent " + std::to_string(i), none);
    CHECK(not rc::ltom_alive(G));
    const auto l1 = add<agent_node_type>(G, "ltom_agent 40", none);
    CHECK(rc::ltom_alive(G));                      // no state yet counts as live
    set(l1, "Degraded");  CHECK(not rc::ltom_alive(G));
    set(l1, "Operating"); CHECK(rc::ltom_alive(G));
    const auto l2 = add<agent_node_type>(G, "ltom_agent 41", [&](auto& n) { G.add_or_modify_attrib_local<agent_presence_state_att>(n, std::string("Operating")); });
    set(l1, "Waiting");   CHECK(rc::ltom_alive(G));       // the other one is live
    G.delete_node(l2);    CHECK(not rc::ltom_alive(G));
    set(l1, "Operating"); CHECK(rc::ltom_alive(G));
    G.delete_node(l1);    CHECK(not rc::ltom_alive(G));
    const auto l3 = add<agent_node_type>(G, "ltom_agent 40", none);   // the same name, started again
    CHECK(rc::ltom_alive(G));
    const auto room = add<room_node_type>(G, "room_1", none);
    CHECK(not rc::recall_state_known(G, room)); CHECK(not rc::recall_state_known(G, 0));
    const auto marker = add<metaconcept_node_type>(G, std::string(rc::kRecallResolvedName), none);
    CHECK(not rc::recall_state_known(G, room));
    hang(G, room, marker); CHECK(rc::recall_state_known(G, room));
    set(l3, "Degraded");   CHECK(rc::recall_state_known(G, 0));
    set(l3, "Operating");

    const auto us = [](auto&& f) { const auto t = std::chrono::steady_clock::now(); for (int i = 0; i < 2000; ++i) f();
                                   return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 2000; };
    std::printf("find_mask_nodes %.1f us, recall_state_known %.1f us\n", us([&] { (void)rc::masks::find_mask_nodes(G); }), us([&] { (void)rc::recall_state_known(G, room); }));
    std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad != 0;
}
