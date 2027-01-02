// PF3 bench: does the per-cycle cost of door_concept's graph traffic on ONE door node grow with the number of writes that node has
// taken? A standalone DSRGraph (private DDS domain): 2 door-like object nodes under a room, written every "cycle" the way
// publish_door_cycle writes them (get_node, a handful of attributes incl. a residual cloud, update_node, the RT edge), plus the
// reads the cycle makes (get_nodes_by_type("object"), room<-door transform at ts=0). Prints ms per cycle per block. No assertion.
#include <charconv>
#include <chrono>
#include <cmath>
#include <format>
#include <print>
#include <string_view>
#include <vector>
#include <dsr/api/dsr_api.h>
#include <dsr/core/types/type_checking/dsr_attr_name.h>
#include <dsr/core/types/type_checking/dsr_node_type.h>
#include <dsr/core/types/type_checking/dsr_edge_type.h>
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — a bench fixture's writes carry no meaning

int main(int argc, char** argv)
{
    using Clock = std::chrono::steady_clock;
    int cycles = 3000;   // from_chars (house rule), not atoi
    if (argc > 1) { const std::string_view a = argv[1]; std::from_chars(a.data(), a.data() + a.size(), cycles); }
    DSR::DSRGraph G("graph_write_growth", 988, std::string(SHADOW_JSON), true, int8_t(88), DSR::Queue);
    auto rt = G.get_rt_api();
    auto ie = G.get_inner_eigen_api();
    auto room_n = DSR::Node::create<room_node_type>("room_1");
    G.add_or_modify_attrib_local<level_att>(room_n, 1);
    const auto room = G.insert_node(room_n).value_or(0);
    std::vector<std::uint64_t> doors;
    for (int i = 0; i < 2; ++i)
    {
        auto n = DSR::Node::create<object_node_type>(std::format("door_{}", i + 1));
        G.add_or_modify_attrib_local<level_att>(n, 2);
        G.add_or_modify_attrib_local<parent_att>(n, room);
        const auto id = G.insert_node(n).value_or(0);
        if (auto p = G.get_node(room); p.has_value()) rc::rt::discard(rt->insert_or_assign_edge_RT(p.value(), id, {1.f * i, 0.f, 0.f}, {0.f, 0.f, 0.f}));
        doors.push_back(id);
    }
    std::vector<float> res(900);
    double acc = 0; int n_acc = 0;
    std::println("{:>6} {:>10} {:>10} {:>10} {:>10}", "cycle", "total_ms", "write_ms", "read_ms", "rt_ms");
    double w_acc = 0, r_acc = 0, t_acc = 0;
    for (int c = 0; c < cycles; ++c)
    {
        const float f = 0.001f * float(c);
        const auto t0 = Clock::now();
        for (const auto id : doors)
        {
            auto n = G.get_node(id);
            if (not n.has_value()) continue;
            G.add_or_modify_attrib_local<obj_exist_prob_att>(n.value(), 0.5f + 0.4f * std::sin(f));
            G.add_or_modify_attrib_local<free_energy_att>(n.value(), f);
            G.add_or_modify_attrib_local<width_m_att>(n.value(), 1.0f + 0.001f * std::sin(f));
            for (std::size_t k = 0; k < res.size(); ++k) res[k] = f + float(k);
            G.add_or_modify_attrib_local<residual_pts_att>(n.value(), res);
            G.add_or_modify_attrib_local<door_roi_offset_att>(n.value(), std::vector<float>{f, -f});
            G.update_node(n.value());
        }
        const auto t1 = Clock::now();
        { volatile auto s = G.get_nodes_by_type("object").size(); (void)s; }
        const auto t2 = Clock::now();
        for (const auto id : doors)
        {
            if (auto p = G.get_node(room); p.has_value()) rc::rt::discard(rt->insert_or_assign_edge_RT(p.value(), id, {f, 0.f, 0.f}, {0.f, 0.f, f}));
            const auto dn = G.get_node(id);
            if (not dn.has_value()) continue;
            volatile auto m = ie->get_transformation_matrix("room_1", dn->name(), 0); (void)m;
        }
        const auto t3 = Clock::now();
        w_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
        r_acc += std::chrono::duration<double, std::milli>(t2 - t1).count();
        t_acc += std::chrono::duration<double, std::milli>(t3 - t2).count();
        acc += std::chrono::duration<double, std::milli>(t3 - t0).count(); ++n_acc;
        if (n_acc == 250)
        {
            std::println("{:>6} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f}", c + 1, acc / n_acc, w_acc / n_acc, r_acc / n_acc, t_acc / n_acc);
            acc = w_acc = r_acc = t_acc = 0; n_acc = 0;
        }
    }
    return 0;
}
