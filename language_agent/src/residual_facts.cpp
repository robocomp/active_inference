#include "residual_facts.h"

#include <chrono>

#include "../../common/world_query/door_query.h"

namespace rc::chat
{

std::vector<ResidualObs> read_residuals(DSR::DSRGraph& G, DSR::InnerEigenAPI& inner)
{
    std::vector<ResidualObs> out;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
    for (const auto& n : G.get_nodes_by_type("obstacle"))
    {
        if (not n.name().starts_with("residual_")) continue;
        const std::uint64_t room_id = rc::world::room_of(G, n.id());
        if (room_id == 0) continue;
        const auto room = G.get_node(room_id);
        if (not room.has_value()) continue;

        const auto w = G.get_attrib_by_name<width_m_att>(n);
        const auto d = G.get_attrib_by_name<depth_m_att>(n);
        const auto h = G.get_attrib_by_name<height_m_att>(n);
        if (not (w.has_value() and d.has_value() and h.has_value())) continue;

        // Pose and covariance from the room -> node RT edge (6x6 row-major, [x,y,z,rx,ry,rz]).
        const auto edge = G.get_edge(room_id, n.id(), "RT");
        if (not edge.has_value()) continue;
        const auto cov = G.get_attrib_by_name<rt_covariance_att>(edge.value());
        if (not (cov.has_value() and cov->get().size() >= 36)) continue;
        const auto T = inner.get_transformation_matrix(room->name(), n.name());
        if (not T.has_value()) continue;

        ResidualObs o;
        o.id = n.id();
        o.name = n.name();
        o.room_id = room_id;
        o.room_name = room->name();
        o.x = static_cast<float>(T->translation().x());
        o.y = static_cast<float>(T->translation().y());
        o.w = w.value();
        o.d = d.value();
        o.h = h.value();
        const auto& c = cov->get();
        o.pos_cov << c[0], c[1], c[6], c[7];
        o.stamp_ms = now_ms;
        out.push_back(std::move(o));
    }
    return out;
}

}   // namespace rc::chat
