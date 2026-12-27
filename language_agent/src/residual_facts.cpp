#include "residual_facts.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "../../common/world_query/door_query.h"

namespace rc::chat
{

std::optional<std::vector<ResidualObs>> ResidualReader::read_residuals(DSR::DSRGraph& G, DSR::InnerEigenAPI& inner)
{
    const auto g = G.get_node("residual");
    if (not g.has_value() or g->type() != "grid")
    {
        components_.clear();   // no grid: nothing is occupied, so nothing remains to be explained
        stamp_ = 0;
        return std::vector<ResidualObs>{};
    }
    // residual republishes at its own rate: the attribute's stamp changes on every write (the controller keys on it too).
    const std::uint64_t stamp = G.get_attrib_timestamp<grid_occupied_cells_att>(g.value()).value_or(0);
    if (stamp != 0 and stamp == stamp_) return std::nullopt;
    const auto cs = G.get_attrib_by_name<grid_cell_size_att>(g.value());
    const auto cells = G.get_attrib_by_name<grid_occupied_cells_att>(g.value());
    if (not (cs.has_value() and cells.has_value())) return std::nullopt;

    float ox = 0.f, oy = 0.f;
    if (const auto m = G.get_attrib_by_name<grid_field_meta_att>(g.value()); m.has_value() and m->get().size() >= 5)
        { ox = m->get()[0]; oy = m->get()[1]; }

    const std::uint64_t room_id = rc::world::room_of(G, g->id());
    const auto room = room_id != 0 ? G.get_node(room_id) : std::nullopt;
    if (not room.has_value()) { components_.clear(); obs_.clear(); return obs_; }

    // The cells are in the room frame (the node hangs from the room with an identity RT). Apply the node->room transform
    // anyway when the graph gives one, so a moved node stays right; no transform => the cells cannot be placed.
    std::vector<float> xyz = cells->get();
    const auto T = inner.get_transformation_matrix(room->name(), g->name());
    if (not T.has_value()) return std::nullopt;
    if (not T->matrix().isApprox(Eigen::Matrix4d::Identity(), 1e-9))
        for (std::size_t k = 0; k + 2 < xyz.size(); k += 3)
        {
            const Eigen::Vector3d p = *T * Eigen::Vector3d(xyz[k], xyz[k + 1], xyz[k + 2]);
            xyz[k] = static_cast<float>(p.x()); xyz[k + 1] = static_cast<float>(p.y()); xyz[k + 2] = static_cast<float>(p.z());
        }

    stamp_ = stamp;   // only now: a read that failed above must be retried on the same stamp
    components_ = residual_grid::cluster(xyz, cs.value(), ox, oy);
    xyz_ = xyz; cell_ = cs.value(); ox_ = ox; oy_ = oy;
    tracker_.assign(components_);

    // stamp_ms is the grid attribute's own stamp (ms since epoch), the clock ResidualWatch is fed with.
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
    const std::int64_t stamp_ms = stamp != 0 ? static_cast<std::int64_t>(stamp) : now_ms;
    obs_.clear();
    for (const auto& c : components_)
    {
        ResidualObs o;
        o.id = c.id;
        o.name = "residual_" + std::to_string(c.id);
        o.room_id = room_id;
        o.room_name = room->name();
        o.x = c.centre.x(); o.y = c.centre.y(); o.w = c.w; o.d = c.d; o.h = c.h;
        o.n_cells = c.n_cells; o.yaw = c.yaw; o.z = 0.5f * c.h;   // cells carry the top z; the box stands on the floor
        o.pos_cov = c.pos_cov;
        o.stamp_ms = stamp_ms;
        obs_.push_back(std::move(o));
    }
    return obs_;
}

std::vector<std::array<float, 3>> ResidualReader::cells_of(std::uint64_t id) const
{
    std::vector<std::array<float, 3>> out;
    const auto it = std::ranges::find(components_, id, &residual_grid::Component::id);
    if (it == components_.end() or not (cell_ > 0.f)) return out;
    for (std::size_t k = 0; k + 2 < xyz_.size(); k += 3)
    {
        const residual_grid::CellKey key{static_cast<int>(std::lround((xyz_[k] - ox_) / cell_ - 0.5f)),
                                         static_cast<int>(std::lround((xyz_[k + 1] - oy_) / cell_ - 0.5f))};
        if (std::ranges::binary_search(it->keys, key)) out.push_back({xyz_[k], xyz_[k + 1], xyz_[k + 2]});
    }
    return out;
}

}   // namespace rc::chat
