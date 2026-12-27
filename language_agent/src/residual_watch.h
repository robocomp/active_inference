#pragma once
// Watches the residual clusters residual_concept publishes (components of the `residual` grid node, named "residual_N", see residual_grid.h) and says which one the
// language agent may ask the owner about. Pure (std + Eigen): the graph reader is residual_facts.h.
//
// Stability comes from the node's OWN posterior, not a size cutoff: a cluster is localised when the standard
// deviation of its position (sqrt of the larger eigenvalue of pos_cov) is below half its smaller box side, i.e. the
// position is known to within the cluster itself. Two consecutive such updates raise it.
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace rc::chat
{

struct ResidualObs
{
    std::uint64_t id = 0;
    std::string name;
    std::uint64_t room_id = 0;
    std::string room_name;
    float x = 0, y = 0, w = 0, d = 0, h = 0;
    float yaw = 0;   ///< box orientation in the room frame (rad); w runs along it
    float z = 0;     ///< box centre height in the room frame
    int n_cells = 0; ///< occupied cells of the component: the evidence behind it (candidate order)
    Eigen::Matrix2f pos_cov = Eigen::Matrix2f::Zero();
    std::int64_t stamp_ms = 0;
};

class ResidualWatch
{
public:
    void update(const std::vector<ResidualObs>& obs, std::int64_t now_ms)
    {
        std::map<std::uint64_t, Track> next;
        for (const auto& o : obs)
        {
            Track t;
            t.first_ms = now_ms;
            if (const auto it = tracks_.find(o.id); it != tracks_.end()) t = it->second;
            t.streak = localised(o) ? t.streak + 1 : 0;
            t.obs = o;
            next.insert_or_assign(o.id, std::move(t));
        }
        tracks_ = std::move(next);
    }

    /// Every residual the loop may ask about now (stable over two grid stamps, not parked), most cells first.
    [[nodiscard]] std::vector<ResidualObs> candidates() const
    {
        std::vector<ResidualObs> out;
        if (busy_) return out;
        for (const auto& [id, t] : tracks_)
            if (t.streak >= 2 and not parked_.contains(id)) out.push_back(t.obs);
        std::ranges::stable_sort(out, std::greater{}, &ResidualObs::n_cells);
        return out;
    }

    [[nodiscard]] std::optional<ResidualObs> candidate() const
    {
        if (busy_) return std::nullopt;
        const Track* best = nullptr;
        for (const auto& [id, t] : tracks_)
        {
            if (t.streak < 2 or parked_.contains(id)) continue;
            // most occupied cells first (a sofa before a speckle), oldest as the tie-break, then map order (by id)
            if (best == nullptr or t.obs.n_cells > best->obs.n_cells or
                (t.obs.n_cells == best->obs.n_cells and t.first_ms < best->first_ms)) best = &t;
        }
        if (best == nullptr) return std::nullopt;
        return best->obs;
    }

    void park(std::uint64_t id) { parked_.insert(id); }
    void set_busy(bool b) { busy_ = b; }

private:
    struct Track
    {
        std::int64_t first_ms = 0;
        int streak = 0;
        ResidualObs obs;
    };

    static bool localised(const ResidualObs& o)
    {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(o.pos_cov);
        const float var = std::max(es.eigenvalues().maxCoeff(), 0.0f);
        return std::sqrt(var) < 0.5f * std::min(o.w, o.d);
    }

    std::map<std::uint64_t, Track> tracks_;
    std::set<std::uint64_t> parked_;
    bool busy_ = false;
};

}   // namespace rc::chat
