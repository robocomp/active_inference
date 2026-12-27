#pragma once
// The residual clusters, built here from residual_concept's `residual` grid node (std + Eigen, no DSR / Qt).
//
// residual_concept stopped publishing one obstacle node per cluster; it publishes ONE grid node whose
// `grid_occupied_cells` is the occupied-and-unexplained cell list [x,y,z]xN in the ROOM frame (the node hangs from the
// room with an identity RT edge). This header turns that list into clusters (8-connected components of the cell
// lattice) and keeps their identity from one read to the next. ResidualReader (residual_facts.h) does the graph I/O.
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rc::chat::residual_grid
{

using CellKey = std::pair<int, int>;   // lattice indices (i, j)

struct Component
{
    Eigen::Vector2f centre = Eigen::Vector2f::Zero();   // cell mean, room frame
    float w = 0, d = 0, h = 0;                          // extents along the principal axes (major, minor) + one cell; h = max z
    float yaw = 0;                                      // direction of the major axis (rad, room frame)
    int n_cells = 0;
    Eigen::Matrix2f pos_cov = Eigen::Matrix2f::Zero();  // standard error of the centre
    std::vector<CellKey> keys;                          // sorted
    std::uint64_t id = 0;                               // set by Tracker
};

/// A component needs at least this many cells: a centre estimated from one sample has no scatter, hence no covariance of
/// its own (the model term cell^2/12 alone would claim a certainty the data cannot give). Two samples are the least that
/// make "the mean of N positions" a statistic with a standard error.
inline constexpr int kMinCells = 2;

/// Connected components (8-connectivity on the (i,j) lattice) of `cells` ([x,y,z] triplets, row-major in `xyz`).
/// (ox,oy) is the lattice origin (the grid's xmin,ymin) so a cell's index is the same on every read.
[[nodiscard]] inline std::vector<Component> cluster(const std::vector<float>& xyz, float cell, float ox = 0.f, float oy = 0.f)
{
    std::vector<Component> out;
    if (not (cell > 0.f)) return out;
    struct C { int i, j; float x, y, z; };
    std::vector<C> cs;
    cs.reserve(xyz.size() / 3);
    for (std::size_t k = 0; k + 2 < xyz.size(); k += 3)
        cs.push_back({static_cast<int>(std::lround((xyz[k] - ox) / cell - 0.5f)),
                      static_cast<int>(std::lround((xyz[k + 1] - oy) / cell - 0.5f)), xyz[k], xyz[k + 1], xyz[k + 2]});
    std::map<CellKey, std::size_t> at;
    for (std::size_t k = 0; k < cs.size(); ++k) at.emplace(CellKey{cs[k].i, cs[k].j}, k);
    std::vector<char> seen(cs.size(), 0);
    for (std::size_t s = 0; s < cs.size(); ++s)
    {
        if (seen[s]) continue;
        std::vector<std::size_t> comp{s};
        seen[s] = 1;
        for (std::size_t q = 0; q < comp.size(); ++q)
            for (int di = -1; di <= 1; ++di)
                for (int dj = -1; dj <= 1; ++dj)
                {
                    const auto it = at.find({cs[comp[q]].i + di, cs[comp[q]].j + dj});
                    if (it != at.end() and not seen[it->second]) { seen[it->second] = 1; comp.push_back(it->second); }
                }
        if (static_cast<int>(comp.size()) < kMinCells) continue;
        Component c;
        c.n_cells = static_cast<int>(comp.size());
        Eigen::Vector2f mu = Eigen::Vector2f::Zero();
        float zmax = cs[comp[0]].z;
        for (const auto k : comp) { mu += Eigen::Vector2f(cs[k].x, cs[k].y); zmax = std::max(zmax, cs[k].z); c.keys.push_back({cs[k].i, cs[k].j}); }
        mu /= static_cast<float>(c.n_cells);
        Eigen::Matrix2f S = Eigen::Matrix2f::Zero();
        for (const auto k : comp) { const Eigen::Vector2f e = Eigen::Vector2f(cs[k].x, cs[k].y) - mu; S += e * e.transpose(); }
        S /= static_cast<float>(c.n_cells);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(S);   // ascending eigenvalues: column 1 = major axis
        const Eigen::Vector2f major = es.eigenvectors().col(1), minor = es.eigenvectors().col(0);
        float lo1 = 1e30f, hi1 = -1e30f, lo2 = 1e30f, hi2 = -1e30f;
        for (const auto k : comp)
        {
            const Eigen::Vector2f e = Eigen::Vector2f(cs[k].x, cs[k].y) - mu;
            lo1 = std::min(lo1, e.dot(major)); hi1 = std::max(hi1, e.dot(major));
            lo2 = std::min(lo2, e.dot(minor)); hi2 = std::max(hi2, e.dot(minor));
        }
        c.centre = mu;
        c.w = hi1 - lo1 + cell;
        c.d = hi2 - lo2 + cell;
        c.h = zmax;
        c.yaw = std::atan2(major.y(), major.x());
        // Standard error of the centre: the mean of N cell positions has covariance S/N; each position is itself only known
        // to its cell (uniform over cell x cell: variance cell^2/12 per axis). Both are model terms, no cutoff.
        c.pos_cov = S / static_cast<float>(c.n_cells) + (cell * cell / 12.f) * Eigen::Matrix2f::Identity();
        std::ranges::sort(c.keys);
        out.push_back(std::move(c));
    }
    return out;
}

/// Does the oriented box of `c` (centre, yaw, w x d) contain the room-frame point (x,y)?
[[nodiscard]] inline bool contains(const Component& c, float x, float y)
{
    const Eigen::Vector2f e = Eigen::Vector2f(x, y) - c.centre;
    const float u = e.x() * std::cos(c.yaw) + e.y() * std::sin(c.yaw);
    const float v = -e.x() * std::sin(c.yaw) + e.y() * std::cos(c.yaw);
    return std::abs(u) <= 0.5f * c.w and std::abs(v) <= 0.5f * c.d;
}

/// "Residual gone" for the point (x,y): no current component contains it.
[[nodiscard]] inline bool gone(const std::vector<Component>& now, float x, float y)
{
    return std::ranges::none_of(now, [&](const Component& c) { return contains(c, x, y); });
}

/// Persistent ids: a component keeps the id of the previous component whose cells it overlaps most (one-to-one, greedy by
/// overlap); otherwise it gets a fresh id. Ids are never reused.
class Tracker
{
public:
    void assign(std::vector<Component>& now)
    {
        struct Pair { int overlap; std::size_t a; std::uint64_t id; };
        std::vector<Pair> pairs;
        for (std::size_t a = 0; a < now.size(); ++a)
            for (const auto& [id, keys] : prev_)
            {
                std::vector<CellKey> both;
                std::ranges::set_intersection(now[a].keys, keys, std::back_inserter(both));
                if (not both.empty()) pairs.push_back({static_cast<int>(both.size()), a, id});
            }
        std::ranges::sort(pairs, [](const Pair& p, const Pair& q) {
            if (p.overlap != q.overlap) return p.overlap > q.overlap;
            return std::pair(p.id, p.a) < std::pair(q.id, q.a); });
        std::set<std::uint64_t> used;
        std::vector<char> done(now.size(), 0);
        for (const auto& p : pairs)
            if (not done[p.a] and not used.contains(p.id)) { now[p.a].id = p.id; done[p.a] = 1; used.insert(p.id); }
        for (std::size_t a = 0; a < now.size(); ++a)
            if (not done[a]) now[a].id = ++last_id_;
        prev_.clear();
        for (const auto& c : now) prev_[c.id] = c.keys;
    }

private:
    std::map<std::uint64_t, std::vector<CellKey>> prev_;
    std::uint64_t last_id_ = 0;
};

}   // namespace rc::chat::residual_grid
