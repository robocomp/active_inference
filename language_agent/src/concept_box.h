#pragma once
// The box of the unexplained OBJECT, for the question's drawing, the crop and the words "in front of me". The residual cluster is only the
// part of it no model explains (live 12-29: a plant in a corner left two cells, the wall model took the rest), so when a mask of the
// detector covers the cluster the box is taken from the mask's points. The cluster itself stays what the loop follows. Pure (std + Eigen).
#include "concept_names.h"
#include "residual_grid.h"

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <vector>

namespace rc::chat
{
/// The box round the mask's points, on a plan lattice of side `cell` with origin (ox, oy). A mask's rim also hits what lies behind the object;
/// those points are left out by connection, not by a distance: only the cells joined to `own` count (none given: the piece with most points).
/// The heights are those of the points, so a thing that hangs on a wall gets a box that hangs. nullopt: nothing of the mask is joined to `own`.
[[nodiscard]] inline std::optional<ResidualObs> mask_box(std::span<const Eigen::Vector3f> points, float cell, float ox = 0.f, float oy = 0.f,
                                                         const std::set<residual_grid::CellKey>& own = {})
{
    using residual_grid::CellKey;
    if (not (cell > 0.f)) return std::nullopt;
    struct Seen { float lo, hi; int n; };
    std::map<CellKey, Seen> seen;
    for (const auto& p : points)
    {
        if (not p.allFinite()) continue;
        const CellKey k{static_cast<int>(std::floor((p.x() - ox) / cell)), static_cast<int>(std::floor((p.y() - oy) / cell))};
        const auto [it, fresh] = seen.try_emplace(k, Seen{p.z(), p.z(), 1});
        if (not fresh) { it->second.lo = std::min(it->second.lo, p.z()); it->second.hi = std::max(it->second.hi, p.z()); ++it->second.n; }
    }
    std::set<CellKey> left = own;
    for (const auto& kv : seen) left.insert(kv.first);
    std::vector<CellKey> mine;
    int most = 0;
    while (not left.empty())   // the 8-connected pieces
    {
        std::vector<CellKey> piece{*left.begin()};
        left.erase(left.begin());
        int n = 0;
        bool joined = own.empty();
        for (std::size_t q = 0; q < piece.size(); ++q)
        {
            const auto [i, j] = piece[q];
            if (const auto it = seen.find({i, j}); it != seen.end()) n += it->second.n;
            joined = joined or own.contains({i, j});
            for (int di = -1; di <= 1; ++di)
                for (int dj = -1; dj <= 1; ++dj)
                    if (const auto it = left.find({i + di, j + dj}); it != left.end()) { piece.push_back(*it); left.erase(it); }
        }
        if (joined and n > most) { most = n; mine = std::move(piece); }
    }
    if (mine.empty()) return std::nullopt;

    const auto centre = [&](const CellKey& k) { return Eigen::Vector2f(ox + (static_cast<float>(k.first) + 0.5f) * cell, oy + (static_cast<float>(k.second) + 0.5f) * cell); };
    Eigen::Vector2f mu = Eigen::Vector2f::Zero();
    for (const auto& k : mine) mu += centre(k);
    mu /= static_cast<float>(mine.size());
    Eigen::Matrix2f S = Eigen::Matrix2f::Zero();
    for (const auto& k : mine) S += (centre(k) - mu) * (centre(k) - mu).transpose();
    const Eigen::Vector2f u = Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f>(S).eigenvectors().col(1), v(-u.y(), u.x());   // u: the long side
    constexpr float inf = std::numeric_limits<float>::infinity();
    float u0 = inf, u1 = -inf, v0 = inf, v1 = -inf, z0 = inf, z1 = -inf;
    for (const auto& k : mine)
    {
        const Eigen::Vector2f p = centre(k);
        u0 = std::min(u0, p.dot(u)); u1 = std::max(u1, p.dot(u));
        v0 = std::min(v0, p.dot(v)); v1 = std::max(v1, p.dot(v));
        if (const auto b = seen.find(k); b != seen.end()) { z0 = std::min(z0, b->second.lo); z1 = std::max(z1, b->second.hi); }
    }
    const Eigen::Vector2f c = 0.5f * (u0 + u1) * u + 0.5f * (v0 + v1) * v;
    ResidualObs out;
    out.x = c.x(); out.y = c.y(); out.yaw = std::atan2(u.y(), u.x());
    out.w = u1 - u0 + cell; out.d = v1 - v0 + cell;
    out.z = 0.5f * (z0 + z1); out.h = z1 - z0;
    return out;
}

/// The cluster `o` with the box of the mask called `label` that has most evidence inside it. nullopt: no such mask touches the cluster.
/// `cells`: the cluster's own ([x,y,z], centres of cells of side `cell`); they give the lattice, and the mask counts where it joins them.
[[nodiscard]] inline std::optional<ResidualObs> object_box(const ResidualObs& o, const std::vector<std::array<float, 3>>& cells, float cell,
                                                           std::span<const LabelledPoints> masks, std::string_view label)
{
    if (cells.empty() or not (cell > 0.f)) return std::nullopt;
    const LabelledPoints* best = nullptr;
    double most = 0.0;
    for (const auto& m : masks)
    {
        if (concept_view::normalize_label(m.label) != label) continue;
        LabelVotes v;
        v.add(o, std::span(&m, 1));
        const double n = v.all().empty() ? 0.0 : v.all().begin()->second;
        if (n > most) { most = n; best = &m; }
    }
    if (best == nullptr) return std::nullopt;
    const float ox = cells.front()[0] - 0.5f * cell, oy = cells.front()[1] - 0.5f * cell;
    std::set<residual_grid::CellKey> own;
    for (const auto& c : cells) own.insert({static_cast<int>(std::floor((c[0] - ox) / cell)), static_cast<int>(std::floor((c[1] - oy) / cell))});
    auto b = mask_box(best->points, cell, ox, oy, own);
    if (not b.has_value()) return std::nullopt;
    b->id = o.id; b->name = o.name; b->room_id = o.room_id; b->room_name = o.room_name;
    b->n_cells = o.n_cells; b->pos_cov = o.pos_cov; b->stamp_ms = o.stamp_ms;
    return b;
}

/// The thing the developer names and the detector sees, whether or not anything there is unexplained: the mask of that name with most evidence.
/// A mirror 3 cm deep is explained by its wall, so no cluster will ever bring it up.
[[nodiscard]] inline std::optional<ResidualObs> seen_box(std::span<const LabelledPoints> masks, std::string_view label, float cell)
{
    const LabelledPoints* best = nullptr;
    const auto weight = [](const LabelledPoints& m) { return double(m.confidence) * static_cast<double>(m.points.size()); };
    for (const auto& m : masks)
        if (concept_view::normalize_label(m.label) == label and (best == nullptr or weight(m) > weight(*best))) best = &m;
    return best == nullptr ? std::nullopt : mask_box(best->points, cell);
}
}   // namespace rc::chat
