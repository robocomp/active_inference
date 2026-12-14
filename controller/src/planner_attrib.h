// planner_attrib.h — WHO MARKED THIS CELL? Per-source attribution of the planner's hard occupancy.
//
// The policy's free test reads one number per point (GridPlanner::distance_at > the inscribed radius), and the planner's
// occupancy is one byte per cell: once rasterised, a wall, an object box, a residual cell and a live return are the same 1.
// tourDVw_p2 leg 2 (2026-12-14) failed on a one-cell-thick row of occupied cells at y = 1.308 m that no log could name —
// the dump said "free 0, dist 0.18" and nothing about which layer drew it. This header answers that question from the SAME
// inputs and the SAME rules as rc::standpoint::rasterise (common/standpoint/standpoint_oracle.h), so an attribution can be
// checked against the raster it explains: every hard cell has at least one source, and every source names a hard cell.
// Pure (Eigen/STL), no Qt, no graph.
#pragma once

#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "../../common/standpoint/standpoint_oracle.h"

namespace rc::attrib
{
// Everything GridPlanner::set_world rasterises, with a name per polygon / object. The session fills it from the very
// containers it passes to set_world, so the snapshot cannot describe a different world from the one the planner holds.
struct PlannerInputs
{
    std::vector<Eigen::Vector2f> room;
    std::vector<std::vector<Eigen::Vector2f>> passages;
    std::vector<std::vector<Eigen::Vector2f>> polygons;   // hard obstacle polygons (set_world `obstacles`)
    std::vector<std::string> polygon_labels;              // one per polygon ("object:<node>", "temp:o_3", "passed_leaf", ...)
    rc::OccupiedCells cells;                              // residual's cells, priced / live-hard exactly as set_world got them
    std::vector<rc::ObjectObstacle> objects;              // OX1 objects (hard when risk_nats is +inf)
    std::vector<std::string> object_labels;               // one per object
    bool room_mask_usable = true;                         // GridPlanner's degraded mode: false = the room mask was discarded
};

// The lattice the raster lives on (GridPlanner: xmin_ / ymin_ / cell_ — the lower-left corner of cell (0, 0)).
struct Lattice
{
    float xmin = 0.f, ymin = 0.f, cell = 0.05f;
    [[nodiscard]] Eigen::Vector2f centre(int ix, int iy) const
    { return {xmin + (static_cast<float>(ix) + 0.5f) * cell, ymin + (static_cast<float>(iy) + 0.5f) * cell}; }
    void to_cell(const Eigen::Vector2f &p, int &ix, int &iy) const
    {
        ix = static_cast<int>(std::floor((p.x() - xmin) / cell));
        iy = static_cast<int>(std::floor((p.y() - ymin) / cell));
    }
};

inline std::string label_or(const std::vector<std::string> &labels, std::size_t k, const char *kind)
{ return k < labels.size() and not labels[k].empty() ? labels[k] : std::string(kind) + "#" + std::to_string(k); }

// Every source that marks cell (ix, iy) HARD, by rasterise()'s own rules, in its order:
//   "room_mask"                — the cell centre is outside the room polygon and every passage (and the mask is in use)
//   <polygon label>            — the centre is inside a hard obstacle polygon
//   <object label>             — the centre is inside an object of certain/unstated existence (risk_nats = +inf)
//   "residual_hard@(x,y)"      — a residual cell with no belief / +inf risk whose square touches the cell (rounding outward)
//   "residual_live@(x,y)"      — a residual cell hard ONLY from a live return this cycle (live_hard), same square rule
//   "live_hit:<object label>"  — a live body-band return inside an uncertain object's footprint lands in the cell
// Empty = the raster leaves the cell free. A soft residual cell or an uncertain object's footprint never appears: they price
// the cell, they do not occupy it.
inline std::vector<std::string> hard_sources(const PlannerInputs &in, const Lattice &L, int ix, int iy)
{
    std::vector<std::string> out;
    if (in.room.size() < 3) return out;
    const Eigen::Vector2f c = L.centre(ix, iy);
    if (in.room_mask_usable and not rc::standpoint::inside_room_or_passage(in.room, in.passages, c)) out.emplace_back("room_mask");
    for (std::size_t k = 0; k < in.polygons.size(); ++k)
        if (in.polygons[k].size() >= 3 and rc::standpoint::detail::point_in_polygon(in.polygons[k], c))
            out.push_back(label_or(in.polygon_labels, k, "polygon"));
    for (std::size_t k = 0; k < in.objects.size(); ++k)
        if (not std::isfinite(in.objects[k].risk_nats) and in.objects[k].polygon.size() >= 3
            and rc::standpoint::detail::point_in_polygon(in.objects[k].polygon, c))
            out.push_back(label_or(in.object_labels, k, "object"));
    const auto &cs = in.cells;
    if (cs.cell_size_m > 0.f)
    {
        const float hh = 0.5f * cs.cell_size_m;
        const bool priced = cs.risk_nats.size() == cs.centres.size();
        const bool flagged = cs.live_hard.size() == cs.centres.size();
        for (std::size_t k = 0; k < cs.centres.size(); ++k)
        {
            const bool soft = priced and std::isfinite(cs.risk_nats[k]);
            const bool live = flagged and cs.live_hard[k] and not soft;
            if (soft and not live) continue;
            int x0, y0, x1, y1;
            L.to_cell(cs.centres[k] - Eigen::Vector2f::Constant(hh), x0, y0);
            L.to_cell(cs.centres[k] + Eigen::Vector2f::Constant(hh), x1, y1);
            if (ix < x0 or ix > x1 or iy < y0 or iy > y1) continue;
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s@(%.2f,%.2f)", live ? "residual_live" : "residual_hard", cs.centres[k].x(), cs.centres[k].y());
            out.emplace_back(buf);
        }
    }
    for (std::size_t k = 0; k < in.objects.size(); ++k)
    {
        if (not std::isfinite(in.objects[k].risk_nats)) continue;
        for (const auto &q : in.objects[k].live_hits)
        {
            int qx, qy;
            L.to_cell(q, qx, qy);
            if (qx == ix and qy == iy) { out.push_back("live_hit:" + label_or(in.object_labels, k, "object")); break; }
        }
    }
    return out;
}
}  // namespace rc::attrib
