// test_planner_attrib.cpp — rc::attrib::hard_sources (src/planner_attrib.h) against the raster it explains
// (rc::standpoint::rasterise, common/standpoint/standpoint_oracle.h). Header-only, no Qt/DSR. Build + run (from controller/):
//   g++ -std=c++23 -O2 -Wall -Wextra -I/usr/include/eigen3 -Isrc tests/test_planner_attrib.cpp -o <out> && <out>
//
// What is checked:
//  1. EXACTNESS against the raster: on a world holding every layer GridPlanner::set_world composes (room mask, a passage,
//     a hard polygon, a hard object, a soft object with a live hit, hard / soft / live-hard residual cells), every cell the
//     raster marks hard has >= 1 source, and every cell it leaves free has none. An attribution that can disagree with the
//     raster would name the wrong culprit exactly when it is needed.
//  2. The tourDVw_p2 signature: a 1.0 x 0.05 m box (a door's footprint) on y = 1.31 draws a ONE-cell-thick occupied row at
//     the cell centres y = 1.308 (the lattice of the dump, origin -2.567 m), and the row is attributed to that box by name.
#include <algorithm>
#include <clocale>
#include <cstdio>
#include <string>
#include "../src/planner_attrib.h"

static int fails = 0, checks = 0;
static void check(bool c, const char *what) { ++checks; if (not c) { ++fails; std::printf("  FAIL: %s\n", what); } }

static std::vector<Eigen::Vector2f> box(Eigen::Vector2f c, float w, float d)
{ return {{c.x() - w / 2, c.y() - d / 2}, {c.x() + w / 2, c.y() - d / 2}, {c.x() + w / 2, c.y() + d / 2}, {c.x() - w / 2, c.y() + d / 2}}; }

int main()
{
    std::setlocale(LC_ALL, "");
    rc::attrib::PlannerInputs in;
    in.room = {{-3.5f, 0.f}, {3.f, 0.f}, {3.f, 4.2f}, {-3.5f, 4.2f}};
    in.passages = {box({3.2f, 1.4f}, 0.6f, 1.0f)};
    in.polygons = {box({-0.93f, 1.31f}, 1.0f, 0.05f), box({1.5f, 3.0f}, 0.4f, 0.4f)};
    in.polygon_labels = {"object:door_x", "temp:o_1"};
    rc::ObjectObstacle hard_obj{.polygon = box({-2.f, 3.f}, 0.5f, 0.5f), .risk_nats = std::numeric_limits<float>::infinity(), .live_hits = {}, .pos_cov = Eigen::Matrix2f::Zero()};
    rc::ObjectObstacle soft_obj{.polygon = box({0.5f, 2.5f}, 0.6f, 0.6f), .risk_nats = 0.5f, .live_hits = {{0.52f, 2.48f}}, .pos_cov = Eigen::Matrix2f::Zero()};
    in.objects = {hard_obj, soft_obj};
    in.object_labels = {"object:chair_1", "object:bed_2"};
    in.cells.cell_size_m = 0.05f;
    in.cells.centres = {{2.f, 1.f}, {2.2f, 1.f}, {2.4f, 1.f}};
    in.cells.risk_nats = {std::numeric_limits<float>::infinity(), 0.7f, std::numeric_limits<float>::infinity()};
    in.cells.live_hard = {0, 0, 1};

    const float cell = 0.05f, pad = 0.4f;
    const auto r = rc::standpoint::rasterise(in.room, in.passages, in.polygons, in.cells, cell, pad, in.objects);
    in.room_mask_usable = r.room_mask_usable;
    const rc::attrib::Lattice L{r.xmin, r.ymin, r.cell};

    // 1. exactness
    long hard = 0, unexplained = 0, phantom = 0;
    for (int iy = 0; iy < r.h; ++iy)
        for (int ix = 0; ix < r.w; ++ix)
        {
            const bool occ = r.occ[static_cast<std::size_t>(iy * r.w + ix)] != 0;
            const auto s = rc::attrib::hard_sources(in, L, ix, iy);
            hard += occ;
            if (occ and s.empty()) ++unexplained;
            if (not occ and not s.empty()) ++phantom;
        }
    std::printf("  raster %dx%d: %ld hard cells, %ld unexplained, %ld attributed-but-free\n", r.w, r.h, hard, unexplained, phantom);
    check(hard > 0 and unexplained == 0, "every hard cell has a source");
    check(phantom == 0, "no source is named for a free cell");

    const auto has = [&](const Eigen::Vector2f &p, const std::string &prefix)
    {
        int ix, iy;
        L.to_cell(p, ix, iy);
        const auto s = rc::attrib::hard_sources(in, L, ix, iy);
        return std::ranges::any_of(s, [&](const std::string &x) { return x.starts_with(prefix); });
    };
    check(has({-3.7f, 2.f}, "room_mask"), "outside the room -> room_mask");
    check(not has({3.2f, 1.4f}, "room_mask"), "inside a passage is not room_mask");
    check(has({1.5f, 3.f}, "temp:o_1"), "a temp polygon is named");
    check(has({-2.f, 3.f}, "object:chair_1"), "a hard object is named");
    check(not has({0.4f, 2.4f}, "object:bed_2"), "an uncertain object's footprint is priced, not hard");
    check(has({0.52f, 2.48f}, "live_hit:object:bed_2"), "a live hit inside an uncertain object is named");
    check(has({2.f, 1.f}, "residual_hard"), "a no-belief residual cell is named");
    check(not has({2.2f, 1.f}, "residual"), "a soft residual cell occupies nothing");
    check(has({2.4f, 1.f}, "residual_live"), "a live-hard residual cell is named as live");

    // 2. the tourDVw_p2 row, on the dump's own lattice (grid origin -4.04954 -2.56707, cell 0.05)
    {
        const rc::attrib::Lattice D{-4.04954f, -2.56707f, 0.05f};
        rc::attrib::PlannerInputs w;
        w.room = in.room;
        w.polygons = {box({-0.93f, 1.31f}, 1.0f, 0.05f)};
        w.polygon_labels = {"object:door_x"};
        int rows_hit = 0, cols = 0;
        for (int iy = 70; iy < 85; ++iy)
        {
            int n = 0;
            for (int ix = 40; ix < 90; ++ix)
                if (const auto s = rc::attrib::hard_sources(w, D, ix, iy); not s.empty() and s.front() == "object:door_x") ++n;
            if (n > 0) { ++rows_hit; cols = n; std::printf("  dump lattice: row iy=%d (centre y %.3f) has %d cells of object:door_x\n",
                                                           iy, D.centre(0, iy).y(), n); }
        }
        check(rows_hit == 1 and cols >= 19, "a 1.0 x 0.05 m box is a one-cell-thick row of ~20 cells, attributed by name");
    }

    std::printf("test_planner_attrib: %d checks, %d failures\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
