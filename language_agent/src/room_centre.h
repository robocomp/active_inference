#pragma once
/*
 * room_centre.h — the centre of a room, from its outline (the room node's delimiting_polygon_x/y, room frame,
 * metres), so "go to the centre of the room" becomes `go_to pose:ROOM(x, y)` (owner 2026-12-09). Pure, header-only.
 *
 * The centre is the AREA centroid, not the vertex mean: a box cover's outline carries extra vertices along its seams,
 * and the vertex mean drifts towards them. In a non-convex room (an L) the area centroid can fall outside the room,
 * where nobody can stand; then the centre moves along its own row (y = cy) to the middle of the nearest inside span.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <ranges>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "place_words.h"   // P2

namespace rc::chat
{
struct RoomCentre
{
    float x = 0.f, y = 0.f;            ///< room frame, metres
    float size_x = 0.f, size_y = 0.f;  ///< the outline's extent along the room's x and y axes
};

/// Even-odd rule; a point on an edge may go either way.
[[nodiscard]] inline bool point_in_polygon(P2 p, std::span<const P2> poly)
{
    bool in = false;
    for (std::size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
    {
        const P2 a = poly[i], b = poly[j];
        if ((a.y > p.y) != (b.y > p.y) and p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = not in;
    }
    return in;
}

[[nodiscard]] inline std::optional<RoomCentre> room_centre(std::span<const P2> poly)
{
    if (poly.size() < 3) return std::nullopt;
    double a2 = 0.0, cx = 0.0, cy = 0.0;   // twice the signed area, and the centroid sums
    for (std::size_t i = 0; i < poly.size(); ++i)
    {
        const P2 p = poly[i], q = poly[(i + 1) % poly.size()];
        const double cr = double(p.x) * q.y - double(q.x) * p.y;
        a2 += cr;
        cx += (double(p.x) + q.x) * cr;
        cy += (double(p.y) + q.y) * cr;
    }
    // An outline with no area (collinear points) has no centre. 1e-9 m² is "exactly zero" up to rounding, not a tuning.
    if (std::abs(a2) < 1e-9) return std::nullopt;
    RoomCentre c{.x = float(cx / (3.0 * a2)), .y = float(cy / (3.0 * a2))};

    const auto [mnx, mxx] = std::ranges::minmax(poly | std::views::transform(&P2::x));
    const auto [mny, mxy] = std::ranges::minmax(poly | std::views::transform(&P2::y));
    c.size_x = mxx - mnx;
    c.size_y = mxy - mny;

    if (not point_in_polygon({c.x, c.y}, poly))
    {
        // The row y = c.y crosses the outline at an even number of xs; consecutive pairs are the inside spans.
        std::vector<float> xs;
        for (std::size_t i = 0; i < poly.size(); ++i)
        {
            const P2 a = poly[i], b = poly[(i + 1) % poly.size()];
            if ((a.y > c.y) != (b.y > c.y)) xs.push_back(a.x + (c.y - a.y) * (b.x - a.x) / (b.y - a.y));
        }
        std::ranges::sort(xs);
        float best = std::numeric_limits<float>::infinity(), mid = c.x;
        for (std::size_t i = 0; i + 1 < xs.size(); i += 2)
        {
            const float d = c.x < xs[i] ? xs[i] - c.x : c.x - xs[i + 1];   // distance from c.x to the span
            if (d < best) { best = d; mid = 0.5f * (xs[i] + xs[i + 1]); }
        }
        c.x = mid;
    }
    return c;
}

/// The STATE line: a pose the planner copies into `go_to pose:...` as it stands.
[[nodiscard]] inline std::string room_centre_line(const std::string& room, const RoomCentre& c)
{
    return std::format("centre of {}: pose:{}({:.2f}, {:.2f}), the room is about {:.1f} x {:.1f} m", room, room, c.x, c.y,
                       c.size_x, c.size_y);
}
}   // namespace rc::chat
