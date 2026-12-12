// countable_data_solid.h — NI1 v3, ruling R16 (owner 12-12): the DATA-ONLY solid, published for the neighbours' RECURSION.
//
// What the agent publishes as the object's pose (the room→object RT edge, width_m / depth_m / height_m, the mesh) is the NI
// projection of its data-only belief (countable_interpenetration.h). The neighbours' recursions read the object four ways: the G3
// foreign density (CountableFitter::refresh_neighbours), the exclusion claims (explained_by_other, point by point in the fit), the
// existence / birth weight p_unclaimed (the same claims), and the rests_on support base (collect_support_candidates). Fed the
// PROJECTED solid, each of them carries NI back into a neighbour's data-only belief (review B-I1: G3 alone moved it 0.0018 σ; the
// binary explained_by_other risks a cross-agent ratchet). R16: the agent also publishes the data-only solid, node attribute
// `data_solid` (cortex dsr_attr_name.h), and those four read it; the NI projection keeps reading the published solid (R13); the
// consumers (controller, LTOM, viewer) keep reading the RT.
//
// Layout (room frame, the RT edge's parent room; the same conventions as the RT + extents, so a reader swaps one for the other):
//   { x, y, z, yaw, width_m, depth_m, height_m }
// x, y the footprint centre; z the body's ORIGIN as the RT carries it (the base: 0 floor-anchored, H − e hanging, b̄ resting); yaw
// about +z; width_m, depth_m the footprint extents; height_m the vertical extent above z (VerticalSpan::height). Pure, DSR-free:
// the readers and the tests share it.
#pragma once

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include "countable_model.h"            // CountableState
#include "countable_vertical_span.h"    // rc::countable::VerticalSpan
#include "../../common/ai_belief/foreign_box.h"   // rc::ai::beam::ForeignBox
#include "../../common/exclusion/claims.h"        // rc::exclusion::Claim

namespace rc
{
struct DataSolid
{
    float x = 0.0f, y = 0.0f, z = 0.0f, yaw = 0.0f, w = 0.0f, d = 0.0f, height = 0.0f;
};
inline constexpr std::size_t kDataSolidLen = 7;

// The attribute's value for a data-only state, with the instance's span (the same z / height_m the RT and height_m would carry).
inline std::vector<float> pack_data_solid(const CountableState& s, const rc::countable::VerticalSpan& span)
{
    return {s.cx, s.cy, span.z0(s.countable_height), s.yaw, s.w, s.h, span.height(s.countable_height)};
}

// The attribute read back: nullopt when malformed (wrong length, a non-finite field, a non-positive extent) — the reader then keeps
// the published solid, which is what an agent that does not publish the attribute (a legacy agent, NI off) leaves on the graph.
inline std::optional<DataSolid> parse_data_solid(std::span<const float> v)
{
    if (v.size() != kDataSolidLen) return std::nullopt;
    for (const float f : v)
        if (not std::isfinite(f)) return std::nullopt;
    const DataSolid s{v[0], v[1], v[2], v[3], v[4], v[5], v[6]};
    if (not (s.w > 0.0f and s.d > 0.0f and s.height > 0.0f)) return std::nullopt;
    return s;
}

// The neighbour as the RECURSION sees it (G3, the support base): its published ForeignBox (std, class, solid table, id unchanged)
// with the data-only pose and extents in place of the projected ones. No data solid ⇒ the published box, unchanged.
inline rc::ai::beam::ForeignBox recursion_view(rc::ai::beam::ForeignBox published, const std::optional<DataSolid>& ds)
{
    if (not ds) return published;
    published.c = {ds->x, ds->y};
    published.z0 = ds->z;
    published.yaw = ds->yaw;
    published.w = ds->w;
    published.h = ds->d;
    published.H = ds->height;
    return published;
}

// A claim (exclusion) as the recursion reads it: the data-only footprint and band [z, z + height_m]. No data solid ⇒ unchanged.
inline rc::exclusion::Claim recursion_claim(rc::exclusion::Claim c, const std::optional<DataSolid>& ds)
{
    if (not ds) return c;
    c.fp.cx = ds->x; c.fp.cy = ds->y; c.fp.w = ds->w; c.fp.h = ds->d; c.fp.yaw = ds->yaw;
    c.z0 = ds->z;
    c.z1 = ds->z + ds->height;
    return c;
}
}  // namespace rc
