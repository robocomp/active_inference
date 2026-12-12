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
#include "../../common/exclusion/data_solid.h"    // rc::exclusion::DataSolid, parse_data_solid, recursion_claim

namespace rc
{
// DataSolid, kDataSolidLen, parse_data_solid, recursion_claim: common/exclusion/data_solid.h (final review v3.1 I3: the claims of
// EVERY agent read the data solid, in rc::exclusion::foreign_claims). Named here for the countable readers.
using rc::exclusion::DataSolid;
using rc::exclusion::kDataSolidLen;
using rc::exclusion::parse_data_solid;
using rc::exclusion::recursion_claim;

// The attribute's value for a data-only state, with the instance's span (the same z / height_m the RT and height_m would carry).
inline std::vector<float> pack_data_solid(const CountableState& s, const rc::countable::VerticalSpan& span)
{
    return {s.cx, s.cy, span.z0(s.countable_height), s.yaw, s.w, s.h, span.height(s.countable_height)};
}

// M4 (final review v3.1): an instance (re)created over its OWN node — an agent restart, a re-ensure — seeds from the data-only
// solid it published, not from its RT: the RT carries the NI projection, and seeding the data-only belief there would feed the
// projection back into the recursion it was kept out of (R12, R16). Every span reads H back the same way: the node's origin z is
// the body's base and height_m its extent above it, so H = z + height (floor: z = 0; hanging: z = H − e; resting: z = b̄). A
// resting body's base mean is that z. No data solid ⇒ unchanged (the RT seed stands).
inline void seed_from_data_solid(CountableState& s, float& rests_base_mean, bool rests_on, const std::optional<DataSolid>& ds)
{
    if (not ds) return;
    s.cx = ds->x;
    s.cy = ds->y;
    s.yaw = ds->yaw;
    s.w = ds->w;
    s.h = ds->d;
    s.countable_height = ds->z + ds->height;
    if (rests_on) rests_base_mean = ds->z;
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

}  // namespace rc
