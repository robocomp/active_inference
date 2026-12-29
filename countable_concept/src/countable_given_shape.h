// countable_given_shape.h — the shape an object is GIVEN OUT with (graph, viewer, controller) changes only while the robot stands still.
//
// Owner's rule, 2026-12-28 ("completely FORBIDDEN": an object seen changing its shape while the robot turned), realised as "the shape
// changing only at standstill". The estimator is not touched: 79 % of the updates of tour A1 are made on the move, and holding the size
// inside it left newborns without a size and made their places wander. What the robot shows and acts on is the estimate's place and
// heading as they come, with the body's own width, depth and height as they were at the last cycle at rest. Until the first stop the
// shape is the first one given out: over A1's 41 objects met on the move it is nearer to the size at the first stop than the class's
// typical size (worst axis, median / 90 %: 0.10 / 0.33 m against 0.13 / 0.56 m).
//
// The height is the BODY's (VerticalSpan::height): a resting body goes up with its support and a hanging one with its top; those are
// places, not shapes. The size's uncertainty is given out about the size given out, so it carries the distance to the estimate.
// Pure and DSR-free so the tests run the agent's rule.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "countable_model.h"
#include "countable_vertical_span.h"

namespace rc
{

struct GivenShape
{
    bool  set = false;                               // nothing given out yet
    float w = 0.0f, depth = 0.0f, height = 0.0f;     // the body's own extents, named as the estimator named its sides at `turns`
    int   turns = 0;                                 // CountableBelief::quarter_turns() then
};

// The state to give out for the estimate `s`. `quarter_turns`: how often the estimator has renamed the sides (w <-> depth with a quarter
// turn of the yaw); an odd number since the shape was kept swaps the kept names too, so that the body in the room does not turn.
inline CountableState give_out(CountableState s, countable::VerticalSpan span, int quarter_turns, bool moving, GivenShape& g)
{
    if (not moving or not g.set)
    {
        g = {true, s.w, s.h, span.height(s.countable_height), quarter_turns};
        return s;
    }
    if ((quarter_turns - g.turns) % 2 != 0) std::swap(g.w, g.depth);
    g.turns = quarter_turns;
    s.w = g.w;
    s.h = g.depth;
    if (not span.hangs()) s.countable_height = span.z0(s.countable_height) + g.height;
    s.leg_length = std::max(0.05f, s.countable_height - CountableModel::TOP_THICKNESS);   // derived as the write-back derives it
    return s;
}

// The span the shape is given out with: a hanging object's own height, when it is learned (countable_own_height.h), is kept like the other
// two extents, and its variance is about the height given out. Every other span comes back as it is.
inline countable::VerticalSpan given_span(countable::VerticalSpan span, const GivenShape& g)
{
    if (not span.hangs() or not g.set) return span;
    const float d = span.extent_m - g.height;
    span.extent_var += d * d;
    span.extent_m = g.height;
    return span;
}

// size_std_m about the extents given out: E[(x − given)²] = σ² + (estimate − given)². Order {width, depth, height}.
inline std::vector<float> given_size_std(std::vector<float> sd, const CountableState& estimate, const CountableState& given,
                                         countable::VerticalSpan span)
{
    const float d[3] = {estimate.w - given.w, estimate.h - given.h,
                        span.height(estimate.countable_height) - span.height(given.countable_height)};
    for (std::size_t i = 0; i < sd.size() and i < 3; ++i)
        if (d[i] != 0.0f) sd[i] = std::hypot(sd[i], d[i]);
    return sd;
}

}  // namespace rc
