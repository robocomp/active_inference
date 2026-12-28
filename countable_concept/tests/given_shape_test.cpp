// given_shape_test — owner rule 2026-12-28: the shape an object is given out with (graph, viewer, controller) changes only while the
// robot stands still. The estimator keeps learning the size on the move; its place and heading are given out as they come.
// Run: ./given_shape_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include "countable_given_shape.h"
#include "countable_motion.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool near(float a, float b) { return std::abs(a - b) < 1e-6f; }

using rc::CountableState;
using rc::GivenShape;
using rc::countable::VerticalSpan;

static CountableState st(float cx, float cy, float w, float h, float H, float yaw)
{
    CountableState s; s.cx = cx; s.cy = cy; s.w = w; s.h = h; s.countable_height = H; s.yaw = yaw;
    s.leg_length = std::max(0.05f, H - rc::CountableModel::TOP_THICKNESS);
    return s;
}

int main()
{
    const VerticalSpan floor{};
    {   // the first shape given out is the first estimate, also on the move, and it then stays until the first stop
        GivenShape g;
        auto p = rc::give_out(st(1, 2, 0.8f, 0.5f, 0.9f, 0.1f), floor, 0, true, g);
        CHECK(p.w == 0.8f and p.h == 0.5f and p.countable_height == 0.9f);
        p = rc::give_out(st(1.2f, 2.1f, 1.4f, 0.2f, 0.6f, 0.3f), floor, 0, true, g);
        CHECK(p.w == 0.8f and p.h == 0.5f and p.countable_height == 0.9f);
        CHECK(p.cx == 1.2f and p.cy == 2.1f and p.yaw == 0.3f);              // place and heading follow the estimate
        CHECK(near(p.leg_length, 0.9f - rc::CountableModel::TOP_THICKNESS));  // derived from the height that is given out
        p = rc::give_out(st(1.2f, 2.1f, 1.4f, 0.2f, 0.6f, 0.3f), floor, 0, false, g);   // the stop
        CHECK(p.w == 1.4f and p.h == 0.2f and p.countable_height == 0.6f);
        p = rc::give_out(st(1.2f, 2.1f, 1.5f, 0.3f, 0.7f, 0.3f), floor, 0, false, g);   // still at rest: it may improve
        CHECK(p.w == 1.5f and p.h == 0.3f and p.countable_height == 0.7f);
        p = rc::give_out(st(1.2f, 2.1f, 0.1f, 0.1f, 0.1f, 0.3f), floor, 0, true, g);
        CHECK(p.w == 1.5f and p.h == 0.3f and p.countable_height == 0.7f);
    }
    {   // the estimator renames the sides (a quarter turn: w <-> depth, yaw + 90 deg) while driving: the body in the room does not turn
        GivenShape g;
        rc::give_out(st(0, 0, 2.0f, 1.0f, 0.8f, 0.2f), floor, 4, false, g);
        const float q = 0.5f * std::numbers::pi_v<float>;
        auto p = rc::give_out(st(0, 0, 1.1f, 2.3f, 0.8f, 0.2f + q), floor, 5, true, g);
        CHECK(p.w == 1.0f and p.h == 2.0f and near(p.yaw, 0.2f + q));
        p = rc::give_out(st(0, 0, 1.1f, 2.3f, 0.8f, 0.2f + q), floor, 5, true, g);        // once, not every cycle
        CHECK(p.w == 1.0f and p.h == 2.0f);
        p = rc::give_out(st(0, 0, 1.1f, 2.3f, 0.8f, 0.2f - q), floor, 3, true, g);        // a half turn further
        CHECK(p.w == 1.0f and p.h == 2.0f);
        p = rc::give_out(st(0, 0, 2.3f, 1.1f, 0.8f, 0.2f), floor, 4, true, g);            // and back
        CHECK(p.w == 2.0f and p.h == 1.0f);
    }
    {   // the shape is the body's own height: a body resting on a support goes up with it, a hanging one goes up with its top
        VerticalSpan r; r.rests = true; r.base_m = 0.70f;
        GivenShape g;
        rc::give_out(st(0, 0, 0.5f, 0.2f, 1.10f, 0), r, 0, false, g);
        r.base_m = 0.75f;
        auto p = rc::give_out(st(0, 0, 0.6f, 0.3f, 1.40f, 0), r, 0, true, g);
        CHECK(near(p.countable_height, 1.15f) and near(r.height(p.countable_height), 0.40f) and p.w == 0.5f);
        VerticalSpan hg; hg.extent_m = 0.6f;
        GivenShape gh;
        rc::give_out(st(0, 0, 0.5f, 0.1f, 1.80f, 0), hg, 0, false, gh);
        p = rc::give_out(st(0, 0, 0.7f, 0.1f, 1.90f, 0), hg, 0, true, gh);
        CHECK(p.countable_height == 1.90f and p.w == 0.5f and near(hg.height(p.countable_height), 0.6f));
    }
    {   // a hanging object that learns its own height: the height given out is kept too, and its variance is about the height given out
        VerticalSpan m; m.extent_m = 0.80f; m.extent_var = 0.0016f;
        GivenShape g;
        rc::give_out(st(0, 0, 0.5f, 0.1f, 1.80f, 0), m, 0, false, g);
        auto o = rc::given_span(m, g);
        CHECK(o.extent_m == 0.80f and o.extent_var == 0.0016f);
        m.extent_m = 0.83f;                                                  // learned on the move
        const auto p = rc::give_out(st(0, 0, 0.5f, 0.1f, 1.85f, 0), m, 0, true, g);
        o = rc::given_span(m, g);
        CHECK(p.countable_height == 1.85f and o.extent_m == 0.80f and near(o.extent_var, 0.0025f));
        rc::give_out(st(0, 0, 0.5f, 0.1f, 1.85f, 0), m, 0, false, g);        // the stop
        CHECK(rc::given_span(m, g).extent_m == 0.83f and rc::given_span(m, g).extent_var == 0.0016f);
        VerticalSpan hood; hood.extent_m = 0.5f;                             // the class constant: nothing changes
        GivenShape gh;
        rc::give_out(st(0, 0, 0.5f, 0.1f, 1.80f, 0), hood, 0, false, gh);
        CHECK(rc::given_span(hood, gh).extent_m == 0.5f and rc::given_span(hood, gh).extent_var == 0.0f);
        CHECK(rc::given_span(floor, g).extent_m == floor.extent_m and rc::given_span(floor, g).extent_var == 0.0f);
    }
    {   // the uncertainty given out is about the size given out: it includes how far the estimate has moved from it since
        const auto sd = rc::given_size_std({0.03f, 0.04f, 0.05f}, st(0, 0, 1.04f, 0.50f, 0.80f, 0), st(0, 0, 1.00f, 0.53f, 0.80f, 0), floor);
        CHECK(near(sd[0], 0.05f) and near(sd[1], 0.05f) and near(sd[2], 0.05f));
        const auto same = rc::given_size_std({0.03f, 0.04f, 0.05f}, st(0, 0, 1, 1, 1, 0), st(5, 5, 1, 1, 1, 2), floor);
        CHECK(same[0] == 0.03f and same[1] == 0.04f and same[2] == 0.05f);
    }
    {   // at rest
        using rc::motion_cm::at_rest;
        CHECK(at_rest(0.0f, 0.0f) and at_rest(0.0036f, 0.0023f));   // the jitter of a parked robot (ncVanity1, 90 %)
        CHECK(not at_rest(0.05f, 0.0f) and not at_rest(0.0f, 0.05f) and not at_rest(0.0f, -0.2f));
        CHECK(not at_rest(std::numeric_limits<float>::quiet_NaN(), 0.0f) and not at_rest(0.0f, std::numeric_limits<float>::infinity()));
    }
    std::printf(bad ? "FAILED (%d)\n" : "given_shape_test: all passed\n", bad);
    return bad ? 1 : 0;
}
