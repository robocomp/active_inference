/*
 * z_span_test.cpp — the vertical-span rule, tested ON THE HEADER'S OWN rc::manifest::Geometry::z_span().
 *
 * Built and run by countable_concept/tests/CMakeLists.txt (ctest z_span_test), against concept_manifest.h with the test
 * genericworker.h stub (countable_concept/tests/manifest_stub) and the real ConfigLoader.cpp, as manifest_load_test is.
 *
 * ★WHY THIS EXISTS (2026-08-17). z_span() decides the ONE band the SDF, the point-admission gate, the NBV
 * Target and the LiDAR carve all derive from — and it had NO test anywhere in the tree. It caught a real bug the same hour
 * (adopt_span passed z_base_m = 0 unconditionally, which put a counter_top object ON THE FLOOR).
 *
 * ★OF1 fix round 1 (2026-12-09): this file used to DUPLICATE the struct (concept_manifest.h drags in genericworker.h), so it tested a
 * copy and passed whatever the header did. It now includes the header: a change to z_span() is a change to what this tests.
 *
 * OF1 (2026-12-09): `counter_top` is RETIRED — its constant z_base_m is what `rests_on` replaces. A `rests_on` object's base is the
 * top of whatever surface it stands on, a per-instance belief (countable_support_mixture.h), so it has NO class-level z_base and
 * no class-level span: z_span() yields the empty band, like `resolved`.
 */
#include <cstdio>
#include <cmath>
#include <utility>
#include "concept_manifest.h"
using rc::manifest::Support;
using rc::manifest::Geometry;
int fails = 0;
void ck(bool c, const char* w) { if (!c) { std::printf("FAIL: %s\n", w); ++fails; } }
void span(Support s, float top, float ext, float& a, float& b)
{ Geometry g; g.support=s; g.z_top_m=top; g.extent_m=ext; g.z_span(a,b); }
int main()
{
    float a, b;
    span(Support::floor_anchored, 1.90f, 1.90f, a, b);
    ck(a==0.0f && std::abs(b-1.90f)<1e-6f, "floor_anchored fridge spans [0,1.90]");
    span(Support::hangs, 2.05f, 0.50f, a, b);
    ck(std::abs(a-1.55f)<1e-6f && std::abs(b-2.05f)<1e-6f, "hanging hood spans [1.55,2.05]");
    // ★OF1: rests_on has NO class-level z_base. Whatever top or extent a manifest might carry, the class-level band is EMPTY — the
    // base is per instance (the support mixture), so a caller that builds a band from the class gets nothing, never the floor.
    span(Support::rests_on, 0, 0.30f, a, b);
    ck(a==0.0f && b==0.0f, "rests_on yields an EMPTY class-level band (no z_base)");
    span(Support::rests_on, 1.19f, 0.30f, a, b);
    ck(a==0.0f && b==0.0f, "rests_on IGNORES a declared z_top — the base is per instance, not a class constant");
    span(Support::resolved, 1.0f, 0.3f, a, b);
    ck(a==0.0f && b==0.0f, "resolved yields an EMPTY band, never a plausible guess");
    span(Support::unknown, 1.0f, 0.3f, a, b);
    ck(a==0.0f && b==0.0f, "unknown yields an EMPTY band");
    span(Support::hangs, 0.40f, 0.50f, a, b);
    ck(a<=b, "an extent exceeding the top still yields an ordered span");
    std::printf(fails ? "z_span: %d FAILED\n" : "z_span: all checks passed\n", fails);
    return fails ? 1 : 0;
}
