/*
 * countable_vertical_span.h — WHERE the class's box stands vertically, stated once (header-only, pure).
 *
 * θ = [cx, cy, H, w, h, yaw]: H is the box TOP above the floor for every class. What differs is the base:
 *   floor_anchored (bed, nightstand, toilet, refrigerator): z ∈ [0, H]           — the extent is H itself;
 *   hangs          (hood):                                  z ∈ [H − e, H]       — e = the manifest's [model.geometry]
 *                                                                                 extent_m, a class PARAMETER, not a DOF.
 * Every site that needs the body's z-band (the SDF, the beam part, the point admission and moment bands, the silhouette,
 * the existence carve, the NBV target, the published RT origin / height_m / mesh) asks this struct instead of writing
 * 0 and H, so a hanging class cannot inherit a floor-anchored assumption site by site (the hood_concept clone lesson,
 * hood.concept.toml [model.geometry]).
 *
 *   rests_on       (OF1: a cup on a table):                 z ∈ [b, H]           — b = base_m, the top of whatever THIS instance
 *                                                                                 rests on: the support mixture's moment-matched base
 *                                                                                 (countable_support_mixture.h readout), with its
 *                                                                                 variance base_var. A per-INSTANCE belief, not a
 *                                                                                 class constant: the span lives on the instance's
 *                                                                                 params (CountableBeliefParams::span()), the config
 *                                                                                 only seeds it at birth.
 *
 * 12-28 (mirror): a hanging class that states the spread of its own height ([model.geometry] extent_std_m) has e per INSTANCE, a belief
 * (extent_m, extent_var) staged before every update like a resting body's base.
 *
 * extent_m ≤ 0 and rests false is floor-anchored, the default: every existing class is bit-identical to before (the floor and
 * hanging branches are the pre-OF1 expressions, unchanged; tests/vertical_span_test.cpp checks them bit for bit). A rests_on span
 * with base_m = 0 is the floor span exactly (0 + H, (0 + H)/2 and H − 0 are exact in IEEE arithmetic).
 */
#pragma once

namespace rc::countable
{
struct VerticalSpan
{
    float extent_m = -1.0f;   // > 0: the box hangs with this vertical extent below its top H; ≤ 0: it stands on a base
    bool  rests    = false;   // OF1 rests_on: the base is base_m (the support top under this instance), not the floor
    float base_m   = 0.0f;    // rests_on: the mean of the base (m above the floor); unread otherwise
    float base_var = 0.0f;    // rests_on: its variance (m²) — the RT z variance of a resting body (countable_size_std.h)
    float extent_var = 0.0f;  // hangs: the variance (m²) of extent_m. 0 = the class states no spread and extent_m is its constant (the
                              // hood); > 0 = THIS instance's own height, learned (countable_own_height.h)

    // Templated on the scalar so the double paths (the beam part) keep their own precision: the floor-anchored values are
    // the exact expressions the code used before (0, H, H/2), in the caller's type.
    bool hangs() const { return extent_m > 0.0f; }
    bool rests_on() const { return not hangs() and rests; }
    template <class T> T z0(T H) const { return hangs() ? H - T(extent_m) : rests_on() ? T(base_m) : T(0); }   // the underside
    template <class T> T z1(T H) const { return H; }                                                // the body's top
    template <class T> T zc(T H) const
    { return hangs() ? H - T(0.5) * T(extent_m) : rests_on() ? (T(base_m) + H) / T(2) : T(0.5) * H; }
    template <class T> T half(T H) const                                                            // vertical half extent
    { return hangs() ? T(0.5) * T(extent_m) : rests_on() ? (H - T(base_m)) / T(2) : T(0.5) * H; }
    template <class T> T height(T H) const { return hangs() ? T(extent_m) : rests_on() ? H - T(base_m) : H; }   // vertical extent
    // ∂zc/∂H and ∂half/∂H: a hanging box translates with its top; a floor-anchored or resting one stretches (its base is the
    // floor or the support top, neither of which moves with H).
    double dzc_dH() const { return hangs() ? 1.0 : 0.5; }
    double dhalf_dH() const { return hangs() ? 0.0 : 0.5; }
};
}  // namespace rc::countable
