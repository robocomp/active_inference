/*
 * countable_size_std.h — the published size std (`size_std_m`, shared-engine Task S1), both halves, header-only and pure.
 *
 * Publisher: the per-axis 1-σ of the box extents the node PUBLISHES, ordered like them {width_m, depth_m, height_m}.
 *   width_m = s.w, depth_m = s.h, height_m = VerticalSpan.height(H) — so σ_w = √Σ(3,3), σ_d = √Σ(4,4) (state order cx, cy, H, w, h, yaw),
 *   and σ_height = √Σ(2,2) when the body is floor-anchored (its extent IS H), √extent_var when it hangs (0 for a class constant e, the
 *   hood; the variance of the object's own learned height since 12-28, which then also adds to the RT z = H − e), and the posterior σ of its OWN height h = H − b when it rests on a support (OF1, own_height_var below:
 *   the RT z carries the base b̄ with σ_b², so a reader's z + height_m and σ_b² + σ_h² are the top's). Σ is the belief's θθ block: with the persistent latents on it is the joint's θθ marginal, so the shape
 *   and wall latents are already integrated in — the published extents are θ's mean (no latent added to the mean), so this is
 *   exactly their marginal. A c2v class publishes the state's own w, h and so the std of those same two entries.
 * MEANING / SCALE: σ is the posterior at the LAST COVARIANCE PUBLISH (it moves with rt_covariance, not with the extents' 3 mm
 * dead-band). CS1: the caller passes the SAME scaled Σ (cfg.rt_cov_scale·Σ) that rt_covariance is built from (countable_pose_cov.h), so size_std_m and the pose block are on ONE scale; at the default scale 1 that is the raw √Σ.
 * HOOD: height σ is 0 (height_m is the constant e) while rt_covariance z carries H's variance (z = H − e, ∂z/∂H = 1): the two are
 * different quantities by design. LATENTS: Σ is the θθ block the belief carries. With params.persistent on it is the joint's θθ
 * marginal (latents integrated); with it off it is the per-frame Σ with its common-mode floor folded in (countable_belief.h) —
 * the same Σ rt_covariance publishes, so the two agree either way; nothing is guarded because nothing is wrong, only differently
 * derived.
 * Reader: a neighbour's footprint axes are its width_m / depth_m, so {σ_w, σ_h} = the attribute's first two entries. An absent,
 * malformed or non-finite attribute (a legacy agent) is nullopt and the caller keeps the manifest interim (countable_neighbour_size.h).
 */
#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <vector>
#include <Eigen/Core>

#include "countable_vertical_span.h"
#include "../../common/support_parent/support_top.h"

namespace rc
{

// OF1 Task 8: the posterior variance of a resting body's OWN height h = H − b. The generative model is H = b + h with b ~ N(b̄, σ_b²)
// (the staged base) and h ~ N(h̄, σ_h²) (the own-height prior) independent, so H's prior variance is V = σ_b² + σ_h² (the belief's
// height_prior_var). The data inform only the sum; conditioning the joint Gaussian on H's posterior variance S22 gives
//   Cov(b, h | data) = P − (P a)(P a)ᵀ (V − S22)/V²,  P = diag(σ_b², σ_h²), a = (1, 1)   ⇒   var_h = σ_h² − σ_h⁴ (V − S22)/V².
// No clamp: σ_h²/V ≤ 1 and (V − S22)/V ≤ 1, so var_h ≥ 0 for every S22 ≥ 0. With no data (S22 = V) it is σ_h² and a reader's
// σ_b² + var_h = V = var(top) exactly; as data pin the top, cov(b, h) < 0 and the additive reader (rt var_z + size var) OVER-states
// var(top) by −2·cov(b, h) — the conservative side; nothing publishes the covariance. (S22 > V, a belief aged past its prior, which
// the predict clamp to the prior does not allow, would make var_h > σ_h²: still a variance.) V = 0 (no prior spread at all) has no
// own-height information to split: S22 is returned (numerical guard on a degenerate input, not a model cut).
inline float own_height_var(float S22, float base_var, float own_prior_var)
{
    const float V = base_var + own_prior_var;
    if (not (V > 0.0f)) return S22;
    return own_prior_var - own_prior_var * own_prior_var * (V - S22) / (V * V);
}

// own_prior_var: σ_h², the own-height prior variance — read only for a rests_on span (CountableBeliefParams::prior_height_std²).
inline std::vector<float> published_size_std(const Eigen::Matrix<float, 6, 6>& S, rc::countable::VerticalSpan span,
                                             float own_prior_var = 0.0f)
{
    const auto sd = [&](int i) { return std::sqrt(std::max(S(i, i), 0.0f)); };   // a variance is ≥ 0: a rounding negative is 0, not NaN
    if (span.rests_on())   // numerical guard as above (a rounding-negative S22 is not a variance)
        return {sd(3), sd(4), std::sqrt(std::max(own_height_var(std::max(S(2, 2), 0.0f), span.base_var, own_prior_var), 0.0f))};
    return {sd(3), sd(4), span.hangs() ? std::sqrt(std::max(span.extent_var, 0.0f)) : sd(2)};
}

// The variance of the RT z the edge carries — the RT origin is the BASE of the body (OF1 convention), so a body standing on the
// floor has a base that is the floor itself: 0 (its H variance is the HEIGHT's, carried by size_std_m, never counted twice); a
// hanging body's origin is the underside z = H − e ⇒ ∂z/∂H = 1 ⇒ S(2,2). A body resting on another object (OF1 `rests_on`) has
// its origin at the support top: the instance span's base_var. Callers apply their own scale (rt_cov_scale).
inline float rt_var_z(const Eigen::Matrix<float, 6, 6>& S, rc::countable::VerticalSpan span)
{
    return span.hangs() ? S(2, 2) + span.extent_var : span.rests_on() ? span.base_var : 0.0f;
}

// WHEN it is published (S1 fix round 1): with rt_covariance, on the rtcov::publish gate (`cov_published` = its return), and once
// when the belief is first seeded (`ever` false ⇒ due, then set). Pure so the policy is testable without a graph.
inline std::optional<std::vector<float>> size_std_to_publish(bool cov_published, bool& ever, const Eigen::Matrix<float, 6, 6>& S,
                                                             rc::countable::VerticalSpan span, float own_prior_var = 0.0f)
{
    if (not (cov_published or not ever)) return std::nullopt;
    ever = true;
    return published_size_std(S, span, own_prior_var);
}

// σ_H of a neighbour box from its RT z-variance: √(var_z + size var_H) when it publishes a size σ (OF1 convention: var_z is the
// base's), else the legacy 2√var_z (z = H/2). Chair/refrigerator/hood still publish the legacy convention.
inline float neighbour_height_std(float rt_var_z, const std::optional<rc::support::SizeVar>& size)
{
    return std::sqrt(rc::support::top_var_z(rt_var_z, size, 4.0f));
}

// {σ_w, σ_h} of a neighbour's footprint from its published size_std_m; nullopt when it is not a usable {w, d, height} std.
inline std::optional<std::array<float, 2>> neighbour_footprint_std(const std::vector<float>& v)
{
    if (v.size() != 3) return std::nullopt;
    for (const float x : v) if (not (std::isfinite(x) and x >= 0.0f)) return std::nullopt;
    return std::array<float, 2>{v[0], v[1]};
}

}  // namespace rc
