#pragma once
// Support top belief: where is the top surface of a support (room frame), and how sure are we?
// Pure arithmetic (size_var_from, top_from) lives here so it can be tested without a graph;
// the graph reader top_belief() is in support_parent.h.
//
// mean = room→support RT z + height_m;  var = RT z-variance + height variance (size σ² of the support).
// No thresholds: an unknown height is not a certain one, so with neither a size σ nor an RT variance the
// belief is simply absent (nullopt).
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace rc::support
{
struct SizeVar { std::array<float, 3> var{}; bool published = false; };   // {width_m, depth_m, height_m}, m²
struct TopBelief { float mean = 0.0f; float var = 0.0f; };

namespace detail
{
inline bool usable(const std::optional<std::vector<float>>& v)
{
    if (not v.has_value() or v->size() != 3) return false;
    for (const float x : *v) if (not std::isfinite(x) or x < 0.0f) return false;
    return true;
}
}

// The writer's side of size_std_m: {σ_w, σ_d, σ_h} from the three size variances (m²). A negative input (numerical noise on a
// difference of correlated marginals) is not a variance; it reads as no uncertainty rather than a NaN.
inline std::vector<float> size_std_from_var(const std::array<float, 3>& var)
{
    return {std::sqrt(std::max(0.0f, var[0])), std::sqrt(std::max(0.0f, var[1])), std::sqrt(std::max(0.0f, var[2]))};
}

inline std::optional<SizeVar> size_var_from(const std::optional<std::vector<float>>& size_std_m,
                                            const std::optional<std::vector<float>>& object_size_variance)
{
    SizeVar s;
    s.published = true;
    if (detail::usable(size_std_m))
    {
        for (int i = 0; i < 3; ++i) s.var[i] = (*size_std_m)[i] * (*size_std_m)[i];
        return s;
    }
    if (detail::usable(object_size_variance))
    {
        for (int i = 0; i < 3; ++i) s.var[i] = (*object_size_variance)[i];
        return s;
    }
    return std::nullopt;
}

inline std::optional<TopBelief> top_from(float rt_z, float height_m, std::optional<float> rt_var_z,
                                         std::optional<SizeVar> size)
{
    if (not rt_var_z.has_value() and not size.has_value())
        return std::nullopt;
    return TopBelief{rt_z + height_m, rt_var_z.value_or(0.0f) + (size.has_value() ? size->var[2] : 0.0f)};
}

// Variance of an object's TOP height as a reader of its RT z-variance sees it. With a published size σ the RT z-variance is the
// BASE's (OF1 convention), so the top adds the height's size variance; with none (a legacy publisher: chair, refrigerator, hood)
// the old convention holds, z = H/2 ⇒ var_z = var_H/4, so var_H = legacy_scale · var_z (4 for a height, 1 for "the z variance").
inline float top_var_z(float rt_var_z, const std::optional<SizeVar>& size, float legacy_scale)
{
    return size.has_value() ? rt_var_z + size->var[2] : legacy_scale * rt_var_z;
}
}  // namespace rc::support
