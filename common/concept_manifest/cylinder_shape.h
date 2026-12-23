/*
 * cylinder_shape.h — the [model] shape = "cylinder" declaration of a <concept>.concept.toml (cylinder primitive, Task 6).
 *
 *   [model]            shape = "cylinder"   state = ["cx","cy","H","r"]
 *   [prior.radius]     mean_m, std_m        the cylinder's radius prior
 *   [prior.height]     mean_m, std_m        the cylinder's own-height prior (same block the box classes use)
 *
 * A card without shape = "cylinder" returns nullopt: every box card is untouched. A cylinder card without a usable
 * [prior.radius] or [prior.height] is refused naming the card. toml++ parses numbers locale-independently.
 */
#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>

#include "manifest_toml.h"

namespace rc::manifest {

struct CylinderPrior
{
    float radius_m = -1.0f, radius_std = -1.0f, height_m = -1.0f, height_std = -1.0f;
};

inline std::optional<CylinderPrior> cylinder_prior(const std::string& path)
{
    const toml::table m = parse_manifest(path);
    const auto shape = m.at_path("model.shape").value<std::string>();
    if (not shape or *shape != "cylinder") return std::nullopt;
    const auto num = [&](const char* key) -> float
    {
        const auto v = m.at_path(key).value<double>();
        if (not v or not std::isfinite(*v) or not (*v > 0.0))
            throw std::runtime_error(std::format("{}: shape = \"cylinder\" needs [{}] as a finite positive number", path, key));
        return static_cast<float>(*v);
    };
    return CylinderPrior{num("prior.radius.mean_m"), num("prior.radius.std_m"), num("prior.height.mean_m"), num("prior.height.std_m")};
}

}  // namespace rc::manifest
