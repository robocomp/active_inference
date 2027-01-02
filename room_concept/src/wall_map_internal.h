// Internal stateless math helpers shared across the WallMap translation units.
#pragma once

#include "wall_map.h"

#include <cmath>
#include <optional>

namespace rc::wallmap::detail
{
        inline constexpr float kPi = static_cast<float>(M_PI);
        using linefit::wrap_pi;

        inline Eigen::Matrix2f rot2(float th)
        {
            Eigen::Matrix2f R;
            R << std::cos(th), -std::sin(th), std::sin(th), std::cos(th);
            return R;
        }

        /// Covariance of a (φ, d) pair from its information, or nullopt when not positive definite.
        inline std::optional<Eigen::Matrix2f> cov_of(const Eigen::Matrix2f& info)
        {
            if (not info.allFinite()) return std::nullopt;
            const float det = info.determinant();
            if (not (det > 0.f) or info(0, 0) <= 0.f or info(1, 1) <= 0.f) return std::nullopt;
            Eigen::Matrix2f c = info.inverse();
            if (not c.allFinite()) return std::nullopt;
            return c;
        }
} // namespace rc::wallmap::detail
