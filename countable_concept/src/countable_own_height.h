// countable_own_height.h — the own height e of a HANGING object, learned per object (owner 2026-12-28, for the mirror).
//
// A hanging body spans [H − e, H] (countable_vertical_span.h). H is one of the engine's six numbers; e was a constant of the class, held as
// exactly known. A mirror 22 cm taller than its class's typical one then had its looks refused by the shape gate (23 of 1,440 used). e is
// now a Gaussian belief beside the state: it starts at the class's typical height and spread, each look corrects it, and it is staged on
// the instance's span before the update that reads it, as the base of a resting body is.
//
// One look measures y = e + b + n. b is the detector's error on the two edges (variance 2·σ_edge²), shared by looks from the same place:
// between looks it keeps the share ρ, the engine's own camera viewpoint correlation. n is the noise of the two edge points (2·σ_base²). So
// the pair (e, b) is filtered exactly; looks from one place cannot make e more certain than the detector is.
// y is the span between the 3 % and 97 % quantiles of the points' heights (the robust top the fitter uses, on both ends), divided by the 0.94
// of a uniformly covered face that they enclose.
// ⚑ APPROXIMATIONS: the face is evenly covered; a look the image border cuts counts by its probability of not being cut; a mirror partly
// hidden by something in front of it is read as shorter; what b learns is not passed to the engine's own camera bias.
// A class that states no spread (the hood) never enters here. Pure and DSR-free.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <Eigen/Dense>

#include "countable_vertical_span.h"

namespace rc::countable
{

struct OwnHeight
{
    bool set = false;
    Eigen::Vector2d m = Eigen::Vector2d::Zero();        // (e, b)
    Eigen::Matrix2d P = Eigen::Matrix2d::Zero();
    std::int64_t stamp_ms = 0;                          // the last picture used: one picture is one look
};

inline bool learns_own_height(const VerticalSpan& s) { return s.hangs() and s.extent_var > 0.0f; }

// Take one look's point heights `zs` into the belief and stage it on `span`. False (nothing changed): the class does not learn e, no
// points, the same picture again, or a look that shows nothing of the size (p_seen = 0).
inline bool observe_own_height(OwnHeight& o, VerticalSpan& span, std::vector<float> zs, double edge_std, double base_std, double rho,
                               double p_seen, std::int64_t stamp_ms)
{
    if (not learns_own_height(span) or zs.size() < 2 or not (p_seen > 0.0) or (o.set and stamp_ms == o.stamp_ms)) return false;
    constexpr double q = 0.97;                          // ⚑ inherited: the fitter's robust top (z_top_obs)
    const auto at = [&](double f)
    {
        const auto k = zs.begin() + std::ptrdiff_t(f * double(zs.size() - 1));
        std::ranges::nth_element(zs, k);
        return double(*k);
    };
    const double y = (at(q) - at(1.0 - q)) / (2.0 * q - 1.0);
    if (not (y > 0.0)) return false;                    // all at one height (not finite included)
    const double vb = 2.0 * edge_std * edge_std, r = 2.0 * base_std * base_std / std::min(p_seen, 1.0);
    if (not o.set)
    {
        o.m = {double(span.extent_m), 0.0};
        o.P = Eigen::Vector2d(double(span.extent_var), vb).asDiagonal();
        o.set = true;
    }
    else
    {
        const double k = std::clamp(rho, 0.0, 1.0);
        const Eigen::Matrix2d A = Eigen::Vector2d(1.0, k).asDiagonal();
        o.m = A * o.m;
        o.P = A * o.P * A;
        o.P(1, 1) += (1.0 - k * k) * vb;
    }
    const Eigen::Vector2d a = Eigen::Vector2d::Ones(), Pa = o.P * a;
    const double S = a.dot(Pa) + r + (1.0 / std::min(p_seen, 1.0) - 1.0) * vb;   // a look that may be cut is worth its share of a whole one
    o.m += Pa * ((y - a.dot(o.m)) / S);
    o.P -= Pa * Pa.transpose() / S;
    o.stamp_ms = stamp_ms;
    span.extent_m = float(o.m(0));
    span.extent_var = float(o.P(0, 0));
    return true;
}

}  // namespace rc::countable
