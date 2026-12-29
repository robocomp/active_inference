#pragma once
// Which mask slices are this class's. Two ways to own one:
//   by LABEL: the detector writes its own words ("bathroom vanity"), a class is named by its slug ("bathroom_vanity");
//   by PLACE: a person said that the thing there is of this class ("sofa_1 is an armchair"), so what retina calls "sofa" THERE is mine.
// Right after a new packet the slices owned take the class's name, and everything after that compares with the class name only.
#include <Eigen/Core>

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "countable_merge_explain.h"   // rc::MergeTrack
#include "../../common/reported/reported.h"

namespace rc
{
/// Returns how many slices were renamed. With label == cls the packet is not touched.
template <class Slices>
int claim_labels(Slices& slices, std::string_view cls, std::string_view label)
{
    if (label == cls) return 0;
    int n = 0;
    for (auto& s : slices) if (s.label == label) { s.label = cls; ++n; }
    return n;
}

struct ClaimedPlace { std::string room; std::string label; MergeTrack where; };   // label: what retina calls the thing there

/// An answer's place as the merge compares it: where the object was drawn when the person answered. The answer carries no spread, only its
/// numbers, which the sender rounds to kPlaceRounding; what the masks scatter by is on the detection's side of the comparison.
inline constexpr float kPlaceRounding = 0.01f;   // m, rad
inline MergeTrack place_track(const reported::Place& p)
{
    MergeTrack t;
    t.mu = {p.x, p.y}; t.yaw = p.yaw; t.w = p.w; t.h = p.d;
    const float v = kPlaceRounding * kPlaceRounding / 12.0f;   // uniform over the rounding
    t.P = Eigen::Matrix2f::Identity() * v;
    t.w_var = t.h_var = t.yaw_var = v;
    return t;
}

/// The slices that ARE the thing at a claimed place of this room. same_object(where, xy, look): is a mask at xy that thing, given the other
/// masks with its label. A slice with no 3D points has a direction and no place, so no place claims it. Returns how many were renamed.
template <class Slices, class SameObject>
int claim_places(Slices& slices, std::string_view cls, std::span<const ClaimedPlace> places, std::string_view room, SameObject&& same_object)
{
    int n = 0;
    for (const auto& p : places)
    {
        if (p.room != room or p.label == cls) continue;
        std::vector<std::size_t> of_label;
        for (std::size_t k = 0; k < slices.size(); ++k)
            if (slices[k].label == p.label and slices[k].support_end > slices[k].support_begin and slices[k].centroid.allFinite()) of_label.push_back(k);
        const auto xy = [&](std::size_t k) -> Eigen::Vector2f { return slices[k].centroid.template head<2>(); };
        for (const std::size_t k : of_label)
        {
            std::vector<Eigen::Vector2f> look;
            for (const std::size_t o : of_label) if (o != k) look.push_back(xy(o));
            if (same_object(p.where, xy(k), std::span<const Eigen::Vector2f>(look))) { slices[k].label = cls; ++n; }
        }
    }
    return n;
}
}   // namespace rc
