#pragma once
// Which mask slices are this class's. The detector writes its own words ("bathroom vanity"), a class is named by its slug
// ("bathroom_vanity"): right after a new packet the slices with the class's label take the class's name, and everything after that
// compares with the class name only.
#include <string_view>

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
}   // namespace rc
