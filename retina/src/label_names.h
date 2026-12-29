#pragma once
// The detector's names → the names the concept agents key on. "coffee table" / "range hood" are names of the open-vocabulary household
// export (tools/export_yoloe_household.py); consumers key on "table" and "hood".
#include <algorithm>
#include <cctype>
#include <string>

namespace rc
{
inline std::string normalized_label(std::string label)
{
    std::ranges::transform(label, label.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (label == "dining table" or label == "coffee table" or label == "desk") return "table";   // a desk is a kind of table (owner, 12-29)
    if (label == "range hood") return "hood";
    if (label == "tv") return "monitor";
    return label;
}
}  // namespace rc
