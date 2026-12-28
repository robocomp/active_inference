// The person's open reports as LTOM publishes them: one `ltom_report_<stamp>` metaconcept node each, gone when the report is withdrawn or
// replaced (ltom_agent/src/report_publisher.cpp). Graph reads only; call it on the main thread and not at every cycle: it copies the nodes.
#pragma once
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>

#include <dsr/api/dsr_api.h>

#include "reported.h"

namespace rc::reported
{
struct OpenReport { std::uint64_t stamp = 0; Report report; double nats = 0.0; };

/// Oldest first. A scored report (it has an outcome) is no longer open.
inline std::vector<OpenReport> open_reports(DSR::DSRGraph& G)
{
    constexpr std::string_view prefix = "ltom_report_";
    std::vector<OpenReport> out;
    for (const auto& n : G.get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(prefix) or G.get_attrib_by_name<report_outcome_att>(n).has_value()) continue;
        const auto pred = G.get_attrib_by_name<report_predicate_att>(n), target = G.get_attrib_by_name<report_target_att>(n);
        const auto llr = G.get_attrib_by_name<report_llr_att>(n);
        if (not pred or not target or not llr or not std::isfinite(*llr)) continue;
        const std::string_view tail = std::string_view(n.name()).substr(prefix.size());
        std::uint64_t stamp = 0;
        const auto [end, ec] = std::from_chars(tail.data(), tail.data() + tail.size(), stamp);
        if (ec != std::errc{} or end != tail.data() + tail.size() or stamp == 0) continue;
        const std::string claim = std::string(*pred) + "|" + std::string(*target);
        if (auto r = decode_claim(claim)) out.push_back({stamp, std::move(*r), double(*llr)});
    }
    std::ranges::sort(out, {}, &OpenReport::stamp);
    return out;
}
}   // namespace rc::reported
