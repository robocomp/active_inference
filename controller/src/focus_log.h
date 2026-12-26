#pragma once
// focus_log.h — the shadow log of the focus selector (controller_focus.csv). Pure std; shared by the session and the locale harness.
// One row per object per control cycle. std::format is locale-independent (decimal POINT whatever LC_NUMERIC), and the stream is
// imbued with the classic locale at open — the file is read back with std::from_chars (CLAUDE.md, "Parsing numbers from files").
#include "focus_selector.h"
#include <format>
#include <ostream>
#include <string_view>

namespace rc::focus
{
inline constexpr std::string_view kLogHeader =
    "stamp_ms,progress_m,robot_x,robot_y,robot_yaw,node_id,node_name,p_exist,pos_var_m2,r_touch,s_peak_m,path_focus,target_focus\n";

// The selector evaluates the exact touch probability at every route sample inside the window; at the curve's 0.05 m spacing that is 31
// body placements per object per cycle. A body 0.6 m wide changes its overlap smoothly over 5 cm, so the log searches the peak on a
// coarser sub-sampling of the same polyline (first and last kept): a SAMPLING RESOLUTION of the peak search (s_peak_m is good to
// about step_m), not a gate on what is computed. Measured in tests/test_focus_cost.cpp.
inline std::vector<Eigen::Vector2f> thin_route(const std::vector<Eigen::Vector2f>& r, float step_m)
{
    if (r.size() < 3) return r;
    std::vector<Eigen::Vector2f> o{r.front()};
    for (std::size_t i = 1; i + 1 < r.size(); ++i)
        if ((r[i] - o.back()).norm() >= step_m) o.push_back(r[i]);
    o.push_back(r.back());
    return o;
}
inline constexpr float kLogRouteStepM = 0.15f;

inline void write_header(std::ostream& os) { os << kLogHeader; }

// Node names never contain a comma in this graph; one that did would be quoted away rather than split the row.
inline void write_rows(std::ostream& os, std::uint64_t stamp_ms, double progress_m, double rx, double ry, double ryaw,
                       const std::vector<ObjectOut>& rows)
{
    for (const auto& o : rows)
    {
        std::string name = o.name;
        for (auto& c : name) if (c == ',' or c == '\n') c = '_';
        os << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{}\n", stamp_ms, progress_m, rx, ry, ryaw, o.node_id, name,
                          o.p_exist, o.pos_var_m2, o.r_touch, o.s_peak_m, o.path_focus ? 1 : 0, o.target_focus ? 1 : 0);
    }
}
}  // namespace rc::focus
