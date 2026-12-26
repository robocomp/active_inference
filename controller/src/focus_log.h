#pragma once
// focus_log.h — the shadow log of the focus selector (controller_focus.csv). Pure std; shared by the session and the locale harness.
// One row per object per control cycle. std::format is locale-independent (decimal POINT whatever LC_NUMERIC), and the stream is
// imbued with the classic locale at open — the file is read back with std::from_chars (CLAUDE.md, "Parsing numbers from files").
#include "focus_selector.h"
#include <cmath>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <ostream>
#include <string_view>

namespace rc::focus
{
inline constexpr std::string_view kLogHeader =
    "stamp_ms,cycle,progress_m,robot_x,robot_y,robot_yaw,node_id,node_name,p_exist,pos_var_m2,r_touch,s_peak_m,path_focus,target_focus\n";

// What the selector sweeps: the route window the session hands it. A route with no valid progress is NOT swept from s = 0 (that would
// log the first L metres of the route as if the robot were there): the sweep is empty, the rows are logged with progress NaN and r NaN.
struct Sweep
{
    std::vector<Eigen::Vector2f> route;   // empty = nothing to sweep
    double progress_m = std::numeric_limits<double>::quiet_NaN();
};

// The window [progress, progress+lookahead] of `curve` at its NATIVE sample spacing, as a sub-polyline plus the progress re-expressed on it.
// select() takes chord length from sample 0, so cutting at the sample at or before `progress` and keeping one sample past the window's
// end (select() takes the last pose's tangent from it) gives it exactly the poses and tangents the whole route would: same r_k, same
// path_focus (tests/test_focus_selector.cpp pins it). It only avoids copying the rest of the route every cycle. No spatial decimation.
inline Sweep make_sweep(const std::vector<Eigen::Vector2f>* curve, std::optional<double> progress_m, double lookahead_m)
{
    Sweep sw;
    if (curve == nullptr or not progress_m.has_value() or not std::isfinite(*progress_m) or curve->size() < 2) return sw;
    const auto& r = *curve;
    const std::size_t n = r.size();
    std::vector<double> S(n, 0.0);
    for (std::size_t i = 1; i < n; ++i) S[i] = S[i - 1] + double((r[i] - r[i - 1]).norm());
    sw.progress_m = *progress_m;
    if (*progress_m > S[n - 1]) return sw;   // past the end: select() yields no poses either; the row says so (r NaN)
    std::size_t i0 = 0;
    while (i0 + 2 < n and S[i0 + 1] < *progress_m) ++i0;
    std::size_t j = i0 + 1;
    while (j + 1 < n and S[j] <= *progress_m + lookahead_m) ++j;
    if (j + 1 < n) ++j;
    sw.route.assign(r.begin() + i0, r.begin() + j + 1);
    sw.progress_m = *progress_m - S[i0];
    return sw;
}

// An approach affordance node is "aff_<object>_<verb>": the target object is the LONGEST known object name that fits (the trailing '_' is
// required, so chair_1 never matches chair_10's affordance). No affordance (empty name, e.g. cleared on arrival), or one that is not an
// object's (a door's), gives "".
inline std::string target_object(std::string_view affordance_name, const std::vector<std::string>& object_names)
{
    std::string best;
    for (const auto& n : object_names)
        if (n.size() > best.size() and affordance_name.starts_with("aff_" + n + "_")) best = n;
    return best;
}

// One cycle's rows: the pure part of the shadow log, shared by the session and the cost harness so both time the same path.
// `affordance_name` is last_target_info_'s node name ("" when there is none).
inline std::vector<ObjectOut> focus_cycle(const std::vector<Eigen::Vector2f>* curve, std::optional<double> progress_m, double lookahead_m,
                                          const std::function<std::vector<Eigen::Vector2f>(const Eigen::Vector2f&, float)>& place_body,
                                          const std::vector<ObjectIn>& objects, std::string_view affordance_name)
{
    std::vector<std::string> names;
    names.reserve(objects.size());
    for (const auto& o : objects) names.push_back(o.name);
    const Sweep sw = make_sweep(curve, progress_m, lookahead_m);
    return select(sw.route, sw.progress_m, lookahead_m, place_body, objects, target_object(affordance_name, names));
}

inline constexpr std::uint64_t kFocusEveryCycles = 2;   // TIME decimation: 866 us per call at k=1 on the real path (tests/test_focus_cost.cpp) -> 433 us amortised < 500 us

inline void write_header(std::ostream& os) { os << kLogHeader; }

// A ',' or newline in a node name would split the row: it is written as '_' (the graph's names never contain one; documented, not quoted).
inline void write_rows(std::ostream& os, std::uint64_t stamp_ms, std::uint64_t cycle, double progress_m, double rx, double ry, double ryaw,
                       const std::vector<ObjectOut>& rows)
{
    for (const auto& o : rows)
    {
        std::string name = o.name;
        for (auto& c : name) if (c == ',' or c == '\n') c = '_';
        os << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", stamp_ms, cycle, progress_m, rx, ry, ryaw, o.node_id, name,
                          o.p_exist, o.pos_var_m2, o.r_touch, o.s_peak_m, o.path_focus ? 1 : 0, o.target_focus ? 1 : 0);
    }
}
}  // namespace rc::focus
