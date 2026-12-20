// The Helios SensorModel as a text file, for a dump recorded before the frame carried it (replay --lidar-sensor-model FILE).
// Lines are `key = value`; `#` starts a comment; keys: azimuth_step_deg, range_sigma_floor_m, range_k_rel, ring_elev_room_deg
// (comma-separated, ROOM frame). Numbers go through std::from_chars (locale independent: the agents run LANG=es_ES).
#pragma once
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include "countable_belief.h"

namespace rc::replay
{
namespace detail
{
inline std::string_view trim(std::string_view s)
{
    while (not s.empty() and (s.front() == ' ' or s.front() == '\t' or s.front() == '\r')) s.remove_prefix(1);
    while (not s.empty() and (s.back() == ' ' or s.back() == '\t' or s.back() == '\r')) s.remove_suffix(1);
    return s;
}
inline bool to_double(std::string_view s, double& out)
{
    s = trim(s);
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} and p == s.data() + s.size() and not s.empty();
}
}   // namespace detail

// Parses the file text. False (with err) on a bad line, an unknown key or a bad number; `out` is then partly filled.
inline bool parse_lidar_sensor(std::string_view text, LidarSensor& out, std::string& err)
{
    out = LidarSensor{};
    err.clear();
    while (not text.empty())
    {
        const auto nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
        if (const auto h = line.find('#'); h != std::string_view::npos) line = line.substr(0, h);
        line = detail::trim(line);
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string_view::npos) { err = "no '=' in line: " + std::string(line); return false; }
        const std::string_view key = detail::trim(line.substr(0, eq)), val = line.substr(eq + 1);
        double x = 0.0;
        if (key == "ring_elev_room_deg")
        {
            std::string_view rest = val;
            out.ring_elev_rad.clear();
            while (true)
            {
                const auto c = rest.find(',');
                if (not detail::to_double(rest.substr(0, c), x)) { err = "bad number in ring_elev_room_deg"; return false; }
                out.ring_elev_rad.push_back(x * M_PI / 180.0);
                if (c == std::string_view::npos) break;
                rest = rest.substr(c + 1);
            }
            continue;
        }
        if (not detail::to_double(val, x)) { err = "bad number for " + std::string(key); return false; }
        if (key == "azimuth_step_deg") out.az_step_rad = x * M_PI / 180.0;
        else if (key == "range_sigma_floor_m") out.range_sigma_floor_m = x;
        else if (key == "range_k_rel") out.range_k_rel = x;
        else { err = "unknown key " + std::string(key); return false; }
    }
    return true;
}
}   // namespace rc::replay
