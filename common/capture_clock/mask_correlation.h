// common/capture_clock/mask_correlation.h — the mask detector's frame correlation time T_c per class, from the MEASURED table.
//
// Source: common/concept_manifest/mask_pd_by_visibility.csv, written by docs/superpowers/results/2026-12-05-mask-correlation.py
// --csv on feat/model-birth (PMB1 round 3). Its `rho` rows are the lag-1 correlation of the detector's detect/miss verdicts within
// visibility cells, and its header `rho_dt_ms` the spacing they were measured at (the dumps' median, 159 ms). T_c = −Δt_m / ln ρ
// (rc::capture::LookCorrelation::from_lag).
// ⚠ IN-SAMPLE SENSOR MEASUREMENT: the base world, two dump runs, route-dependent. Not a tuned constant, not a world constant.
// A class whose ρ the table could not measure (bed: never missed; toilet: no within-cell variation) takes the POOLED value — the
// mean of the measured classes' ρ — ⚠ flagged: the measurement says those detectors are persistent (toilet P(miss | miss) = 1.0,
// bed never missed), so "independent" (ρ = 0, frame counting) is the one reading the data rules out.
// Locale: numbers through std::from_chars (CLAUDE.md).
#pragma once

#include <charconv>
#include <cmath>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "capture_clock.h"

namespace rc::capture
{

struct MaskCorrelation
{
    LookCorrelation corr;     // T_c
    float rho = 0.0f;         // the ρ it came from
    float lag_s = 0.0f;       // at this spacing
    bool  pooled = false;     // the class's own ρ was unmeasurable: the pooled mean
    std::string note;         // one line for the log
};

namespace detail
{
inline bool num(std::string_view s, float& v)
{
    while (not s.empty() and s.front() == ' ') s.remove_prefix(1);
    while (not s.empty() and (s.back() == ' ' or s.back() == '\r')) s.remove_suffix(1);
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() and std::isfinite(v);
}
}

// nullopt when the file cannot be read or carries neither the class's ρ nor any other (a caller then has no T_c to use and must
// say so); otherwise the class's T_c, or the pooled one.
inline std::optional<MaskCorrelation> load_mask_correlation(const std::string& path, const std::string& cls)
{
    std::ifstream f(path);
    if (not f) return std::nullopt;
    float lag_ms = 0.0f;
    std::optional<float> own;
    std::vector<float> all;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.starts_with("#"))
        {
            const std::string_view key = "rho_dt_ms ";
            if (const auto k = line.find(key); k != std::string::npos)
            {
                std::string_view rest(line); rest.remove_prefix(k + key.size());
                const auto e = rest.find(' ');
                float v; if (detail::num(rest.substr(0, e), v)) lag_ms = v;
            }
            continue;
        }
        std::vector<std::string_view> c;
        std::string_view sv(line);
        for (std::size_t p = 0;;) { const auto q = sv.find(',', p); c.push_back(sv.substr(p, q - p)); if (q == std::string_view::npos) break; p = q + 1; }
        if (c.size() < 7 or c[1] != "rho") continue;
        float r;
        if (not detail::num(c[6], r) or not (r > 0.0f and r < 1.0f)) continue;
        all.push_back(r);
        if (c[0] == cls) own = r;
    }
    if (not (lag_ms > 0.0f) or (not own and all.empty())) return std::nullopt;
    MaskCorrelation m;
    m.lag_s = lag_ms * 1e-3f;
    if (own) m.rho = *own;
    else
    {
        float s = 0.0f; for (const float r : all) s += r;
        m.rho = s / static_cast<float>(all.size());
        m.pooled = true;
    }
    m.corr = LookCorrelation::from_lag(m.rho, m.lag_s);
    m.note = std::string(m.pooled ? "POOLED (the class's own rho is unmeasurable) " : "") + "rho " + std::to_string(m.rho)
           + " at " + std::to_string(lag_ms) + " ms -> T_c " + std::to_string(m.corr.tc_s) + " s (in-sample, " + path + ")";
    return m;
}

}  // namespace rc::capture
