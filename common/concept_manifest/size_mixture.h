/*
 * size_mixture.h — the [[prior.size_mixture]] rows of a <concept>.concept.toml (TB1, 2026-12-08): a class size prior that is a
 * MIXTURE over furniture types, each type carrying its LONG side, its SHORT side and its height, rather than one Gaussian.
 *
 *   [[prior.size_mixture]]
 *   name          = "dining_rect"
 *   weight        = 0.25          # the type's prior weight (the rows' weights must sum to 1)
 *   long_mean_m   = 1.6176        # the top's longer side
 *   long_std_m    = 0.3988
 *   short_mean_m  = 0.8729        # the top's shorter side
 *   short_std_m   = 0.1167
 *   height_mean_m = 0.7714        # the top surface's height
 *   height_std_m  = 0.0183
 *   source        = "…"           # MANDATORY
 *   round_frac    = 0.5           # OPTIONAL (NI1 follow-up 1), in [0, 1]: the share of this type whose outline-variant parts
 *                                 #   ([[shape.part]] outline = "variant") are discs; absent ⇒ 0 (boxes). Read only by the
 *                                 #   non-interpenetration solid (round_share, size_mixture_math.h); the size prior never reads it.
 *
 * Why. One Gaussian per extent cannot say "a table is long × short": for a class with no labelled sides (symmetry c2v) the
 * marginal of each extent is the same broad distribution ("square on average"), and a front-only view then has nothing honest
 * to hold the unseen extent (task-K2c-live-diagnosis.md §Q4). The invariant prior over the UNORDERED pair is the swap mixture
 *     p(w, h, H) = Σ_types π_t · ½ [ N(w; L_t) N(h; S_t) + N(w; S_t) N(h; L_t) ] · N(H; H_t)
 * — every type row expands into the component and its swap image (expand_swap), so the prior is exactly invariant under
 * (w, h) → (h, w). For a class WITH labelled sides (no swap), the rows are used as stated, long ≡ w, short ≡ h.
 *
 * How it enters the countable engine (countable_belief.cpp, CountableEngineModel::accumulate_extra): the engine enters the class
 * prior ONCE, at the first update, as N(μ̄, Σ̄) on (H, w, h) — μ̄, Σ̄ the mixture's own moments (the loader below requires the
 * config's AI2Prior{Footprint,Depth,Height}{M,Std} to equal them). On that update the model adds the correction
 *     E_corr(z) = −log mix(z) + log N(z; μ̄, Σ̄),
 * so the first update's prior IS the mixture, exactly; the GN information of −log mix is Σ_k r_k Λ_k (r_k the components'
 * continuous responsibilities at the iterate — no switch, no w ≥ h fold). The Laplace posterior then carries it; it is never
 * re-entered (a class prior counted once). Header-only, Qt-free; toml++ parses numbers locale-independently.
 */
#pragma once

#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "manifest_toml.h"
#include "size_mixture_math.h"

namespace rc::manifest {

struct SizeType
{
    std::string name;
    std::string type;   // TB1 r1 (Q2): the furniture TYPE the row belongs to (rows of one type split its weight); absent ⇒ name
    float weight = 0.0f;
    float long_mean_m = 0.0f, long_std_m = 0.0f, short_mean_m = 0.0f, short_std_m = 0.0f, height_mean_m = 0.0f, height_std_m = 0.0f;
    float round_frac = 0.0f;   // NI1 follow-up 1: the share of this type whose outline-variant parts are discs (absent ⇒ 0)
    std::string source;
};

// Absent ⇒ {}. Malformed (a missing / non-finite / non-positive number, a blank name or source, weights not summing to 1 within
// 1e-3) ⇒ throws std::runtime_error naming the file and the row.
inline std::vector<SizeType> load_size_mixture(const std::string& path)
{
    const toml::table m = parse_manifest(path);
    const toml::array* rows = m.at_path("prior.size_mixture").as_array();
    if (rows == nullptr) return {};
    std::vector<SizeType> out;
    double wsum = 0.0;
    for (std::size_t i = 0; i < rows->size(); ++i)
    {
        const toml::table* t = (*rows)[i].as_table();
        if (t == nullptr) throw std::runtime_error(std::format("{}: [[prior.size_mixture]] row {} is not a table", path, i));
        SizeType s;
        const auto str = [&](const char* k) -> std::string
        {
            const auto v = (*t)[k].value<std::string>();
            if (not v or v->find_first_not_of(" \t") == std::string::npos)
                throw std::runtime_error(std::format("{}: [[prior.size_mixture]] row {} needs a non-blank {}", path, i, k));
            return *v;
        };
        const auto num = [&](const char* k) -> float
        {
            const auto v = (*t)[k].value<double>();
            if (not v or not std::isfinite(*v) or *v <= 0.0)
                throw std::runtime_error(std::format("{}: [[prior.size_mixture]] row {} ({}): {} is missing or not a finite positive number",
                                                     path, i, s.name, k));
            return static_cast<float>(*v);
        };
        s.name = str("name");
        s.type = (*t)["type"] ? str("type") : s.name;
        s.weight = num("weight");
        s.long_mean_m = num("long_mean_m");     s.long_std_m = num("long_std_m");
        s.short_mean_m = num("short_mean_m");   s.short_std_m = num("short_std_m");
        s.height_mean_m = num("height_mean_m"); s.height_std_m = num("height_std_m");
        s.source = str("source");
        if ((*t)["round_frac"])
        {
            const auto v = (*t)["round_frac"].value<double>();
            if (not v or not std::isfinite(*v) or *v < 0.0 or *v > 1.0)
                throw std::runtime_error(std::format("{}: [[prior.size_mixture]] row {} ({}): round_frac must be a number in [0, 1]",
                                                     path, i, s.name));
            s.round_frac = static_cast<float>(*v);
        }
        wsum += s.weight;
        out.push_back(std::move(s));
    }
    if (out.empty()) return {};
    if (std::abs(wsum - 1.0) > 1e-3)
        throw std::runtime_error(std::format("{}: the [[prior.size_mixture]] weights sum to {} (must be 1)", path, wsum));
    return out;
}

// The components over (H, w, h). swap = true (a c2v class): each type gives (w = long, h = short) and its swap image, each with half
// the type's weight. swap = false: (w = long, h = short) only.
inline std::vector<SizeComponent> expand_swap(const std::vector<SizeType>& types, bool swap)
{
    std::vector<SizeComponent> out;
    for (const auto& t : types)
    {
        const double w = swap ? 0.5 * t.weight : double(t.weight);
        out.push_back({w, {t.height_mean_m, t.long_mean_m, t.short_mean_m}, {t.height_std_m, t.long_std_m, t.short_std_m}, t.round_frac});
        if (swap)
            out.push_back({w, {t.height_mean_m, t.short_mean_m, t.long_mean_m}, {t.height_std_m, t.short_std_m, t.long_std_m}, t.round_frac});
    }
    return out;
}

}  // namespace rc::manifest
