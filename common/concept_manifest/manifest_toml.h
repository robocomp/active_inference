/*
 * manifest_toml.h — parse a <concept>.concept.toml as TOML (toml++). SHARED, header-only, Qt-free.
 *
 * The one parser for whole-manifest reads (load_geometry, layer_spread, the agents' cross-checks). Its own header so
 * standalone tests and Qt-free readers can use it without concept_manifest.h's genericworker.h.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <toml++/toml.h>

namespace rc::manifest {

// ─── PARSING A MANIFEST: toml++ directly, never ConfigLoader ──────────────────────────────────────
//
// ★A manifest is TOML, and ConfigLoader is not a TOML reader. ConfigLoader (RoboComp's agent-config loader) flattens a
// file into scalars and homogeneous scalar arrays and THROWS on anything else: an array of tables ("Unsupported array
// type encountered." — [[shape.part]], on bed / nightstand / toilet since 2026-11-15) or an empty array ("Empty arrays
// are not supported." — hood). A whole-file load then fails for a valid manifest, and every live countable run printed
// MANIFEST NOT LOADED while the textual readers (back panel, shape parts, class prior) read the same file fine. So the
// whole-file reads parse with toml++ (the parser ConfigLoader itself wraps) and look keys up by dotted path. Throws
// with the parser's reason (file, line) on an unreadable or malformed file — callers print it, never swallow it.
inline toml::table parse_manifest(const std::string& path)
{
    try { return toml::parse_file(path); }
    catch (const toml::parse_error& e)
    {
        const auto& b = e.source().begin;
        throw std::runtime_error(std::format("{}:{}:{}: {}", path, b.line, b.column, e.description()));
    }
}

// ─── OF1: `counter_top` IS RETIRED ─────────────────────────────────────────────────────────────────────────────────────────
// Its constant z_base_m (a worktop height written into a class manifest) is what `rests_on` replaces: the base of an object that
// stands on furniture is the top of WHATEVER it stands on, a per-instance belief read from the support's own published top. No
// shipped manifest used counter_top. One declaring it is REFUSED (not read as floor_anchored, not ignored) with a message naming
// the replacement. Shared by load_geometry (concept_manifest.h) and load_support_block below, so both readers refuse alike.
inline void refuse_retired_support(std::string_view support, const std::string& path)
{
    if (support == "counter_top")
        throw std::runtime_error(std::format("{}: [model.geometry] support = \"counter_top\" is RETIRED (OF1, 2026-12-09): its constant "
                                             "z_base_m is replaced by support = \"rests_on\" with a [model.support] block (the base is the "
                                             "top of whatever surface the object rests on, a per-instance belief) — declare rests_on", path));
}

// ─── OF1: [model.support] — what a `rests_on` object may stand on, as PROBABILITIES ─────────────────────────────────────────
//
// Read by the support mixture (countable_concept/src/countable_support_mixture.h). π_k = P(the object RESTS ON k): the floor
// (floor_prior), one broad surface no agent models (unmodelled_prior, top ~ N(unmodelled_mean_m, unmodelled_sd_m²)), and the
// support nodes of each class in `on`, which share the rest evenly: π per `on` class = (1 − floor_prior − unmodelled_prior)/|on|
// (on_class_prior()). The engine matches a node to a class by name.starts_with(cls + "_"). π is a probability of resting on k,
// never a prior per square metre: the footprint likelihood (mass_k / A_k for a node, 1 / A_room for the floor and the unmodelled
// surface) carries the area.
//   own_height_*        the object's own height (its top minus its base), the class height prior shifted by the base per instance.
//   room_area_prior_m2  A_room when the room node's area is unknown — the floor and unmodelled likelihood 1/A_room needs SOME area,
//                       and a documented class-level prior is honest where a silent constant would not be. Each real class must
//                       cite it (a generic room-size survey), never measure it on a graded room.
//   switch_hazard_per_s λ of step()'s HMM (re-draw the support with probability 1 − e^(−λ·dt)). ★UNUSED BY THE ENGINE: the engine's
//                       xy and H beliefs are cumulative, so it calls readout() each tick and never step() (which is kept for a
//                       future per-observation evidence path). It is kept REQUIRED anyway: the plan's interface and its move-off-
//                       the-table test (Task 10 case 5) are stated in it, and a class that declares rests_on should say how often
//                       its object changes surface — dropping it now and re-adding it with that path would leave every class
//                       manifest written in between silently without it.
// ★A rests_on manifest must NOT carry the prose mirror `support = "..."` in [model] (every other manifest does): in TOML
// `model.support` is then this table, and a string of the same name fails the parse ("cannot redefine existing string
// 'model.support' as table"). [model.geometry].support is the authoritative statement.
// ALL keys are required when [model.geometry] support = "rests_on" (a missing one throws, naming it); the block is IGNORED for
// any other support. Numbers come from toml++, which parses them itself (locale-free: CLAUDE.md, 0.80 under es_ES stays 0.80).
struct SupportBlock
{
    std::vector<std::string> on;        // support classes (node-name prefixes)
    float floor_prior         = 0.0f;   // P(rests on the floor)
    float unmodelled_prior    = 0.0f;   // P(rests on a surface no agent models)
    float switch_hazard_per_s = 0.0f;   // λ (step() only; unused by the engine — see above)
    float unmodelled_mean_m   = 0.0f;   // the unmodelled surface's top, mean (m above the floor)
    float unmodelled_sd_m     = 0.0f;   // … and its sd (m)
    float own_height_mean_m   = 0.0f;   // the object's own height (top − base), mean (m)
    float own_height_sd_m     = 0.0f;   // … and its sd (m)
    float room_area_prior_m2  = 0.0f;   // A_room when the room's area is unknown (m²)

    // π of each support node class: the mass left after the floor and the unmodelled surface, split evenly over `on`.
    [[nodiscard]] float on_class_prior() const
    { return (1.0f - floor_prior - unmodelled_prior) / static_cast<float>(on.size()); }
};

// The [model.support] block of a `rests_on` manifest; nullopt when the class does not rest on anything (the block is ignored then).
// Throws std::runtime_error, naming the file and the key, on an unreadable manifest, on support = "counter_top" (retired), on a
// rests_on manifest without the block or with a key missing, and on values that are not a probability distribution / a positive
// spread / a positive area — a statement that cannot be a prior, not a tuning choice.
inline std::optional<SupportBlock> load_support_block(const std::string& path)
{
    const toml::table m = parse_manifest(path);
    const std::string support = m.at_path("model.geometry.support").value_or(std::string{});
    refuse_retired_support(support, path);
    if (support != "rests_on") return std::nullopt;
    const auto* blk = m.at_path("model.support").as_table();
    if (blk == nullptr)
        throw std::runtime_error(std::format("{}: support = \"rests_on\" but there is no [model.support] block — a rests_on class must "
                                             "declare what it may rest on and with what probability (on, floor_prior, unmodelled_prior, "
                                             "unmodelled_mean_m, unmodelled_sd_m, own_height_mean_m, own_height_sd_m, room_area_prior_m2, "
                                             "switch_hazard_per_s)", path));
    const auto num = [&](const char* key) -> float
    {
        const auto v = blk->at_path(key).value<double>();
        if (not v or not std::isfinite(*v))
            throw std::runtime_error(std::format("{}: [model.support] {} is missing or not a number (required for rests_on)", path, key));
        return static_cast<float>(*v);
    };
    SupportBlock b;
    const auto* on = blk->at_path("on").as_array();
    if (on == nullptr or on->empty())
        throw std::runtime_error(std::format("{}: [model.support] on is missing or empty (required for rests_on: the support classes)", path));
    for (const auto& e : *on)
    {
        const auto s = e.value<std::string>();
        if (not s or s->empty())
            throw std::runtime_error(std::format("{}: [model.support] on must list non-empty class names", path));
        if (std::ranges::contains(b.on, *s))
            throw std::runtime_error(std::format("{}: [model.support] on lists '{}' twice (it would get two shares of the prior)", path, *s));
        b.on.push_back(*s);
    }
    b.floor_prior         = num("floor_prior");
    b.unmodelled_prior    = num("unmodelled_prior");
    b.switch_hazard_per_s = num("switch_hazard_per_s");
    b.unmodelled_mean_m   = num("unmodelled_mean_m");
    b.unmodelled_sd_m     = num("unmodelled_sd_m");
    b.own_height_mean_m   = num("own_height_mean_m");
    b.own_height_sd_m     = num("own_height_sd_m");
    b.room_area_prior_m2  = num("room_area_prior_m2");
    // The axioms of what each number IS (a probability, a spread, an area, a rate), not cut-offs on their values.
    if (not (b.floor_prior >= 0.0f and b.unmodelled_prior >= 0.0f and b.floor_prior + b.unmodelled_prior < 1.0f))
        throw std::runtime_error(std::format("{}: [model.support] floor_prior {} and unmodelled_prior {} must be ≥ 0 and sum below 1 (the "
                                             "rest is P(rests on an `on` class))", path, b.floor_prior, b.unmodelled_prior));
    if (not (b.unmodelled_sd_m > 0.0f and b.own_height_sd_m > 0.0f and b.own_height_mean_m > 0.0f and b.room_area_prior_m2 > 0.0f
             and b.switch_hazard_per_s >= 0.0f))
        throw std::runtime_error(std::format("{}: [model.support] unmodelled_sd_m, own_height_mean_m, own_height_sd_m and room_area_prior_m2 "
                                             "must be > 0 and switch_hazard_per_s ≥ 0", path));
    return b;
}

}  // namespace rc::manifest
