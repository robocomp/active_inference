/*
 * countable_sections.h — refuse a config written for one of the pre-countable clones.
 *
 * nightstand_concept / bed_concept / toilet_concept each had their own [<X>Model] / [<X>Concept] sections. The
 * countable reader reads only [Model] / [Concept], and every key is optional, so an unmigrated config would start
 * with EVERY tuned value silently replaced by a code default. A section name is not a belief: there is no model term
 * for it, so this is a plain structural check — it names the section and points at the key map.
 *
 * Needs only RoboComp's ConfigLoader (no Qt / DSR), so a standalone test can include it.
 */
#pragma once

#include <ConfigLoader/ConfigLoader.h>

#include "countable_config_error.h"   // rc::CountableConfigError
#include "countable_beam_config.h"    // rc::beam_config_problem

#include <algorithm>
#include <array>
#include <utility>
#include <cmath>
#include <optional>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace rc {

// The first (alphabetically, so the message is deterministic) top-level section whose name ends in "Model" or
// "Concept" and is not exactly [Model] / [Concept]; nullopt when there is none.
inline std::optional<std::string> pre_countable_section(const ConfigLoader& cfg)
{
    std::vector<std::string> found;
    for (const std::string_view k : cfg.getKeys())
    {
        const std::string_view sec = k.substr(0, k.find('.'));
        if (sec.size() == k.size()) continue;   // a key outside any section
        if ((sec.ends_with("Model") or sec.ends_with("Concept")) and sec != "Model" and sec != "Concept")
            found.emplace_back(sec);
    }
    if (found.empty()) return std::nullopt;
    return *std::ranges::min_element(found);
}

// Throw rc::CountableConfigError (main prints it and exits non-zero) when the config still uses a pre-countable section.
inline void refuse_pre_countable_config(const ConfigLoader& cfg)
{
    if (const auto sec = pre_countable_section(cfg))
        throw CountableConfigError(std::format("config uses pre-countable section [{}] — see countable_concept/KEYMAP.md\n", *sec));
}

// Keys whose model term was REMOVED, refused rather than silently ignored (every key is optional, so a stale one would otherwise
// read as if it still acted). WD3 (owner 2026-12-04, "Remove it"): the wall-parallel yaw term; yaw relative to the room is the
// class room-axis prior (Model.RoomAxisStdDeg / [prior.alignment]).
// BB2 (2026-12-06): the binary "be-still-to-update" gate's ON switch. Round 3 restored the gate in the UPDATE path (the split; its
// AI2Still* / AI2MovingUpdateCenterRadius keys are live again); its switch is now Model.BB2ContinuousUpdate (the inverse).
inline constexpr std::string_view kBb2Gate =
    "replaced by Model.BB2ContinuousUpdate (its inverse; default false = the gate on moving frames' updates, BB2 round 3)";
// (BB2 round 4: MotionCm{Pos,Size,Yaw}Gain and AI2AngLeverM are LIVE again — BASE's tuned common-mode is the default update
// path's; only the flagged continuous path replaces it with the measured timing model.)
// XP1 (owner 2026-12-09): the obj_exist_prob switch. Every class states P(exists) on its node, always; a config that still sets the
// key (either value) is refused so that a `false` cannot silently read as "this class states nothing".
// EG1 (2026-12-09): the constant verification floor and its trigger. A look's existence value is now I(E;Y) from P(exists) and the
// face's P(detect) (common/existence_belief/existence_information.h), so the floor's gain, the pixel-count surprise that armed it
// and that surprise's smoothing have no term left to set.
inline constexpr std::string_view kEg1Verify =
    "the verification floor was removed (EG1); a look's existence value is I(E;Y) from P(exists) and the face's P(detect)";
inline constexpr std::string_view kGf1Gate =
    "the hard gate was replaced by a model term (GF1): ego-motion is the interaction-matrix variance in the update (no be-still gate), a "
    "border-clipped mask censors the observed top (no truncation gate), the per-frame innovation likelihood (rate = the detection table, spread = the association gate) replaced the step guard";
inline constexpr std::array<std::pair<std::string_view, std::string_view>, 12> kRetiredKeys{{
    {"Model.AI2WallParallelPrecision", "the wall-parallel yaw term was removed (WD3); yaw relative to the room is Model.RoomAxisStdDeg"},
    {"Model.AI2MotionConfirmOnly", kBb2Gate},
    {"Concept.PublishExistProb", "obj_exist_prob = P(exists) is published by every class, always (XP1)"},
    {"Model.ExistenceVerifyGain", kEg1Verify},
    {"Model.ExistenceVerifySurprise", kEg1Verify},
    {"Model.VerifySurpriseSmooth", kEg1Verify},
    {"Model.AI2StillLinMps", kGf1Gate},
    {"Model.AI2StillAngRadps", kGf1Gate},
    {"Model.AI2StillDotd", kGf1Gate},
    {"Model.AI2MovingUpdateCenterRadius", kGf1Gate},
    {"Model.AI2TruncGateFrac", kGf1Gate},
    {"Model.MaxStepM", kGf1Gate},
}};
inline std::optional<std::string> retired_key(const ConfigLoader& cfg)
{
    for (const auto& [k, why] : kRetiredKeys)
        if (cfg.exists(std::string(k))) return std::format("{}: {}", k, why);
    return std::nullopt;
}
inline void refuse_retired_keys(const ConfigLoader& cfg)
{
    if (const auto r = retired_key(cfg))
        throw CountableConfigError(std::format("config sets a retired key — {}; remove it\n", *r));
}
// beam_config_problem (the smooth-beam config validation) lives in countable_beam_config.h (pure, shared with the belief).

// The same check on a loaded config, at the Helios range sigma kHeliosRangeSigmaM (the value the fitter builds the beam density
// with). Does nothing unless Model.LidarMeasuresOnGated is true. A missing MaskPixelErrorRate reads as 0 => refused.
inline void refuse_bad_beam_config(const ConfigLoader& cfg)
{
    const auto get = [&](const char* k, double def) {
        try { return cfg.exists(k) ? cfg.get<double>(k) : def; } catch (...) { return def; }
    };
    bool on = false;
    try { on = cfg.exists("Model.LidarMeasuresOnGated") and cfg.get<bool>("Model.LidarMeasuresOnGated"); } catch (...) {}
    if (not on) return;
    if (const auto why = beam_config_problem(get("Model.MaskPixelErrorRate", 0.0), get("Model.LidarPrecision", 0.0),
                                             get("Model.LidarRobustCM", 0.05), kHeliosRangeSigmaM))
        throw CountableConfigError(std::format("config: {} — refusing to start\n", *why));
    if (const auto why = floor_sigma_problem(get("Model.FloorSigmaM", 0.0)))   // missing ⇒ 0 ⇒ refused (no default)
        throw CountableConfigError(std::format("config: {} — refusing to start\n", *why));
    if (const auto why = model_sigma_problem(get("Model.ModelSigmaM", 0.010)))   // the loader's own default is 0.010
        throw CountableConfigError(std::format("config: {} — refusing to start\n", *why));
}

}  // namespace rc
