// door_permanence.h — DU1: the door's PERMANENCE hyperprior from door.concept.toml [prior.permanence] into DoorConfig.
// Qt-free, shared by the agent (load_door_config) and tools/door_replay, so both run the same hyperprior.
// The block is the volatility's hyperprior (common/ai_belief/volatility.h): Q is inferred around q₀ = r·T₀·M.
#pragma once

#include <print>
#include <string>

#include "door_config.h"
#include "../../common/concept_manifest/permanence.h"   // rc::manifest::permanence (SHARED, toml++)

namespace rc::door
{
// Malformed block ⇒ throws std::runtime_error (the caller refuses to start). An ABSENT block or an unreadable manifest keeps the
// compiled-in defaults (DoorConfig's, = this branch's manifest values) and says so LOUDLY: an agent launched from a checkout whose
// common/ predates DU1 (run_crossing.sh runs agents from the main checkout's directory) must still start, on the same numbers.
inline void apply_door_permanence(DoorConfig& out, const std::string& path)
{
    std::optional<rc::manifest::Permanence> p;
    try { p = rc::manifest::permanence(path); }
    catch (const std::runtime_error& e)
    {
        if (std::string(e.what()).find("[prior.permanence]") != std::string::npos) throw;   // a malformed block: refuse
        std::print("[manifest] door ⚠ {} unreadable ({}) — PERMANENCE NOT LOADED, compiled-in defaults: {:g} moves/day, {:g} m\n",
                   path, e.what(), out.door_move_rate_per_day, out.door_move_scale_m);
        return;
    }
    if (not p.has_value())
    {
        std::print("[manifest] door ⚠ {} has no [prior.permanence] — PERMANENCE NOT LOADED, compiled-in defaults: {:g} moves/day, {:g} m\n",
                   path, out.door_move_rate_per_day, out.door_move_scale_m);
        return;
    }
    out.door_move_rate_per_day = p->move_rate_per_day;
    out.door_move_scale_m      = p->move_scale_m;
    out.door_permanence_source = p->source;
    std::print("[manifest] door ✓ permanence {:g} moves/day, move scale {:g} m (volatility hyperprior)\n",
               out.door_move_rate_per_day, out.door_move_scale_m);
}
}  // namespace rc::door
