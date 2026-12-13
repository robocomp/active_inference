// Preference nodes: LTOM's copy of the person's ACTIVE place preferences on the WORKING graph, where the controller and
// language_agent can read them (they cannot read the memory graph, domain 5). One `metaconcept` `ltom_pref_<n>` per
// preference, under `root` by a `has` edge (no RT: a preference has no pose), attributes pref_* (cortex dsr_attr_name.h).
// Reader: common/preferences/preference_graph.h. Main thread only.
#pragma once
#include "../../common/owned_nodes/owned_nodes.h"
#include "../../common/preferences/place_preferences.h"

#include <dsr/api/dsr_api.h>

#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string>

namespace ltom
{
inline const rc::owned::Spec kPrefSpec{.agent = "ltom_agent", .name_prefix = "ltom_pref_", .node_types = {"metaconcept"},
                                       .legacy_parent_types = {}, .affordance_prefix = {}};

class PrefPublisher
{
public:
    explicit PrefPublisher(std::shared_ptr<DSR::DSRGraph> G);
    /// Make the graph hold exactly `want`: one node per (kind, target), updated in place when its level/words change,
    /// deleted when no longer wanted. Writes only on change; touches only metaconcept nodes named ltom_pref_*.
    /// `live_name` maps a memory uid to the live node that continues it ("" = not live): a clearance / slow_near preference
    /// names its object as "mem:<uid>" (stable across restarts) and is published with that live node's name as its target.
    using LiveName = std::function<std::string(std::uint64_t)>;
    void sync(std::span<const rc::pref::PlacePreference> want, const LiveName& live_name = {});

private:
    std::shared_ptr<DSR::DSRGraph> G_;
    std::set<std::string> warned_;
    void warn_once(const std::string& name, const char* what);
    void write(DSR::Node& n, const rc::pref::PlacePreference& p);
};
}
