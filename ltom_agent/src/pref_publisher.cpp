#include "pref_publisher.h"
#include "../../common/preferences/preference_graph.h"

#include <algorithm>
#include <map>
#include <print>
#include <ranges>

namespace ltom
{
PrefPublisher::PrefPublisher(std::shared_ptr<DSR::DSRGraph> G) : G_(std::move(G)) {}

void PrefPublisher::warn_once(const std::string& name, const char* what)
{
    if (warned_.insert(name + "|" + what).second) std::println(stderr, "[ltom] preference node {}: {}", name, what);
}

void PrefPublisher::write(DSR::Node& n, const rc::pref::PlacePreference& p)
{
    G_->add_or_modify_attrib_local<pref_kind_att>(n, std::string(rc::pref::kind_name(p.kind)));
    G_->add_or_modify_attrib_local<pref_target_att>(n, p.target);
    G_->add_or_modify_attrib_local<pref_precision_att>(n, rc::pref::precision_nats(p.level));
    G_->add_or_modify_attrib_local<pref_level_att>(n, std::string(rc::pref::level_name(p.level)));
    G_->add_or_modify_attrib_local<pref_scope_att>(n, std::string(rc::pref::scope_name(p.scope)));
    G_->add_or_modify_attrib_local<pref_words_att>(n, p.words);
    G_->add_or_modify_attrib_local<pref_said_ms_att>(n, static_cast<std::uint64_t>(p.said_ms));
}

static bool same(const rc::pref::PlacePreference& a, const rc::pref::PlacePreference& b)
{
    return a.kind == b.kind and a.target == b.target and a.level == b.level and a.scope == b.scope and a.words == b.words
           and a.said_ms == b.said_ms;
}

void PrefPublisher::sync(std::span<const rc::pref::PlacePreference> want)
{
    // What the graph holds now, by place (the graph, not a cache: a leftover of a previous run is reconciled too).
    std::map<std::string, DSR::Node> held;
    std::set<std::string> names;
    for (auto& n : G_->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(rc::pref::kNodePrefix)) continue;
        names.insert(n.name());
        const auto p = rc::pref::read_preference_node(*G_, n);
        const std::string key = p ? rc::pref::pref_key(p->kind, p->target) : "?" + n.name();
        if (held.contains(key)) { G_->delete_node(n.id()); names.erase(n.name()); continue; }   // a duplicate place
        held.emplace(key, std::move(n));
    }
    std::set<std::string> wanted;
    for (const auto& p : want)
    {
        const std::string key = rc::pref::pref_key(p.kind, p.target);
        wanted.insert(key);
        if (const auto it = held.find(key); it != held.end())
        {
            const auto now = rc::pref::read_preference_node(*G_, it->second);
            if (now and same(*now, p)) continue;
            write(it->second, p);
            if (not G_->update_node(it->second)) warn_once(it->second.name(), "update_node failed");
            continue;
        }
        std::string name;
        for (int i = 0; name.empty(); ++i)
            if (const auto c = std::string(rc::pref::kNodePrefix) + std::to_string(i); not names.contains(c)) name = c;
        const auto root = G_->get_node("root");
        if (not root) { warn_once(name, "no root node"); return; }
        auto n = DSR::Node::create<metaconcept_node_type>(name);
        G_->add_or_modify_attrib_local<parent_att>(n, root->id());
        G_->add_or_modify_attrib_local<level_att>(n, 1);
        write(n, p);
        const auto id = G_->insert_node(n);
        if (not id) { warn_once(name, "insert_node failed"); continue; }
        names.insert(name);
        G_->insert_or_assign_edge(DSR::Edge::create<has_edge_type>(root->id(), *id));
    }
    for (const auto& [key, n] : held)
        if (not wanted.contains(key)) G_->delete_node(n.id());
}
}
