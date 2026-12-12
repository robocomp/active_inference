#include "pref_publisher.h"
#include "../../common/preferences/preference_graph.h"

#include <algorithm>
#include <charconv>
#include <format>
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
    if (rc::pref::is_motion_kind(p.kind)) G_->add_or_modify_attrib_local<pref_value_att>(n, p.value);
    if (p.object_uid != 0) G_->add_or_modify_attrib_local<object_uid_att>(n, p.object_uid);
    if (p.kind == rc::pref::Kind::slow_near) G_->add_or_modify_attrib_local<pref_radius_att>(n, p.radius);
}

namespace
{
bool follows_object(rc::pref::Kind k) { return k == rc::pref::Kind::clearance or k == rc::pref::Kind::slow_near; }

// The place a preference holds on the graph: its stable identity (a clearance / slow_near's published target is only the
// live node's name, which changes or is empty as the object comes and goes).
std::string place_key(const rc::pref::PlacePreference& p) { return rc::pref::pref_identity_key(p); }

// "mem:<uid>" -> the live node's name ("" when not live); anything else unchanged.
rc::pref::PlacePreference resolved(rc::pref::PlacePreference p, const PrefPublisher::LiveName& live_name)
{
    if (not follows_object(p.kind) or not p.target.starts_with("mem:")) return p;
    std::uint64_t uid = 0;
    const auto digits = std::string_view(p.target).substr(4);
    const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), uid);
    const bool ok = ec == std::errc{} and ptr == digits.data() + digits.size();
    p.object_uid = ok ? uid : 0;
    p.target = (ok and live_name) ? live_name(uid) : std::string{};
    return p;
}
}   // namespace

static bool same(const rc::pref::PlacePreference& a, const rc::pref::PlacePreference& b)
{
    return a.kind == b.kind and a.target == b.target and a.level == b.level and a.scope == b.scope and a.words == b.words
           and a.said_ms == b.said_ms and a.value == b.value and a.radius == b.radius and a.object_uid == b.object_uid;
}

void PrefPublisher::sync(std::span<const rc::pref::PlacePreference> want_in, const LiveName& live_name)
{
    std::vector<rc::pref::PlacePreference> want;
    for (const auto& p : want_in) want.push_back(resolved(p, live_name));
    // What the graph holds now, by place (the graph, not a cache: a leftover of a previous run is reconciled too).
    std::map<std::string, DSR::Node> held;
    std::set<std::string> names;
    for (auto& n : G_->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(rc::pref::kNodePrefix)) continue;
        names.insert(n.name());
        const auto p = rc::pref::read_preference_node(*G_, n);
        const std::string key = p ? place_key(*p) : "?" + n.name();
        if (held.contains(key)) { G_->delete_node(n.id()); names.erase(n.name()); continue; }   // a duplicate place
        held.emplace(key, std::move(n));
    }
    std::set<std::string> wanted;
    for (const auto& p : want)
    {
        const std::string key = place_key(p);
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
