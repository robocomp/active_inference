// Offline test of src/pref_publisher.h + common/preferences/preference_graph.h: a standalone DSR graph on the private
// DDS domain 63, seeded from ltom_root.json. No fleet, no viewer.
#include "../src/pref_publisher.h"
#include "../src/human.h"
#include "../src/repertory.h"
#include "../../common/preferences/preference_graph.h"
#include "../../common/owned_nodes/owned_nodes.h"

#include <limits>
#include <memory>
#include <optional>
#include <print>

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

using rc::pref::Kind; using rc::pref::Level; using rc::pref::Scope; using rc::pref::PlacePreference;

namespace
{
struct Fixture
{
    std::shared_ptr<DSR::DSRGraph> G;
    std::unique_ptr<ltom::PrefPublisher> pub;
    Fixture()
    {
        G = std::make_shared<DSR::DSRGraph>("ltom_test", 63, std::string(LTOM_ROOT_JSON), true, static_cast<int8_t>(63), DSR::Queue);
        pub = std::make_unique<ltom::PrefPublisher>(G);
    }
    int count()
    {
        int c = 0;
        for (const auto& n : G->get_nodes_by_type("metaconcept")) c += n.name().starts_with("ltom_pref_");
        return c;
    }
};
const PlacePreference kNever3{.kind = Kind::avoid_room, .target = "room_3", .level = Level::never, .scope = Scope::always,
                              .words = "never go into the bathroom", .said_ms = 1794420000000};
const PlacePreference kDoor2{.kind = Kind::avoid_door, .target = "door_2", .level = Level::rather, .scope = Scope::now,
                             .words = "rather not door_2", .said_ms = 1794420001000};
}   // namespace

static void test_published_and_read()
{
    Fixture f;
    f.pub->sync(std::vector{kNever3, kDoor2});
    CHECK(f.count() == 2);
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 2);
    const auto it = std::ranges::find_if(got, [](const PlacePreference& p) { return p.target == "room_3"; });
    CHECK(it != got.end());
    if (it != got.end())
        CHECK(it->kind == Kind::avoid_room and it->level == Level::never and it->scope == Scope::always
              and it->words == "never go into the bathroom" and it->said_ms == 1794420000000);
    const auto n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_precision_att>(*n) == 20.f);
}
static void test_retracted_removed()
{
    Fixture f;
    f.pub->sync(std::vector{kNever3, kDoor2});
    f.pub->sync(std::vector{kDoor2});
    CHECK(f.count() == 1);
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 1 and got[0].target == "door_2");
    f.pub->sync({});
    CHECK(f.count() == 0);
}
static void test_repeatable_no_duplicates()
{
    Fixture f;
    for (int i = 0; i < 3; ++i) f.pub->sync(std::vector{kNever3});
    CHECK(f.count() == 1);
    auto stronger = kNever3; stronger.level = Level::dont;   // the same place, a new level: updated in place
    f.pub->sync(std::vector{stronger});
    CHECK(f.count() == 1);
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 1 and got[0].level == Level::dont);
}
static void test_session_pref_removed_when_chat_gone()
{
    Fixture f;
    ltom::Repertory r(3000);
    ltom::HumanBook b;
    b.apply(ltom::Claim{ltom::ClaimKind::prefers, "avoid_door|door_2|rather|now", 0, "rather not door_2", 1}, r, 1000);
    f.pub->sync(b.active_preferences());
    CHECK(f.count() == 1);
    CHECK(not f.G->get_node("chat_intention").has_value());
    b.drop_session_preferences();   // what the worker does while no chat_intention is on the graph
    f.pub->sync(b.active_preferences());
    CHECK(f.count() == 0);
}
static void test_pref_matches_live_room_by_room_id()
{
    Fixture f;
    auto room = DSR::Node::create<room_node_type>("room_A");
    f.G->add_or_modify_attrib_local<room_id_att>(room, std::uint64_t{3});
    f.G->add_or_modify_attrib_local<parent_att>(room, f.G->get_node("root")->id());
    f.G->add_or_modify_attrib_local<level_att>(room, 1);
    const auto rid = f.G->insert_node(room);
    CHECK(rid.has_value());
    f.pub->sync(std::vector{kNever3});
    const auto prefs = rc::pref::load_place_preferences(*f.G);
    const auto key = rc::pref::live_room_key(*f.G, *rid);
    CHECK(key == std::optional<std::uint64_t>(3));
    CHECK(rc::pref::place_cost_nats(prefs, rc::pref::Place{.room_key = key}) == 20.f);
}
static void test_stale_sweep()
{
    Fixture f;
    f.pub->sync(std::vector{kNever3, kDoor2});
    CHECK(rc::owned::remove_instance_nodes(*f.G, ltom::kPrefSpec) == 2);
    CHECK(f.count() == 0);
}
static void test_publishes_pref_value()
{
    Fixture f;
    PlacePreference sp{.kind = Kind::max_speed, .target = "self", .level = Level::dont, .scope = Scope::always,
                       .words = "slower", .said_ms = 5, .value = 0.3f};
    f.pub->sync(std::vector{sp});
    const auto n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_value_att>(*n) == 0.3f);
    CHECK(n.has_value() and not f.G->get_attrib_by_name<pref_radius_att>(*n).has_value());
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 1 and got[0].value == 0.3f and got[0].radius == 0.f);
}
static void test_clearance_target_follows_live_node()
{
    Fixture f;
    const PlacePreference c{.kind = Kind::clearance, .target = "mem:7", .level = Level::dont, .scope = Scope::always,
                            .words = "keep away from the table", .said_ms = 9, .value = 1.0f};
    ltom::Repertory r(3000);
    ltom::Sighting s; s.uid = 7; s.cls = "table"; s.name = "table_3"; s.room_key = 1;
    r.observe(std::vector{s}, {}, {7}, 1000);
    const auto live = [&r](std::uint64_t uid) { return r.live_name_for_memory(uid); };
    f.pub->sync(std::vector{c}, live);
    auto n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_target_att>(*n) == std::string("table_3"));
    f.pub->sync(std::vector{c}, [](std::uint64_t) { return std::string{}; });   // no mapping: the node stays, target ""
    CHECK(f.count() == 1);
    n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_target_att>(*n) == std::string(""));
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_value_att>(*n) == 1.0f);
}
static void test_slow_near_follows_the_chair()
{
    Fixture f;
    const PlacePreference c{.kind = Kind::slow_near, .target = "mem:41", .level = Level::dont, .scope = Scope::always,
                            .words = "slow near the chair", .said_ms = 11, .value = 0.3f, .radius = 1.f};
    ltom::Repertory r(3000);
    ltom::Sighting s; s.uid = 41; s.cls = "chair"; s.name = "chair_3"; s.room_key = 1;
    r.observe(std::vector{s}, {}, {41}, 1000);
    const auto live = [&r](std::uint64_t uid) { return r.live_name_for_memory(uid); };
    f.pub->sync(std::vector{c}, live);
    auto n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_target_att>(*n) == std::string("chair_3"));
    // restart: the memory is gone from the graph, a new live uid (chair_9) continues it
    ltom::Sighting s2; s2.uid = 90; s2.cls = "chair"; s2.name = "chair_9"; s2.room_key = 1;
    r.observe(std::vector{s2}, {}, {90}, 9000);
    r.record_link(41, 90, 9000);
    f.pub->sync(std::vector{c}, live);
    CHECK(f.count() == 1);
    n = f.G->get_node("ltom_pref_0");
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_target_att>(*n) == std::string("chair_9"));
    CHECK(n.has_value() and f.G->get_attrib_by_name<pref_value_att>(*n) == 0.3f
          and f.G->get_attrib_by_name<pref_radius_att>(*n) == 1.f);
}
static void test_forget_restores_speed()
{
    Fixture f;
    ltom::Repertory r(3000);
    ltom::HumanBook b;
    const PlacePreference sp{.kind = Kind::max_speed, .target = "self", .level = Level::dont, .scope = Scope::always,
                             .words = "slower", .said_ms = 5, .value = 0.3f};
    CHECK(b.apply(ltom::Claim{ltom::ClaimKind::prefers, rc::pref::encode_claim(sp), 0, "slower", 1}, r, 1000).text == "recorded");
    f.pub->sync(b.active_preferences());
    CHECK(f.count() == 1);
    CHECK(b.apply(ltom::Claim{ltom::ClaimKind::forget, "pref:max_speed:self", 0, "forget", 2}, r, 2000).text == "recorded");
    f.pub->sync(b.active_preferences());
    CHECK(f.count() == 0 and not f.G->get_node("ltom_pref_0").has_value());
}
static void test_clearance_forgotten_by_the_key_the_chat_builds()
{
    Fixture f;
    ltom::Repertory r(3000);
    ltom::HumanBook b;
    const PlacePreference c{.kind = Kind::clearance, .target = "mem:7", .level = Level::dont, .scope = Scope::always,
                            .words = "keep away from the table", .said_ms = 9, .value = 1.0f};
    CHECK(b.apply(ltom::Claim{ltom::ClaimKind::prefers, rc::pref::encode_claim(c), 0, c.words, 1}, r, 1000).text == "recorded");
    ltom::Sighting s; s.uid = 7; s.cls = "table"; s.name = "table_3"; s.room_key = 1;
    r.observe(std::vector{s}, {}, {7}, 1000);
    const auto live = [&r](std::uint64_t uid) { return r.live_name_for_memory(uid); };
    f.pub->sync(b.active_preferences(), live);
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 1 and got[0].target == "table_3" and got[0].object_uid == 7);
    const std::string key = got.empty() ? std::string{} : rc::pref::pref_identity_key(got[0]);   // language_agent's forget key
    CHECK(key == "pref:clearance:mem:7");
    CHECK(b.apply(ltom::Claim{ltom::ClaimKind::forget, key, 0, "forget", 2}, r, 2000).text == "recorded");
    f.pub->sync(b.active_preferences(), live);
    CHECK(f.count() == 0);
}

// A node another (or a buggy) writer put on the shared, persistent graph, bypassing decode_claim: a motion value or a
// slow_near radius that is zero, negative or not finite. The reader must refuse it (the costs divide by both).
static void put_raw_motion_node(Fixture& f, const std::string& name, const std::string& kind, float value, std::optional<float> radius)
{
    auto n = DSR::Node::create<metaconcept_node_type>(name);
    f.G->add_or_modify_attrib_local<parent_att>(n, f.G->get_node("root")->id());
    f.G->add_or_modify_attrib_local<level_att>(n, 1);
    f.G->add_or_modify_attrib_local<pref_kind_att>(n, kind);
    f.G->add_or_modify_attrib_local<pref_target_att>(n, std::string("self"));
    f.G->add_or_modify_attrib_local<pref_level_att>(n, std::string("dont"));
    f.G->add_or_modify_attrib_local<pref_scope_att>(n, std::string("always"));
    f.G->add_or_modify_attrib_local<pref_value_att>(n, value);
    if (radius) f.G->add_or_modify_attrib_local<pref_radius_att>(n, *radius);
    f.G->insert_node(n);
}
static void test_graph_reader_rejects_non_positive_values()
{
    Fixture f;
    put_raw_motion_node(f, "ltom_pref_90", "max_speed", 0.f, std::nullopt);
    put_raw_motion_node(f, "ltom_pref_91", "clearance", 0.f, std::nullopt);
    put_raw_motion_node(f, "ltom_pref_92", "max_turn_rate", -0.5f, std::nullopt);
    put_raw_motion_node(f, "ltom_pref_93", "slow_near", 0.3f, 0.f);
    put_raw_motion_node(f, "ltom_pref_94", "slow_near", 0.3f, -1.f);
    put_raw_motion_node(f, "ltom_pref_95", "max_speed", std::numeric_limits<float>::quiet_NaN(), std::nullopt);
    put_raw_motion_node(f, "ltom_pref_96", "slow_near", 0.3f, std::nullopt);   // slow_near with no radius at all
    CHECK(f.count() == 7);
    CHECK(rc::pref::load_place_preferences(*f.G).empty());
    put_raw_motion_node(f, "ltom_pref_97", "slow_near", 0.3f, 1.f);              // the well-formed one is still read
    const auto got = rc::pref::load_place_preferences(*f.G);
    CHECK(got.size() == 1 and got[0].kind == Kind::slow_near and got[0].value == 0.3f and got[0].radius == 1.f);
}

int main()
{
    test_published_and_read();
    test_retracted_removed();
    test_repeatable_no_duplicates();
    test_session_pref_removed_when_chat_gone();
    test_pref_matches_live_room_by_room_id();
    test_stale_sweep();
    test_publishes_pref_value();
    test_clearance_target_follows_live_node();
    test_slow_near_follows_the_chair();
    test_forget_restores_speed();
    test_clearance_forgotten_by_the_key_the_chat_builds();
    test_graph_reader_rejects_non_positive_values();
    if (failures == 0) std::println("test_pref_publisher: all passed");
    return failures == 0 ? 0 : 1;
}
