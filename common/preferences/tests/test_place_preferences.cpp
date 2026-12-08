// Offline test of common/preferences/place_preferences.h (pure). Build+run: run_tests.sh
#include "../place_preferences.h"
#include <cassert>
#include <print>

using namespace rc::pref;

int main()
{
    int checks = 0;
    // precision_table
    assert(precision_nats(Level::rather) == 1.f and precision_nats(Level::dont) == 5.f and precision_nats(Level::never) == 20.f); ++checks;

    // claim_round_trip
    for (const Kind k : {Kind::avoid_room, Kind::prefer_room, Kind::avoid_door})
        for (const Scope s : {Scope::now, Scope::always})
        {
            const PlacePreference p{.kind = k, .target = k == Kind::avoid_door ? "door_2" : "room_3", .level = Level::dont, .scope = s};
            const auto d = decode_claim(encode_claim(p));
            assert(d.has_value() and d->kind == p.kind and d->target == p.target and d->level == p.level and d->scope == p.scope); ++checks;
        }
    assert(encode_claim(PlacePreference{.kind = Kind::avoid_room, .target = "room_3", .level = Level::never, .scope = Scope::always})
           == "avoid_room|room_3|never|always"); ++checks;

    // decode_rejects_unknown
    assert(not decode_claim("avoid_house|x|never|always").has_value()); ++checks;
    assert(not decode_claim("avoid_room|room_3|sometimes|always").has_value()); ++checks;
    assert(not decode_claim("avoid_room||never|always").has_value()); ++checks;
    assert(not decode_claim("avoid_room|room_3|never").has_value()); ++checks;

    assert(pref_key(Kind::avoid_room, "room_3") == "pref:avoid_room:room_3"); ++checks;
    assert(room_key_of("room_3") == std::optional<std::uint64_t>(3) and not room_key_of("door_3").has_value()
           and not room_key_of("room_") and not room_key_of("room_3x")); ++checks;

    // avoid_room_costs_only_there
    const std::vector<PlacePreference> never3{{.kind = Kind::avoid_room, .target = "room_3", .level = Level::never}};
    assert(place_cost_nats(never3, Place{.room_key = 3}) == 20.f); ++checks;
    assert(place_cost_nats(never3, Place{.room_key = 2}) == 0.f); ++checks;
    assert(place_cost_nats(never3, Place{}) == 0.f); ++checks;

    // prefer_room_costs_elsewhere
    const std::vector<PlacePreference> pref1{{.kind = Kind::prefer_room, .target = "room_1", .level = Level::rather}};
    assert(place_cost_nats(pref1, Place{.room_key = 2}) == 1.f); ++checks;
    assert(place_cost_nats(pref1, Place{.room_key = 1}) == 0.f); ++checks;
    assert(place_cost_nats(pref1, Place{}) == 0.f); ++checks;

    // avoid_door_per_door
    const std::vector<PlacePreference> door2{{.kind = Kind::avoid_door, .target = "door_2", .level = Level::never}};
    assert(place_cost_nats(door2, Place{.doors = {"door_2", "door_2"}}) == 40.f); ++checks;
    assert(place_cost_nats(door2, Place{.doors = {"door_1"}}) == 0.f); ++checks;

    // costs_add
    const std::vector<PlacePreference> both{{.kind = Kind::avoid_room, .target = "room_3", .level = Level::dont},
                                            {.kind = Kind::avoid_door, .target = "door_2", .level = Level::rather}};
    assert(place_cost_nats(both, Place{.room_key = 3, .doors = {"door_2"}}) == 6.f); ++checks;

    // line_names_rooms / line_empty
    const std::string line = preferences_line(both, {{"room_3", "bathroom"}});
    assert(line.starts_with("preferences: ")); ++checks;
    assert(line.contains("room_3 (\"bathroom\")") and line.contains("door_2")); ++checks;
    assert(preferences_line({}, {}).empty()); ++checks;

    // I2 (review): several prefer_room are ONE preference — zero in any preferred room, else the strongest one's precision
    const std::vector<PlacePreference> pref12{{.kind = Kind::prefer_room, .target = "room_1", .level = Level::dont},
                                              {.kind = Kind::prefer_room, .target = "room_2", .level = Level::rather}};
    assert(place_cost_nats(pref12, Place{.room_key = 1}) == 0.f); ++checks;
    assert(place_cost_nats(pref12, Place{.room_key = 2}) == 0.f); ++checks;
    assert(place_cost_nats(pref12, Place{.room_key = 3}) == 5.f); ++checks;

    // I1 (review): an offer at a door leads into the room beyond it: an avoided room there costs too
    assert(place_cost_nats(never3, Place{.room_key = 1, .beyond = {3}}) == 20.f); ++checks;
    assert(place_cost_nats(never3, Place{.room_key = 1, .beyond = {2}}) == 0.f); ++checks;
    assert(place_cost_nats(never3, Place{.room_key = 3, .beyond = {3}}) == 20.f); ++checks;   // once, not twice

    // I1: the room beyond a door, from the remembered passages (live door name or passage id; the far side of `near`)
    struct Pass { std::string id, room_a, room_b; std::optional<std::string> live_door; };
    const std::vector<Pass> ps{{"p1", "room_1", "room_3", "door_2"}, {"p2", "room_1", "room_2", std::nullopt}};
    assert((far_room_keys(ps, {"door_2"}, 1) == std::vector<std::uint64_t>{3})); ++checks;
    assert((far_room_keys(ps, {"door_2"}, 3) == std::vector<std::uint64_t>{1})); ++checks;
    assert((far_room_keys(ps, {"p2"}, 1) == std::vector<std::uint64_t>{2})); ++checks;
    assert(far_room_keys(ps, {"door_9"}, 1).empty()); ++checks;
    assert((far_room_keys(ps, {"door_2"}, std::nullopt) == std::vector<std::uint64_t>{1, 3})); ++checks;   // near unknown: both sides

    std::println("test_place_preferences: {} checks passed", checks);
    return 0;
}
