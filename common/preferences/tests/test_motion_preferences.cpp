// Offline test of common/preferences/motion_preferences.h and the motion kinds of place_preferences.h (pure).
#include "../motion_preferences.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <print>

using namespace rc::pref;

static float argmin_speed(auto&& cost, float k)
{
    float best = 0.f, bc = 1e30f;
    for (int i = 0; i <= 10000; ++i)
    {
        const float v = static_cast<float>(i) * 1e-4f;
        const float c = cost(v) - k * v;
        if (c < bc) { bc = c; best = v; }
    }
    return best;
}

int main()
{
    int checks = 0;
    const auto near = [](float a, float b, float eps) { return std::fabs(a - b) <= eps; };

    // speed_minimiser_is_v_pref_times_one_plus_tol
    for (const auto& [lv, f] : std::vector<std::pair<Level, float>>{{Level::dont, 1.10f}, {Level::never, 1.02f}, {Level::rather, 1.30f}})
    {
        const float v = argmin_speed([&](float x) { return speed_cost_nats(x, 0.3f, lv, 15.f); }, 15.f);
        assert(near(v, 0.3f * f, 1e-3f)); ++checks;
        assert(near(preferred_speed(0.3f, lv, 10.f), 0.3f * f, 1e-6f)); ++checks;
    }
    assert(speed_cost_nats(0.2f, 0.3f, Level::dont, 15.f) == 0.f); ++checks;
    assert(preferred_speed(2.0f, Level::dont, 0.6f) == 0.6f); ++checks;

    // turn: same form, credit scaled by body radius
    {
        const float k = 15.f, r = 0.4f;
        const float w = argmin_speed([&](float x) { return turn_cost_nats(x, 0.3f, Level::dont, k, r); }, k * r);
        assert(near(w, 0.33f, 1e-3f)); ++checks;
        assert(turn_cost_nats(0.2f, 0.3f, Level::dont, k, r) == 0.f); ++checks;
    }

    // clearance
    assert(clearance_density_nats_per_m(1.2f, {"table_3", 1.0f, Level::dont}) == 0.f); ++checks;
    assert(near(clearance_density_nats_per_m(0.9f, {"table_3", 1.0f, Level::dont}), 0.5f, 1e-5f)); ++checks;

    // claims
    {
        const auto d = decode_claim(encode_claim({.kind = Kind::max_speed, .target = "self", .level = Level::dont,
                                                  .scope = Scope::always, .value = 0.3f}));
        assert(d and d->kind == Kind::max_speed and d->target == "self" and d->value == 0.3f); ++checks;
        const auto l = decode_claim("avoid_room|room_3|never|always");
        assert(l and l->value == 0.f); ++checks;
        const auto s = decode_claim(encode_claim({.kind = Kind::slow_near, .target = "mem:41", .level = Level::dont,
                                                  .scope = Scope::always, .value = 0.3f, .radius = 1.f}));
        assert(s and s->kind == Kind::slow_near and s->value == 0.3f and s->radius == 1.f and s->target == "mem:41"); ++checks;
        assert(not decode_claim("max_speed|self|dont|always").has_value()); ++checks;            // motion kinds need a value
        assert(not decode_claim("slow_near|mem:41|dont|always|0.3").has_value()); ++checks;     // slow_near needs a radius
        assert(not decode_claim("max_speed|self|dont|always|0.3|1").has_value()); ++checks;     // radius only for slow_near
        assert(not decode_claim("max_speed|self|dont|always|abc").has_value()); ++checks;
        assert(not decode_claim("max_speed|self|dont|always|0.3x").has_value()); ++checks;
        for (const Kind k : {Kind::max_turn_rate, Kind::clearance})
        {
            const auto r = decode_claim(encode_claim({.kind = k, .target = "table_3", .value = 1.5f}));
            assert(r and r->kind == k and r->value == 1.5f); ++checks;
        }
    }

    // motion_value_must_be_positive
    for (const char* k : {"max_speed|self", "max_turn_rate|self", "clearance|table_3"})
        for (const char* v : {"0", "-0.3"})
        {
            assert(not decode_claim(std::string(k) + "|dont|always|" + v).has_value()); ++checks;
        }
    for (const char* v : {"0", "-0.3"})
    {
        assert(not decode_claim(std::string("slow_near|mem:41|dont|always|") + v + "|1").has_value()); ++checks;
        // slow_near_radius_must_be_positive
        assert(not decode_claim(std::string("slow_near|mem:41|dont|always|0.3|") + v).has_value()); ++checks;
    }

    // place_cost_ignores_motion_kinds
    {
        const std::vector<PlacePreference> ps{{.kind = Kind::max_speed, .target = "self", .level = Level::never, .value = 0.3f}};
        assert(place_cost_nats(ps, Place{.room_key = 3}) == 0.f); ++checks;
        assert(not preference_words(ps[0], {}).empty()); ++checks;
        for (const Kind k : {Kind::max_turn_rate, Kind::clearance, Kind::slow_near})
            assert(not preference_words({.kind = k, .target = "x", .value = 0.3f, .radius = 1.f}, {}).empty());
        ++checks;
    }

    // motion_prefs_latest_wins
    {
        const std::vector<PlacePreference> ps{
            {.kind = Kind::max_speed, .target = "self", .level = Level::dont, .said_ms = 1, .value = 0.4f},
            {.kind = Kind::max_speed, .target = "self", .level = Level::never, .said_ms = 2, .value = 0.2f},
            {.kind = Kind::max_turn_rate, .target = "self", .level = Level::rather, .said_ms = 1, .value = 0.5f},
            {.kind = Kind::clearance, .target = "table_3", .level = Level::dont, .said_ms = 1, .value = 1.f},
            {.kind = Kind::slow_near, .target = "chair_3", .level = Level::dont, .said_ms = 1, .value = 0.3f, .radius = 1.f},
            {.kind = Kind::avoid_room, .target = "room_3", .said_ms = 1}};
        const auto m = motion_prefs(ps);
        assert(m.v_pref and *m.v_pref == 0.2f and m.v_level == Level::never); ++checks;
        assert(m.w_pref and *m.w_pref == 0.5f and m.w_level == Level::rather); ++checks;
        assert(m.clear.size() == 1 and m.clear[0].object == "table_3" and m.clear[0].d == 1.f); ++checks;
        assert(m.slow.size() == 1 and m.slow[0].object == "chair_3" and m.slow[0].radius == 1.f and m.slow[0].v == 0.3f); ++checks;
        assert(not motion_prefs({}).v_pref.has_value()); ++checks;
    }

    // slow_near
    {
        const SlowNear s{"chair_3", 0.3f, 1.f, Level::dont};
        assert(slow_near_speed(5.f, s, 0.6f) == 0.6f); ++checks;
        assert(near(slow_near_speed(0.f, s, 0.6f), 0.33f, 1e-4f)); ++checks;
        const float v = argmin_speed([&](float x) { return slow_near_cost_nats(x, 1.f, s, 15.f); }, 15.f);
        assert(near(v, 0.3f * (1.f + 0.1f / std::exp(-0.5f)), 1e-3f)); ++checks;
        assert(near(proximity_weight(1.f, 1.f), std::exp(-0.5f), 1e-6f)); ++checks;
        float prev = slow_near_speed(0.f, s, 0.6f);
        for (int i = 1; i <= 500; ++i)
        {
            const float cur = slow_near_speed(static_cast<float>(i) * 0.01f, s, 0.6f);
            assert(std::fabs(cur - prev) <= 0.02f);
            prev = cur;
        }
        ++checks;
    }

    std::println("test_motion_preferences: {} checks passed", checks);
    return 0;
}
