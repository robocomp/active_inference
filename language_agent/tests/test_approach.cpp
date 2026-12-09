// approach_object's pure side (src/approach.h): which object, where to stand, and the one-step go_to mission.
#include "../src/approach.h"

#include <clocale>
#include <cmath>
#include <print>

#include "../../common/mission/mission_json.h"

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok)
    {
        ++failures;
        std::println("FAIL line {}: {}", line, what);
    }
}
#define CHECK(x) check((x), __LINE__, #x)
bool near(double a, double b) { return std::abs(a - b) < 1e-6; }

using namespace rc::chat;
}   // namespace

int main()
{
    std::setlocale(LC_ALL, "");   // es_ES here: the mission JSON must still carry decimal points

    // ── which object: a name, else the nearest of a class, in the CURRENT room only ─────────────────────────────
    const std::vector<ObjectFact> objs{
        {.id = 1, .name = "chair_1", .subtype = "chair", .room = "room_1", .in_current_room = true, .dist_m = 2.2},
        {.id = 2, .name = "chair_2", .subtype = "chair", .room = "room_1", .in_current_room = true, .dist_m = 1.4},
        {.id = 3, .name = "table_1", .subtype = "table", .room = "room_1", .in_current_room = true, .dist_m = 2.3,
         .width_m = 0.71f, .depth_m = 0.78f},
        {.id = 4, .name = "fridge_1", .subtype = "refrigerator", .room = "room_2", .in_current_room = false},
    };
    {
        const auto a = pick_object(objs, "chair_1");
        CHECK(a.has_value() and a->name == "chair_1");          // by name, even when not the nearest chair
        const auto b = pick_object(objs, "the chair");
        CHECK(b.has_value() and b->name == "chair_2");          // by class: the nearest
        const auto c = pick_object(objs, "Table");
        CHECK(c.has_value() and c->name == "table_1");
        const auto d = pick_object(objs, "fridge");
        CHECK(not d.has_value() and d.error().find("room_2") != std::string::npos);   // seen, but not here
        const auto e = pick_object(objs, "sofa");
        CHECK(not e.has_value() and e.error().find("not perceived") != std::string::npos);
    }

    // ── no standpoint of its own: approach_object claims the object's affordance or fails (owner rule 2026-12-08) ────
    {
        // (d) the object publishes no approach: a clean refusal that names the object, never a pose
        const auto none = approach_command("sofa_1", {}, "");
        CHECK(not none.has_value() and none.error() == "sofa_1 offers no approach");
        CHECK(not approach_command("sofa_1", {}, "from the left").has_value());
        // …and when it does, the command binds to ITS option: the default, or the one the person's words name
        auto sides = *parse_sides("front,left,back,right", {2, 2, 2, 2.7}, {0.7, -0.7, -0.7, 0}, {0, 0, 0, 0});
        label_sides(sides, {2, 0}, {0, 0});
        const auto def = approach_command("chair_1", sides, "");
        CHECK(def.has_value() and def->command == "approach chair_1" and def->side == "front");   // the default is the first option
        const auto back = approach_command("chair_1", sides, "from behind");
        CHECK(back.has_value() and back->command == "approach chair_1 from back" and back->side == "back");
        const auto bad = approach_command("chair_1", sides, "upside");
        CHECK(not bad.has_value() and bad.error().starts_with("chair_1: "));
    }

    CHECK(display_command("cross door_1") == "cross door_1");

    // ── an object's approach SIDES (its aff_<object>_approach options): where each is, as seen from the robot ──────
    {
        // looking from (0,0) at an object at (2,0): +y is the robot's left
        CHECK(view_of({2, 0}, {0, 0}, {1.3, 0}) == "near");
        CHECK(view_of({2, 0}, {0, 0}, {2.7, 0}) == "far");
        CHECK(view_of({2, 0}, {0, 0}, {2, 0.7}) == "left");
        CHECK(view_of({2, 0}, {0, 0}, {2, -0.7}) == "right");

        const auto bad = parse_sides("xn,yp", {1.3}, {0, 0.7}, {0, 0});
        CHECK(not bad.has_value());                                   // parallel lists of different length
        const auto t = parse_sides("xn,yp,yn,xp", {1.3, 2, 2, 2.7}, {0, 0.7, -0.7, 0}, {0, -1.57, 1.57, 3.14});
        CHECK(t.has_value() and t->size() == 4 and t->front().name == "xn");
        auto table = *t;
        label_sides(table, {2, 0}, {0, 0});
        CHECK(table[0].view == "near" and table[1].view == "left" and table[2].view == "right" and table[3].view == "far");

        // a frontless object: the person's words are taken as seen from the robot
        CHECK((resolve_side(table, "") == std::expected<std::string, std::string>("")));   // the object's default
        CHECK((resolve_side(table, "right") == std::expected<std::string, std::string>("yn")));
        CHECK((resolve_side(table, "the right side") == std::expected<std::string, std::string>("yn")));
        CHECK((resolve_side(table, "Derecha") == std::expected<std::string, std::string>("yn")));
        CHECK((resolve_side(table, "por la izquierda") == std::expected<std::string, std::string>("yp")));
        CHECK((resolve_side(table, "the far side") == std::expected<std::string, std::string>("xp")));
        CHECK((resolve_side(table, "behind it") == std::expected<std::string, std::string>("xp")));
        CHECK((resolve_side(table, "xp") == std::expected<std::string, std::string>("xp")));   // the option itself
        auto against_wall = table;
        against_wall.pop_back();                                      // xp not offered
        const auto r = resolve_side(against_wall, "far side");
        CHECK(not r.has_value() and r.error().find("xn") != std::string::npos and r.error().find("near") != std::string::npos);
        CHECK(not resolve_side(table, "upside").has_value());

        // a fronted object: left/right/front/back are the OBJECT's own; near/far are still as seen from here
        auto chair = *parse_sides("front,left,back,right", {2, 2, 2, 2.7}, {0.7, -0.7, -0.7, 0}, {0, 0, 0, 0});
        label_sides(chair, {2, 0}, {0, 0});
        CHECK((resolve_side(chair, "its right") == std::expected<std::string, std::string>("right")));   // not the view
        CHECK((resolve_side(chair, "from behind") == std::expected<std::string, std::string>("back")));
        CHECK((resolve_side(chair, "de frente") == std::expected<std::string, std::string>("front")));
        CHECK((resolve_side(chair, "the far side") == std::expected<std::string, std::string>("right")));   // its view

        // the STATE line
        CHECK(sides_line(table) == "xn (near side, as seen from here), yp (left side, as seen from here), "
                                   "yn (right side, as seen from here), xp (far side, as seen from here)");
        CHECK(sides_line(chair).starts_with("front (its own front; left side as seen from here), "));
    }

    // go around: only the sides the object OFFERS (no ring of the chat's own, owner rule 2026-12-08)
    {
        const std::vector<ApproachSide> sides{{"xp", 1, 0, 3.14}, {"yp", 0, 1, -1.57}, {"xn", -1, 0, 0}, {"yn", 0, -1, 1.57}};
        const auto ok = go_around_mission("chair_1", "room_1", {0, 0}, {0, 3}, sides, /*left=*/false);   // counter-clockwise
        CHECK(ok.has_value() and ok->steps.size() == 5u);
        const auto& m = *ok;
        std::vector<std::pair<double, double>> got;
        for (const auto& s : m.steps) got.emplace_back(s.ref("to")->pose.x, s.ref("to")->pose.y);
        CHECK((got == std::vector<std::pair<double, double>>{{0, 1}, {-1, 0}, {0, -1}, {1, 0}, {0, 1}}));
        CHECK(near(m.steps[1].ref("to")->pose.yaw, 0.0));   // the side's own yaw, not a computed one
        CHECK(std::ranges::all_of(m.steps, [](const auto& s) { return s.on_fail.kind == rc::mission::OnFail::Kind::Skip and s.op == "go_to"; }));
        CHECK(rc::mission::decode_json(rc::mission::encode_json(m)).has_value());
        const auto cw = go_around_mission("chair_1", "room_1", {0, 0}, {3, 0}, sides, /*left=*/true);   // set off clockwise from the nearest
        CHECK(cw.has_value() and near(cw->steps[0].ref("to")->pose.x, 1.0) and cw->steps[1].ref("to")->pose.y < -0.8);
        // fewer than three offered (a wall took the rest): a refusal that names the sides it does offer, never a ring
        const std::vector<ApproachSide> two{{"xn", -1, 0, 0}, {"yp", 0, 1, -1.57, "left"}};
        const auto no = go_around_mission("table_1", "room_1", {0, 0}, {3, 0}, two, true);
        CHECK(not no.has_value() and no.error().find("only xn") != std::string::npos and no.error().find("yp") != std::string::npos
              and no.error().find("at least 3") != std::string::npos);
        const auto none = go_around_mission("table_1", "room_1", {0, 0}, {3, 0}, {}, true);
        CHECK(not none.has_value() and none.error().find("no sides") != std::string::npos);
    }
    CHECK(parse_around_direction("") == std::optional<bool>(true));
    CHECK(parse_around_direction("por la derecha") == std::optional<bool>(false));
    CHECK(parse_around_direction("to the left") == std::optional<bool>(true));
    CHECK(parse_around_direction("counterclockwise") == std::optional<bool>(false));
    CHECK(parse_around_direction("clockwise") == std::optional<bool>(true));
    CHECK(not parse_around_direction("twice").has_value());

    std::println("test_approach: {} checks, {} failures", checks, failures);
    return failures == 0 ? 0 : 1;
}
