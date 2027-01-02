// DR3 fix round 1, F2: restore_rows' flags on a REAL DSR graph (private DDS domain) — live_door_facts (door_restore_facts.h),
// which restore_rows calls. A wrong flag (of_room, entry_face) or a wrong owning room would pass every pure test of hole_holders.
// The graph is dr2acc_01's room_2 entry from room_3: room_3 holds door_16 (the face crossed, link 2 door_16 -> room_2) and door_28
// (its DOOR_0 face); room_2 holds the entry mirror door_29 (link 3 door_29 -> door_16), each door under a wall (door -> wall -> room
// by parent_att and by RT, as door_concept writes them).
// Bands, stated before the run:
//   before link 2: no door is the entry face; door_29 is of room_2; door_16/door_28 are not; rooms read room_3/room_3/room_2.
//   after link 2:  door_16 alone is the entry face. own_place is asked only for door_29, chain_place for the others.
//   end to end (facts -> hole_holders -> plan_restore, 01 geometry): door_2 restored, door_3 skipped by door_29.
//   carry pending (door_29 deleted, door_16's chain place unresolved) with memory's passage: door_3 skipped BY FACT, door_2 restored.
#include "door_restore_facts.h"
#include "door_passage_proof.h"
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — test fixtures write fresh edges: the result cannot matter

#include <cmath>
#include <map>
#include <print>
#include <set>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, std::string_view what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); }
}
#define CHECK(x) check((x), __LINE__, #x)
}  // namespace

int main()
{
    using namespace rc::door;
    auto G = std::make_shared<DSR::DSRGraph>("restore_facts_test", 989, std::string(SHADOW_JSON), true, int8_t(89), DSR::Queue);
    auto rt = G->get_rt_api();
    const auto add = [&](DSR::Node n)   // an RT source needs a level (cortex commit_RT_edge)
    {
        if (not G->get_attrib_by_name<level_att>(n).has_value()) G->add_or_modify_attrib_local<level_att>(n, 1);
        return G->insert_node(n).value_or(0);
    };
    const auto child = [&](DSR::Node n, std::uint64_t parent, float x, float y)
    {
        G->add_or_modify_attrib_local<parent_att>(n, parent);
        const auto id = add(n);
        if (auto p = G->get_node(parent); p.has_value())
            rc::rt::discard(rt->insert_or_assign_edge_RT(p.value(), id, {x, y, 0.f}, {0.f, 0.f, 0.f}));
        return id;
    };
    const auto door = [&](const char* name, std::uint64_t wall, float x)
    {
        auto n = DSR::Node::create<object_node_type>(name);
        G->add_or_modify_attrib_local<object_subtype_att>(n, std::string("door"));
        return child(n, wall, x, 0.f);
    };
    const auto room_3 = add(DSR::Node::create<room_node_type>("room_3"));
    const auto room_2 = add(DSR::Node::create<room_node_type>("room_2"));
    const auto w3 = child(DSR::Node::create<wall_node_type>("room_3_wall_2"), room_3, 0.f, 0.f);
    const auto w2 = child(DSR::Node::create<wall_node_type>("room_2_wall_1"), room_2, 0.f, 0.f);
    const auto d16 = door("door_16", w3, 0.2f);
    const auto d28 = door("door_28", w3, 3.3f);
    const auto d29 = door("door_29", w2, 3.1f);
    CHECK(room_3 != 0 and room_2 != 0 and d16 != 0 and d28 != 0 and d29 != 0);

    std::set<std::uint64_t> own_asked;
    std::set<std::string> chain_asked;
    std::map<std::string, std::optional<Eigen::Vector2f>> chain{{"door_16", Eigen::Vector2f(3.00f, 1.45f)},
                                                               {"door_28", Eigen::Vector2f(0.90f, -1.40f)}};
    const auto own_place = [&](std::uint64_t id) -> std::optional<std::optional<Eigen::Vector2f>>
    {
        own_asked.insert(id);
        if (id == d29) return std::optional<Eigen::Vector2f>(Eigen::Vector2f(3.09f, 1.55f));
        return std::nullopt;
    };
    const auto chain_place = [&](const std::string& name) -> std::optional<Eigen::Vector2f>
    {
        chain_asked.insert(name);
        const auto it = chain.find(name);
        return it != chain.end() ? it->second : std::nullopt;
    };
    const auto by_name = [](const std::vector<LiveDoorFact>& f, const char* n) -> const LiveDoorFact*
    {
        for (const auto& x : f) if (x.name == n) return &x;
        return nullptr;
    };

    {   // before link 2
        const auto f = live_door_facts(*G, room_2, own_place, chain_place);
        const auto *a = by_name(f, "door_29"), *b = by_name(f, "door_16"), *c = by_name(f, "door_28");
        CHECK(f.size() == 3 and a and b and c);
        if (a and b and c)
        {
            CHECK(a->of_room and not b->of_room and not c->of_room);
            CHECK(not a->entry_face and not b->entry_face and not c->entry_face);
            CHECK(a->room == "room_2" and b->room == "room_3" and c->room == "room_3");
            CHECK(a->id == d29 and b->id == d16 and c->id == d28);
        }
    }
    CHECK(rc::exit_fact::write_entered(*G, d16, room_2));   // link 2
    CHECK(rc::exit_fact::write_twin(*G, d29, d16));         // link 3
    own_asked.clear(); chain_asked.clear();
    const float radius = 0.2f * std::sqrt(2.0f * 9.0f);
    const auto note = [](const char* name, float x, float y)
    {
        IdentityRow r; r.room = "room_2"; r.name = name; r.xy = {x, y}; r.pose = RestorePose{0.f, 1.01f, 2.14f, 0.05f}; r.exist_logodds = 7.7f;
        return r;
    };
    const std::vector<IdentityRow> notes{note("door_2", 0.11f, 0.03f), note("door_3", 3.04f, 1.42f)};
    {   // after link 2, end to end
        const auto f = live_door_facts(*G, room_2, own_place, chain_place);
        const auto *a = by_name(f, "door_29"), *b = by_name(f, "door_16"), *c = by_name(f, "door_28");
        CHECK(a and b and c);
        if (a and b and c)
        {
            CHECK(b->entry_face and not a->entry_face and not c->entry_face);
            CHECK(a->xy_in_room.has_value() and b->xy_in_room.has_value() and c->xy_in_room.has_value());
        }
        CHECK(own_asked == std::set<std::uint64_t>{d29});
        CHECK(chain_asked == (std::set<std::string>{"door_16", "door_28"}));
        const auto d = plan_restore(notes, "room_2", true, hole_holders(f), radius);
        CHECK(std::ranges::any_of(d.restore, [](const auto& r) { return r.name == "door_2"; }));
        bool d3 = false;
        for (const auto& k : d.skipped)
            if (k.name == "door_3" and k.reason == SkipReason::PlaceLive)
                d3 = k.by.has_value() and (k.by->name == "door_29" or k.by->name == "door_16");
        CHECK(d3);
    }
    {   // carry pending: no mirror, the entry face's chain place unresolved, memory's passage names the entry hole
        G->delete_node(d29);
        chain["door_16"] = std::nullopt;
        rc::topo::Topology t;
        rc::topo::TopoPassageInfo p; p.id = "p1"; p.room_a = "room_3"; p.face_a = "r3_door_16"; p.room_b = "room_2"; p.face_b = "r2_door_3";
        t.passages.push_back(p);
        const auto f = live_door_facts(*G, room_2, own_place, chain_place);
        const auto* b = by_name(f, "door_16");
        CHECK(f.size() == 2 and b and b->entry_face and not b->xy_in_room.has_value());
        std::optional<EntryHole> eh;
        if (b)
            if (const auto n = entry_hole_note(t, "room_2", b->room, b->name); n.has_value()) eh = EntryHole{*n, b->name, b->room};
        CHECK(eh.has_value() and eh->note == "door_3");
        const auto d = plan_restore(notes, "room_2", true, hole_holders(f, eh.has_value()), radius, eh);
        CHECK(d.restore.size() == 1 and d.restore[0].name == "door_2");
        bool by_fact = false;
        for (const auto& k : d.skipped) if (k.name == "door_3") by_fact = k.by.has_value() and k.by->by_fact;
        CHECK(by_fact);
    }
    std::println("test_door_restore_facts: {} checks, {} failure(s)", checks, failures);
    return failures != 0;
}
