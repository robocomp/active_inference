// test_door_face_names.cpp — DN1: door names stay stable across tours.
//
// Two rooms joined by one passage (hole 0); room_1 also has a door it never crosses (hole 1). Run 1 starts from an EMPTY memory,
// crosses room_1 -> room_2 and back. Run 2 is a WARM start from run 1's memory and crosses the same way. The names are NOT written
// into the expectations: the truth is what memory holds for each (room, hole) face after run 1, built by the same steps the fleet
// takes, and run 2 must reproduce it with the counter where run 1 left it.
//
// What is real and what is modelled:
//   real     door_concept's name allocator (allocate_door_name), the mirror's name plan (door_face_names.h), ltsm's topology
//            ENCODER (ltsm_agent/src/topology_digest.h) and door_concept's DECODER (common/ltsm_topology/topology_decode.h).
//   modelled ltsm's archive "onto the face memory already knows by place" (room_eviction.cpp: `door_26 is the hole memory already
//            knows as r2_door_2 — archived onto that face`), door_concept's reap of an archived room's doors (link 5), the restore of
//            a recalled room's notes (a note whose hole a live door of the room holds is skipped; the rest ask for their own name),
//            and the counter going to ltsm (save_identities -> ltsm_door_memory -> topology "door_memory" at the next start).
// A third case is the HELD name: memory names both faces of a passage alike (r1_door_7 <-> r3_door_7, as door_21 in tour1), so the
// mirror cannot take its remembered name while the source lives; it takes it when the source is reaped (rename on archive).
//
// Shown failing at the 6e8ecef0 rule (the mirror asks for its source's name) and passing after DN1.
#include <algorithm>
#include <clocale>
#include <cstdint>
#include <map>
#include <print>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "../src/door_face_names.h"
#include "../src/door_identity_table.h"
#include "../src/door_memory_note.h"
#include "../../ltsm_agent/src/topology_digest.h"
#include "../../common/ltsm_topology/topology_decode.h"

static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}  {}\n", __FILE__, __LINE__, #c); } } while (0)

namespace
{
struct LiveDoor { std::uint64_t id; std::string name, room; int hole; };

struct Fleet
{
    // ── the live graph ─────────────────────────────────────────────────────────────────────────────────────────────────────
    std::vector<LiveDoor> live;
    std::uint64_t next_id = 1;
    // ── ltsm's memory ──────────────────────────────────────────────────────────────────────────────────────────────────────
    std::map<std::string, int> room_idx;                           // memory room -> its r<idx>_ prefix
    std::map<std::pair<std::string, int>, std::string> face;       // (room, hole) -> the face's live name in memory
    std::map<int, std::pair<std::string, std::string>> passage;    // hole -> its two rooms
    std::map<int, int> crossings;
    std::uint64_t mem_next = 0;                                    // ltsm_door_memory.next_index
    // ── door_concept ───────────────────────────────────────────────────────────────────────────────────────────────────────
    std::uint64_t next = 1;
    std::vector<std::pair<std::uint64_t, std::string>> pending;    // (node id, remembered name) to rename to once free
    std::vector<std::string> created;                              // every name a node was created or renamed with, this run

    std::vector<std::string> names() const
    {
        std::vector<std::string> v;
        for (const auto& d : live) v.push_back(d.name);
        return v;
    }
    bool unique() const
    {
        auto v = names();
        std::ranges::sort(v);
        return std::ranges::adjacent_find(v) == v.end();
    }
    const LiveDoor* at(const std::string& room, int hole) const
    {
        const auto it = std::ranges::find_if(live, [&](const LiveDoor& d) { return d.room == room and d.hole == hole; });
        return it == live.end() ? nullptr : &*it;
    }
    std::string mem_name(const std::string& room, const std::string& name)
    {
        room_idx.try_emplace(room, int(room_idx.size()) + 1);
        return std::format("r{}_{}", room_idx.at(room), name);
    }
    // ltsm_topology, as ltsm encodes it and door_concept decodes it
    rc::topo::Topology topology()
    {
        std::vector<rc::ltsm::TopoRoom> rooms;
        for (const auto& [r, i] : room_idx) rooms.push_back({r, false});
        std::vector<rc::ltsm::TopoPassage> ps;
        for (const auto& [hole, rr] : passage)
        {
            const auto fa = face.find({rr.first, hole});
            const auto fb = face.find({rr.second, hole});
            if (fa == face.end() or fb == face.end()) continue;   // a passage with one face joins nothing
            rc::ltsm::TopoPassage p;
            p.id = std::format("passage_{}", hole);
            p.room_a = rr.first;  p.face_a = mem_name(rr.first, fa->second);
            p.room_b = rr.second; p.face_b = mem_name(rr.second, fb->second);
            p.crossings = crossings[hole];
            ps.push_back(p);
        }
        const auto json = rc::ltsm::encode_topology(rooms, ps, {}, rc::doormem::DoorMemory{mem_next, 0.0, 0.0});
        const auto t = rc::topo::decode_topology(json);
        CHECK(t.has_value());
        return t.value_or(rc::topo::Topology{});
    }

    std::uint64_t make(const std::string& room, int hole, std::string_view preferred)
    {
        const auto nm = rc::door::allocate_door_name(preferred, names(), next);
        live.push_back({next_id, nm, room, hole});
        created.push_back(nm);
        CHECK(unique());
        return next_id++;
    }
    void start(const std::string& room)
    {
        live.clear(); pending.clear(); created.clear();
        const auto t = topology();
        next = std::max<std::uint64_t>(1, t.door_memory.has_value() ? t.door_memory->next_index : 0);   // adoption at start
        restore(room);
    }
    void birth(const std::string& room, int hole) { make(room, hole, {}); }
    void restore(const std::string& room)
    {
        for (const auto& [key, nm] : face)
            if (key.first == room and at(room, key.second) == nullptr)
                make(room, key.second, rc::door::memnote::is_plain_door_name(nm) ? std::string_view(nm) : std::string_view{});
        mem_next = std::max(mem_next, next);
    }
    void apply_renames()
    {
        for (auto it = pending.begin(); it != pending.end();)
        {
            const auto d = std::ranges::find_if(live, [&](const LiveDoor& x) { return x.id == it->first; });
            if (d == live.end()) { it = pending.erase(it); continue; }
            if (std::ranges::none_of(live, [&](const LiveDoor& x) { return x.name == it->second; }))
            {
                d->name = it->second;
                created.push_back(it->second);
                CHECK(unique());
                it = pending.erase(it);
                continue;
            }
            ++it;
        }
    }
    // A crossing: the entry mirror (link 3), ltsm's promotion (archive the room left, copy the entered room's twin), door_concept's
    // reap of the archived room's doors (link 5), renames that became possible, and the restore of the entered room's notes.
    std::string cross(const std::string& from, const std::string& to, int hole)
    {
        const LiveDoor* src = at(from, hole);
        CHECK(src != nullptr);
        if (src == nullptr) return {};
        const auto topo = topology();
        const auto plan = rc::door::facename::mirror_name_plan(&topo, to, from, src->name, names());
        const auto mid = make(to, hole, plan.preferred);
        if (plan.rename_to.has_value()) pending.emplace_back(mid, *plan.rename_to);
        for (const auto& d : live)
            if (d.room == from or d.id == mid)
                face.try_emplace({d.room, d.hole}, d.name);   // archived onto the face memory already knows, else a new face
        passage.try_emplace(hole, from, to);
        ++crossings[hole];
        mem_next = std::max(mem_next, next);
        std::erase_if(live, [&](const LiveDoor& d) { return d.room == from; });
        apply_renames();
        restore(to);
        const auto m = std::ranges::find_if(live, [&](const LiveDoor& d) { return d.id == mid; });
        return m == live.end() ? std::string{} : m->name;
    }
};
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");

    // ── A two-room passage, crossed in a cold run and again in a warm one ──────────────────────────────────────────────────
    {
        Fleet f;
        // RUN 1: empty memory. room_1's two doors are born; the passage is crossed there and back.
        f.start("room_1");
        f.birth("room_1", 0);
        f.birth("room_1", 1);
        const std::string r1_face0 = f.at("room_1", 0)->name;
        const std::string r1_face1 = f.at("room_1", 1)->name;
        const std::string run1_into_r2 = f.cross("room_1", "room_2", 0);
        const std::string run1_back_r1 = f.cross("room_2", "room_1", 0);
        const auto counter_after_1 = f.mem_next;
        const std::set<std::string> names_run1(f.created.begin(), f.created.end());
        // memory's names for the two faces of the passage, as run 1 left them
        const auto mem_r1 = f.face.at({"room_1", 0});
        const auto mem_r2 = f.face.at({"room_2", 0});
        CHECK(mem_r1 == r1_face0);            // a face's first name is the one memory keeps
        CHECK(mem_r2 == run1_into_r2);
        CHECK(run1_back_r1 == mem_r1);        // re-entering room_1 in the same run: its face of the passage comes back by name
        CHECK(f.at("room_1", 1) != nullptr and f.at("room_1", 1)->name == r1_face1);   // the uncrossed door restored by name

        // RUN 2: warm start from run 1's memory, the same crossings.
        f.start("room_1");
        CHECK(f.at("room_1", 0) != nullptr and f.at("room_1", 0)->name == mem_r1);
        const std::string run2_into_r2 = f.cross("room_1", "room_2", 0);
        const std::string run2_back_r1 = f.cross("room_2", "room_1", 0);
        std::print("cold run: room_1 face {} -> room_2 face {} -> room_1 face {}; warm run: room_2 face {} -> room_1 face {}; "
                   "counter {} -> {}\n", r1_face0, run1_into_r2, run1_back_r1, run2_into_r2, run2_back_r1, counter_after_1, f.mem_next);
        CHECK(run2_into_r2 == mem_r2);        // the same name for room_2's face of the passage
        CHECK(run2_back_r1 == mem_r1);        // and for room_1's
        CHECK(f.at("room_1", 1) != nullptr and f.at("room_1", 1)->name == r1_face1);
        CHECK(f.mem_next == counter_after_1); // no name growth: the warm run mints nothing
        for (const auto& n : f.created) CHECK(names_run1.contains(n));
        CHECK(f.face.at({"room_1", 0}) == mem_r1 and f.face.at({"room_2", 0}) == mem_r2);
    }

    // ── A HELD name: memory names both faces of a passage door_7 (like door_21 in tour1) ───────────────────────────────────
    {
        Fleet f;
        f.face[{"room_1", 5}] = "door_7";
        f.face[{"room_3", 5}] = "door_7";
        f.passage[5] = {"room_1", "room_3"};
        f.crossings[5] = 1;
        f.mem_next = 8;
        f.start("room_1");
        CHECK(f.at("room_1", 5) != nullptr and f.at("room_1", 5)->name == "door_7");
        const auto into = f.cross("room_1", "room_3", 5);   // the source still wears door_7 when the mirror is made
        CHECK(into == "door_7");                             // ...and the mirror has it once the source is reaped
        CHECK(f.face.at({"room_3", 5}) == "door_7");
        const auto back = f.cross("room_3", "room_1", 5);
        CHECK(back == "door_7");
        CHECK(f.unique());
    }

    if (fails) std::print("test_door_face_names: {} FAILURE(S)\n", fails); else std::print("test_door_face_names: ALL PASS\n");
    return fails != 0;
}
