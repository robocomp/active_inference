#pragma once
// door_passage_proof.h — DR1: the restore's glue between ltsm's topology and a room's remembered door rows. Pure (no DSR), so
// the restore's decisions are tested (tests/test_door_passage_proof.cpp) and the worker only reads the graph and logs.
//
// A face of a passage ltsm remembers as crossed is restored with the crossed latch (door_identity_table.h with_passage_proof); the
// proof's evidence re-enters unaged at restore (PlaceTable::restore_into). What the worker must be told, not left to guess:
//   * the topology is ABSENT (node or attribute not there yet, or malformed): no proof can be applied, and consuming the notes now
//     would restore crossed doors as uncrossed for good. The caller defers and says so.
//   * a crossed passage's face in this room that NO note row matches (by live face name): the proof has nowhere to land — a name
//     mismatch between ltsm's passage faces and its notes, logged so it is seen, not silently lost.
#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "door_identity_table.h"
#include "../../common/ltsm_topology/topology_decode.h"

namespace rc::door
{
struct PassageProofReport
{
    bool topology_present = false;
    std::vector<std::string> proved;      // rows that gained the latch from the topology (their own record did not say crossed)
    std::vector<std::string> unmatched;   // faces in this room of crossed passages that no row matches
};

/// ★DR3 F3: the note of `room` that is the entry hole, by FACT — the face, in `room`, of the passage ltsm remembers between `from_room`'s
/// face `entry_face` (the face the room was entered through, a live name) and `room`. nullopt when memory has no such passage (a hole
/// never crossed before, or a face born fresh in `from_room`): the caller then falls back on the entry face's place.
[[nodiscard]] inline std::optional<std::string> entry_hole_note(const rc::topo::Topology& t, std::string_view room, std::string_view from_room,
                                                                std::string_view entry_face)
{
    for (const auto& p : t.passages)
    {
        if (p.room_a == from_room and p.room_b == room and rc::topo::face_live_name(p.face_a) == entry_face)
            return rc::topo::face_live_name(p.face_b);
        if (p.room_b == from_room and p.room_a == room and rc::topo::face_live_name(p.face_b) == entry_face)
            return rc::topo::face_live_name(p.face_a);
    }
    return std::nullopt;
}

[[nodiscard]] inline PassageProofReport apply_passage_proofs(std::vector<IdentityRow>& rows, const rc::topo::Topology* topo,
                                                             std::string_view room)
{
    PassageProofReport rep;
    if (topo == nullptr)   // absent: nothing applied, reported
        return rep;
    rep.topology_present = true;
    for (auto& r : rows)
    {
        const bool before = r.crossed.value_or(false);
        const bool passage_crossed = rc::topo::face_of_crossed_passage(*topo, room, r.name);
        r = with_passage_proof(r, passage_crossed);
        if (r.crossed.value_or(false) and not before)
            rep.proved.push_back(r.name);
    }
    for (const auto& p : topo->passages)
    {
        if (p.crossings < 1)
            continue;
        for (const auto* side : {&p.room_a, &p.room_b})
        {
            if (*side != room)
                continue;
            const std::string& fc = side == &p.room_a ? p.face_a : p.face_b;
            const auto live = rc::topo::face_live_name(fc);
            if (std::ranges::none_of(rows, [&](const IdentityRow& r) { return r.name == live; }))
                rep.unmatched.emplace_back(live);
        }
    }
    return rep;
}
}  // namespace rc::door
