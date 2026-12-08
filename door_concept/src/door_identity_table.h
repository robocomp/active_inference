/*
 * door_identity_table.h — the room-keyed door identity table (etc/door_identities.csv) and the RESTORE decision.
 *
 * The table maps, per room, a door NAME to its aperture PLACE in that room's frame. IDENTITY ONLY since 2026-11-14 (door memory
 * through ltsm): the file is `room,name,ap_x,ap_y` plus the `#next_door` / `#hazard` lines, and nothing else. What it carried from
 * 2026-10-20 to 11-13 — the door's pose and size, existence belief, leaf memory, ledger, removed_ms, crossed … — was a SECOND world
 * memory beside ltsm's; it is gone from the file. ltsm remembers the world's doors (remembered_door notes, door_note_reader.h) and the
 * refuted places live in the private etc/door_phantom_memory.csv. The READER still accepts the older 17..25-column rows (so an existing
 * file loads) and ignores everything after the place; the IdentityRow fields stay as in-memory state of THIS run (offers, looks,
 * actuation, crossed), they are just never persisted nor reloaded.
 *
 * WHY RESTORE (2026-10-20, tourP2): room_1 → room_2 → room_1. ltsm recalls room_1 (same name, same frame, remembered
 * outline) but door_concept recreated only the door just crossed; room_1's other door (door_1) was gone until the
 * tracker saw it again, and "cross door_1" failed with "not in the graph". The knowledge was not lost — it is restored
 * here as a PRIOR, and the normal existence channel then confirms it (seen) or removes it (absent where visible).
 *
 * Pure (Eigen + std): tests/test_door_identity_table.cpp. Parsing uses std::from_chars (locale-free; CLAUDE.md) and
 * writing imbues the classic locale, so the file has decimal POINTS whatever LC_NUMERIC the Qt process runs under.
 */
#pragma once
#include <format>

#include <Eigen/Dense>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <chrono>
#include <utility>
#include <cmath>
#include <istream>
#include <limits>
#include <locale>
#include <numbers>
#include <optional>
#include <ostream>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rc::door
{

/// The aperture's pose and size in the room frame (the door node's RT is (xy, 0) yaw, base on the floor).
struct RestorePose
{
    float yaw = 0.f, width = 0.f, height = 0.f, depth = 0.f;
};

/// The leaf, as the room-frame hint DoorFitter's belief init consumes (leaf_side_hint), plus the phi filter.
struct LeafMemory
{
    Eigen::Vector2f hinge_xy = Eigen::Vector2f::Zero();   ///< room frame
    Eigen::Vector2f open_dir = Eigen::Vector2f::Zero();   ///< room frame: the side the leaf opens to
    float hinge_llr = 0.f, swing_llr = 0.f, phi = 0.f, phi_sigma = 0.f;
};

struct IdentityRow
{
    std::string     room;
    std::string     name;
    Eigen::Vector2f xy = Eigen::Vector2f::Zero();   ///< aperture centre, THAT room's frame
    std::optional<RestorePose> pose;                 ///< absent ⇒ identity only, not restorable
    std::optional<float>       exist_logodds;        ///< the existence belief when written; absent ⇒ unknown
    std::optional<LeafMemory>  leaf;
    /// Task D-C: wall-clock ms (system clock, epoch) at which the door was last DETECTED — the age of `exist_logodds`.
    /// Absent ⇒ unknown age (a 17-column row): the remembered belief is not trusted beyond its identity (see
    /// PlaceTable::aged_L).
    std::optional<std::int64_t> seen_wall_ms;
    /// Task D-C round 2 (tour3C): the aperture centre's σ along its wall when written (m) — how well the remembered PLACE was
    /// known. Absent ⇒ unknown (a row written before the column existed): the restored belief keeps the birth seed's σ.
    std::optional<float> place_sd;
    /// Door-existence model (Task 7): the place table's memory. All three are OPTIONAL columns (a row of 19 or fewer
    /// columns loads with all three absent). `ledger` is ViewLedger::serialise() (one comma-free cell, parsed by the
    /// place table, not here), `visit` the visit counter, `removed_ms` the wall-clock ms at which the phantom was removed.
    std::optional<std::string>  ledger;
    std::optional<int>          visit;
    std::optional<std::int64_t> removed_ms;
    /// Wall-clock ms of the last SIGHTING of the place (a detection). A commanded actuation moves `seen_wall_ms` (the belief is aged
    /// to the command) but NOT this: the revisit's elapsed time (the hazard's exposure) counts from the last time the place was SEEN.
    /// Absent (a row of 22 or fewer columns) => `seen_wall_ms`.
    std::optional<std::int64_t> sighted_ms;
    /// The part of exist_logodds that is PHYSICAL evidence (actuation, crossing): what stays outside vision's saturation on a restore (place_belief.h).
    /// Absent (a row of 23 or fewer columns, written before the look-alike model): PlaceTable::row_of saturates its L once.
    std::optional<float> exist_physical;
    /// The place was crossed (proof, place_belief.h): it never gets a delete verdict. Absent (a row of 24 or fewer columns) => not crossed.
    std::optional<bool> crossed;
};

inline constexpr std::string_view kIdentityHeader = "room,name,ap_x,ap_y";   ///< identity only; older files had 25 columns (still read)
inline constexpr std::size_t kIdentityColsOld  = 4;
inline constexpr std::size_t kIdentityCols17   = 17;   ///< 2026-10-20 .. 10-21: no seen_ms column (age unknown)
inline constexpr std::size_t kIdentityCols18   = 18;   ///< 2026-10-21 .. 10-22: no place_sd column (place precision unknown)
inline constexpr std::size_t kIdentityCols19   = 19;   ///< up to Task 7: no ledger / visit / removed_ms
inline constexpr std::size_t kIdentityCols22   = 22;   ///< Task 7 .. 10: no sighted_ms column
inline constexpr std::size_t kIdentityCols23   = 23;   ///< Task 10 .. look-alike model: no exist_physical column
inline constexpr std::size_t kIdentityCols24   = 24;   ///< look-alike model round 1: no crossed column
inline constexpr std::size_t kIdentityColsFull = 25;

/// A transform read before the room existed resolves to |t| ~ 1e13 m (try35): not a place.
inline constexpr float kIdentityMaxPlaceM = 1.0e3f;

struct ParsedIdentityTable
{
    std::vector<IdentityRow> rows;
    bool unkeyed_format = false;   ///< the pre-2026-10-13 (name,ap_x,ap_y) table: refused whole
    int  malformed      = 0;       ///< rows dropped (bad arity, non-door name, unparsable or non-finite place)
    std::uint64_t next_door_index = 0;   ///< the persisted name counter (`#next_door,N` line); 0 = absent (older file)
    /// The place table's learned change hazard (`#hazard,changes,sum_elapsed_s` line): revisits that found the place changed, and the
    /// total exposure in seconds. Absent (older file) => the Gamma prior alone.
    struct Hazard { double changes = 0.0, sum_elapsed_s = 0.0; };
    std::optional<Hazard> hazard;
};

// ── DOOR NAMES ARE OPAQUE (2026-10-29, door-identity-design part 1) ─────────────────────────────────────────────────
// A door node's name is `door_<N>` with N drawn from ONE monotonic counter that is persisted with this table and never
// goes back: a name is never handed to a second door, in this run or a later one. The name records nothing — not birth
// order, not which hole, not which room: identity across crossings is the PLACE (the (room, place) rows of the place table), and
// the passage identity is ltsm's. A door that is a door we already know (an identity row matched by
// place, a restored row, the crossed door carried across) asks for its remembered name; it gets it when no live node
// holds it, otherwise a fresh counter name — and nothing in door_concept depends on which of the two it got.
// (Was: the LOWEST free number, reserved names, and three rename paths that re-made a live node under a remembered
//  name — a name then recorded birth order and timing, drifted, and was reused for a different hole.)

/// The counter line appended after the rows: `#next_door,<N>`. A pre-counter reader drops it as one malformed row.
inline constexpr std::string_view kNextDoorTag = "#next_door";
inline constexpr std::string_view kHazardTag   = "#hazard";

/// N of a `door_<N>` name (N ≥ 1, digits only); nullopt for anything else.
inline std::optional<std::uint64_t> door_name_index(std::string_view name)
{
    if (not name.starts_with("door_")) return std::nullopt;
    const std::string_view digits = name.substr(5);
    std::uint64_t v = 0;
    if (digits.empty()) return std::nullopt;
    const auto [p, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), v);
    if (ec != std::errc{} or p != digits.data() + digits.size() or v == 0) return std::nullopt;
    return v;
}

/// Raise `next` past every `door_<N>` in `names` (a counter can only move forward).
template <class Names>
void observe_door_names(std::uint64_t& next, const Names& names)
{
    next = std::max<std::uint64_t>(next, 1);
    for (const auto& nm : names)
        if (const auto n = door_name_index(nm); n.has_value()) next = std::max(next, *n + 1);
}

/// The counter a run starts from: the persisted one, raised past every name the table remembers (a file written before
/// the counter existed, or edited by hand, cannot make the counter hand out a remembered name).
inline std::uint64_t next_door_index_floor(const ParsedIdentityTable& t)
{
    std::uint64_t next = std::max<std::uint64_t>(t.next_door_index, 1);
    for (const auto& r : t.rows)
        if (const auto n = door_name_index(r.name); n.has_value()) next = std::max(next, *n + 1);
    return next;
}

/// The name a new door node gets. `preferred_name` (the remembered name of a door we know) when no node in
/// `graph_door_names` (every live `door_*` node) wears it; otherwise `door_<next++>`. `next` is first raised past every
/// live name, so a fresh name can never collide with a node of an earlier run or another writer.
inline std::string allocate_door_name(std::string_view preferred_name, std::span<const std::string> graph_door_names,
                                      std::uint64_t& next)
{
    observe_door_names(next, graph_door_names);
    const bool preferred_free = not preferred_name.empty()
                                and std::ranges::find(graph_door_names, preferred_name) == graph_door_names.end();
    if (preferred_free)
    {
        // A remembered name in use again: the counter must stay past it too.
        if (const auto n = door_name_index(preferred_name); n.has_value()) next = std::max(next, *n + 1);
        return std::string(preferred_name);
    }
    return "door_" + std::to_string(next++);
}

namespace detail
{
inline bool num(std::string_view v, float& out)
{
    while (not v.empty() and (v.back() == '\r' or v.back() == ' ')) v.remove_suffix(1);
    if (v.empty()) return false;
    const auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
    return ec == std::errc{} and p == v.data() + v.size() and std::isfinite(out);
}
inline bool num_d(std::string_view v, double& out)
{
    while (not v.empty() and (v.back() == '\r' or v.back() == ' ')) v.remove_suffix(1);
    if (v.empty()) return false;
    const auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
    return ec == std::errc{} and p == v.data() + v.size() and std::isfinite(out);
}
inline bool num_i64(std::string_view v, std::int64_t& out)
{
    while (not v.empty() and (v.back() == '\r' or v.back() == ' ')) v.remove_suffix(1);
    if (v.empty()) return false;
    const auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
    return ec == std::errc{} and p == v.data() + v.size();
}
inline std::vector<std::string_view> split(std::string_view line)
{
    std::vector<std::string_view> c;
    for (std::size_t p = 0;;)
    {
        const auto q = line.find(',', p);
        c.emplace_back(line.substr(p, q == std::string_view::npos ? std::string_view::npos : q - p));
        if (q == std::string_view::npos) break;
        p = q + 1;
    }
    return c;
}
}   // namespace detail

inline ParsedIdentityTable parse_identity_table(std::istream& in)
{
    ParsedIdentityTable out;
    std::string line;
    if (not std::getline(in, line)) return out;   // empty file
    // A pre-2026-10-13 table (name,ap_x,ap_y) has no room column: its coordinates are in whichever room the agent sat
    // in when each row was written, so they cannot be trusted against any one room.
    if (not line.starts_with("room,")) { out.unkeyed_format = true; return out; }
    while (std::getline(in, line))
    {
        if (line.empty() or line == "\r") continue;
        const auto c = detail::split(line);
        if (c.size() == 2 and c[0] == kNextDoorTag)
        {
            if (std::int64_t n = 0; detail::num_i64(c[1], n) and n > 0)
                out.next_door_index = static_cast<std::uint64_t>(n);
            else
                ++out.malformed;
            continue;
        }
        if (c.size() == 3 and c[0] == kHazardTag)
        {
            double ch = 0.0, el = 0.0;
            if (detail::num_d(c[1], ch) and detail::num_d(c[2], el) and ch >= 0.0 and el >= 0.0) out.hazard = ParsedIdentityTable::Hazard{ch, el};
            else ++out.malformed;
            continue;
        }
        float x = 0.f, y = 0.f;
        if ((c.size() != kIdentityColsOld and c.size() != kIdentityCols17 and c.size() != kIdentityCols18
             and c.size() != kIdentityCols19 and c.size() != kIdentityCols22 and c.size() != kIdentityCols23
             and c.size() != kIdentityCols24 and c.size() != kIdentityColsFull) or c[0].empty()
            or not c[1].starts_with("door_") or not detail::num(c[2], x) or not detail::num(c[3], y)
            or std::hypot(x, y) > kIdentityMaxPlaceM)
        {
            ++out.malformed;
            continue;
        }
        IdentityRow r{std::string(c[0]), std::string(c[1]), Eigen::Vector2f(x, y), {}, {}, {}, {}};
        // Columns past the place (pose, leaf, belief, ledger …, 2026-10-20..11-13) are ignored: ltsm owns that memory now.
        out.rows.push_back(std::move(r));
    }
    return out;
}

inline void write_identity_table(std::ostream& f, std::span<const IdentityRow> rows, std::uint64_t next_door_index = 0,
                                 std::optional<ParsedIdentityTable::Hazard> hazard = std::nullopt)
{
    f.imbue(std::locale::classic());   // never emit a comma decimal separator
    f << kIdentityHeader << '\n';
    for (const auto& i : rows)
    {
        f << i.room << ',' << i.name << ',' << i.xy.x() << ',' << i.xy.y() << '\n';
    }
    if (next_door_index > 0) f << kNextDoorTag << ',' << next_door_index << '\n';
    if (hazard.has_value()) f << std::format("{},{},{}\n", kHazardTag, hazard->changes, hazard->sum_elapsed_s);   // shortest round-trip, locale-free
}

// ── THE RESTORE DECISION ─────────────────────────────────────────────────────────────────────────────────────────

/// A door node live in the graph at the moment of the re-entry: its name, and its aperture in the ENTERED room's
/// frame when that resolves (a door HELD in the room left behind may not resolve; its name still blocks).
struct LiveDoor
{
    std::string                    name;
    std::optional<Eigen::Vector2f> xy_in_room;
    std::string                    room;   ///< DR3 F1: the room the node hangs from (for the PlaceLive log); empty = unknown
};

/// Values are logged (RestoreSkip a=); NameLive is RETIRED (2026-10-29: a live name no longer blocks a restore — the
/// restored door takes a fresh name) and kept only so PlaceLive stays 2.
enum class SkipReason { NoPose, NameLive, PlaceLive, Removed };

/// ★DR3 (dr2acc_01/04): what the restore knows of a live door node — whether it descends from the room being restored
/// (`of_room`), whether it is the face that room was ENTERED through (`entry_face`: the exit fact, link 2), and its aperture
/// placed in that room's frame.
struct LiveDoorFact
{
    std::string                    name;
    bool                           of_room = false;
    bool                           entry_face = false;
    std::optional<Eigen::Vector2f> xy_in_room;
    std::string                    room;   ///< the room the node hangs from (exit_fact::room_of), for the log
    std::uint64_t                  id = 0;
};

/// The live doors that can HOLD a hole of the room being restored. A face belongs to one room (a passage has one face per room),
/// so a face of another room is never the same face as one of this room's notes, wherever the cross-room chain
/// (room <- robot <- other room <- wall <- door, two localisations) places it: dr2acc_01 restored room_2 while room_3's faces were
/// still held (ltsm archives the room left behind a cycle later) and room_3's DOOR_0 face, placed near door_2 through a fresh room
/// frame, kept door_2 from coming back. The one face of another room that does hold a hole here is the one the room was entered
/// through: that is a fact (link 2), not a place, and it covers the carry-pending case (the crossed face still held in the room
/// left behind, its mirror not made yet). Names pass through unchanged (the one-model adoption reads them).
/// ★DR3 F3: when memory names the note of the entry hole (EntryHole, from ltsm's passage: the entry face's twin in this room),
/// that note is held BY FACT (plan_restore), whatever the chain makes of the entry face's pose — so the entry face then holds no
/// place at all: a mis-placed entry face (it is placed through the same two-localisation chain) cannot block another note.
/// Without that fact the entry face holds its hole by place, as a door of the room does (the fallback; its pose may not resolve,
/// which the caller logs).
[[nodiscard]] inline std::vector<LiveDoor> hole_holders(std::span<const LiveDoorFact> doors, bool entry_hole_by_fact = false)
{
    std::vector<LiveDoor> out;
    out.reserve(doors.size());
    for (const auto& d : doors)
    {
        const bool holds = d.of_room or (d.entry_face and not entry_hole_by_fact);
        out.push_back({d.name, holds ? d.xy_in_room : std::nullopt, d.room});
    }
    return out;
}

/// ★DR3 F3: the entry hole as a FACT: the note of this room that is the twin (ltsm's passage) of the face the room was entered
/// through. `face` names that entry face, `face_room` its room, for the log.
struct EntryHole { std::string note, face, face_room; };

struct RestoreDecision
{
    /// DR3 F1: what holds the hole of a PlaceLive skip — the nearest live door inside the same-hole distance (its name, room and
    /// place in the restoring room's frame), or the entry face by fact (no place).
    struct Blocker { std::string name, room; std::optional<Eigen::Vector2f> xy; bool by_fact = false; };
    struct Skip { std::string name; SkipReason reason; std::optional<Blocker> by = std::nullopt; };
    std::vector<IdentityRow> restore;
    std::vector<Skip>        skipped;
    bool not_recalled = false;   ///< the room is fresh (not a recall): nothing is restored, whatever its name
};

/// The same-hole distance of a remembered door: the identity radius + its width (note_identity's gate). ONE expression, shared by
/// plan_restore's place test and drop_refuted_places.
[[nodiscard]] inline float restore_same_hole_m(float reacquire_radius_m, float width_m)
{
    return std::max(0.f, reacquire_radius_m) + std::max(0.f, width_m);
}

/// Which of `room`'s remembered doors to recreate on entering it.
///  · Only when the room IS a recall (`recalled`): a fresh room sharing a name with old rows restores nothing.
///  · A row without a pose cannot be recreated (old 4-column / birth row) — skipped, the caller logs it.
///  · A door already live is not duplicated: by PLACE — a live door whose aperture lies within the same-hole distance
///    (identity radius + the remembered width, as note_identity uses). NOT by name (2026-10-29): names are opaque, a
///    row whose name a live node wears is still restored when its hole is free, under a fresh name (allocate_door_name).
inline RestoreDecision plan_restore(std::span<const IdentityRow> rows, std::string_view room, bool recalled,
                                    std::span<const LiveDoor> live, float reacquire_radius_m,
                                    const std::optional<EntryHole>& entry = std::nullopt)
{
    RestoreDecision d;
    if (not recalled) { d.not_recalled = true; return d; }
    for (const auto& r : rows)
    {
        if (r.room != room) continue;
        if (r.removed_ms.has_value()) { d.skipped.push_back({r.name, SkipReason::Removed}); continue; }   // "no door here", kept as a prior
        if (entry.has_value() and r.name == entry->note)   // DR3 F3: the entry hole, by fact (before the pose: it needs none)
        {
            d.skipped.push_back({r.name, SkipReason::PlaceLive, RestoreDecision::Blocker{entry->face, entry->face_room, std::nullopt, true}});
            continue;
        }
        if (not r.pose.has_value()) { d.skipped.push_back({r.name, SkipReason::NoPose}); continue; }
        const float same_hole = restore_same_hole_m(reacquire_radius_m, r.pose->width);
        const LiveDoor* nearest = nullptr;
        float best = same_hole;
        for (const auto& l : live)
            if (l.xy_in_room.has_value() and l.xy_in_room->allFinite())
                if (const float dist = (*l.xy_in_room - r.xy).norm(); dist < best) { best = dist; nearest = &l; }
        if (nearest != nullptr)
            d.skipped.push_back({r.name, SkipReason::PlaceLive, RestoreDecision::Blocker{nearest->name, nearest->room, nearest->xy_in_room, false}});
        else
            d.restore.push_back(r);
    }
    return d;
}

/// ONE-MODEL (S10): which of `room`'s remembered doors to recreate, with no same-hole radius. A note is a labelled Bernoulli (its note's L
/// and state, seeded by seed_restored_instance) unless a live door already CARRIES its responsibility: `explained(row)` says the live
/// door's aperture takes the note place's likelihood against "a new door at that place" (core::place_explained_by, the MAP comparison of
/// the masks' responsibilities). That note is skipped as PlaceLive: the caller adopts it into the live door (mark_adopted), no second door.
template <class Explained>
inline RestoreDecision plan_restore_by_responsibility(std::span<const IdentityRow> rows, std::string_view room, bool recalled,
                                                      Explained&& explained)
{
    RestoreDecision d;
    if (not recalled) { d.not_recalled = true; return d; }
    for (const auto& r : rows)
    {
        if (r.room != room) continue;
        if (r.removed_ms.has_value()) { d.skipped.push_back({r.name, SkipReason::Removed}); continue; }
        if (not r.pose.has_value()) { d.skipped.push_back({r.name, SkipReason::NoPose}); continue; }
        if (explained(r)) d.skipped.push_back({r.name, SkipReason::PlaceLive});
        else              d.restore.push_back(r);
    }
    return d;
}

/// Rows (notes from ltsm carry no removed_ms) that lie on a REFUTED place of this room (a removed PlaceRow: "no door here", also the rows
/// injected from the private phantom file): memory never deletes a refuted face, so the agent drops them here, same-hole gate as
/// plan_restore. `dropped` names them, for the log and for adoption (ltsm then retires the note).
/// A refutation is EVIDENCE WITH A DATE, not a verdict for ever (live dm10, 2026-11-14): door_4 was removed, re-born 0.23 m away,
/// crossed, and its note was then dropped on re-entry by the stale removed row. So a refuted place drops a note only when the
/// removal is NEWER than the note's last sighting (the later observation supersedes the earlier one; an unknown sighting time
/// counts as oldest), and a CROSSED door is never dropped: a crossing is proof that the opening exists (place_belief.h).
// kept: memory, not evidence — the dated refutation (04d256d7) is a record of what was seen and when, not a model term; its same-hole
// test is the identity gate that names the same place (no responsibility exists for a place no live door holds).
struct RefutedPlace { Eigen::Vector2f xy = Eigen::Vector2f::Zero(); std::int64_t removed_ms = 0; };
struct RefutedSplit { std::vector<IdentityRow> kept; std::vector<std::string> dropped; };
[[nodiscard]] inline RefutedSplit drop_refuted_places(std::span<const IdentityRow> rows, std::span<const RefutedPlace> refuted,
                                                      float reacquire_radius_m)
{
    RefutedSplit out;
    for (const auto& r : rows)
    {
        const float same_hole = restore_same_hole_m(reacquire_radius_m, r.pose.has_value() ? r.pose->width : 0.f);
        const std::int64_t last_seen = std::max(r.seen_wall_ms.value_or(0), r.sighted_ms.value_or(0));
        const bool drop = not r.crossed.value_or(false) and std::ranges::any_of(refuted, [&](const RefutedPlace& p)
        { return p.xy.allFinite() and (p.xy - r.xy).norm() < same_hole and p.removed_ms > last_seen; });
        if (drop) out.dropped.push_back(r.name);
        else      out.kept.push_back(r);
    }
    return out;
}

/// Upsert BY PLACE WITHIN `room`: ONE row per hole, under its REMEMBERED (oldest) name.
/// The target is the oldest row of this room that has the same name or lies on the same hole (`same_hole_m` = reacquire
/// radius + the opening's width); later duplicates of it are dropped. Rows are updated IN PLACE, so table order is age.
/// ★THE OLDEST NAME WINS (tourP9, 2026-10-21; supersedes the 2026-10-18 "the live door's name wins"). room_1's main door
///  kept turning into `door_4`: a duplicate birth on door_1's hole (tourP6: the restored door_1 sat at (0,0), the tracker
///  re-detected the real hole and could not reuse the live name) wrote ITS row over door_1's, and every later run
///  re-acquired the hole as door_4. A hole's name is a fact about the building, learnt once; a duplicate does not rename it.
/// ★THE PLACE IS A POSTERIOR, NOT THE LAST WRITE (tourP8 → tourP9). door_2's row moved 0.56 → 0.35 m along its wall: at
///  shutdown the door's fit had degraded (FE 1.60 vs 0.06, existence L = −4, P 0.02) and its estimate replaced a good
///  memory; tourP9's look then aimed 0.2–0.4 m off the hole. The writer is THIS hole's door with probability `weight`
///  (its P(exists)); otherwise the memory stands — so the remembered place moves to the posterior mean
///  xy + weight·(xy_new − xy). A credible door updates its row fully, a dying one barely moves it.
/// ★A HOLE IS CUT IN ONE WALL (2026-11-12, chat_e2e13): `same_hole_yaw_rad` = the gate's reach in the apertures' yaw difference
///  (mod π: a door seen from its other side is the same hole), joined with the place in ONE elliptical gate
///  (|Δxy| / same_hole_m)² + (δ / same_hole_yaw_rad)² < 1. Without it a door on the PERPENDICULAR wall 0.7 m from a corner —
///  door_24, framed in room_1's partition — was "the same hole" as DOOR_0 (door_22, removed a minute before) at shutdown:
///  door_22's row took the partition pose (yaw −3.11 → +1.59) and lost its removal, so the next session would restore DOOR_0
///  in the partition. A row without a pose (a birth) has no yaw: the place alone decides, as before. Default ∞ = place only.
inline bool upsert_row(std::vector<IdentityRow>& rows, const std::string& room, IdentityRow row, float same_hole_m,
                       float weight = 1.0f, float same_hole_yaw_rad = std::numeric_limits<float>::infinity())
{
    if (room.empty() or not row.name.starts_with("door_") or not row.xy.allFinite() or row.xy.norm() > kIdentityMaxPlaceM)
        return false;
    const auto same = [&](const IdentityRow& i, const Eigen::Vector2f& at, const std::string& nm)
    {
        if (i.room != room) return false;
        if (i.name == nm) return true;
        const float dp = (i.xy - at).norm() / same_hole_m;
        float dy = 0.0f;
        if (i.pose.has_value() and row.pose.has_value() and std::isfinite(same_hole_yaw_rad) and same_hole_yaw_rad > 0.0f)
        {
            const float d = std::remainder(i.pose->yaw - row.pose->yaw, std::numbers::pi_v<float>);   // mod π: either face
            dy = std::isfinite(d) ? d / same_hole_yaw_rad : 0.0f;
        }
        return dp * dp + dy * dy < 1.0f;
    };
    auto it = std::ranges::find_if(rows, [&](const IdentityRow& i) { return same(i, row.xy, row.name); });
    if (it == rows.end())
    {
        row.room = room;
        rows.push_back(std::move(row));
        return true;
    }
    const float a = std::isfinite(weight) ? std::clamp(weight, 0.f, 1.f) : 0.f;   // clamp: `weight` is a probability, kept in its domain [0,1]; not a decision threshold
    const auto mix = [a](float o, float n) { return o + a * (n - o); };
    const auto mix_angle = [a](float o, float n) { return o + a * std::remainder(n - o, 2.0f * std::numbers::pi_v<float>); };
    IdentityRow& t = *it;
    const std::string incoming = row.name;
    t.xy = t.xy + a * (row.xy - t.xy);
    // the place's precision moves with the place (Task D-C round 2): a mixed place is as well known as the mix of the two
    if (row.place_sd.has_value())
        t.place_sd = t.place_sd.has_value() ? mix(*t.place_sd, *row.place_sd) : *row.place_sd;
    if (row.pose.has_value())
    {
        if (t.pose.has_value())
            t.pose = RestorePose{mix_angle(t.pose->yaw, row.pose->yaw), mix(t.pose->width, row.pose->width),
                                 mix(t.pose->height, row.pose->height), mix(t.pose->depth, row.pose->depth)};
        else
            t.pose = row.pose;
    }
    if (row.exist_logodds.has_value())
    {
        t.exist_logodds = row.exist_logodds;   // the belief as it is now: it is already a posterior
        t.exist_physical = row.exist_physical;
        t.crossed = t.crossed.value_or(false) or row.crossed.value_or(false);   // proof is monotonic: a later write cannot unlearn it
        t.seen_wall_ms  = row.seen_wall_ms;    // …and its age goes with it (Task D-C)
        t.ledger        = row.ledger;          // …and the views it came from (L_evidence = their sum + the carried part)
        t.visit         = row.visit;
        t.removed_ms    = row.removed_ms;      // a live door writing here ends a removal; the removal itself writes it back
    }
    if (row.leaf.has_value())
    {
        if (t.leaf.has_value())
        {
            LeafMemory m;
            m.hinge_xy  = t.leaf->hinge_xy + a * (row.leaf->hinge_xy - t.leaf->hinge_xy);
            const Eigen::Vector2f od = t.leaf->open_dir + a * (row.leaf->open_dir - t.leaf->open_dir);
            m.open_dir  = od.norm() > 1e-6f ? Eigen::Vector2f(od.normalized()) : row.leaf->open_dir;
            m.hinge_llr = mix(t.leaf->hinge_llr, row.leaf->hinge_llr);
            m.swing_llr = mix(t.leaf->swing_llr, row.leaf->swing_llr);
            m.phi       = mix(t.leaf->phi, row.leaf->phi);
            m.phi_sigma = mix(t.leaf->phi_sigma, row.leaf->phi_sigma);
            t.leaf = m;
        }
        else
            t.leaf = row.leaf;
    }
    // ONE row per hole: drop every later row of this room that is the incoming name or lies on the target's hole.
    const IdentityRow keep = t;
    const auto first = std::distance(rows.begin(), it);
    for (auto j = rows.begin() + first + 1; j != rows.end();)
        j = (same(*j, keep.xy, keep.name) or (j->room == room and j->name == incoming)) ? rows.erase(j) : j + 1;
    return true;
}

/// Room recognition swap (spec 2026-10-22): a room entered FRESH while ltsm had not yet recognised it is PROVISIONAL.
/// When ltsm then posts a LATE recall (recall_late) for the room entered, that room is a recalled entry (its doors
/// are restored) and the provisional room just left is dead: room names are never reused, so its identity rows go
/// (drop_room). An early recall, or none, drops nothing.
struct RoomEntryPlan { bool recalled = false; bool drop_left = false; };
// `startup_announced` (warm start, 2026-11-01): the announcement is ltsm's START-UP recall of the room the robot starts in
// (common/room_transition/startup_recall.h) — the first room is then a remembered one and its doors are restored.
inline RoomEntryPlan plan_room_entry(bool first_resolution, bool recall_announced, bool recall_late,
                                     std::string_view left_room, std::string_view entered_room, bool startup_announced = false)
{
    RoomEntryPlan p;
    p.recalled = recall_announced and (not first_resolution or startup_announced);
    p.drop_left = p.recalled and recall_late and not left_room.empty() and left_room != entered_room;
    return p;
}

/// Room-transition protocol, case 2 (C2.8): ltsm's recognition proposal for the room the robot is IN, as door_concept sees it.
/// room_concept ACCEPTS by renaming the proposal's parent P to K IN PLACE (same node id) and writing state="accepted" on
/// proposal_<K>; it REJECTS by writing state="rejected" only.
struct ProposalView { std::string name; std::uint64_t parent = 0; std::string state; };

/// What following `current` means this cycle. Identity is the NODE ID: the same id under a new name is a RENAME, never a
/// room change (nothing is released or held), and no `current` edge at all is "no information", not a release.
enum class FollowKind { NoInformation, Same, First, Change };
[[nodiscard]] inline FollowKind room_follow_kind(std::uint64_t followed_id, std::optional<std::uint64_t> current)
{
    if (not current.has_value()) return FollowKind::NoInformation;
    if (followed_id == *current) return FollowKind::Same;
    return followed_id == 0 ? FollowKind::First : FollowKind::Change;
}

struct AdoptionPlan { bool restore = false; bool drop_old = false; bool reseat = false; };

/// A CROSSING WITHDRAWN (clean16, 2026-11-09). The room P is adopted IN PLACE as the very room the crossed door was carried from: recognition has concluded the robot
/// never left. `adopted_name` = the name P wears now, `carried_from` = the room the door crossed in (the carried door's source room). The door must go.
[[nodiscard]] inline bool crossing_withdrawn(std::string_view adopted_name, std::string_view carried_from)
{
    return not carried_from.empty() and adopted_name == carried_from;
}

/// Every name THIS agent has held beliefs under, per room node id. The frame change P -> K applies to beliefs formed under a
/// name other than K, whichever of {rename, "accepted"} arrives first (room_concept renames FIRST and writes "accepted"
/// LAST, so the rename is normally seen a cycle earlier). First sight already named K ⇒ no other name ⇒ nothing to move.
class RoomNameHistory
{
public:
    void observe(std::uint64_t room_id, const std::string& name) { names_[room_id].insert(name); }
    [[nodiscard]] std::vector<std::string> others(std::uint64_t room_id, std::string_view name) const
    {
        std::vector<std::string> out;
        if (const auto it = names_.find(room_id); it != names_.end())
            for (const auto& n : it->second) if (n != name) out.push_back(n);
        return out;
    }
private:
    std::unordered_map<std::uint64_t, std::set<std::string>> names_;
};

/// Does `id` belong to `room_id`? Walk the parent chain (door -> wall -> floor -> room, or door -> room), the same chain
/// resolve_wall relies on, stopping at the root (parent 0) or at a node already visited (a malformed cyclic graph).
template <class ParentOf>
[[nodiscard]] bool descends_from(std::uint64_t id, std::uint64_t room_id, ParentOf parent_of)
{
    std::set<std::uint64_t> visited;
    while (id != 0 and visited.insert(id).second)
    {
        id = parent_of(id);
        if (id == room_id) return true;
    }
    return false;
}

/// An ACCEPTED proposal for the current room (parent == its id, named for the name it now wears): that room is RECALLED
/// under K, once (`already_handled`). `other_names` = the names this agent held beliefs under for this room id that are not
/// K (RoomNameHistory::others): their identity rows go (names are never reused) and the beliefs are re-seated by the frame
/// change. Rejected / pending: nothing — the room stays as entered (FRESH). Merging the live doors into K's remembered ones
/// is plan_restore's place test (PlaceLive).
[[nodiscard]] inline AdoptionPlan plan_adoption(std::span<const ProposalView> proposals, std::uint64_t room_id,
                                                std::string_view room_name, std::span<const std::string> other_names,
                                                bool already_handled)
{
    AdoptionPlan p;
    if (already_handled or room_id == 0 or room_name.empty()) return p;
    const std::string want = "proposal_" + std::string(room_name);
    p.restore = std::ranges::any_of(proposals, [&](const ProposalView& v)
    { return v.parent == room_id and v.name == want and v.state == "accepted"; });
    p.drop_old = p.restore and not other_names.empty();
    p.reseat = p.drop_old;
    return p;
}

/// Room-transition protocol, case C1.4: a room ltsm ANNOUNCED (recall_<room>) is a REMEMBERED room, not a new one. Its
/// doors come back from the identity table (plan_restore, the crossed door's face included: it is a row of that room, and
/// a face already live at its place is skipped by place), so no entry mirror is invented for it. Only a proto-room nobody
/// announced is new, and gets the mirror of the door it was entered through.
/// Which room nodes were ANNOUNCED, as a fact about the room's identity that persists: the verdict is taken ONCE, when a
/// room node is first seen, from whether its recall_<name> metaconcept is live THEN (room_concept builds a recalled room by
/// reading that very node, so it is live while the room is born), and kept under the room's node id until that node is gone.
/// It does not depend on the recall still existing later (ltsm retires it), nor on a name latch cleared at a room switch,
/// nor on a stale latch for a room never entered (another room is another id).
class AnnouncedRooms
{
public:
    /// First sight of `room_id` fixes the verdict; later calls ignore `recall_live_now`.
    void observe(std::uint64_t room_id, bool recall_live_now) { verdict_.emplace(room_id, recall_live_now); }
    [[nodiscard]] bool announced(std::uint64_t room_id) const
    { const auto it = verdict_.find(room_id); return it != verdict_.end() and it->second; }
    [[nodiscard]] bool seen(std::uint64_t room_id) const { return verdict_.contains(room_id); }
    /// Forget rooms whose node is gone.
    template <class Pred> void prune(Pred room_exists) { std::erase_if(verdict_, [&](const auto& kv) { return not room_exists(kv.first); }); }
    [[nodiscard]] std::size_t size() const { return verdict_.size(); }
private:
    std::unordered_map<std::uint64_t, bool> verdict_;
};

[[nodiscard]] inline bool entry_mirror_wanted(bool room_is_proto, bool recall_announced)
{
    return room_is_proto and not recall_announced;
}

/// Delete every identity row of `room`; returns the dropped door names (for the decision log).
inline std::vector<std::string> drop_room(std::vector<IdentityRow>& rows, std::string_view room)
{
    std::vector<std::string> names;
    std::erase_if(rows, [&](const IdentityRow& r) { if (r.room != room) return false; names.push_back(r.name); return true; });
    return names;
}

/// A REMEMBERED LEAF STATE has an AGE. The existence of a restored door is aged by PlaceTable::aged_L (a hazard learned
/// from revisits, Gamma prior). This constant serves the LEAF only: the leaf channel's move-hazard HYPERPRIOR
/// (door_leaf_channel.h: one uncommanded leaf move per 10-min run length), kept as a copy here so this header stays pure (no
/// door_belief.h); tests/test_door_identity_table.cpp static_asserts it equals the leaf channel's ratio. It is a BORROWED rate
/// and is stated as such: it is not a measured rate of change of a door's existence.
inline constexpr double kLeafRestoreHazardPerS = 1.0 / 600.0;   // BORROWED: kLeafMoveHyperShape / kLeafMoveHyperTimeS

/// THE REMEMBERED LEAF AGES (2026-11-01, warm13: DOOR_2 remembered open at 120 deg from a run 5517 s earlier, restored at its
/// old σ; the door was shut, P(passable) stayed 1.00 while the robot stared at it, and nothing asked to open it). The angle
/// is a STATE: with probability e^{-hΔt} (the same hazard as above — here it is the leaf channel's own move hazard, its
/// proper source) the leaf is still where it was seen, else it was moved since and is anywhere in [0, phi_max] (uniform).
/// The mixture, moment-matched to the (phi, σ) the belief is seeded with. Hinge and swing side are STRUCTURE: not aged.
/// No stamp ⇒ the age is unknown ⇒ the uniform prior.
[[nodiscard]] inline std::pair<float, float> restore_leaf_phi(float phi, float sigma, std::optional<std::int64_t> seen_wall_ms,
                                                              std::int64_t now_wall_ms, float phi_max)
{
    const double surv = seen_wall_ms.has_value()
        ? std::exp(-kLeafRestoreHazardPerS * std::max<double>(0.0, double(now_wall_ms - *seen_wall_ms) * 1e-3)) : 0.0;
    const double pm = std::max(1e-3, double(phi_max));
    const double u_mean = 0.5 * pm, u_m2 = pm * pm / 3.0;   // uniform on [0, pm]: E[phi], E[phi^2]
    const double mean = surv * double(phi) + (1.0 - surv) * u_mean;
    const double m2 = surv * (double(sigma) * sigma + double(phi) * phi) + (1.0 - surv) * u_m2;
    return {static_cast<float>(mean), static_cast<float>(std::sqrt(std::max(0.0, m2 - mean * mean)))};
}

/// THE EXISTENCE A ROW REMEMBERS IS THE EVIDENCE, NOT THE STRUCTURAL PRIOR. The prior is replaced from the place every update
/// (PlaceBelief), so writing the full L would count it twice on every round trip. The row stores the evidence part.
/// DR1 round 1: without a crossing's term — the crossing is the latch `crossed`, re-entered unaged at restore (PlaceBelief::memory_evidence).
template <class Inst>
[[nodiscard]] float remembered_logodds(const Inst& inst)
{
    return inst.belief.memory_evidence();   // Task 8: the place belief's evidence part (spec §3.7: the row is the belief)
}

/// The part of remembered_logodds that is physical evidence (PlaceBelief::Sp): stored alongside so a restore does not saturate it (place_belief.h).
template <class Inst>
[[nodiscard]] float remembered_physical(const Inst& inst) { return inst.belief.memory_physical(); }

/// THE AGE OF WHAT A ROW REMEMBERS IS THE AGE OF ITS LAST EVIDENCE (DR1). A row's seen_ms dates its evidence for the restore's
/// ageing (PlaceTable::age_factor); a row with none is "evidence of unknown age" and comes back as ignorance. A detection is evidence,
/// and so is a crossing: the entry mirror is born carrying the crossed face's evidence plus the crossing (carried_belief) and may never
/// be detected from its own room — its row had no seen_ms, so a restore threw the crossing proof away. The later of the two times;
/// absent when neither happened.
[[nodiscard]] inline std::optional<std::int64_t> remembered_seen_ms(std::int64_t last_detection_ms, std::int64_t last_evidence_ms)
{
    const std::int64_t t = std::max(last_detection_ms, last_evidence_ms);
    return t > 0 ? std::optional<std::int64_t>(t) : std::nullopt;
}

/// ★ONE DOOR, TWO FACES (DR1, toiletpilot1_D01). A crossing is a fact about the HOLE: P(crossed | no door) = 0 whichever face the
/// robot went in by. Yet the proof reached one face's memory only: the entry mirror is born with it, while the face of the room LEFT
/// is archived by ltsm without it (confirm_carried_crossing writes it to the CSV row and the place row, never to the node ltsm
/// archives) — ltsm_20261208_005942: r1_door_1 never crossed, its mirror r2_door_2 crossed. ltsm's topology holds the fact for the
/// PASSAGE (passage_crossings), i.e. for both faces. So a face of a passage memory says was crossed is restored with the latch set.
/// Its evidence is NOT touched: a memory stores the evidence without the crossing's term (PlaceBelief::memory_evidence), and the
/// proof's evidence enters at restore from the latch, unaged (PlaceTable::restore_into) — so every face, whether its own record says
/// crossed (the confirmed mirror), says nothing (the face left; a mirror archived while its crossing was pending) or carries no
/// evidence at all (a record from before the notes format), comes back with exactly one crossing term.
[[nodiscard]] inline IdentityRow with_passage_proof(IdentityRow r, bool passage_crossed)
{
    if (passage_crossed) r.crossed = true;
    return r;
}

/// A door with fewer matched frames than this and no fresh detection is not fitted this cycle (process_door_node). A door
/// that is KNOWN without being seen now — the crossed door carried across, a door restored from memory — is given this
/// many so it is fitted (its belief initialised from its node), which is also what lets the existence channel judge it
/// and what lets its pragmatic affordances (approach / open / cross, which need a fitted aperture) be offered.
inline constexpr int kFitWithoutFreshDataFrames = 5;
inline bool fitted_this_cycle(bool has_fresh_data, int matched_frames)
{
    return has_fresh_data or matched_frames >= kFitWithoutFreshDataFrames;
}

/// Seed the instance of a RESTORED door from its row. ★Writes the pose too (tourP6): the node-added path may already
/// have built the instance the moment the node was inserted — BEFORE its RT edge existed — reading its place as (0,0);
/// the restore must not trust that read (nor skip seeding because the instance "already exists"), it must state it.
/// `Inst` is rc::DoorInstance (templated so the harness needs no DSR).
/// A door RESTORED from memory and not detected since (its last detection is still the row's). Its approach is offered
/// without × P(exists): driving to the standpoint is what settles whether it exists (chat_e2e15: door_21 restored at
/// P 0.30 got neither an approach nor a look, and `cross door_21` failed approach_not_offered 3/3). Every other door,
/// a fresh phantom included (pingpong27), keeps its approach × P(exists).
template <class Inst>
[[nodiscard]] bool restored_unseen(const Inst& inst)
{
    return inst.restored_detection_wall_ms >= 0 and inst.last_detection_wall_ms == inst.restored_detection_wall_ms;
}

template <class Inst, class Belief>
void seed_restored_instance(Inst& inst, const IdentityRow& r, const Belief& restored,
                            std::chrono::steady_clock::time_point now)
{
    auto s = inst.model.state();
    s.cx = s.ap_cx = r.xy.x();
    s.cy = s.ap_cy = r.xy.y();
    s.cz = 0.f;
    if (r.pose.has_value())
    {
        s.yaw = s.ap_yaw = r.pose->yaw;
        s.w = r.pose->width; s.h = r.pose->height; s.thickness = r.pose->depth;
    }
    s.phi = 0.f;
    inst.model.set_state(s);
    // Task 9: THE belief comes back from the row (PlaceTable::restored_belief): its ledger, and its evidence aged by the learned
    // change hazard. The structural prior re-enters from the room at the first update.
    inst.belief.carried = restored.carried;
    inst.belief.carried_sc = restored.carried_sc;
    inst.belief.crossing = restored.crossing;
    inst.belief.ledger = restored.ledger;
    inst.belief.lookalike = restored.lookalike;
    inst.belief.crossed = restored.crossed;
    inst.belief.identity_only_g = restored.identity_only_g;
    // The door's age carries on from the row's stamp (a restored door not seen this visit keeps aging).
    // Task D-C round 2 (tour3C): the remembered place's precision seeds the belief's along-wall σ (DoorFit's lazy init).
    inst.remembered_place_sd = r.place_sd;
    inst.last_detection_wall_ms = r.seen_wall_ms.value_or(0);
    inst.restored_detection_wall_ms = inst.last_detection_wall_ms;   // restored_unseen(): until a fresh detection moves it
    inst.place_row_name = r.name;   // the revisit is sampled by the core, per visit, against this row
    inst.matched_frames   = std::max(inst.matched_frames, kFitWithoutFreshDataFrames);
    inst.seed_wh_from_box = true;
    if (r.leaf.has_value())
    {
        inst.leaf_side_hint   = std::make_pair(r.leaf->hinge_xy, r.leaf->open_dir);
        inst.phi_est          = r.leaf->phi;
        inst.phi_sigma        = r.leaf->phi_sigma;
        inst.hinge_llr        = r.leaf->hinge_llr;
        inst.swing_llr        = r.leaf->swing_llr;
        inst.phi_last_t       = now;
        inst.phi_from_command = false;
    }
}

inline const char* to_string(SkipReason s)
{
    switch (s)
    {
        case SkipReason::NoPose:    return "no remembered pose (identity-only row)";
        case SkipReason::NameLive:  return "a door of that name is already live (retired reason)";
        case SkipReason::PlaceLive: return "a live door already holds that hole";
        case SkipReason::Removed:   return "removed for absence (kept as a prior: no door here)";
    }
    return "?";
}

}   // namespace rc::door
