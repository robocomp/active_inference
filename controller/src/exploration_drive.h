#pragma once
// exploration_drive.h — the EXPLORATION DRIVE's decision core (spec docs/superpowers/specs/2026-11-05-exploration-tour-design.md).
// Pure: no DSR. SpecificWorker builds the inputs each cycle and acts through start_door_passage.
//
// Doors are the curiosity (door_concept's looks find them); crossing is the intrinsic motivation. In a room:
//   explore (the open contest: afford_room + door looks) until the room is PROMOTED, or MaxRoomS has passed (the one
//   deliberate time limit, decision 5 — every leave says which); then cross the door of greatest door_value (P(exists)/distance:
//   the nearest when all are certain) that is found and not yet crossed; if there is none, return through the door the room was FIRST entered by (a depth-first search whose root is
//   the start room, which has no entry door); in the start room with nothing left: Done.
// A door whose passage failed is skipped for the rest of that visit (re-entering the room clears it) — UNLESS there is NEW
// EVIDENCE about it (DoorEvidence below): a model event, never a timer (clean58, 2026-11-12).
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace rc::explore
{
/// ★ WHAT THE DRIVE KNOWS OF A DOOR THAT CAN CHANGE ITS MIND ABOUT A FAILED PASSAGE (clean58, 2026-11-12: the robot parked 26+ min at a
///   phantom door_3 whose cross was never offered; owner: "the robot should do something if it is not allowed to cross"). A failed
///   passage skips the door; it may be retried only once this differs from what it was at the failure — every field a DISCRETE model
///   event, no level of our own:
///     node_id      the door node re-born (door_concept deleted it and made another under the same name: a new hypothesis);
///     exists_map   its MAP on existence flipped (door_believed: P(exists) >= 1/2) — discrete ON PURPOSE, an event that lifts a record;
///     step_offered door_concept now offers a step it did not (`open` or `cross` on offer: the very thing a failed passage waited for).
///   NOT evidence here: a geometry refit (model_generation — door_concept bumps it every 3 mm, it would retry the door at once) and
///   the open/shut MAP (clean58's door_3 sat at P(passable) 0.54: noise around 1/2 would retake the door on every flicker). Both
///   reach the drive anyway through the step door_concept offers or withdraws.
struct DoorEvidence
{
    std::uint64_t node_id = 0;
    bool exists_map = true;
    bool step_offered = false;
    bool operator==(const DoorEvidence&) const = default;
};

struct DoorCand
{
    std::string door;
    bool found = false;     ///< door_concept offers aff_<door>_approach
    bool crossed = false;   ///< a crossing fact names it, or the LTSM holds a passage through it with crossings >= 1
    double dist_m = std::numeric_limits<double>::infinity();
    double p_exists = 1.0;  ///< P(exists) of the door (door_exists_p; no published belief = 1)
    DoorEvidence evidence{};///< the door's discrete belief now (a failed door is retried once this changes)
};

enum class Cause { None, Promoted, MaxTime, Return, Done, Stuck };

[[nodiscard]] inline const char* to_string(Cause c)
{
    switch (c)
    {
        case Cause::None: return "none";
        case Cause::Promoted: return "promoted";
        case Cause::MaxTime: return "max-time";
        case Cause::Return: return "return";
        case Cause::Done: return "done";
        case Cause::Stuck: return "stuck";
    }
    return "?";
}

struct Decision
{
    Cause cause = Cause::None;
    std::optional<std::string> door;
    bool is_return = false;
};

/// Recognition's posterior over [known rooms..., new] (ltsm_agent room_recognizer.cpp, `new` last): is a remembered room its best explanation?
/// A comparison between hypotheses, not a level. Before any candidates exist (fewer than 2 entries) there is nothing to lean on.
[[nodiscard]] inline bool recognition_leans_known(std::span<const float> posterior)
{
    if (posterior.size() < 2) return false;
    return *std::ranges::max_element(posterior.first(posterior.size() - 1)) >= posterior.back();
}

/// P(exists) of a door; a door with no published belief (an older door agent, a door restored this cycle) is p = 1, explicitly.
[[nodiscard]] inline double door_exists_p(std::optional<float> p_exists) { return p_exists.has_value() ? static_cast<double>(p_exists.value()) : 1.0; }

/// The value of approaching a door that exists with probability p, per metre of path (dist_m, the controller's path cost):
///   p / dist.  With probability p the crossing happens (the drive's one intrinsic reward, a crossing, taken as the unit); with
///   probability 1-p the approach is wasted (value 0). The approach costs dist either way, so it is the shared denominator.
/// Pure expectation, no epistemic bonus: resolving a door's existence is door_concept's job (its looks, during the room's open
/// contest), and the value of information of a single-option choice is zero. Continuous and monotone in p on [0, 1]; p = 1 is
/// 1/dist (the drive's former "nearest"); p = 0 is 0. dist_m is the STRAIGHT-LINE robot-to-door distance (door_facts), not a route
/// length. It is +inf when unknown (mission_door_relation.h): p/inf would be 0 and drop a found door that is the only candidate, which
/// the old nearest-first rule kept as a last resort; so an unknown distance is valued as the farthest KNOWN one of the candidates (see
/// effective_dist), never as nothing. A door at dist 0 is worth +inf (it is at the doorway), harmless for the argmax.
[[nodiscard]] inline double door_value(double p, double dist_m) { return std::clamp(p, 0.0, 1.0) / dist_m; }

/// The distance a candidate is valued at: its own when known; +inf (unknown) is taken as the farthest known one among `doors` (the
/// least attractive KNOWN place, so an unknown never beats a measured door of equal p), or 1 m when none is known (then all tie).
[[nodiscard]] inline double effective_dist(const DoorCand& d, std::span<const DoorCand> doors)
{
    if (std::isfinite(d.dist_m)) return d.dist_m;
    double far = 0.0;
    for (const auto& o : doors) if (std::isfinite(o.dist_m)) far = std::max(far, o.dist_m);
    return far > 0.0 ? far : 1.0;
}
[[nodiscard]] inline double door_value(const DoorCand& d, std::span<const DoorCand> doors) { return door_value(d.p_exists, effective_dist(d, doors)); }

/// Is this door's MAP "exists" (P >= 1/2)? Used ONLY for DoorEvidence.exists_map: an EVENT (the MAP flipped) that lifts a failure record.
/// It must be discrete: a continuous p would differ from its value at the failure on every cycle and retry the door on every flicker
/// (clean58). Choosing and continuing use door_value instead; the one hold that still reads P >= 1/2 is Drive::step's door_coming (pre-existing, flagged there).
[[nodiscard]] inline bool door_believed(std::optional<float> p_exists) { return not p_exists.has_value() or p_exists.value() >= 0.5f; }

/// door_concept's statement (node `door_questions`): the room it speaks about and "open" | "settled".
struct DoorQuestions { std::uint64_t room_id = 0; std::string state; };

/// Has door_concept no open question about this room? A statement about another room is no answer (promotion and re-entry race it);
/// no statement at all (an older door agent) does not hold the drive. Spec 2026-11-09-undecided-candidate-look.
[[nodiscard]] inline bool doors_settled(const std::optional<DoorQuestions>& q, std::uint64_t room_id)
{
    return not q.has_value() or (q->room_id == room_id and q->state == "settled");
}

class Drive
{
public:
    explicit Drive(double max_room_s) : max_room_s_(max_room_s) {}

    // `remembered_uncrossed`: passages of this room the LTSM remembers, never crossed, whose door is not in view yet (a
    // re-entered room shows only the face it was entered by at first — final review C1). While there is one, and the room's
    // clock has not run out, the drive waits: the room's looks re-find it. No new limit: MaxRoomS bounds the wait.
    Decision step(const std::string& room, bool promoted, const std::vector<DoorCand>& doors, bool passage_active, double now_s,
                  int remembered_uncrossed = 0, bool doors_are_settled = true)
    {
        if (not start_room_.has_value()) start_room_ = room;
        if (not entered_s_.contains(room)) entered_s_[room] = now_s;
        if (passage_active) return {};   // reconsider() owns the observations while a passage is in flight
        (void)observe(room, doors);      // the snapshot reconsider() compares against: a decision is not itself an event
        const bool timed_out = now_s - entered_s_.at(room) > max_room_s_;
        if (not promoted and not timed_out) return {};
        const auto entry = entry_door(room);
        if (const DoorCand* best = best_door(room, doors); best != nullptr)
            return {.cause = promoted ? Cause::Promoted : Cause::MaxTime, .door = best->door, .is_return = false};
        // An open door question holds the drive: door_concept's own statement (`door_questions` -> `doors_are_settled`) about doors
        // not found yet, and the LTSM's remembered passages. MaxRoomS bounds it.
        // A believed door whose approach is not offered yet is a door about to be found (clean28: born, Done, offered 0.3 s later).
        // door_concept's "settled" does NOT cover it: its question is about doors NOT FOUND yet, and a just-born door already counts
        // as found there while its aff_<door>_approach is still pending here.
        // ⚠ THRESHOLD — the one left in this drive, PRE-EXISTING at 62f23ead and kept exactly: "believed" = P(exists) >= 1/2. It is
        //   also why a disproved P 0.05 door does not stall a room. The model-level replacement is for door_concept to publish "open"
        //   while any born door of the room has no approach decision yet; then this term goes and `doors_are_settled` alone holds.
        const bool door_coming = std::ranges::any_of(doors, [&](const DoorCand& d)
                                 { return d.p_exists >= 0.5 and not d.found and not d.crossed and not crossed_.contains(d.door)
                                          and d.door != entry.value_or("") and not still_failed(room, d); });
        if ((remembered_uncrossed > 0 or not doors_are_settled or door_coming) and not timed_out) return {};   // an open door question: leaving for good waits, MaxRoomS bounds it
        // ★ THE START ROOM WITH NO DOOR AT ALL is not evidence of a house with one room (clean43, 2026-11-11: the robot started in
        //   room_2, a small room whose shape converged — promoted — before it moved; every door was shut at the start and none was
        //   born yet; the drive read "no uncrossed door anywhere" and ended the tour DONE 5 s in). Every other room has at least the
        //   door it was entered by; the start room has none until one is found. So no door known there is an open door question,
        //   bounded by the same MaxRoomS — the room's own exploration goes on and finds its doors.
        if (not entry.has_value() and doors.empty() and not timed_out) return {};
        // a Return that already failed is not retried (final review C2) until there is new evidence about its door: Stuck says so
        if (entry.has_value() and still_failed(room, *entry, doors)) return {.cause = Cause::Stuck, .door = std::nullopt, .is_return = false};
        if (entry.has_value()) return {.cause = Cause::Return, .door = *entry, .is_return = true};
        return {.cause = Cause::Done, .door = std::nullopt, .is_return = false};
    }

    /// The room's clock has not run out (a room not entered yet has not started it).
    [[nodiscard]] bool within_room_time(const std::string& room, double now_s) const
    {
        const auto it = entered_s_.find(room);
        return it == entered_s_.end() or now_s - it->second <= max_room_s_;
    }

    /// ★ EVENT-DRIVEN, one rule. A passage in flight (a Return or a door) that has not committed to its doorway is reconsidered ONLY when
    /// a door EVENT happened since the last decision/reconsideration: a door newly found (offered), re-born (new node id), or newly
    /// offering a step (a step withdrawn and offered again counts: door_concept changed its offer, the same event DoorEvidence.step_offered
    /// uses to lift a failure; a near-tie can flip on such a poll, rarely, and only toward a strictly better door). Drift of p or of a distance is not evidence about which door to take (the straight-line distance even grows
    /// while the route bends; a poll-level comparison would flip between near-equal doors on pose jitter). No switching constant.
    /// On an event: a Return is worth 0 (no crossing), so any candidate door with p > 0 supersedes it (explore_tour11: DOOR_0 born
    /// 2.6 s after the Return was decided); a door in flight is superseded only by a STRICTLY greater door_value.
    [[nodiscard]] std::optional<Decision> reconsider(const std::string& room, const std::string& in_flight, const std::vector<DoorCand>& doors, bool in_flight_is_return)
    {
        if (not observe(room, doors)) return std::nullopt;
        const DoorCand* best = best_door(room, doors);
        if (best == nullptr or best->door == in_flight) return std::nullopt;
        const auto cur = std::ranges::find(doors, in_flight, &DoorCand::door);
        const double v_cur = (in_flight_is_return or cur == doors.end()) ? 0.0 : door_value(*cur, doors);
        if (not (door_value(*best, doors) > v_cur)) return std::nullopt;
        return Decision{.cause = Cause::Promoted, .door = best->door, .is_return = false};
    }

    /// After a crossing into `room` through `via_door` (the door of `room` the robot came in by).
    void note_entered(const std::string& room, const std::string& via_door, double now_s)
    {
        if (not via_door.empty())   // never an empty entry (final review C2): a later real one is still the first REAL entry
        {
            if (room != start_room_ and not entry_.contains(room)) entry_[room] = via_door;   // the FIRST entry: the DFS parent
            crossed_.insert(via_door);
        }   // the face just come in by is a crossed doorway in EVERY room, the start room included
        entered_s_[room] = now_s;
        failed_[room].clear();
        current_ = room;
    }

    /// The drive itself crossed `door` (its run memory; the graph's crossing fact / the LTSM may name other faces).
    void note_crossed(const std::string& door) { crossed_.insert(door); }

    /// A crossing that recognition withdrew (clean16): `door` of `from_room` was gone through, `into_room` turned out to be `from_room`. The
    /// crossing did not happen: the room the robot is in is `from_room`, the false room leaves no trace, the door is failed there.
    void note_crossing_withdrawn(const std::string& door, const std::string& entry_face, const std::string& into_room, const std::string& from_room)
    {
        crossed_.erase(door);
        crossed_.erase(entry_face);
        entry_.erase(into_room);
        entered_s_.erase(into_room);
        failed_.erase(into_room);
        failed_[from_room].insert_or_assign(door, DoorEvidence{});
        current_ = from_room;
    }

    /// The passage through `door` failed in the room the robot is in; `evidence` = the door's discrete belief at the failure (it is
    /// skipped until that changes — DoorEvidence). Default: a door with no evidence to read, skipped for the visit.
    void note_failed(const std::string& door, DoorEvidence evidence = {})
    {
        failed_[current_.value_or(start_room_.value_or(""))].insert_or_assign(door, evidence);
    }
    /// Doors whose failure was lifted by new evidence since the last call (the caller logs them).
    [[nodiscard]] std::vector<std::string> take_retried() { return std::exchange(retried_, {}); }
    /// Is `door` failed in `room` now (its failure not lifted by new evidence)?
    [[nodiscard]] bool is_failed(const std::string& room, const std::string& door) const
    {
        const auto r = failed_.find(room);
        return r != failed_.end() and r->second.contains(door);
    }

    [[nodiscard]] std::optional<std::string> entry_door(const std::string& room) const
    {
        if (const auto it = entry_.find(room); it != entry_.end()) return it->second;
        return std::nullopt;
    }

private:
    /// The most valuable door (door_value: expected crossing per metre, P(exists)/distance) of `room` that is found, not crossed, not the room's entry and not failed this visit (nullptr = none).
    /// ★ BELIEVED is read HERE, each decision, not frozen into `failed_` (clean46, 2026-11-11: door_7 = DOOR_0 dipped to P 0.41 for a
    ///   few seconds, was marked failed for the visit, recovered to 0.97 and was never taken again — the tour ended DONE at 2/3 doors).
    ///   A door is weighed by its belief each decision (door_value), so a dip lowers it smoothly and recovery restores it.
    [[nodiscard]] const DoorCand* best_door(const std::string& room, const std::vector<DoorCand>& doors)
    {
        const auto entry = entry_door(room);
        const DoorCand* best = nullptr;
        double best_v = 0.0;   // a door worth exactly nothing (p = 0) is no candidate
        for (const auto& d : doors)
        {
            if (not d.found or d.crossed or crossed_.contains(d.door) or (entry.has_value() and d.door == *entry) or still_failed(room, d)) continue;
            if (const double v = door_value(d, doors); v > best_v) { best = &d; best_v = v; }
        }
        return best;
    }

    /// Has a door EVENT happened in `room` since the last observation (a door new to the list, found where it was not, re-born under
    /// another node id, or offering a step it did not)? Records the snapshot either way.
    bool observe(const std::string& room, const std::vector<DoorCand>& doors)
    {
        auto& seen = seen_[room];
        bool event = false;
        for (const auto& d : doors)
        {
            const Snap now{.found = d.found, .node_id = d.evidence.node_id, .step_offered = d.evidence.step_offered};
            const auto it = seen.find(d.door);
            if (it == seen.end() or (now.found and not it->second.found) or now.node_id != it->second.node_id
                or (now.step_offered and not it->second.step_offered)) event = true;
            seen.insert_or_assign(d.door, now);
        }
        return event;
    }

    /// Is this door's failure in `room` still standing? NEW EVIDENCE (its DoorEvidence now differs from the one at the failure) lifts
    /// it, once: the record is erased, so the door is a candidate again and a second failure records the evidence anew.
    bool still_failed(const std::string& room, const DoorCand& d)
    {
        auto& failed = failed_[room];
        const auto it = failed.find(d.door);
        if (it == failed.end()) return false;
        if (it->second == d.evidence) return true;
        failed.erase(it);
        retried_.push_back(d.door);
        return false;
    }
    /// The same for a door named only (the entry door): with no candidate for it this cycle there is nothing new — still failed.
    bool still_failed(const std::string& room, const std::string& door, const std::vector<DoorCand>& doors)
    {
        const auto c = std::ranges::find(doors, door, &DoorCand::door);
        if (c != doors.end()) return still_failed(room, *c);
        return failed_[room].contains(door);
    }

    struct Snap { bool found = false; std::uint64_t node_id = 0; bool step_offered = false; };
    std::map<std::string, std::map<std::string, Snap>> seen_;   ///< room -> door -> what the drive last saw (observe)
    double max_room_s_;
    std::optional<std::string> start_room_, current_;
    std::map<std::string, std::string> entry_;
    std::map<std::string, double> entered_s_;
    std::map<std::string, std::map<std::string, DoorEvidence>> failed_;   ///< room -> door -> its evidence at the failure
    std::vector<std::string> retried_;   ///< failures lifted by new evidence (take_retried)
    std::set<std::string> crossed_;   ///< faces this drive crossed or entered by (explore_tour1: a re-entered face looked new)
};
}  // namespace rc::explore
