// entry_merge.h — FM1: two stored entries that are the same object are one memory. The comparison is the live engine's
// (rc::one_or_two, countable_merge_explain.h: one object vs two on both position beliefs, the MAP decides), not a distance cutoff.
//
// Why LTOM needs it. LTOM keys memories by the uid an owner mints, and an owner mints a fresh uid whenever a birth cannot claim
// the dead one (the offer gap, a twin birth: ltom_diag_1209). Each such uid is a permanent entry, so one chair was remembered two
// or three times (tour5: chair_326, chair_327 stored beside chair_321). The entries are dead objects, so there is no latest look:
// the decision is the beliefs alone (kappa = 0 drops the look term), exactly as merge_decide does for a track pair with no detection.
//
// What LTOM knows of each entry: the last keyframe (mean and variances in the room frame), and its fitted footprint. The class's
// typical footprint and spread are the owner's (not published to LTOM): the pair's own mean footprint stands in, spread 0, so
// a part-fit's offset term is the pair's own size difference. ⚑ The room area is not published either: the same default the
// recall match uses when a room has no outline (rc::recall::Params::room_area_m2 = 20 m2). Both only enter H2's density.
// Entries that are in a moved-link, or still alive, are left alone: the owner's word (or its live node) is the identity there.
#pragma once

#include <cmath>
#include <utility>
#include <vector>

#include "repertory.h"
#include "../../countable_concept/src/countable_merge_explain.h"

namespace ltom
{
inline constexpr float kDefaultRoomAreaM2 = 20.f;

inline bool mergeable(const Entry& e)
{
    return not e.lives.empty() and not e.keyframes.empty() and e.lives.back().end != End::alive and not e.continued_by and
           not e.continues and e.moves.empty();
}

inline rc::MergeTrack track_of(const Entry& e)
{
    const Keyframe& k = *std::ranges::max_element(e.keyframes, {}, &Keyframe::t_ms);
    rc::MergeTrack t;
    t.mu = Eigen::Vector2f(static_cast<float>(k.pose.x), static_cast<float>(k.pose.y));
    t.P = Eigen::Matrix2f::Zero();
    t.P(0, 0) = static_cast<float>(k.pose.vx);
    t.P(1, 1) = static_cast<float>(k.pose.vy);
    t.yaw = static_cast<float>(k.pose.yaw);
    t.yaw_var = static_cast<float>(k.pose.vyaw);
    t.w = e.w; t.h = e.d;
    return t;
}

// P(one object) > 1/2 for two dead entries of one class in one room.
inline bool same_object(const Entry& a, const Entry& b)
{
    const auto ka = std::ranges::max_element(a.keyframes, {}, &Keyframe::t_ms);
    const auto kb = std::ranges::max_element(b.keyframes, {}, &Keyframe::t_ms);
    if (a.cls != b.cls or ka->room_key != kb->room_key) return false;
    rc::MergeModel m;
    m.area_m2 = kDefaultRoomAreaM2;
    m.width_m = 0.5f * (a.w + b.w); m.depth_m = 0.5f * (a.d + b.d);
    m.kappa = 0.f;   // dead objects: no latest look to weigh
    return rc::one_or_two(track_of(a), track_of(b), {}, m).log_odds > 0.0;
}

// Collapses every pair of stored entries that are one object. The survivor is the entry with the most sightings (the most
// evidence), the lower uid on a tie. Returns the (survivor, dropped) pairs.
inline std::vector<std::pair<std::uint64_t, std::uint64_t>> collapse_duplicates(Repertory& r)
{
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    for (bool again = true; again;)
    {
        again = false;
        const auto& es = r.entries();
        for (auto a = es.begin(); a != es.end() and not again; ++a)
        {
            if (not mergeable(a->second)) continue;
            for (auto b = std::next(a); b != es.end(); ++b)
            {
                if (not mergeable(b->second) or not same_object(a->second, b->second)) continue;
                const bool a_wins = a->second.n_sightings >= b->second.n_sightings;
                const auto keep = a_wins ? a->first : b->first, drop = a_wins ? b->first : a->first;
                r.absorb(keep, drop);
                out.emplace_back(keep, drop);
                again = true;
                break;
            }
        }
    }
    return out;
}
}   // namespace ltom
