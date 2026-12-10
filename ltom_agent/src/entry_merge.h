// entry_merge.h — FM1: two stored entries that are the same object are one memory. The comparison is the live engine's
// (rc::one_or_two, countable_merge_explain.h: one object vs two on both position beliefs, the MAP decides), not a distance cutoff.
//
// Why LTOM needs it. LTOM keys memories by the uid an owner mints, and an owner mints a fresh uid whenever a birth cannot claim
// the dead one (the offer gap, a twin birth: ltom_diag_1209). Each such uid is a permanent entry, so one chair was remembered two
// or three times (tour5: chair_326, chair_327 stored beside chair_321). The entries are dead objects, so there is no latest look:
// the decision is the beliefs alone (kappa = 0 drops the look term), exactly as merge_decide does for a track pair with no detection.
//
// The model's inputs, none of them chosen here:
//   · each entry's last keyframe: mean and variances in the room frame, and its fitted footprint;
//   · the class's footprint prior (mean and spread across objects) from the class manifest [prior.footprint] / [prior.depth] — the
//     same numbers the live engine's merge model reads (merge_model). A class whose manifest declares none (table, cabinet,
//     bottle: "no canonical footprint") is never compared: with no prior there is no one-vs-two model, so the entries stay as is;
//   · the room's outline area as LTOM read it from the room node (Repertory::room_area). A room never seen with an outline is not
//     compared either (the live engine WAITs on a missing outline too, it does not guess).
// The measured clutter intensity (detection table) and P_D enter only through the latest look, which a dead entry does not have.
// Entries that are in a moved-link, or still alive, are left alone: the owner's word (or its live node) is the identity there.
#pragma once

#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "repertory.h"
#include "../../countable_concept/src/countable_merge_explain.h"
#include "../../common/concept_manifest/manifest_toml.h"

namespace ltom
{
// A class's footprint prior across objects (manifest [prior.footprint] = width, [prior.depth] or depth_* = depth).
struct ClassFootprint { float w = 0, w_sd = 0, d = 0, d_sd = 0; };

// <dir>/<cls>.concept.toml; nullopt when the file or the prior (mean AND spread) is not declared.
inline std::optional<ClassFootprint> load_class_footprint(const std::string& dir, const std::string& cls)
{
    try
    {
        const auto t = rc::manifest::parse_manifest(dir + "/" + cls + ".concept.toml");
        const auto num = [&](const char* path) { return t.at_path(path).value<double>(); };
        const auto w = num("prior.footprint.mean_m"), wsd = num("prior.footprint.std_m");
        if (not w or not wsd) return std::nullopt;
        auto d = num("prior.footprint.depth_mean_m"), dsd = num("prior.footprint.depth_std_m");
        if (not d) d = num("prior.depth.mean_m");
        if (not dsd) dsd = num("prior.depth.std_m");
        if (not d) d = w;                                // a square-footprint prior: the one extent describes both
        if (not dsd) dsd = wsd;                          // one declared spread (bed): it covers both extents, as the live engine's depth_std()
        return ClassFootprint{static_cast<float>(*w), static_cast<float>(*wsd), static_cast<float>(*d), static_cast<float>(*dsd)};
    }
    catch (const std::exception&) { return std::nullopt; }
}
inline std::map<std::string, ClassFootprint> load_class_footprints(const std::string& dir, const std::vector<std::string>& classes)
{
    std::map<std::string, ClassFootprint> out;
    for (const auto& c : classes)
        if (const auto f = load_class_footprint(dir, c)) out[c] = *f;
    return out;
}
using ClassFootprints = std::map<std::string, ClassFootprint>;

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

// P(one object) > 1/2 for two dead entries of one class in one room; false when the class prior or the room area is unknown.
inline bool same_object(const Entry& a, const Entry& b, const ClassFootprints& fp, const Repertory& r)
{
    const auto ka = std::ranges::max_element(a.keyframes, {}, &Keyframe::t_ms);
    const auto kb = std::ranges::max_element(b.keyframes, {}, &Keyframe::t_ms);
    if (a.cls != b.cls or ka->room_key != kb->room_key) return false;
    const auto f = fp.find(a.cls);
    const auto area = r.room_area(ka->room_key);
    if (f == fp.end() or not area) return false;
    rc::MergeModel m;
    m.area_m2 = *area;
    m.width_m = f->second.w; m.width_sd = f->second.w_sd;
    m.depth_m = f->second.d; m.depth_sd = f->second.d_sd;
    m.kappa = 0.f;   // dead objects: no latest look to weigh
    return rc::one_or_two(track_of(a), track_of(b), {}, m).log_odds > 0.0;
}

// Collapses every pair of stored entries that are one object. The survivor is the entry with the most sightings (the most
// evidence), the lower uid on a tie. Returns the (survivor, dropped) pairs.
inline std::vector<std::pair<std::uint64_t, std::uint64_t>> collapse_duplicates(Repertory& r, const ClassFootprints& fp)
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
                if (not mergeable(b->second) or not same_object(a->second, b->second, fp, r)) continue;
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
