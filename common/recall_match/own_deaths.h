// own_deaths.h — RO5: an owner's OWN record of the objects it removed in the working room, offered as recall candidates until
// ltom's offer of the same uid stands. Pure (no graph): the agent records at the death and merges at the birth. Main thread only.
//
// The gap (GR5 finding 3, RO3 concern 2). An in-room death (a MERGE, the class factor, free-space removal) reaches ltom only
// through its poll and its owner-grace (~3.5 s measured: store3w chair_2 merged at 620.75, re-offered 624.25; store2 chair_27
// removed 1365.31, offered 1368.75). A birth at that spot inside the gap saw no candidate for the uid that just died there and
// took a fresh one (chair_8, chair_28): a duplicate memory of one object.
//
// The model. RO1's rule is "not knowing the recall state is not 'nothing remembered'". Here the state IS known, and known by
// the owner itself: it has just removed the object, so it has the dead uid, where it was (the belief's room-frame mean and
// covariance) and what it was worth. That record is the same statement ltom will make a few seconds later, so the owner
// offers it at once — no wait, no timer, no new graph node:
//   · record(room, cand)   at the death (in the working room only: a left-behind object is not a death, ltom offers it back);
//   · with(room, offers)   at a birth: ltom's offers + the records ltom does not offer yet. A record whose uid ltom now offers is
//                          DROPPED (ltom's statement supersedes it: its prior pools the owner's statements across sessions);
//                          records of another room are dropped (a candidate must be in the birth's frame, as recall_room says);
//   · taken(uid)           a birth took it (take once).
// A record ltom never offers (ltom down, or the uid never reached its repertory) lasts for the visit: the owner remembers its own
// dead in the room it is in.
//
// What a record is worth (its log prior) is RO3's quantity: the time-average of the owner's published existence statements over
// the object's life (pooled_log_prior); none published = not stated (log 1, position alone), exactly as recall_candidates reads
// an offer without obj_exist_prob. ⚑ Approximation: this life only; ltom's pool also holds earlier sessions' statements.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "recall_match.h"

namespace rc
{
class OwnDeaths
{
public:
    void record(std::uint64_t room, const RecallCand& c)
    {
        enter(room);
        std::erase_if(recs_, [&](const RecallCand& r) { return r.cand.uid == c.cand.uid; });
        recs_.push_back(c);
    }
    std::vector<RecallCand> with(std::uint64_t room, std::vector<RecallCand> offers)
    {
        enter(room);
        std::erase_if(recs_, [&](const RecallCand& r)
        { return std::ranges::any_of(offers, [&](const RecallCand& o) { return o.cand.uid == r.cand.uid; }); });
        offers.insert(offers.end(), recs_.begin(), recs_.end());
        return offers;
    }
    void taken(std::uint64_t uid) { std::erase_if(recs_, [&](const RecallCand& r) { return r.cand.uid == uid; }); }
    std::size_t size() const { return recs_.size(); }

private:
    void enter(std::uint64_t room)
    {
        if (room != room_) { recs_.clear(); room_ = room; }
    }
    std::uint64_t room_ = 0;
    std::vector<RecallCand> recs_;
};

// FM1: what an in-room death is worth as a memory — the BELIEF AT DEATH, and whether it is a memory at all.
//   merged       the dead node was the SAME object as the survivor (the one-vs-two comparison said so): its memory is the survivor's,
//                so nothing is stored under the dead uid (a candidate for it would be a second memory of one object);
//   unmeasured   no look ever updated the belief (matched_looks == 0): its existence is the prior alone, which says nothing about
//                an object having been SEEN, so it does not become a memory of one;
//   otherwise    the existence posterior at death, p_final: an absence-killed node carries what the evidence left (hood_31 died at
//                p 0.05 and was stored at 0.400 as the time-average of its life). Returned as the candidate's log prior.
// nullopt = store nothing.
inline std::optional<float> death_log_prior(bool merged, float matched_looks, float p_final)
{
    if (merged or not (matched_looks > 0.f) or not std::isfinite(p_final)) return std::nullopt;
    return std::log(std::clamp(p_final, 0.f, 1.f));
}

// log of the mean of n published statements (sum / n); 0 (not stated) when none was published.
inline float pooled_log_prior(double sum, int n)
{
    if (n <= 0) return 0.f;
    return std::log(static_cast<float>(std::clamp(sum / n, 0.0, 1.0)));
}
}   // namespace rc
