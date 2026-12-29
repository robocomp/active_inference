#pragma once
// The person's open answers about a CLASS ("sofa_1 is an armchair", "it is not a sofa"), as the agent of one class reads them. LTOM keeps one
// `ltom_report_*` node per open answer; what follows from them is DERIVED at every poll and never stored, so a later "yes, it is a sofa" or a
// withdrawn answer undoes it, and coming back to the room or a restart keeps it.
//   denials      places where this agent makes no object: it was said to be of another class, or not of this one
//   places       places whose masks are this agent's although retina gives them another class's label
//   about_mine   the answers about an object this agent holds or will hold there
// An answer acts by its PLACE, not by the object's name: names are given again after a restart.
#include <span>
#include <string>
#include <vector>

#include "countable_tracker_cycle.h"   // trk::Denial
#include "../../common/reported/class_answers.h"
#include "label_claim.h"               // rc::ClaimedPlace, rc::place_track

namespace rc::countable::reports
{
using rc::reported::ClassReport;
using rc::reported::class_report;
struct ClassView { std::vector<trk::Denial> denials; std::vector<rc::ClaimedPlace> places; std::vector<ClassReport> about_mine; };

/// The answers are settled first: a newer one at the same place corrects the older ones (class_answers.h).
inline ClassView view_of(std::span<const ClassReport> open, const std::string& own_class)
{
    ClassView v;
    for (const auto& r : rc::reported::settled({open.begin(), open.end()}))
    {
        const std::string held_as = rc::reported::class_of_node(r.claim.object);
        const bool said_mine = r.claim.cls == own_class, was_mine = held_as == own_class;
        if (not said_mine and not (r.is and was_mine)) continue;            // about two other classes, or a denial of another one
        v.about_mine.push_back(r);
        const auto where = rc::place_track(*r.claim.place);
        if (r.is != said_mine) v.denials.push_back({r.claim.place->room, where});
        else if (not was_mine) v.places.push_back({r.claim.place->room, rc::reported::label_of_class(held_as), where});
    }
    return v;
}

/// Which of the objects held is the one at `where`: the most probable to be ONE object with it, if that is more probable than two. -1: none.
inline int object_at(const rc::MergeTrack& where, std::span<const rc::MergeTrack> held, const rc::MergeModel& mm)
{
    int best = -1;
    double p_best = 0.5;
    for (std::size_t k = 0; k < held.size(); ++k)
        if (const double p = rc::one_or_two(held[k], where, {}, mm).p_one; p > p_best) { p_best = p; best = int(k); }
    return best;
}
}   // namespace rc::countable::reports
