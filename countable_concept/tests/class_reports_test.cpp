// The person's open answers about a class, as one agent reads them (plan new-concepts 2, Task 3).
#include "class_reports.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
namespace rep = rc::countable::reports;
using rc::reported::Predicate;

const std::string kPlace = "#room_1#-2.49#3.51#0.97#1.05#1";
rep::ClassReport said(Predicate p, const std::string& target, std::uint64_t stamp = 5)
{
    const auto r = rep::class_report(p, target, 4.595, stamp);
    CHECK(r.has_value());
    return *r;
}
struct Counts { std::size_t denied, places, mine; bool operator==(const Counts&) const = default; };
Counts of(const std::vector<rep::ClassReport>& open, const std::string& cls)
{ const auto v = rep::view_of(open, cls); return {v.denials.size(), v.places.size(), v.about_mine.size()}; }

int main()
{
    // "sofa_1 is an armchair": the sofa's place is denied to the sofa agent, given to the armchair agent, nothing to the table's
    const std::vector is_armchair{said(Predicate::is_a, "sofa_1#armchair" + kPlace)};
    CHECK((of(is_armchair, "sofa") == Counts{1, 0, 1}));
    CHECK((of(is_armchair, "armchair") == Counts{0, 1, 1}));
    CHECK((of(is_armchair, "table") == Counts{0, 0, 0}));
    const auto v = rep::view_of(is_armchair, "armchair");
    CHECK(v.places[0].room == "room_1" and v.places[0].label == "sofa" and v.places[0].where.mu.x() == -2.49f and v.places[0].where.w == 1.05f);
    CHECK(rep::view_of(is_armchair, "sofa").denials[0].room == "room_1");
    // retina's words for the giving class, and a name with more than a number after it
    CHECK(rep::view_of(std::vector{said(Predicate::is_a, "tv_stand_2#desk" + kPlace)}, "desk").places[0].label == "tv stand");
    CHECK(rep::view_of(std::vector{said(Predicate::is_a, "cabinet_w0_base#bathroom_vanity" + kPlace)}, "bathroom_vanity").places[0].label == "cabinet");
    // "it is not a sofa": denied, and nobody is given it
    CHECK((of({said(Predicate::is_not, "sofa_1#sofa" + kPlace)}, "sofa") == Counts{1, 0, 1}));
    CHECK((of({said(Predicate::is_not, "sofa_1#sofa" + kPlace)}, "armchair") == Counts{0, 0, 0}));
    // "yes, it is a sofa": no denial and no claim, whoever held it before; the sofa agent still folds it
    CHECK((of({said(Predicate::is_a, "sofa_1#sofa" + kPlace)}, "sofa") == Counts{0, 0, 1}));
    CHECK((of({said(Predicate::is_a, "sofa_1#sofa" + kPlace)}, "armchair") == Counts{0, 0, 0}));
    // corrected after the hand-over: "sofa_1 is an armchair", then of the object it became "armchair_1 is a sofa", drawn a little apart.
    // The newer answer holds: the sofa agent may hold it again, the armchair agent may not. In whatever order the reports come.
    const std::string kDrawnAgain = "#room_1#-2.40#3.45#0.90#0.95#0.85", kElsewhere = "#room_1#1.2#0.5#0#0.95#0.85";
    const auto first = said(Predicate::is_a, "sofa_1#armchair" + kPlace, 5), back = said(Predicate::is_a, "armchair_1#sofa" + kDrawnAgain, 9);
    for (const auto& open : {std::vector{first, back}, std::vector{back, first}})
    {
        CHECK(rep::view_of(open, "sofa").denials.empty() and rep::view_of(open, "sofa").places.size() == 1);
        CHECK(rep::view_of(open, "sofa").places[0].label == "armchair");
        CHECK((of(open, "armchair") == Counts{1, 0, 1}));
    }
    // corrected to a third class: neither of the first two may hold it, and what retina calls either of them there is the third's
    const std::vector third{first, said(Predicate::is_a, "armchair_1#bed" + kDrawnAgain, 9)};
    CHECK(of(third, "sofa").denied == 1 and of(third, "armchair").denied == 1);
    CHECK(rep::view_of(third, "bed").places.size() == 2 and of(third, "bed").denied == 0);
    // "it is not an armchair" takes the first answer back: the armchair agent may not hold it, the sofa agent may
    const std::vector taken_back{first, said(Predicate::is_not, "armchair_1#armchair" + kDrawnAgain, 9)};
    CHECK((of(taken_back, "sofa") == Counts{0, 0, 0}) and (of(taken_back, "armchair") == Counts{1, 0, 1}));
    // "it is not a sofa", then "armchair_1 is a sofa"
    CHECK(of({said(Predicate::is_not, "sofa_1#sofa" + kPlace, 5), back}, "sofa").denied == 0);
    // not corrections: an older answer, another place, another room, a newer answer that agrees, one about a thing of another class there
    CHECK(of({said(Predicate::is_a, "sofa_1#armchair" + kPlace, 9), said(Predicate::is_a, "armchair_1#sofa" + kDrawnAgain, 5)}, "sofa").denied == 1);
    CHECK(of({first, said(Predicate::is_a, "armchair_1#sofa" + kElsewhere, 9)}, "sofa").denied == 1);
    CHECK(of({first, said(Predicate::is_a, "armchair_1#sofa#room_2#-2.40#3.45#0.90#0.95#0.85", 9)}, "sofa").denied == 1);
    CHECK((of({first, said(Predicate::is_a, "armchair_1#armchair" + kDrawnAgain, 9)}, "armchair") == Counts{0, 1, 2}));
    CHECK(of({first, said(Predicate::is_a, "chair_4#bed" + kDrawnAgain, 9)}, "sofa").denied == 1
          and of({first, said(Predicate::is_a, "chair_4#bed" + kDrawnAgain, 9)}, "armchair").places == 1);
    // the report withdrawn: nothing is left of it
    CHECK((of({}, "sofa") == Counts{0, 0, 0}) and (of({}, "armchair") == Counts{0, 0, 0}));
    // without a place nothing can be denied, claimed or found again; other answers are not about a class
    CHECK(not rep::class_report(Predicate::is_a, "sofa_1#armchair", 4.595, 5));
    CHECK(not rep::class_report(Predicate::exists, "sofa_1", 4.595, 5) and not rep::class_report(Predicate::gone, "mem:41", 1.4, 5));
    CHECK(not rep::class_report(Predicate::is_a, "sofa_1#armchair" + kPlace, std::nan(""), 5));

    // which of the objects I hold an answer is about: the one at the place, by whatever name it has now
    rc::countable::trk::CoreParams P;
    P.concept_class = "sofa"; P.detection_noise_m = 0.35f; P.prior_footprint_m = 1.95f; P.prior_depth_m = 0.92f;
    P.merge_clutter_rate = 0.01f; P.merge_split_prob = 0.0178f; P.plaus.prior_footprint_std = 0.35f; P.plaus.prior_depth_std = 0.08f;
    const auto mm = rc::countable::trk::merge_model(P, 25.0f);
    const auto held = [](float x, float y) { rc::MergeTrack t; t.mu = {x, y}; t.w = 1.1f; t.h = 0.95f; t.P = Eigen::Matrix2f::Identity() * 0.0009f;
                                             t.w_var = t.h_var = 0.004f; t.yaw_var = 0.01f; return t; };
    const auto& where = v.places[0].where;
    CHECK(rep::object_at(where, std::vector{held(1.0f, 1.0f), held(-2.45f, 3.48f)}, mm) == 1);
    CHECK(rep::object_at(where, std::vector{held(1.0f, 1.0f)}, mm) == -1);
    CHECK(rep::object_at(where, {}, mm) == -1);
    std::printf("class_reports_test: all passed\n");
}
