// What a person's answer takes from the cabinet agent (cabinet_denied_places.h). Run: ./denied_places_test
#include <cstdio>
#include <string>
#include <vector>

#include "cabinet_denied_places.h"

using rc::reported::Predicate;
namespace dp = rc::denied_places;
static int fails = 0;
static void check(const char* what, bool ok) { if (not ok) { std::printf("FAIL %s\n", what); ++fails; } }

int main()
{
    const std::string place = "#room_3#1.2#2.4#0#0.9#0.5";
    const dp::Storeys s;
    const auto taken = [&](Predicate p, const std::string& t, const char* room = "room_3") 
    {
        const auto r = rc::reported::class_report(p, t, 4.6, 5);
        return r ? dp::taken(*r, room, s) : std::nullopt;
    };

    const auto vanity = taken(Predicate::is_a, "cabinet_w0_base#bathroom_vanity" + place);
    check("'it is a bathroom vanity' takes the place", vanity.has_value());
    check("... of the size it was drawn with", vanity and vanity->cx == 1.2f and vanity->cy == 2.4f and vanity->w == 0.9f and vanity->d == 0.5f);
    check("... and only the storey the run stands in", vanity and vanity->z0 == 0.0f and vanity->z1 == s.wall_bottom);
    check("'it is not a cabinet' takes it too", taken(Predicate::is_not, "cabinet_w0_base#cabinet" + place).has_value());
    const auto up = taken(Predicate::is_a, "cabinet_w0_up#bookshelf" + place);
    check("a hanging run leaves the one below it", up and up->z0 == s.base_top and up->z1 == s.ceiling);

    check("'yes, it is a cabinet' takes nothing", not taken(Predicate::is_a, "cabinet_w0_base#cabinet" + place));
    check("... nor does 'it is not a wardrobe'", not taken(Predicate::is_not, "cabinet_w0_base#wardrobe" + place));
    check("another room's answer takes nothing here", not taken(Predicate::is_a, "cabinet_w0_base#bathroom_vanity" + place, "room_1"));
    check("another agent's object is not mine to give", not taken(Predicate::is_a, "sofa_1#armchair" + place));
    check("an answer without a place takes nothing", not taken(Predicate::is_a, "cabinet_w0_base#bathroom_vanity"));
    check("an answer about something else takes nothing", not taken(Predicate::exists, "cabinet_w0_base"));

    // corrected after the hand-over: the vanity made of it "is a cabinet" gives the place back, whichever report comes first
    const auto said = [](std::uint64_t stamp, Predicate p, const std::string& t) { return rc::reported::OpenReport{stamp, {p, t}, 4.6}; };
    const auto given = said(5, Predicate::is_a, "cabinet_w0_base#bathroom_vanity" + place);
    const auto back = said(9, Predicate::is_a, "bathroom_vanity_2#cabinet#room_3#1.25#2.35#0#0.8#0.45");
    check("one answer takes one place", dp::taken_places(std::vector{given}, "room_3", s).size() == 1);
    check("the vanity 'is a cabinet' gives it back", dp::taken_places(std::vector{given, back}, "room_3", s).empty());
    check("... in either order", dp::taken_places(std::vector{back, given}, "room_3", s).empty());
    check("a vanity elsewhere gives nothing back",
          dp::taken_places(std::vector{given, said(9, Predicate::is_a, "bathroom_vanity_3#cabinet#room_3#4#2.4#0#0.8#0.45")}, "room_3", s).size() == 1);

    if (vanity)
    {
        const std::vector claims{dp::claim_of(*vanity)};
        check("a point inside is no evidence for a cabinet", rc::exclusion::explained_by_other(1.2f, 2.4f, 0.5f, claims));
        check("a point beside it still is", not rc::exclusion::explained_by_other(2.2f, 2.4f, 0.5f, claims));
        check("a point of the unit above still is", not rc::exclusion::explained_by_other(1.2f, 2.4f, 1.8f, claims));
    }
    if (fails == 0) std::printf("denied_places_test: all passed\n");
    return fails != 0;
}
