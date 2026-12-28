// Offline test of common/reported/reported.h (pure report model and the speaker's reliability).
#include "../reported.h"

#include <cmath>
#include <print>
#include <vector>

using namespace rc::reported;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

static void generic_prior_llr()
{
    CHECK(std::abs(report_llr(reliability({})) - 1.386) < 1e-3);
}
static void reliability_learns_both_ways()
{
    const std::vector<double> good(10, 1.0), bad(10, 0.0);
    CHECK(report_llr(reliability(good)) > 2.3);
    CHECK(report_llr(reliability(bad)) < 0.0);
}
static void soft_count()
{
    Reliability r;
    r.score(0.25);
    CHECK(std::abs(r.a - 4.25) < 1e-12 and std::abs(r.b - 1.75) < 1e-12);
}
static void claim_round_trip()
{
    for (const Report& x : {Report{Predicate::door_shut, "door_2"}, Report{Predicate::gone, "mem:41"},
                            Report{Predicate::door_open, "door_1"}, Report{Predicate::moved, "mem:7"}})
    {
        const auto d = decode_claim(encode_claim(x));
        CHECK(d.has_value() and d->predicate == x.predicate and d->target == x.target);
    }
    CHECK(encode_claim(Report{Predicate::door_shut, "door_2"}) == "door_shut|door_2");
    CHECK(encode_claim(Report{Predicate::gone, "mem:41"}) == "gone|mem:41");
    CHECK(family_of(Predicate::door_open) == Family::door and family_of(Predicate::gone) == Family::object);
}
static void unknown_predicate_rejected()
{
    CHECK(not decode_claim("colour|mem:3").has_value());
    CHECK(not decode_claim("gone").has_value());
    CHECK(not decode_claim("gone|").has_value());
    CHECK(not decode_claim("").has_value());
}
// An answer about a class may carry the object's place, so that another agent can take the object over there.
static void class_answer_round_trip()
{
    const ClassClaim bare{"sofa_1", "sofa", std::nullopt};
    CHECK(encode_class(bare) == "sofa_1#sofa");
    const auto b = decode_class("sofa_1#sofa");
    CHECK(b and b->object == "sofa_1" and b->cls == "sofa" and not b->place);

    const ClassClaim placed{"sofa_1", "armchair", Place{"room_1", -2.49f, 3.51f, 0.97f, 1.05f, 1.0f}};
    CHECK(encode_class(placed) == "sofa_1#armchair#room_1#-2.49#3.51#0.97#1.05#1");
    const auto p = decode_class(encode_class(placed));
    CHECK(p and p->object == "sofa_1" and p->cls == "armchair" and p->place);
    CHECK(p and p->place and p->place->room == "room_1" and p->place->x == -2.49f and p->place->y == 3.51f and p->place->yaw == 0.97f
          and p->place->w == 1.05f and p->place->d == 1.0f);
    // the detector's own words survive: a class is named by its slug
    const auto v = decode_class("cabinet_2#bathroom_vanity#room_3#0.3#2.1#0#0.9#0.5");
    CHECK(v and v->cls == "bathroom_vanity" and v->place and v->place->yaw == 0.0f);
}
static void class_answer_refused()
{
    for (const char* s : {"", "sofa_1", "sofa_1#", "#sofa", "sofa_1#sofa#room_1", "sofa_1##room_1#1#1#0#1#1",
                          "sofa_1#armchair#room_1#-2,49#3.51#0.97#1.05#1", "sofa_1#armchair#room_1#nan#3.51#0.97#1.05#1",
                          "sofa_1#armchair#room_1#1#1#inf#1#1", "sofa_1#armchair##1#1#0#1#1", "sofa_1#armchair#room_1#1#1#0#0#1",
                          "sofa_1#armchair#room_1#1#1#0#1#-1", "sofa_1#armchair#room_1#1#1#0#1#1#", "sofa_1#armchair#room_1#1#1#0#1#1#9"})
        if (decode_class(s)) { std::println(stderr, "FAIL: decoded '{}'", s); ++failures; }
}
static void one_question_with_or_without_place()
{
    CHECK(question_of({Predicate::is_a, "sofa_1#sofa"}) == "sofa_1#class");
    CHECK(question_of({Predicate::is_a, "sofa_1#armchair#room_1#-2.49#3.51#0.97#1.05#1"}) == "sofa_1#class");
}
// The class an object's node name speaks of: the name up to its first part with a digit; and the detector's words for a class name.
static void class_of_a_name()
{
    CHECK(class_of_node("sofa_12") == "sofa" and class_of_node("tv_stand_3") == "tv_stand" and class_of_node("cabinet_w0_base") == "cabinet");
    CHECK(class_of_node("sofa") == "sofa" and class_of_node("") == "");
    CHECK(label_of_class("tv_stand") == "tv stand" and label_of_class("sofa") == "sofa");
}

int main()
{
    class_of_a_name();
    class_answer_round_trip();
    class_answer_refused();
    one_question_with_or_without_place();
    generic_prior_llr();
    reliability_learns_both_ways();
    soft_count();
    claim_round_trip();
    unknown_predicate_rejected();
    if (failures == 0) std::println("test_reported: all passed");
    return failures == 0 ? 0 : 1;
}
