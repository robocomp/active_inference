// Offline test of src/human.h (pure model of the human at the chat).
#include "../src/human.h"
#include "../src/repertory.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <print>

using namespace ltom;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

constexpr std::uint64_t kA = (20ull << 40) | 34;
constexpr std::uint64_t kB = (20ull << 40) | 35;
constexpr std::uint64_t kUnknown = (20ull << 40) | 999;

static Repertory repertory()
{
    Repertory r(3000);
    Entry a; a.uid = kA; a.cls = "chair"; a.name = "chair_34"; r.insert_loaded(a);
    Entry b; b.uid = kB; b.cls = "chair"; b.name = "chair_35"; r.insert_loaded(b);
    return r;
}
static Claim owns(std::uint64_t uid, std::uint64_t stamp) { return Claim{ClaimKind::owns, "", uid, "that's my chair", stamp}; }
static Claim disowns(std::uint64_t uid, std::uint64_t stamp) { return Claim{ClaimKind::disowns, "", uid, "that is not my chair", stamp}; }
static bool rejected(const Answer& a) { return a.text.starts_with("rejected:"); }

static void test_name_is_kept_with_history()
{
    auto r = repertory();
    HumanBook b;
    CHECK(not b.name().has_value());
    CHECK(b.apply(Claim{ClaimKind::name, "Pablo", 0, "my name is Pablo", 1}, r, 1000).text == "recorded");
    CHECK(b.apply(Claim{ClaimKind::name, "Paul", 0, "call me Paul", 2}, r, 2000).text == "recorded");
    CHECK(b.name() == std::optional<std::string>("Paul"));
    CHECK(b.human().names.size() == 2);
    CHECK(b.human().names[0].value == "Pablo" and b.human().names[0].said.words == "my name is Pablo");
    CHECK(b.human().names[1].said.t_ms == 2000);
    CHECK(b.human().id == "human_1" and b.human().role == "developer");
}
static void test_empty_name_rejected()
{
    auto r = repertory();
    HumanBook b;
    CHECK(rejected(b.apply(Claim{ClaimKind::name, "", 0, "my name is", 1}, r, 1000)));
    CHECK(b.human().names.empty());
}
static void test_owns_needs_a_memory_entry()
{
    auto r = repertory();
    HumanBook b;
    const auto a = b.apply(owns(kUnknown, 1), r, 1000);
    CHECK(rejected(a));
    CHECK(a.stamp == 1);
    CHECK(b.owned().empty());
}
static void test_owns_records_once()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(owns(kA, 1), r, 1000).text == "recorded");
    CHECK(b.apply(owns(kA, 2), r, 2000).text == "recorded");
    CHECK(b.owned().size() == 1);
    CHECK(b.human().things.size() == 1);
    CHECK(b.human().things[0].cls == "chair" and b.human().things[0].name_when_said == "chair_34");
    CHECK(b.human().things[0].said.words == "that's my chair" and b.human().things[0].said.t_ms == 1000);
}
static void test_disown_keeps_history()
{
    auto r = repertory();
    HumanBook b;
    b.apply(owns(kA, 1), r, 1000);
    CHECK(b.apply(disowns(kA, 2), r, 2000).text == "recorded");
    CHECK(b.owned().empty());
    CHECK(b.human().things.size() == 1);
    CHECK(b.human().things[0].retracted.has_value());
    CHECK(b.human().things[0].retracted->t_ms == 2000);
}
static void test_disown_of_not_owned_rejected()
{
    auto r = repertory();
    HumanBook b;
    CHECK(rejected(b.apply(disowns(kA, 1), r, 1000)));
    CHECK(b.human().things.empty());
}
static void test_reclaim_after_disown_is_a_new_entry()
{
    auto r = repertory();
    HumanBook b;
    b.apply(owns(kA, 1), r, 1000);
    b.apply(disowns(kA, 2), r, 2000);
    b.apply(owns(kA, 3), r, 3000);
    CHECK(b.human().things.size() == 2);
    CHECK(b.owned().size() == 1);
    CHECK(b.owned()[0] == &b.human().things[1]);
}
static void test_same_stamp_is_applied_once()
{
    auto r = repertory();
    HumanBook b;
    const auto a1 = b.apply(owns(kA, 7), r, 1000);
    CHECK(b.dirty());
    b.clear_dirty();
    const auto a2 = b.apply(owns(kA, 7), r, 1100);
    CHECK(not b.dirty());
    CHECK(a2.text == a1.text and a2.stamp == 7);
    // a rejected claim repeated with its stamp keeps its answer
    const auto a3 = b.apply(owns(kUnknown, 8), r, 1200);
    const auto a4 = b.apply(owns(kUnknown, 8), r, 1300);
    CHECK(rejected(a3) and a4.text == a3.text);
}
static void test_two_owned_chairs()
{
    auto r = repertory();
    HumanBook b;
    b.apply(owns(kA, 1), r, 1000);
    b.apply(owns(kB, 2), r, 2000);
    CHECK(b.owned().size() == 2);
    CHECK(b.owned()[0]->object_uid == kA and b.owned()[1]->object_uid == kB);
}
static void test_parse_claim_kind()
{
    CHECK(parse_claim_kind("name") == ClaimKind::name);
    CHECK(parse_claim_kind("owns") == ClaimKind::owns);
    CHECK(parse_claim_kind("disowns") == ClaimKind::disowns);
    CHECK(parse_claim_kind("names") == ClaimKind::names);
    CHECK(parse_claim_kind("names_room") == ClaimKind::names_room);
    CHECK(parse_claim_kind("prefers") == ClaimKind::prefers);
    CHECK(not parse_claim_kind("own").has_value());
}
static void test_set_loads_without_dirty()
{
    HumanBook b;
    Human h; h.names.push_back(NameRecord{"Pablo", Said{5, "my name is Pablo"}});
    b.set(h);
    CHECK(not b.dirty());
    CHECK(b.name() == std::optional<std::string>("Pablo"));
}

static void test_unsaved_is_not_recorded()   // I4: "I will remember" never said when the file was not written
{
    CHECK(answer_after_save(Answer{5, "recorded"}, true).text == "recorded");
    const auto a = answer_after_save(Answer{5, "recorded"}, false);
    CHECK(a.stamp == 5 and rejected(a) and a.text.contains("file"));
    CHECK(answer_after_save(Answer{6, "rejected: it was not yours"}, false).text == "rejected: it was not yours");
}

// ── Given names (2026-12-08): the person names an object (by memory uid) or a room (by room key) ──
static Claim names_obj(std::uint64_t uid, std::string n, std::uint64_t stamp) { return Claim{ClaimKind::names, std::move(n), uid, "call it so", stamp}; }
static Claim names_room(std::uint64_t key, std::string n, std::uint64_t stamp) { return Claim{ClaimKind::names_room, std::move(n), key, "this room is so", stamp}; }
static void test_object_name_is_kept_with_history()
{
    auto r = repertory();
    HumanBook b;
    CHECK(not b.given_name(Target::object, kA).has_value());
    CHECK(b.apply(names_obj(kA, "reading chair", 1), r, 1000).text == "recorded");
    CHECK(b.given_name(Target::object, kA) == std::optional<std::string>("reading chair"));
    CHECK(b.apply(names_obj(kA, "grandma's chair", 2), r, 2000).text == "recorded");
    CHECK(b.given_name(Target::object, kA) == std::optional<std::string>("grandma's chair"));
    CHECK(b.human().given.size() == 2);
    CHECK(b.human().given[0].said.words == "call it so" and b.human().given[1].said.t_ms == 2000);
    CHECK(b.dirty());
}
static void test_object_name_needs_a_memory_entry()
{
    auto r = repertory();
    HumanBook b;
    CHECK(rejected(b.apply(names_obj(kUnknown, "reading chair", 1), r, 1000)));
    CHECK(b.human().given.empty());
}
static void test_a_name_belongs_to_one_object()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(names_obj(kA, "reading chair", 1), r, 1000).text == "recorded");
    const auto a = b.apply(names_obj(kB, "The Reading Chair ", 2), r, 2000);   // same name, other object: refused
    CHECK(rejected(a) and a.text.contains("chair_34"));
    CHECK(not b.given_name(Target::object, kB).has_value());
    CHECK(b.apply(names_obj(kA, "reading chair", 3), r, 3000).text == "recorded");   // the same object again: fine
}
static void test_empty_name_removes_it()
{
    auto r = repertory();
    HumanBook b;
    CHECK(rejected(b.apply(names_obj(kA, "", 1), r, 1000)));   // nothing to remove yet
    CHECK(b.apply(names_obj(kA, "reading chair", 2), r, 2000).text == "recorded");
    CHECK(b.apply(names_obj(kA, "", 3), r, 3000).text == "recorded");
    CHECK(not b.given_name(Target::object, kA).has_value());
    CHECK(b.human().given.size() == 2);   // the removal is history too
    CHECK(b.apply(names_obj(kB, "reading chair", 4), r, 4000).text == "recorded");   // the name is free again
}
static void test_room_names()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(names_room(2, "kitchen", 1), r, 1000).text == "recorded");
    CHECK(b.given_name(Target::room, 2) == std::optional<std::string>("kitchen"));
    CHECK(not b.given_name(Target::object, 2).has_value());   // rooms and objects are separate name spaces
    CHECK(rejected(b.apply(names_room(3, "the kitchen", 2), r, 2000)));   // "the" is not part of the name
    CHECK(b.apply(names_obj(kA, "kitchen", 3), r, 3000).text == "recorded");   // an object may share a room's name
    const auto all = b.given_names(Target::room);
    CHECK(all.size() == 1 and all.at(2) == "kitchen");
}
static void test_name_norm()
{
    CHECK(name_norm("  The Reading  Chair ") == name_norm("reading chair"));
    CHECK(name_norm("la Cocina") == name_norm("cocina"));
    CHECK(name_norm("theatre") == "theatre" and name_norm("reading chair") != name_norm("reading chairs"));
}

// ── Place preferences (2026-12-08): "never go into the bathroom" kept with its words; latest per place; forget ──
static Claim prefers(std::string v, std::uint64_t stamp, std::string words = "never go into the bathroom")
{ return Claim{ClaimKind::prefers, std::move(v), 0, std::move(words), stamp}; }
static void test_prefers_recorded()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(prefers("avoid_room|room_3|never|always", 1), r, 1000).text == "recorded");
    const auto a = b.active_preferences();
    CHECK(a.size() == 1 and a[0].kind == rc::pref::Kind::avoid_room and a[0].target == "room_3"
          and a[0].level == rc::pref::Level::never and a[0].words == "never go into the bathroom" and a[0].said_ms == 1000);
    CHECK(b.dirty());
}
static void test_prefers_bad_value_rejected()
{
    auto r = repertory();
    HumanBook b;
    CHECK(rejected(b.apply(prefers("avoid_house|x|never|always", 1), r, 1000)));
    CHECK(b.active_preferences().empty());
}
static void test_later_preference_replaces_earlier()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(prefers("avoid_room|room_3|rather|always", 1), r, 1000).text == "recorded");
    CHECK(b.apply(prefers("avoid_room|room_3|never|always", 2), r, 2000).text == "recorded");
    const auto a = b.active_preferences();
    CHECK(a.size() == 1 and a[0].level == rc::pref::Level::never);
    CHECK(b.human().preferences.size() == 2);
    CHECK(b.apply(prefers("avoid_door|door_2|rather|always", 3), r, 3000).text == "recorded");
    CHECK(b.active_preferences().size() == 2);   // another place: both active
}
static void test_forget_retracts_preference()
{
    auto r = repertory();
    HumanBook b;
    b.apply(prefers("avoid_room|room_3|never|always", 1), r, 1000);
    CHECK(b.apply(Claim{ClaimKind::forget, "pref:avoid_room:room_3", 0, "forget that", 2}, r, 2000).text == "recorded");
    CHECK(b.active_preferences().empty());
    CHECK(b.human().preferences.size() == 1 and b.human().preferences[0].retracted.has_value());
    CHECK(rejected(b.apply(Claim{ClaimKind::forget, "pref:avoid_room:room_3", 0, "forget that", 3}, r, 3000)));
}
static void test_session_dropped()
{
    auto r = repertory();
    HumanBook b;
    b.apply(prefers("avoid_room|room_3|never|always", 1), r, 1000);
    b.apply(prefers("avoid_door|door_2|dont|now", 2), r, 2000);
    CHECK(b.active_preferences().size() == 2);
    b.drop_session_preferences();
    const auto a = b.active_preferences();
    CHECK(a.size() == 1 and a[0].target == "room_3");
}

static void test_forget_retracts_every_record_of_the_place()
{
    // review I3: "never room_3" (always), then "rather not room_3 for now", then "forget that": the older always one
    // must not come back when the session ends
    auto r = repertory();
    HumanBook b;
    b.apply(prefers("avoid_room|room_3|never|always", 1), r, 1000);
    b.apply(prefers("avoid_room|room_3|rather|now", 2), r, 2000);
    CHECK(b.apply(Claim{ClaimKind::forget, "pref:avoid_room:room_3", 0, "forget that", 3}, r, 3000).text == "recorded");
    CHECK(b.active_preferences().empty());
    b.drop_session_preferences();
    CHECK(b.active_preferences().empty());
}

static void test_second_slower_replaces_first()
{
    auto r = repertory();
    HumanBook b;
    CHECK(b.apply(prefers("max_speed|self|dont|always|0.3", 1, "go slower"), r, 1000).text == "recorded");
    CHECK(b.apply(prefers("max_speed|self|dont|always|0.15", 2, "even slower"), r, 2000).text == "recorded");
    const auto a = b.active_preferences();
    CHECK(a.size() == 1 and a[0].kind == rc::pref::Kind::max_speed and a[0].value == 0.15f);
}
static void test_observes_recorded()
{
    auto r = repertory();
    HumanBook b;
    CHECK(parse_claim_kind("observes") == std::optional<ClaimKind>(ClaimKind::observes));
    CHECK(std::string(claim_kind_name(ClaimKind::observes)) == "observes");
    const auto a = b.apply(Claim{ClaimKind::observes, "door_shut|door_2", 0, "door_2 is shut", 1}, r, 5000);
    CHECK(a.text == "recorded");
    CHECK(b.human().reports.size() == 1);
    if (not b.human().reports.empty())
    {
        const ReportRecord& x = b.human().reports[0];
        CHECK(x.report.predicate == rc::reported::Predicate::door_shut and x.report.target == "door_2");
        CHECK(not x.outcome.has_value() and x.said.t_ms == 5000 and x.said.words == "door_2 is shut" and x.stamp == 1);
    }
    CHECK(rejected(b.apply(Claim{ClaimKind::observes, "colour|mem:3", 0, "x", 2}, r, 6000)));
    CHECK(b.human().reports.size() == 1);
}
static void test_family_reliability_from_records()
{
    Human h;
    for (int i = 0; i < 10; ++i)
        h.reports.push_back(ReportRecord{rc::reported::Report{rc::reported::Predicate::door_shut, "door_2"}, Said{}, 1.0f, 1});
    h.reports.push_back(ReportRecord{rc::reported::Report{rc::reported::Predicate::gone, "mem:1"}, Said{}, std::nullopt, 2});
    CHECK(rc::reported::report_llr(family_reliability(h.reports, rc::reported::Family::door)) > 2.3);
    CHECK(std::abs(rc::reported::report_llr(family_reliability(h.reports, rc::reported::Family::object)) - 1.386) < 1e-3);
}

// ask when unsure, step 2 (spec 2026-12-27): the answers to the robot's questions are their own family of reports
static void test_confirmation_claims_round_trip()
{
    using namespace rc::reported;
    for (const Predicate p : {Predicate::is_a, Predicate::is_not, Predicate::exists, Predicate::not_there, Predicate::size, Predicate::pose_ok, Predicate::pose_off})
    {
        const auto r = decode_claim(encode_claim({p, "sofa_1#sofa"}));
        CHECK(r.has_value() and r->predicate == p and r->target == "sofa_1#sofa");
        CHECK(family_of(p) == Family::confirmation);
    }
    for (const char* loc : {"C", "es_ES.UTF-8"})
    {
        std::setlocale(LC_ALL, loc);
        CHECK(encode_size({"sofa_1", 'w', 0.9, 0.05}) == "sofa_1#w#0.9#0.05");
        const auto z = decode_size("sofa_1#w#0.9#0.05");
        CHECK(z.has_value() and z->object == "sofa_1" and z->dof == 'w' and z->value_m == 0.9 and z->rounding_m == 0.05);
        for (const char* bad : {"", "sofa_1", "sofa_1#w#0.9", "#w#0.9#0.05", "sofa_1#x#0.9#0.05", "sofa_1#wd#0.9#0.05", "sofa_1#w#0,9#0.05",
                                "sofa_1#w#-0.9#0.05", "sofa_1#w#0#0.05", "sofa_1#w#nan#0.05", "sofa_1#w#inf#0.05", "sofa_1#w#0.9#0", "sofa_1#w#0.9#0.05#1"})
            CHECK(not decode_size(bad).has_value());
    }
    std::setlocale(LC_ALL, "C");
}
static void test_confirmation_trust()
{
    Human h;
    CHECK(std::abs(rc::reported::report_llr(family_reliability(h.reports, rc::reported::Family::confirmation)) - 4.595) < 1e-3);
    CHECK(std::abs(rc::reported::report_llr(family_reliability(h.reports, rc::reported::Family::door)) - 1.386) < 1e-3);
}
// The newer answer to the SAME question replaces the older; another question about the same object does not.
static void test_newer_answer_supersedes_by_question()
{
    auto r = repertory();
    HumanBook b;
    const auto say = [&](const char* c, std::uint64_t stamp) { CHECK(b.apply(Claim{ClaimKind::observes, c, 0, "x", stamp}, r, 1000).text == "recorded"); };
    say("size|sofa_1#w#0.9#0.05", 1);
    say("size|sofa_1#d#0.8#0.05", 2);
    say("is_a|sofa_1#sofa", 3);
    say("size|sofa_1#w#1.05#0.05", 4);
    say("is_not|sofa_1#sofa", 5);
    say("size|sofa_2#w#1.05#0.05", 6);
    const auto& rs = b.human().reports;
    CHECK(rs.size() == 6);
    if (rs.size() == 6)
    {
        CHECK(rs[0].superseded_by == 4 and rs[1].superseded_by == 0 and rs[2].superseded_by == 5);
        CHECK(rs[3].superseded_by == 0 and rs[4].superseded_by == 0 and rs[5].superseded_by == 0);
    }
}

int main()
{
    test_confirmation_claims_round_trip();
    test_confirmation_trust();
    test_newer_answer_supersedes_by_question();
    test_second_slower_replaces_first();
    test_observes_recorded();
    test_family_reliability_from_records();
    test_name_is_kept_with_history();
    test_empty_name_rejected();
    test_owns_needs_a_memory_entry();
    test_owns_records_once();
    test_disown_keeps_history();
    test_disown_of_not_owned_rejected();
    test_reclaim_after_disown_is_a_new_entry();
    test_same_stamp_is_applied_once();
    test_two_owned_chairs();
    test_parse_claim_kind();
    test_set_loads_without_dirty();
    test_unsaved_is_not_recorded();
    test_object_name_is_kept_with_history();
    test_object_name_needs_a_memory_entry();
    test_a_name_belongs_to_one_object();
    test_empty_name_removes_it();
    test_room_names();
    test_name_norm();
    test_prefers_recorded();
    test_prefers_bad_value_rejected();
    test_later_preference_replaces_earlier();
    test_forget_retracts_preference();
    test_session_dropped();
    test_forget_retracts_every_record_of_the_place();
    if (failures == 0) std::println("test_human: all passed");
    return failures == 0 ? 0 : 1;
}
