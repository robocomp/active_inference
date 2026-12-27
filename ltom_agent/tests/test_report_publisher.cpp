// Offline test of src/report_publisher.h: a standalone DSR graph on the private DDS domain 63, seeded from ltom_root.json.
// Reported evidence (spec 2026-12-08): open reports on the graph, scoring by the robot's own evidence, folding into a memory.
#include "../src/report_publisher.h"
#include "../src/recall_select.h"
#include "../../common/owned_nodes/owned_nodes.h"

#include <cmath>
#include <memory>
#include <print>

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)
static bool near(double a, double b, double tol = 1e-3) { return std::abs(a - b) < tol; }

namespace
{
constexpr std::uint64_t kUid = (std::uint64_t{20} << 40) | 41;
const std::string kMem = "mem:" + std::to_string(kUid);

struct Fixture
{
    std::shared_ptr<DSR::DSRGraph> G;
    std::unique_ptr<ltom::ReportPublisher> pub;
    ltom::Repertory rep{3000};
    ltom::HumanBook book;
    Fixture()
    {
        G = std::make_shared<DSR::DSRGraph>("ltom_test", 63, std::string(LTOM_ROOT_JSON), true, static_cast<int8_t>(63), DSR::Queue);
        pub = std::make_unique<ltom::ReportPublisher>(G);
    }
    void say(const std::string& claim, std::uint64_t stamp, std::int64_t t_ms = 1000)
    {
        book.apply(ltom::Claim{ltom::ClaimKind::observes, claim, 0, "words", stamp}, rep, t_ms);
    }
    int count()
    {
        int c = 0;
        for (const auto& n : G->get_nodes_by_type("metaconcept")) c += n.name().starts_with("ltom_report_");
        return c;
    }
    // A remembered chair, last seen at the origin of room 1.
    void remember()
    {
        ltom::Entry e;
        e.uid = kUid; e.cls = "chair"; e.exist_prob = 0.9f;
        e.lives.push_back(ltom::Life{0, 0, 500, 600, ltom::End::death});
        e.keyframes.push_back(ltom::Keyframe{500, 1, ltom::Pose2{0, 0, 0, 0.01, 0.01, 0.01}});
        rep.insert_loaded(std::move(e));
    }
};
}   // namespace

static void report_node_published_with_llr()
{
    Fixture f;
    f.say("door_shut|door_2", 77);
    f.pub->sync(f.book);
    const auto n = f.G->get_node("ltom_report_77");
    CHECK(n.has_value());
    if (not n) return;
    CHECK(f.G->get_attrib_by_name<report_predicate_att>(*n) == std::optional<std::string>("door_shut"));
    CHECK(f.G->get_attrib_by_name<report_target_att>(*n) == std::optional<std::string>("door_2"));
    CHECK(f.G->get_attrib_by_name<report_words_att>(*n) == std::optional<std::string>("words"));
    CHECK(f.G->get_attrib_by_name<report_said_ms_att>(*n) == std::optional<std::uint64_t>(1000));
    const auto llr = f.G->get_attrib_by_name<report_llr_att>(*n);
    CHECK(llr.has_value() and near(*llr, 1.386));
    CHECK(not f.G->get_attrib_by_name<report_outcome_att>(*n).has_value());
    f.pub->sync(f.book);   // repeatable: still one node
    CHECK(f.count() == 1);
}

static void door_outcome_scores_once()
{
    Fixture f;
    f.say("door_shut|door_2", 77);
    auto door = DSR::Node::create<object_node_type>("door_2");
    f.G->add_or_modify_attrib_local<parent_att>(door, f.G->get_node("root")->id());
    f.G->add_or_modify_attrib_local<level_att>(door, 1);
    f.G->add_or_modify_attrib_local<door_report_stamp_att>(door, std::uint64_t{77});
    f.G->add_or_modify_attrib_local<door_report_outcome_att>(door, 0.75f);
    CHECK(f.G->insert_node(door).has_value());
    CHECK(ltom::score_door_reports(*f.G, f.book) == 1);
    CHECK(ltom::score_door_reports(*f.G, f.book) == 0);   // the same stamp, read again
    const auto& reps = f.book.human().reports;
    CHECK(reps.size() == 1 and reps[0].outcome.has_value() and near(*reps[0].outcome, 0.75));
    // Scored once: the door family's Beta is (4 + 0.75, 1 + 0.25), not counted twice.
    const auto rel = ltom::family_reliability(reps, rc::reported::Family::door);
    CHECK(near(rel.a, 4.75) and near(rel.b, 1.25));
    f.pub->sync(f.book);   // seen open this session? no: it was scored before the first sync, so it is not published
    CHECK(f.count() == 0);
}

// A live chair linked to the memory by PERCEPTION (record_link, p_link = the owner's same_prob); the person's yes optional.
// `live_x` is where the live object is (the memory is at the origin). `ended` = the live object's life is over.
static void link(Fixture& f, double live_x, bool confirm, float p_link = 1.f, bool ended = false, std::int64_t t_ms = 2000)
{
    ltom::Entry l; l.uid = kUid + 1; l.cls = "chair";
    l.lives.push_back(ltom::Life{t_ms, t_ms, t_ms + 500, ended ? t_ms + 600 : -1, ended ? ltom::End::death : ltom::End::alive});
    l.keyframes.push_back(ltom::Keyframe{t_ms, 1, ltom::Pose2{live_x, 0, 0, 0.01, 0.01, 0.01}});
    f.rep.insert_loaded(std::move(l));
    f.rep.record_link(kUid, kUid + 1, t_ms, p_link);
    if (confirm) f.rep.confirm_link(kUid);
}

// The live object's life ends (the robot left, or the owner dropped it): the link's perceptual evidence is final.
static void end_live(Fixture& f, std::int64_t end_ms = 2600)
{
    auto l = f.rep.entries().at(kUid + 1);
    l.lives.back().end = ltom::End::death;
    l.lives.back().end_ms = end_ms;
    f.rep.insert_loaded(std::move(l));
}

// The remembered uid seen again under ITS OWN uid after the person spoke (a later life), at `x`, its owner stating P(exists).
static void reopen_own(Fixture& f, double x, float exist, bool ended)
{
    auto e = f.rep.entries().at(kUid);
    e.lives.push_back(ltom::Life{2000, 2000, 2500, ended ? 2600 : -1, ended ? ltom::End::death : ltom::End::alive});
    e.exist_prob = exist;
    if (x != 0.0) e.keyframes.push_back(ltom::Keyframe{2000, 1, ltom::Pose2{x, 0, 0, 0.01, 0.01, 0.01}});
    f.rep.insert_loaded(std::move(e));
}

static void scored_report_releases_logit()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 5, 1000);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));
    link(f, 0.0, false);                                    // perception links it; the live life is still running
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));   // still open, still folding
    end_live(f);                                            // the link's evidence is final: it is back, so gone was wrong
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
    CHECK(near(*f.book.human().reports[0].outcome, 0.0));   // 1 - p_link, p_link = 1
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(f.rep.entries().at(kUid).report_logit == 0.0);
    CHECK(near(ltom::family_reliability(f.book.human().reports, rc::reported::Family::object).b, 2.0));
}

static void unconfirmed_link_scores_nothing_while_live()
{
    Fixture f;
    f.remember();
    f.say("moved|" + kMem, 6, 1000);
    link(f, 3.0, false);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    CHECK(not f.book.human().reports[0].outcome.has_value());
}

// C1 (final review): the person's own yes to LTOM's moved question is a claim, not perception. It must not score their report,
// and it must not replace the link's perceptual probability (confirm_link forces prob = 1).
static void persons_yes_does_not_score_their_report()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 10, 1000);
    link(f, 0.0, true, 0.8f);                               // perception said 0.8; the person said yes
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);  // the live life runs: nothing final yet
    end_live(f);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
    CHECK(near(*f.book.human().reports[0].outcome, 0.2));   // 1 - the PERCEPTUAL p_link, not 1 - 1
}

static void persons_own_no_does_not_score_their_report()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 7, 1000);
    auto e = f.rep.entries().at(kUid);
    e.gone.push_back(ltom::GoneFromRoom{3000, 1, "no"});    // Entry::gone: the person's word
    f.rep.insert_loaded(std::move(e));
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));
}

static void moved_scores_by_displacement()
{
    {   // near: 0.01 m against variance 0.04 total -> chi2 = 0.0025, P(moved) ~ 0.001
        Fixture f; f.remember(); f.say("moved|" + kMem, 8, 1000); link(f, 0.01, false, 1.f, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome < 0.01f);
    }
    {   // far: 2 m -> chi2 = 100, P(moved) ~ 1
        Fixture f; f.remember(); f.say("moved|" + kMem, 9, 1000); link(f, 2.0, false, 1.f, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome > 0.99f);
    }
}

// C1 (a): the remembered uid reopened under its OWN uid after the report. gone scores 1 - the owner's stated P(exists), final
// when that life ends; moved scores P(different place) of the reopened position against the remembered one.
static void reopened_own_uid_scores_gone_by_existence()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 11, 1000);
    reopen_own(f, 0.0, 0.8f, false);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);  // seen again, life still running: not final
    reopen_own(f, 0.0, 0.8f, true);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
    CHECK(near(*f.book.human().reports[0].outcome, 0.2));   // 1 - P(exists) 0.8
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(f.rep.entries().at(kUid).report_logit == 0.0);    // scored: it stops folding
}

static void reopened_own_uid_scores_moved_by_place()
{
    {   // back where remembered: no new keyframe, P(different place) = 0
        Fixture f; f.remember(); f.say("moved|" + kMem, 12, 1000); reopen_own(f, 0.0, 0.9f, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome < 0.01f);
    }
    {   // 2 m away: chi2 = 100, P(different place) ~ 1
        Fixture f; f.remember(); f.say("moved|" + kMem, 13, 1000); reopen_own(f, 2.0, 0.9f, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome > 0.99f);
    }
}

// The same, through Repertory::observe (the real path): a later life of the uid, then its owner leaves.
static void reopened_through_observe()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 14, 1000);
    ltom::Sighting s;
    s.uid = kUid; s.cls = "chair"; s.room_key = 1; s.pose = ltom::Pose2{0, 0, 0, 0.01, 0.01, 0.01}; s.exist_prob = 0.7f;
    const std::set<std::uint32_t> owners{ltom::owner_of(kUid)};
    f.rep.observe(std::span<const ltom::Sighting>(&s, 1), owners, {kUid}, 2000);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    f.rep.observe({}, {}, {}, 3000);                        // the owner is gone: owner_exit ends the life
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
    CHECK(near(*f.book.human().reports[0].outcome, 0.3));
}

// Perception keeps speaking about a confirmed link: seen_prob follows the owner's same_prob, prob stays the person's 1.
static void seen_prob_tracks_perception_after_yes()
{
    Fixture f;
    f.remember();
    ltom::Sighting s;
    s.uid = kUid + 1; s.cls = "chair"; s.room_key = 1; s.pose = ltom::Pose2{1, 0, 0, 0.01, 0.01, 0.01};
    s.link = ltom::LinkObs{kUid, 0.7f, 0.f};
    const std::set<std::uint32_t> owners{ltom::owner_of(kUid)};
    f.rep.observe(std::span<const ltom::Sighting>(&s, 1), owners, {kUid + 1}, 2000);
    CHECK(f.rep.entries().at(kUid).continued_by == std::optional<std::uint64_t>(kUid + 1));
    f.rep.confirm_link(kUid);
    s.link->same_prob = 0.6f;
    f.rep.observe(std::span<const ltom::Sighting>(&s, 1), owners, {kUid + 1}, 2100);
    const auto& mv = f.rep.entries().at(kUid).moves.back();
    CHECK(mv.confirmed and mv.prob == 1.f);
    CHECK(mv.seen_prob == std::optional<float>(0.6f));
}

// I3 (final review): the same person repeating a report about one target is not two independent reports. The newer one
// supersedes the older open one, which is closed unscored: one fold, one score, one node.
static void repeated_object_report_folds_and_scores_once()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 20, 1000);
    f.say("moved|" + kMem, 21, 1500);                       // same family, same target: supersedes 20
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));   // one report's worth, not two
    f.pub->sync(f.book);
    CHECK(f.count() == 1 and f.G->get_node("ltom_report_21").has_value());
    reopen_own(f, 2.0, 0.9f, true);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);  // only the latest
    const auto& rs = f.book.human().reports;
    CHECK(rs.size() == 2 and not rs[0].outcome.has_value() and rs[1].outcome.has_value());
    CHECK(not ltom::is_open(rs[0]));                        // closed unscored: never scored later either
    CHECK(not f.book.score_report(20, 1.0));
    CHECK(near(ltom::family_reliability(rs, rc::reported::Family::object).a + ltom::family_reliability(rs, rc::reported::Family::object).b, 6.0));
}

static void repeated_door_report_scores_once()
{
    Fixture f;
    f.say("door_shut|door_2", 30, 1000);
    f.pub->sync(f.book);
    CHECK(f.G->get_node("ltom_report_30").has_value());
    f.say("door_shut|door_2", 31, 1500);                    // "I told you, it's shut" + yes
    f.say("door_open|door_3", 32, 1600);                    // another door: untouched
    f.pub->sync(f.book);
    CHECK(not f.G->get_node("ltom_report_30").has_value()); // the superseded one stops folding: its node goes
    CHECK(f.G->get_node("ltom_report_31").has_value() and f.G->get_node("ltom_report_32").has_value());
    auto door = DSR::Node::create<object_node_type>("door_2");
    f.G->add_or_modify_attrib_local<parent_att>(door, f.G->get_node("root")->id());
    f.G->add_or_modify_attrib_local<level_att>(door, 1);
    f.G->add_or_modify_attrib_local<door_report_stamp_att>(door, std::uint64_t{30});   // a stale stamp still on the door
    f.G->add_or_modify_attrib_local<door_report_outcome_att>(door, 1.f);
    CHECK(f.G->insert_node(door).has_value());
    CHECK(ltom::score_door_reports(*f.G, f.book) == 0);
    CHECK(ltom::family_reliability(f.book.human().reports, rc::reported::Family::door).a == 4.0);
}

// M2: a door node's stamp scores only a DOOR report (a stamp naming an object report is ignored).
static void door_slot_scores_only_door_reports()
{
    Fixture f;
    f.say("gone|" + kMem, 40, 1000);
    auto door = DSR::Node::create<object_node_type>("door_2");
    f.G->add_or_modify_attrib_local<parent_att>(door, f.G->get_node("root")->id());
    f.G->add_or_modify_attrib_local<level_att>(door, 1);
    f.G->add_or_modify_attrib_local<door_report_stamp_att>(door, std::uint64_t{40});
    f.G->add_or_modify_attrib_local<door_report_outcome_att>(door, 1.f);
    CHECK(f.G->insert_node(door).has_value());
    CHECK(ltom::score_door_reports(*f.G, f.book) == 0);
    CHECK(not f.book.human().reports[0].outcome.has_value());
}

static void remembered_report_folds_into_recall()
{
    Fixture f;
    f.remember();
    f.say("moved|" + kMem, 6, 1000);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));
    const auto recalls = ltom::select_recalls(f.rep, 1, {}, std::vector<std::string>{"chair"});
    CHECK(recalls.size() == 1 and near(recalls[0].report_logit, -1.386));
}

static void stale_report_nodes_swept()
{
    Fixture f;
    f.say("door_open|door_2", 1);
    f.say("gone|" + kMem, 2);
    f.pub->sync(f.book);
    CHECK(f.count() == 2);
    CHECK(rc::owned::remove_instance_nodes(*f.G, ltom::kReportSpec) == 2);   // a crashed run's leftovers
    CHECK(f.count() == 0);
    f.pub->sync(f.book);
    CHECK(f.count() == 2);
    ltom::HumanBook empty;
    f.pub->sync(empty);   // no longer open and never seen scored: the nodes go
    CHECK(f.count() == 0);
}

// ask when unsure, step 2: an answer is published for the owner agent; the gone/moved and door outcome code leaves it alone
static void confirmation_published_not_scored()
{
    Fixture f;
    f.remember();
    f.say("exists|" + kMem, 90);                             // even when it names a memory
    f.say("size|sofa_1#w#0.9#0.05", 91);
    f.pub->sync(f.book);
    const auto n = f.G->get_node("ltom_report_91");
    CHECK(n.has_value());
    if (n)
    {
        CHECK(f.G->get_attrib_by_name<report_predicate_att>(*n).value_or("") == "size");
        CHECK(f.G->get_attrib_by_name<report_target_att>(*n).value_or("") == "sofa_1#w#0.9#0.05");
        CHECK(near(f.G->get_attrib_by_name<report_llr_att>(*n).value_or(0.f), 4.595));
    }
    link(f, 0.0, false, 1.f, true);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(f.rep.entries().at(kUid).report_logit == 0.0);
}

int main()
{
    confirmation_published_not_scored();
    report_node_published_with_llr();
    door_outcome_scores_once();
    scored_report_releases_logit();
    unconfirmed_link_scores_nothing_while_live();
    persons_yes_does_not_score_their_report();
    persons_own_no_does_not_score_their_report();
    reopened_own_uid_scores_gone_by_existence();
    reopened_own_uid_scores_moved_by_place();
    reopened_through_observe();
    seen_prob_tracks_perception_after_yes();
    repeated_object_report_folds_and_scores_once();
    repeated_door_report_scores_once();
    door_slot_scores_only_door_reports();
    moved_scores_by_displacement();
    remembered_report_folds_into_recall();
    stale_report_nodes_swept();
    if (failures == 0) std::println("test_report_publisher: all passed");
    return failures == 0 ? 0 : 1;
}
