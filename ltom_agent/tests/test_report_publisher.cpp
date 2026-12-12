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

// A live chair linked to the memory; confirmed or not. `live_x` is where the live object is (the memory is at the origin).
static void link(Fixture& f, double live_x, bool confirm, std::int64_t t_ms = 2000)
{
    ltom::Entry l; l.uid = kUid + 1; l.cls = "chair";
    l.keyframes.push_back(ltom::Keyframe{t_ms, 1, ltom::Pose2{live_x, 0, 0, 0.01, 0.01, 0.01}});
    f.rep.insert_loaded(std::move(l));
    f.rep.record_link(kUid, kUid + 1, t_ms, 1.f);
    if (confirm) f.rep.confirm_link(kUid);
}

static void scored_report_releases_logit()
{
    Fixture f;
    f.remember();
    f.say("gone|" + kMem, 5, 1000);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));
    link(f, 0.0, false);                                    // tentative: perception may cut it next cycle
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(near(f.rep.entries().at(kUid).report_logit, -1.386));   // still open, still folding
    f.rep.confirm_link(kUid);                               // confirmed: it is back where it was, so gone was wrong
    CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
    CHECK(near(*f.book.human().reports[0].outcome, 0.0));   // 1 - p_link, p_link = 1
    ltom::apply_object_reports(f.book, f.rep);
    CHECK(f.rep.entries().at(kUid).report_logit == 0.0);
    CHECK(near(ltom::family_reliability(f.book.human().reports, rc::reported::Family::object).b, 2.0));
}

static void unconfirmed_link_scores_nothing()
{
    Fixture f;
    f.remember();
    f.say("moved|" + kMem, 6, 1000);
    link(f, 3.0, false);
    CHECK(ltom::score_object_reports(f.book, f.rep) == 0);
    CHECK(not f.book.human().reports[0].outcome.has_value());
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
        Fixture f; f.remember(); f.say("moved|" + kMem, 8, 1000); link(f, 0.01, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome < 0.01f);
    }
    {   // far: 2 m -> chi2 = 100, P(moved) ~ 1
        Fixture f; f.remember(); f.say("moved|" + kMem, 9, 1000); link(f, 2.0, true);
        CHECK(ltom::score_object_reports(f.book, f.rep) == 1);
        CHECK(*f.book.human().reports[0].outcome > 0.99f);
    }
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

int main()
{
    report_node_published_with_llr();
    door_outcome_scores_once();
    scored_report_releases_logit();
    unconfirmed_link_scores_nothing();
    persons_own_no_does_not_score_their_report();
    moved_scores_by_displacement();
    remembered_report_folds_into_recall();
    stale_report_nodes_swept();
    if (failures == 0) std::println("test_report_publisher: all passed");
    return failures == 0 ? 0 : 1;
}
