// Offline test of src/recall_publisher.h: a standalone DSR graph on the private DDS domain 63, seeded from
// ltom_root.json. No fleet, no viewer.
#include "../src/recall_publisher.h"
#include "../../common/owned_nodes/owned_nodes.h"
#include "../../common/recall_match/recall_resolved.h"
#include "../../common/recall_match/recall_candidates.h"
#include "../src/recall_select.h"
#include "../src/repertory.h"

#include <cmath>
#include <memory>
#include <print>

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace
{
using Id = std::uint64_t;
constexpr std::uint64_t kUid3 = (std::uint64_t{20} << 40) | 3;

Id add_node(DSR::DSRGraph& G, DSR::Node n, Id parent)
{
    G.add_or_modify_attrib_local<parent_att>(n, parent);
    G.add_or_modify_attrib_local<level_att>(n, 1);
    const auto id = G.insert_node(n);
    if (not id) throw std::runtime_error("insert_node failed: " + n.name());
    return *id;
}
void add_rt(DSR::DSRGraph& G, Id from, Id to)
{
    auto e = DSR::Edge::create<RT_edge_type>(from, to);
    G.add_or_modify_attrib_local<rt_translation_att>(e, std::vector<float>{0.f, 0.f, 0.f});
    G.add_or_modify_attrib_local<rt_rotation_euler_xyz_att>(e, std::vector<float>{0.f, 0.f, 0.f});
    G.insert_or_assign_edge(e);
}
ltom::Recall recall(std::uint64_t uid, double x, double y, double yaw, double v = 0.02)
{
    ltom::Recall r; r.uid = uid; r.cls = "chair";
    r.kf.pose = {x, y, yaw, v, v * 2, v * 3};
    return r;
}

struct Fixture
{
    std::shared_ptr<DSR::DSRGraph> G;
    Id root = 0, room1 = 0, room2 = 0;
    std::unique_ptr<ltom::RecallPublisher> pub;
    Fixture()
    {
        G = std::make_shared<DSR::DSRGraph>("ltom_test", 63, std::string(LTOM_ROOT_JSON), true, static_cast<int8_t>(63), DSR::Queue);
        root = G->get_node("root")->id();
        room1 = add_node(*G, DSR::Node::create<room_node_type>("room_1"), root);
        add_rt(*G, root, room1);
        room2 = add_node(*G, DSR::Node::create<room_node_type>("room_2"), root);
        add_rt(*G, root, room2);
        pub = std::make_unique<ltom::RecallPublisher>(G);
    }
    std::optional<DSR::Node> node(const std::string& n) { return G->get_node(n); }
    int recall_count()
    {
        int c = 0;
        for (const auto& n : G->get_nodes_by_type("metaconcept")) c += n.name().starts_with("ltom_recall_");
        return c;
    }
};
std::string rname(std::uint64_t uid) { return "ltom_recall_" + std::to_string(uid); }
}   // namespace

static void test_existence_on_the_recall(Fixture& f)
{
    auto r = recall(kUid3, 1.5, -2.0, 0.5);
    r.exist_prob = 0.06f;
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    const auto n = f.node(rname(kUid3));
    CHECK(n.has_value() and f.G->get_attrib_by_name<obj_exist_prob_att>(*n) == 0.06f);
}
// Reported evidence: one "gone" report about a remembered chair (exist 0.9) lowers what the recall offers, on the log-odds scale.
static void test_gone_lowers_recall_exist_prob(Fixture& f)
{
    auto r = recall(kUid3, 1.5, -2.0, 0.5);
    r.exist_prob = 0.9f;
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    CHECK(f.G->get_attrib_by_name<obj_exist_prob_att>(*f.node(rname(kUid3))) == std::optional<float>(0.9f));
    r.report_logit = -1.386;   // the person's open report, folded in the next sync (the node stays offered)
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    const auto p = f.G->get_attrib_by_name<obj_exist_prob_att>(*f.node(rname(kUid3)));
    const double want = 1.0 / (1.0 + std::exp(-(std::log(9.0) - 1.386)));
    CHECK(p.has_value() and std::abs(*p - want) < 1e-4 and std::abs(*p - 0.692) < 1e-3);
}
// XP1 (owner 2026-12-09): a doubtful object must not come back from memory at full weight. End to end through the real code:
// Repertory::observe (the owner's statements) -> death -> select_recalls -> RecallPublisher (obj_exist_prob on the recall node) ->
// rc::recall_candidates (what the bed agent gathers, with its class prior for an unstated memory) -> rc::choose_recall.
// The truth is the scene, not the prior: memory A is tour1's bed_28 — a mislabelled armchair the bed agent stated at P 0.02 from its
// first cycle to its end (bed_concept.log:669) — memory B is a real bed it believed at 0.95, memory C a bed whose owner stated
// nothing (an older file). In the next pass a REAL bed is detected exactly on A's remembered spot (the worst case for A): it is a
// new object, so the MAP must be "new". The same detection on B's spot is B coming back. Bed parameters as shipped
// (bed_concept/etc/config.toml: Tracker.DetectionNoiseM 0.6, RecallPiMove 0.05, RecallLogPriorNew 0; [prior.class] p_label_true 0.8).
static void test_doubtful_memory_does_not_outrank_a_live_detection(Fixture& f)
{
    constexpr std::uint32_t kBedAgent = 30;
    const auto uid = [](int n) { return (std::uint64_t{kBedAgent} << 40) | static_cast<std::uint64_t>(n); };
    const std::uint64_t A = uid(28), B = uid(29), C = uid(31);
    ltom::Repertory rep(3000);
    const auto sighting = [](std::uint64_t u, double x, double y, std::optional<float> p)
    {
        ltom::Sighting s;
        s.uid = u; s.cls = "bed"; s.name = "bed_" + std::to_string(u & 0xff); s.room_key = 1;
        s.pose = ltom::Pose2{x, y, 0.0, 0.02, 0.04, 0.01};
        s.w = 1.75f; s.d = 2.1f; s.h = 0.5f; s.born_ms = 100;
        s.exist_prob = p;
        return s;
    };
    std::int64_t t = 1000;
    for (int i = 0; i < 100; ++i, t += 500)   // 50 s of life, as bed_28's ~51 s
    {
        const std::vector<ltom::Sighting> v{sighting(A, 3.87, -0.17, 0.02f), sighting(B, 0.5, 2.5, 0.95f), sighting(C, -2.0, -1.0, std::nullopt)};
        rep.observe(v, {kBedAgent}, {A, B, C}, t);
    }
    rep.observe({}, {kBedAgent}, {}, t);              // the room change drops them (the owner still runs)
    rep.observe({}, {kBedAgent}, {}, t + 3001);
    const std::vector<std::string> classes{"bed"};
    const auto recalls = ltom::select_recalls(rep, 1, {}, classes);
    CHECK(recalls.size() == 3);
    for (const auto& r : recalls)   // the recall weights follow p: each memory carries its owner's pooled statement
    {
        if (r.uid == A) CHECK(r.exist_prob.has_value() and std::abs(*r.exist_prob - 0.02f) < 1e-6f);
        if (r.uid == B) CHECK(r.exist_prob.has_value() and std::abs(*r.exist_prob - 0.95f) < 1e-6f);
        if (r.uid == C) CHECK(not r.exist_prob.has_value());
    }
    f.pub->sync(f.room1, recalls);
    const float pi_cls = 0.8f;   // common/concept_manifest/bed.concept.toml [prior.class] p_label_true
    const auto gather = [&] { return rc::recall_candidates(*f.G, f.room1, "bed", kBedAgent, 100, {}, pi_cls); };
    const auto cands = gather();
    CHECK(cands.size() == 3);
    for (const auto& c : cands)
    {
        if (c.cand.uid == A) CHECK(std::abs(c.cand.log_prior - std::log(0.02f)) < 1e-5f);
        if (c.cand.uid == B) CHECK(std::abs(c.cand.log_prior - std::log(0.95f)) < 1e-5f);
        if (c.cand.uid == C) CHECK(std::abs(c.cand.log_prior - std::log(pi_cls)) < 1e-6f);   // unknown: the class prior, not log 1
    }
    rc::recall::Params p;
    p.pi_move = 0.05f; p.log_prior_new = 0.f; p.room_area_m2 = 20.f;
    const auto decide_at = [&](float x, float y, std::vector<rc::RecallCand> cs) { return rc::choose_recall({x, y}, 0.6f, cs, p); };
    const auto on_A = decide_at(3.87f, -0.17f, cands);
    const auto on_B = decide_at(0.5f, 2.5f, cands);
    const auto on_C = decide_at(-2.0f, -1.0f, cands);
    std::println("  XP1: live bed on A's spot -> {}; on B's -> {}; on C's (unstated) -> {}", on_A ? std::to_string(on_A->who.uid & 0xff) : "new",
                 on_B ? std::to_string(on_B->who.uid & 0xff) : "new", on_C ? std::to_string(on_C->who.uid & 0xff) : "new");
    CHECK(not on_A.has_value());                                // the doubtful memory does not out-rank the live detection
    CHECK(on_B.has_value() and on_B->who.uid == B);             // the believed one comes back
    CHECK(on_C.has_value() and on_C->who.uid == C);             // unknown at the class prior: still credible on its own spot
    // The control (the pre-XP1 reading): A's memory with no statement on the node would have been log 1 and taken the detection.
    {
        auto n = *f.node(rname(A));
        f.G->remove_attrib_local<obj_exist_prob_att>(n);
        f.G->update_node(n);
        auto unstated = gather();
        for (auto& c : unstated) if (c.cand.uid == A) c.cand.log_prior = 0.f;   // "not stated = believed", as before XP1
        const auto old = decide_at(3.87f, -0.17f, unstated);
        CHECK(old.has_value() and old->who.uid == A);
    }
}
// Changed object (2026-11-15): the remembered colour rides on the recall, and a memory continuing as a live object
// carries that object's uid; the link can appear and go while the recall stays offered.
static void test_colour_and_link_on_the_recall(Fixture& f)
{
    auto r = recall(kUid3, 1.5, -2.0, 0.5);
    r.color_name = "magenta"; r.color_prob = 0.74f;
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    auto n = f.node(rname(kUid3));
    CHECK(n.has_value() and f.G->get_attrib_by_name<color_name_att>(*n).value_or("") == "magenta");
    CHECK(n.has_value() and f.G->get_attrib_by_name<color_prob_att>(*n) == 0.74f);
    CHECK(n.has_value() and not f.G->get_attrib_by_name<same_as_uid_att>(*n).has_value());
    r.same_as_uid = 777; r.same_as_prob = 0.9f;
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    n = f.node(rname(kUid3));
    CHECK(n.has_value() and f.G->get_attrib_by_name<same_as_uid_att>(*n) == std::optional<std::uint64_t>(777));
    CHECK(n.has_value() and f.G->get_attrib_by_name<same_as_prob_att>(*n) == 0.9f);
    r.same_as_uid = 0; r.same_as_prob = 0.f;
    f.pub->sync(f.room1, std::vector<ltom::Recall>{r});
    n = f.node(rname(kUid3));
    CHECK(n.has_value() and not f.G->get_attrib_by_name<same_as_uid_att>(*n).has_value());
}
static void test_inserts_under_room(Fixture& f)
{
    const std::vector<ltom::Recall> want{recall(kUid3, 1.5, -2.0, 0.5)};
    f.pub->sync(f.room1, want);
    const auto n = f.node(rname(kUid3));
    CHECK(n.has_value());
    if (not n) return;
    CHECK(n->type() == "metaconcept");
    CHECK(f.G->get_attrib_by_name<object_uid_att>(*n).value_or(0) == kUid3);
    CHECK(f.G->get_attrib_by_name<object_subtype_att>(*n).value_or("") == "chair");
    CHECK(not f.G->get_attrib_by_name<width_m_att>(*n).has_value());
    CHECK(not f.G->get_attrib_by_name<obj_exist_prob_att>(*n).has_value());   // not stated: absent, never a made-up 1
    CHECK(f.G->get_attrib_by_name<parent_att>(*n).value_or(0) == f.room1);
    const auto e = f.G->get_edge(f.room1, n->id(), "RT");
    CHECK(e.has_value());
    if (not e) return;
    const auto T = f.G->get_rt_api()->get_edge_RT_as_rtmat(*e);
    const auto cov = f.G->get_attrib_by_name<rt_covariance_att>(*e);
    CHECK(T and cov);
    if (not (T and cov)) return;
    CHECK(std::abs(T->translation().x() - 1.5) < 1e-5 and std::abs(T->translation().y() + 2.0) < 1e-5);
    CHECK(std::abs(std::atan2(T->linear()(1, 0), T->linear()(0, 0)) - 0.5) < 1e-5);
    const auto& c = cov.value().get();
    CHECK(c.size() == 36 and std::abs(c[0] - 0.02f) < 1e-6f and std::abs(c[7] - 0.04f) < 1e-6f and std::abs(c[35] - 0.06f) < 1e-6f);
}

static void test_moves_when_keyframe_changes(Fixture& f)
{
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    const auto id1 = f.node(rname(kUid3))->id();
    f.pub->sync(f.room1, std::vector{recall(kUid3, 3.0, 4.0, 1.0, 0.05)});
    const auto n = f.node(rname(kUid3));
    CHECK(n.has_value() and n->id() == id1);                       // moved, not re-inserted
    CHECK(f.recall_count() == 1);
    const auto e = f.G->get_edge(f.room1, id1, "RT");
    CHECK(e.has_value());
    if (not e) return;
    const auto T = f.G->get_rt_api()->get_edge_RT_as_rtmat(*e);   // the newest ring block
    CHECK(T.has_value());
    if (T)
    {
        CHECK(std::abs(T->translation().x() - 3.0) < 1e-5 and std::abs(T->translation().y() - 4.0) < 1e-5);
        CHECK(std::abs(std::atan2(T->linear()(1, 0), T->linear()(0, 0)) - 1.0) < 1e-5);
    }
    CHECK(std::abs(f.G->get_attrib_by_name<rt_covariance_att>(*e).value().get()[0] - 0.05f) < 1e-6f);
    // A different room: deleted and re-created under room_2.
    f.pub->sync(f.room2, std::vector{recall(kUid3, 3.0, 4.0, 1.0, 0.05)});
    CHECK(f.recall_count() == 1);
    const auto m = f.node(rname(kUid3));
    CHECK(m.has_value() and f.G->get_edge(f.room2, m->id(), "RT").has_value());
    CHECK(m.has_value() and not f.G->get_edge(f.room1, m->id(), "RT").has_value());
}

static void test_removed_when_alive(Fixture& f)
{
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    CHECK(f.recall_count() == 1);
    f.pub->sync(f.room1, std::vector<ltom::Recall>{});
    CHECK(f.recall_count() == 0);
}

static void test_no_room_no_recall(Fixture& f)
{
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    CHECK(f.recall_count() == 1);
    f.pub->sync(std::nullopt, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});   // even a non-empty want is ignored
    CHECK(f.recall_count() == 0);
}

static void test_stale_sweep(Fixture& f)
{
    add_node(*f.G, DSR::Node::create<metaconcept_node_type>("ltom_recall_9"), f.room1);
    add_node(*f.G, DSR::Node::create<metaconcept_node_type>("recall_room_1"), f.room1);
    CHECK(f.recall_count() == 1);
    CHECK(rc::owned::remove_instance_nodes(*f.G, ltom::kRecallSpec) == 1);
    CHECK(f.recall_count() == 0);
    CHECK(f.node("recall_room_1").has_value());
}

static void test_sync_cleans_leftover_from_previous_run(Fixture& f)
{
    const auto leftover = [&]
    {
        const auto id = add_node(*f.G, DSR::Node::create<metaconcept_node_type>(rname(kUid3)), f.room1);
        auto e = DSR::Edge::create<RT_edge_type>(f.room1, id);
        f.G->add_or_modify_attrib_local<rt_translation_att>(e, std::vector<float>{9.f, 9.f, 0.f});
        f.G->add_or_modify_attrib_local<rt_rotation_euler_xyz_att>(e, std::vector<float>{0.f, 0.f, 0.f});
        f.G->insert_or_assign_edge(e);
        return id;
    };
    // wanted at a new pose: the fresh publisher (empty record) re-poses the leftover instead of trusting it
    const auto id = leftover();
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 2.0, 0.0)});
    CHECK(f.recall_count() == 1);
    const auto e = f.G->get_edge(f.room1, id, "RT");
    CHECK(e.has_value());
    if (e)
    {
        const auto T = f.G->get_rt_api()->get_edge_RT_as_rtmat(*e);
        CHECK(T.has_value() and std::abs(T->translation().x() - 1.0) < 1e-5 and std::abs(T->translation().y() - 2.0) < 1e-5);
    }
    // not wanted: a fresh publisher deletes it
    f.pub->sync(f.room1, std::vector<ltom::Recall>{});
    CHECK(f.recall_count() == 0);
    leftover();
    ltom::RecallPublisher fresh(f.G);
    fresh.sync(f.room1, std::vector<ltom::Recall>{});
    CHECK(f.recall_count() == 0);
}

static void test_proto_room_offers_nothing(Fixture& f)
{
    auto e = DSR::Edge::create<proto_edge_type>(f.room1, f.room1);
    f.G->insert_or_assign_edge(e);
    CHECK(not ltom::recall_room(*f.G, f.room1).has_value());
    CHECK(ltom::recall_room(*f.G, f.room2) == f.room2);
    CHECK(not ltom::recall_room(*f.G, std::nullopt).has_value());
    f.pub->sync(ltom::recall_room(*f.G, f.room1), std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    CHECK(f.recall_count() == 0);
    f.pub->sync(ltom::recall_room(*f.G, f.room2), std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    CHECK(f.recall_count() == 1);
}

static void test_never_touches_other_nodes(Fixture& f)
{
    add_node(*f.G, DSR::Node::create<metaconcept_node_type>("recall_room_1"), f.room1);
    add_node(*f.G, DSR::Node::create<object_node_type>("chair_3"), f.room1);
    add_node(*f.G, DSR::Node::create<object_node_type>("ltom_recall_77"), f.room1);   // right name, wrong type
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    f.pub->sync(f.room1, std::vector<ltom::Recall>{});
    f.pub->sync(std::nullopt, {});
    CHECK(f.node("recall_room_1").has_value());
    CHECK(f.node("chair_3").has_value());
    CHECK(f.node("ltom_recall_77").has_value());
}

// RO1: ltom STATES that its offers for the room are on the graph, even when there are none, after them, and retracts the statement
// when the room is left. A concept agent reads it with rc::recall_state_known (no ltom on the graph = nothing to wait for).
static void set_presence(DSR::DSRGraph& G, const char* state)
{
    for (auto n : G.get_nodes_by_type("agent"))
        if (n.name().starts_with("ltom_agent"))
        {
            G.add_or_modify_attrib_local<agent_presence_state_att>(n, std::string(state));
            G.update_node(n);
        }
}
static void test_statement_follows_the_offers(Fixture& f)
{
    const auto statement_room = [&]() -> std::optional<Id>
    {
        const auto n = f.node(std::string(rc::kRecallResolvedName));
        if (not n) return std::nullopt;
        for (const Id room : {f.room1, f.room2}) if (f.G->get_edge(room, n->id(), "RT")) return room;
        return std::nullopt;
    };
    CHECK(not statement_room().has_value());
    CHECK(rc::recall_state_known(*f.G, f.room1));                              // no ltom on the graph: nothing to wait for
    add_node(*f.G, DSR::Node::create<agent_node_type>("ltom_agent 28"), f.root);
    set_presence(*f.G, "Operating");
    CHECK(not rc::recall_state_known(*f.G, f.room1));                          // ltom present, nothing said yet: UNKNOWN
    f.pub->sync(f.room1, std::vector<ltom::Recall>{});
    CHECK(statement_room() == f.room1);                                        // resolved-empty is a statement too
    CHECK(rc::recall_state_known(*f.G, f.room1) and not rc::recall_state_known(*f.G, f.room2));
    f.pub->sync(f.room1, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});
    CHECK(statement_room() == f.room1 and f.recall_count() == 1);              // one statement node, kept across syncs
    int n_statements = 0;
    for (const auto& n : f.G->get_nodes_by_type("metaconcept")) n_statements += n.name() == rc::kRecallResolvedName;
    CHECK(n_statements == 1);
    f.pub->sync(f.room2, std::vector{recall(kUid3, 1.0, 1.0, 0.0)});         // the room changes: the statement moves with the offers
    CHECK(statement_room() == f.room2 and f.recall_count() == 1);
    CHECK(rc::recall_state_known(*f.G, f.room2) and not rc::recall_state_known(*f.G, f.room1));
    f.pub->sync(std::nullopt, {});
    CHECK(not statement_room().has_value() and f.recall_count() == 0);
    CHECK(not rc::recall_state_known(*f.G, f.room2));
    f.pub->sync(f.room1, std::vector<ltom::Recall>{});
    CHECK(rc::owned::remove_instance_nodes(*f.G, ltom::kStatementSpec) == 1);  // the stale sweep reaps it
    CHECK(not statement_room().has_value());
}

// RO1 round 1 (I1/I2): ltom counts only while it is live: a Degraded or Waiting ltom (or a stale statement it left) is absent.
static void test_dead_ltom_is_absent(Fixture& f)
{
    add_node(*f.G, DSR::Node::create<agent_node_type>("ltom_agent 28"), f.root);
    set_presence(*f.G, "Operating");
    f.pub->sync(f.room1, std::vector<ltom::Recall>{}, f.room1);
    CHECK(rc::ltom_alive(*f.G) and rc::recall_state_known(*f.G, f.room1) and not rc::recall_state_known(*f.G, f.room2));
    CHECK(rc::births_may_proceed(*f.G, f.room1, f.room1));
    CHECK(not rc::births_may_proceed(*f.G, f.room2, f.room2));                 // room_2 is current and unstated: wait
    set_presence(*f.G, "Degraded");
    CHECK(not rc::ltom_alive(*f.G));
    CHECK(rc::births_may_proceed(*f.G, f.room2, f.room2));                     // nothing to wait for, whatever the stale statement says
    CHECK(rc::recall_state_known(*f.G, f.room2));
    set_presence(*f.G, "Waiting");
    CHECK(not rc::ltom_alive(*f.G) and rc::births_may_proceed(*f.G, f.room2, f.room2));
    set_presence(*f.G, "Operating");
    CHECK(not rc::births_may_proceed(*f.G, f.room2, f.room2));
}

// I3: the wait exists only where the offers will be read (latched room == current room) and ltom states every room it can be in.
static void test_wait_is_bounded(Fixture& f)
{
    add_node(*f.G, DSR::Node::create<agent_node_type>("ltom_agent 28"), f.root);
    set_presence(*f.G, "Operating");
    CHECK(rc::births_may_proceed(*f.G, f.room2, f.room1));                     // latched != current: no candidate read, no wait
    CHECK(rc::births_may_proceed(*f.G, f.room2, std::nullopt));                // no current room (a doorway): no wait
    CHECK(rc::births_may_proceed(*f.G, 0, f.room1));
    CHECK(not rc::births_may_proceed(*f.G, f.room1, f.room1));
    // a proto room: no offers (recall_room is none) but ltom still STATES it, so the wait ends
    f.G->insert_or_assign_edge(DSR::Edge::create<proto_edge_type>(f.room1, f.room1));
    CHECK(not ltom::recall_room(*f.G, f.room1).has_value());
    f.pub->sync(ltom::recall_room(*f.G, f.room1), std::vector<ltom::Recall>{}, f.room1);
    CHECK(rc::births_may_proceed(*f.G, f.room1, f.room1));
    CHECK(f.recall_count() == 0);
    // a proto room never gets an offer even when one is wanted, yet it is stated
    f.pub->sync(ltom::recall_room(*f.G, f.room1), std::vector{recall(kUid3, 1.0, 1.0, 0.0)}, f.room1);
    CHECK(f.recall_count() == 0 and rc::births_may_proceed(*f.G, f.room1, f.room1));
}

// M1: an offer that failed to insert is no reason to vouch for the set.
static void test_no_statement_when_an_offer_failed(Fixture& f)
{
    add_node(*f.G, DSR::Node::create<agent_node_type>("ltom_agent 28"), f.root);
    set_presence(*f.G, "Operating");
    const Id ghost_room = 999999999;                                          // no such node: the insert fails
    f.pub->sync(ghost_room, std::vector{recall(kUid3, 1.0, 1.0, 0.0)}, ghost_room);
    CHECK(not f.node(std::string(rc::kRecallResolvedName)).has_value());
}

int main()
{
    const auto run = [](const char* name, void (*fn)(Fixture&))
    {
        const int before = failures;
        Fixture f;
        fn(f);
        std::println("{} {}", failures == before ? "ok  " : "FAIL", name);
    };
    run("test_existence_on_the_recall", test_existence_on_the_recall);
    run("test_gone_lowers_recall_exist_prob", test_gone_lowers_recall_exist_prob);
    run("test_doubtful_memory_does_not_outrank_a_live_detection", test_doubtful_memory_does_not_outrank_a_live_detection);
    run("test_colour_and_link_on_the_recall", test_colour_and_link_on_the_recall);
    run("test_inserts_under_room", test_inserts_under_room);
    run("test_moves_when_keyframe_changes", test_moves_when_keyframe_changes);
    run("test_removed_when_alive", test_removed_when_alive);
    run("test_no_room_no_recall", test_no_room_no_recall);
    run("test_stale_sweep", test_stale_sweep);
    run("test_sync_cleans_leftover_from_previous_run", test_sync_cleans_leftover_from_previous_run);
    run("test_proto_room_offers_nothing", test_proto_room_offers_nothing);
    run("test_never_touches_other_nodes", test_never_touches_other_nodes);
    run("test_statement_follows_the_offers", test_statement_follows_the_offers);
    run("test_dead_ltom_is_absent", test_dead_ltom_is_absent);
    run("test_wait_is_bounded", test_wait_is_bounded);
    run("test_no_statement_when_an_offer_failed", test_no_statement_when_an_offer_failed);
    return failures ? 1 : 0;
}
