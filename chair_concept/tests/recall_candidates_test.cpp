// Offline test of common/recall_match/recall_candidates.h on a standalone DSR graph (private DDS domain 65). No fleet, no viewer.
#include "../../common/recall_match/recall_candidates.h"
#include "../../common/rt_covariance/rt_covariance.h"
#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — test fixtures write fresh edges: the result cannot matter

#include <cmath>
#include <memory>
#include <print>

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace
{
using Id = std::uint64_t;
constexpr std::uint32_t kMe = 20;
constexpr std::uint64_t uid_of(std::uint32_t agent, int n) { return (std::uint64_t{agent} << 40) | static_cast<std::uint64_t>(n); }

Id add_node(DSR::DSRGraph& G, DSR::Node n, Id parent)
{
    G.add_or_modify_attrib_local<parent_att>(n, parent);
    G.add_or_modify_attrib_local<level_att>(n, 1);
    const auto id = G.insert_node(n);
    if (not id) throw std::runtime_error("insert_node failed: " + n.name());
    return *id;
}

struct Fixture
{
    std::shared_ptr<DSR::DSRGraph> G;
    Id root = 0, room = 0, other_room = 0;
    Fixture()
    {
        G = std::make_shared<DSR::DSRGraph>("chair_recall_test", 65, std::string(CHAIR_TEST_ROOT_JSON), true, static_cast<int8_t>(65), DSR::Queue);
        root = G->get_node("root")->id();
        room = add_node(*G, DSR::Node::create<room_node_type>("room_1"), root);
        auto rn = *G->get_node("root");
        rc::rt::discard(G->get_rt_api()->insert_or_assign_edge_RT(rn, room, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}));
        other_room = add_node(*G, DSR::Node::create<room_node_type>("room_2"), root);
        rc::rt::discard(G->get_rt_api()->insert_or_assign_edge_RT(rn, other_room, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}));
    }
    // A recall node as ltom_agent writes it.
    void recall(Id parent, std::uint64_t uid, float x, float y, float var, const std::string& cls = "chair", bool with_cov = true)
    {
        auto n = DSR::Node::create<metaconcept_node_type>("ltom_recall_" + std::to_string(uid) + (cls == "chair" ? "" : "_" + cls));   // cls suffix only so two classes can share a uid in one test
        G->add_or_modify_attrib_local<object_uid_att>(n, uid);
        G->add_or_modify_attrib_local<object_subtype_att>(n, cls);
        G->add_or_modify_attrib_local<parent_att>(n, parent);
        G->add_or_modify_attrib_local<level_att>(n, 2);
        const auto id = G->insert_node(n);
        auto pn = *G->get_node(parent);
        rc::rt::discard(G->get_rt_api()->insert_or_assign_edge_RT(pn, *id, {x, y, 0.f}, {0.f, 0.f, 0.f}));
        if (with_cov)
        {
            float last = 0.f;
            rc::rtcov::publish(*G, parent, *id, {var, var * 2, 1e-4f, 5e-4f, 5e-4f, 0.1f}, last, true, "t");
        }
    }
};
}   // namespace

static void test_reads_own_chair_recalls(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 3), 1.5f, -2.0f, 0.02f);
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {});
    CHECK(c.size() == 1);
    if (c.size() != 1) return;
    CHECK(c[0].cand.uid == uid_of(kMe, 3) and c[0].n == 3);
    CHECK(std::abs(c[0].cand.mu.x() - 1.5f) < 1e-5f and std::abs(c[0].cand.mu.y() + 2.0f) < 1e-5f);
    CHECK(std::abs(c[0].cand.cov(0, 0) - 0.02f) < 1e-6f and std::abs(c[0].cand.cov(1, 1) - 0.04f) < 1e-6f);
    CHECK(c[0].cand.cov(0, 1) == 0.f);
}

// 2026-11-11: the owner's last existence belief, as ltom carries it on the recall node, becomes the candidate's prior.
static void test_existence_prior_read(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 3), 1.5f, -2.0f, 0.02f);
    f.recall(f.room, uid_of(kMe, 4), 0.5f, -1.0f, 0.02f);
    auto n = *f.G->get_node("ltom_recall_" + std::to_string(uid_of(kMe, 3)));
    f.G->add_or_modify_attrib_local<obj_exist_prob_att>(n, 0.06f);
    f.G->update_node(n);
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {});
    CHECK(c.size() == 2);
    for (const auto& k : c)
        if (k.n == 3) CHECK(std::abs(k.cand.log_prior - std::log(0.06f)) < 1e-5f);
        else CHECK(std::abs(k.cand.log_prior - std::log(0.5f)) < 1e-6f);   // XP1: not stated = unknown (even odds by default), not believed
    // XP1: the caller's class prior (the countable binary passes its manifest's p_label_true) is what an unstated memory is worth;
    // a stated one keeps its statement.
    const auto d = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {}, 0.8f);
    CHECK(d.size() == 2);
    for (const auto& k : d)
        if (k.n == 3) CHECK(std::abs(k.cand.log_prior - std::log(0.06f)) < 1e-5f);
        else CHECK(std::abs(k.cand.log_prior - std::log(0.8f)) < 1e-6f and k.cand.log_prior < 0.f);
}
// Changed object (2026-11-15): the remembered colour and ltom's link ride on the candidate.
static void test_colour_and_link_read(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 3), 1.5f, -2.0f, 0.02f);
    f.recall(f.room, uid_of(kMe, 4), 0.5f, -1.0f, 0.02f);
    auto n = *f.G->get_node("ltom_recall_" + std::to_string(uid_of(kMe, 3)));
    f.G->add_or_modify_attrib_local<color_name_att>(n, std::string("magenta"));
    f.G->add_or_modify_attrib_local<color_prob_att>(n, 0.74f);
    f.G->add_or_modify_attrib_local<same_as_uid_att>(n, uid_of(kMe, 57));
    f.G->add_or_modify_attrib_local<same_as_prob_att>(n, 1.f);
    f.G->update_node(n);
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {});
    CHECK(c.size() == 2);
    for (const auto& k : c)
        if (k.n == 3) CHECK(k.colour_name == "magenta" and k.colour_prob == 0.74f and k.same_as_uid == uid_of(kMe, 57) and k.same_as_prob == 1.f);
        else CHECK(k.colour_name.empty() and k.same_as_uid == 0);
}
static void test_live_name_excluded(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 3), 1.f, 1.f, 0.02f);
    f.recall(f.room, uid_of(kMe, 4), 2.f, 2.f, 0.02f);
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {"chair_3"});
    CHECK(c.size() == 1 and c[0].n == 4);
}

static void test_other_agent_uid_excluded(Fixture& f)
{
    f.recall(f.room, uid_of(kMe + 1, 3), 1.f, 1.f, 0.02f);         // another agent's uid
    f.recall(f.room, uid_of(kMe, 5), 1.f, 1.f, 0.02f, "table");     // not a chair
    f.recall(f.other_room, uid_of(kMe, 6), 1.f, 1.f, 0.02f);        // another room
    f.recall(f.room, uid_of(kMe, 7), 1.f, 1.f, 0.02f, "chair", false);   // no rt_covariance: skipped
    CHECK(rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {}).empty());
}

static void test_candidate_above_counter_excluded(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 9), 1.f, 1.f, 0.02f);
    f.recall(f.room, uid_of(kMe, 4), 2.f, 2.f, 0.02f);
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 5, {});
    CHECK(c.size() == 1 and c[0].n == 4);
}

static void test_class_is_a_parameter(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 3), 1.f, 1.f, 0.02f, "table");
    f.recall(f.room, uid_of(kMe, 4), 2.f, 2.f, 0.02f, "chair");
    const auto t = rc::recall_candidates(*f.G, f.room, "table", kMe, 100, {});
    const auto c = rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {});
    CHECK(t.size() == 1 and t[0].n == 3);
    CHECK(c.size() == 1 and c[0].n == 4);
}

static void test_live_name_uses_class_prefix(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 5), 1.f, 1.f, 0.02f, "table");
    f.recall(f.room, uid_of(kMe, 5), 2.f, 2.f, 0.02f, "chair");
    CHECK(rc::recall_candidates(*f.G, f.room, "table", kMe, 100, {"table_5"}).empty());
    CHECK(rc::recall_candidates(*f.G, f.room, "chair", kMe, 100, {"table_5"}).size() == 1);
}

static void test_refrigerator_class_not_subtype(Fixture& f)
{
    f.recall(f.room, uid_of(kMe, 2), 1.f, 1.f, 0.02f, "refrigerator");
    const auto c = rc::recall_candidates(*f.G, f.room, "refrigerator", kMe, 100, {});
    CHECK(c.size() == 1 and c[0].n == 2);
}

static void test_candidate_taken_once()
{
    std::vector<rc::RecallCand> v(3);
    v[0].n = 1; v[1].n = 2; v[2].n = 3;
    const auto taken = rc::take_candidate(v, 1);
    CHECK(taken.n == 2 and v.size() == 2 and v[0].n == 1 and v[1].n == 3);
    // Two births at one spot in one cycle: the first resurrects, the second finds nothing left to take.
    std::vector<rc::RecallCand> one(1);
    one[0].n = 9; one[0].cand.uid = 99; one[0].cand.mu = {0.f, 0.f}; one[0].cand.cov = Eigen::Matrix2f::Identity() * 0.01f;
    const Eigen::Matrix2f R = Eigen::Matrix2f::Identity() * 0.04f;
    rc::recall::Params p; p.pi_move = 0.5f;
    int resurrected = 0;
    for (int birth = 0; birth < 2; ++birth)
    {
        const auto d = rc::recall::decide({0.f, 0.f}, R, rc::as_candidates(one), p);
        if (d.index) { rc::take_candidate(one, *d.index); ++resurrected; }
    }
    CHECK(resurrected == 1 and one.empty());
}

static void test_polygon_area()
{
    const std::vector<Eigen::Vector2f> sq{{0.f, 0.f}, {4.f, 0.f}, {4.f, 3.f}, {0.f, 3.f}};
    CHECK(std::abs(rc::polygon_area(sq) - 12.f) < 1e-5f);
    std::vector<Eigen::Vector2f> rev(sq.rbegin(), sq.rend());
    CHECK(std::abs(rc::polygon_area(rev) - 12.f) < 1e-5f);
    CHECK(rc::polygon_area({}) == 0.f);
}

static void test_recall_room_only_when_latched_is_current()
{
    CHECK(rc::recall_room(7, std::optional<std::uint64_t>{7}) == std::optional<std::uint64_t>{7});
    CHECK(not rc::recall_room(7, std::optional<std::uint64_t>{9}).has_value());   // room change in flight
    CHECK(not rc::recall_room(7, std::nullopt).has_value());                        // nobody says where we are
    CHECK(not rc::recall_room(0, std::optional<std::uint64_t>{0}).has_value());    // not latched yet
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
    run("test_reads_own_chair_recalls", test_reads_own_chair_recalls);
    run("test_existence_prior_read", test_existence_prior_read);
    run("test_colour_and_link_read", test_colour_and_link_read);
    run("test_live_name_excluded", test_live_name_excluded);
    run("test_other_agent_uid_excluded", test_other_agent_uid_excluded);
    run("test_candidate_above_counter_excluded", test_candidate_above_counter_excluded);
    run("test_class_is_a_parameter", test_class_is_a_parameter);
    run("test_live_name_uses_class_prefix", test_live_name_uses_class_prefix);
    run("test_refrigerator_class_not_subtype", test_refrigerator_class_not_subtype);
    const auto plain = [](const char* name, void (*fn)())
    {
        const int before = failures;
        fn();
        std::println("{} {}", failures == before ? "ok  " : "FAIL", name);
    };
    plain("test_candidate_taken_once", test_candidate_taken_once);
    plain("test_polygon_area", test_polygon_area);
    plain("test_recall_room_only_when_latched_is_current", test_recall_room_only_when_latched_is_current);
    return failures ? 1 : 0;
}
