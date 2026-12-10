// FM1: LTOM merges stored duplicates by the live engine's one-vs-two comparison (rc::one_or_two), never a distance cutoff, and an
// entry's worth is the owner's LATEST statement (the belief at death), not a time-average.
#include "../src/entry_merge.h"

#include <cmath>
#include <print>

using namespace ltom;

#ifndef MANIFEST_DIR
#define MANIFEST_DIR "../../common/concept_manifest"
#endif

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

constexpr std::uint32_t kOwner = 20;
constexpr std::int64_t kGrace = 3000;
static std::uint64_t uid_of(int n) { return (std::uint64_t{kOwner} << 40) | static_cast<std::uint64_t>(n); }

// a chair of 0.5 x 0.5 m seen at (x, y) with position sigma sd, owner statement p
static Sighting chair(int n, double x, double y, double sd, float p)
{
    Sighting s;
    s.uid = uid_of(n); s.cls = "chair"; s.name = "chair_" + std::to_string(n); s.room_key = 1;
    s.pose = Pose2{x, y, 0.0, sd * sd, sd * sd, 0.01};
    s.w = 0.5f; s.d = 0.5f; s.h = 1.0f; s.born_ms = 100; s.exist_prob = p;
    s.room_area_m2 = 18.f;   // the room's outline area, as graph_sightings reads it
    return s;
}
static const ClassFootprints& fp()
{   // the chair manifest's footprint prior (the live engine's source), not numbers chosen here
    static const auto f = load_class_footprints(MANIFEST_DIR, {"chair", "table", "bed"});
    return f;
}
// both chairs live, then both owner-dead (the owner node is gone)
static Repertory stored(const std::vector<Sighting>& v)
{
    Repertory r(kGrace);
    std::set<std::uint64_t> present;
    for (const auto& s : v) present.insert(s.uid);
    r.observe(v, {kOwner}, present, 1000);
    r.observe(std::vector<Sighting>{}, {kOwner}, {}, 2000);
    r.observe(std::vector<Sighting>{}, {kOwner}, {}, 2000 + kGrace + 1);
    return r;
}

static void test_worth_is_the_belief_at_death()
{
    Repertory r(kGrace);
    Sighting s = chair(1, 1, 1, 0.05, 0.95f);
    r.observe(std::vector<Sighting>{s}, {kOwner}, {s.uid}, 1000);
    s.exist_prob = 0.05f;                       // the owner's belief at the end: the object was argued away
    r.observe(std::vector<Sighting>{s}, {kOwner}, {s.uid}, 2000);
    CHECK(std::abs(*r.entries().at(s.uid).exist_prob - 0.05f) < 1e-6f);
}
static void test_two_stored_duplicates_collapse()
{
    // one chair stored twice: two uids 0.15 m apart, both known to ~5 cm
    auto r = stored({chair(1, 2.00, 3.00, 0.05, 0.9f), chair(2, 2.15, 3.00, 0.05, 0.6f)});
    CHECK(r.entries().size() == 2);
    const auto gone = collapse_duplicates(r, fp());
    CHECK(gone.size() == 1 and r.entries().size() == 1);
    // the survivor keeps both lives (one object, one history)
    if (not r.entries().empty()) CHECK(r.entries().begin()->second.lives.size() == 2);
}
static void test_distinct_neighbours_stay_two()
{
    // two real chairs 0.9 m apart, both well localised
    auto r = stored({chair(1, 2.0, 3.0, 0.05, 0.9f), chair(2, 2.9, 3.0, 0.05, 0.9f)});
    CHECK(collapse_duplicates(r, fp()).empty() and r.entries().size() == 2);
}
static void test_other_class_or_room_is_never_compared()
{
    Sighting a = chair(1, 2.0, 3.0, 0.05, 0.9f), b = chair(2, 2.05, 3.0, 0.05, 0.9f);
    b.cls = "table"; b.name = "table_2";
    auto r = stored({a, b});
    CHECK(collapse_duplicates(r, fp()).empty());
    Sighting c = chair(3, 2.0, 3.0, 0.05, 0.9f), d = chair(4, 2.05, 3.0, 0.05, 0.9f);
    d.room_key = 2;
    auto r2 = stored({c, d});
    CHECK(collapse_duplicates(r2, fp()).empty());
}
static void test_a_live_entry_is_not_collapsed()
{
    Repertory r(kGrace);
    const Sighting a = chair(1, 2.0, 3.0, 0.05, 0.9f), b = chair(2, 2.05, 3.0, 0.05, 0.9f);
    r.observe(std::vector<Sighting>{a, b}, {kOwner}, {a.uid, b.uid}, 1000);
    CHECK(collapse_duplicates(r, fp()).empty());   // the owner still says they are two live objects
}

static void test_the_prior_and_the_room_are_the_manifest_and_the_graph()
{
    CHECK(fp().contains("chair") and not fp().contains("table"));   // table declares no canonical footprint: never compared
    CHECK(fp().contains("bed"));
    CHECK(std::abs(fp().at("chair").w_sd - 0.0926f) < 1e-6f);
    // a room never seen with an outline is not compared (no guess), even for an obvious duplicate
    Sighting a = chair(1, 2.00, 3.00, 0.05, 0.9f), b = chair(2, 2.10, 3.00, 0.05, 0.6f);
    a.room_area_m2 = b.room_area_m2 = 0.f;
    auto r = stored({a, b});
    CHECK(not r.room_area(1).has_value() and collapse_duplicates(r, fp()).empty());
    // a class without a prior is not compared either
    Sighting t1 = chair(3, 2.0, 3.0, 0.05, 0.9f), t2 = chair(4, 2.05, 3.0, 0.05, 0.9f);
    t1.cls = t2.cls = "table";
    auto r2 = stored({t1, t2});
    CHECK(collapse_duplicates(r2, fp()).empty());
}

int main()
{
    test_the_prior_and_the_room_are_the_manifest_and_the_graph();
    test_worth_is_the_belief_at_death();
    test_two_stored_duplicates_collapse();
    test_distinct_neighbours_stay_two();
    test_other_class_or_room_is_never_compared();
    test_a_live_entry_is_not_collapsed();
    if (failures == 0) std::println("test_entry_merge: ok");
    return failures == 0 ? 0 : 1;
}
