// Offline test of src/repertory.h (pure model).
#include "../src/repertory.h"

#include <cmath>
#include <cstdio>
#include <numbers>
#include <print>

using namespace ltom;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

constexpr std::uint64_t kUid = (20ull << 40) | 7;
constexpr std::uint32_t kOwner = 20;
constexpr std::int64_t kGrace = 3000;

static Sighting mk(std::uint64_t uid = kUid, double x = 1.0, std::int64_t room = 1)
{
    Sighting s;
    s.uid = uid; s.cls = "chair"; s.name = "chair_1"; s.room_key = room;
    s.pose = Pose2{x, 2.0, 0.3, 0.03 * 0.03, 0.03 * 0.03, 0.01};
    s.w = 0.5f; s.d = 0.5f; s.h = 1.0f; s.born_ms = 100;
    return s;
}
static Changes obs(Repertory& r, std::vector<Sighting> v, std::set<std::uint32_t> owners, std::int64_t t,
                   std::set<std::uint64_t> extra_present = {})
{
    std::set<std::uint64_t> present = std::move(extra_present);
    for (const auto& s : v) present.insert(s.uid);
    return r.observe(v, owners, present, t);
}
static const std::set<std::uint32_t> kHere{kOwner};
static const std::set<std::uint32_t> kGone{};

static void test_new_uid_creates_entry_and_keyframe()
{
    Repertory r(kGrace);
    const auto ch = obs(r, {mk()}, kHere, 1000);
    CHECK(ch.born.size() == 1 and ch.born[0] == kUid);
    const Entry& e = r.entries().at(kUid);
    CHECK(e.lives.size() == 1 and e.lives[0].born_ms == 100 and e.lives[0].first_seen_ms == 1000);
    CHECK(e.keyframes.size() == 1 and e.n_sightings == 1);
    CHECK(r.dirty());
    r.clear_dirty(); CHECK(not r.dirty());
}
static void test_resighting_counts_without_keyframe_when_still()
{
    Repertory r(kGrace);
    for (int i = 0; i < 10; ++i) obs(r, {mk()}, kHere, 1000 + 100 * i);
    const Entry& e = r.entries().at(kUid);
    CHECK(e.n_sightings == 10 and e.keyframes.size() == 1 and e.lives[0].last_seen_ms == 1900);
}
static void test_moved_object_keyframes()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    obs(r, {mk(kUid, 1.5)}, kHere, 1100);
    CHECK(r.entries().at(kUid).keyframes.size() == 2);
}
static void test_room_change_keyframes()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    obs(r, {mk(kUid, 1.0, 2)}, kHere, 1100);
    CHECK(r.entries().at(kUid).keyframes.size() == 2);
}
static void test_death_after_grace()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    CHECK(obs(r, {}, kHere, 2000).died.empty());
    CHECK(obs(r, {}, kHere, 4900).died.empty());
    const auto ch = obs(r, {}, kHere, 5000);   // now - vanish >= grace
    CHECK(ch.died.size() == 1 and ch.owner_exited.empty());
    const Life& l = r.entries().at(kUid).lives[0];
    CHECK(l.end == End::death and l.end_ms == 2000);
}
static void test_owner_exit_after_graceful_cleanup_order()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    CHECK(obs(r, {}, kHere, 2000).owner_exited.empty());
    const auto ch = obs(r, {}, kGone, 2500);
    CHECK(ch.owner_exited.size() == 1 and ch.died.empty());
    CHECK(r.entries().at(kUid).lives[0].end == End::owner_exit and r.entries().at(kUid).lives[0].end_ms == 2000);
    CHECK(obs(r, {}, kGone, 9000).died.empty());
}
static void test_owner_absent_at_vanish_is_owner_exit()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    const auto ch = obs(r, {}, kGone, 2000);
    CHECK(ch.owner_exited.size() == 1 and r.entries().at(kUid).lives[0].end_ms == 2000);
}
static void test_flap_within_grace_is_not_an_end()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    obs(r, {}, kHere, 2000);
    const auto ch = obs(r, {mk()}, kHere, 3000);
    CHECK(ch.born.empty() and ch.reopened.empty());
    CHECK(obs(r, {}, kHere, 9000).died.empty());      // pending restarts from the new vanish
    const Entry& e = r.entries().at(kUid);
    CHECK(e.lives.size() == 1 and e.lives[0].end == End::alive and e.lives[0].end_ms == -1);
}
static void test_gap_then_same_uid_reopens()
{
    Repertory r(kGrace);
    Entry e; e.uid = kUid; e.lives.push_back(Life{100, 1000, 1500, -1, End::alive});
    e.keyframes.push_back(Keyframe{1000, 1, mk().pose});
    r.insert_loaded(e);
    r.close_open_lives_as_gap();
    const Life& g = r.entries().at(kUid).lives[0];
    CHECK(g.end == End::gap and g.end_ms == 1500);
    const auto ch = obs(r, {mk()}, kHere, 8000);
    CHECK(ch.reopened.size() == 1 and ch.born.empty());
    const Entry& f = r.entries().at(kUid);
    CHECK(f.lives.size() == 1 and f.lives[0].end == End::alive and f.lives[0].end_ms == -1);
}
static void test_death_then_same_uid_is_new_life()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    obs(r, {}, kHere, 2000);
    obs(r, {}, kHere, 6000);
    CHECK(r.entries().at(kUid).lives[0].end == End::death);
    const auto ch = obs(r, {mk()}, kHere, 7000);
    CHECK(ch.born.size() == 1 and r.entries().at(kUid).lives.size() == 2);
}
static void test_present_but_unresolved_is_held()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    for (int i = 0; i < 10; ++i)
    {
        const auto ch = obs(r, {}, kHere, 2000 + 600 * i, {kUid});   // still on the graph, just not resolvable
        CHECK(ch.died.empty() and ch.owner_exited.empty());
    }
    const Entry& e = r.entries().at(kUid);
    CHECK(e.lives.size() == 1 and e.lives[0].end == End::alive and e.lives[0].end_ms == -1 and e.n_sightings == 1);
    // owner gone while merely unresolvable is still not an end: the node is there
    CHECK(obs(r, {}, kGone, 9000, {kUid}).owner_exited.empty());
}
static void test_pending_cleared_when_present_again()
{
    Repertory r(kGrace);
    obs(r, {mk()}, kHere, 1000);
    obs(r, {}, kHere, 2000);                       // vanishes: pending
    obs(r, {}, kHere, 3000, {kUid});               // back on the graph (unresolved): flap, pending cleared
    CHECK(obs(r, {}, kHere, 5100).died.empty());   // would be death had the pending survived (5100-2000 >= 3000)
    CHECK(r.entries().at(kUid).lives[0].end == End::alive);
}
static void test_yaw_wrap_no_keyframe()
{
    Repertory r(kGrace);
    Sighting a = mk(); a.pose.yaw = 0.1; a.pose.vyaw = 0.05 * 0.05;
    Sighting b = a;    b.pose.yaw = 2 * std::numbers::pi - 0.1;
    obs(r, {a}, kHere, 1000);
    obs(r, {b}, kHere, 1100);
    CHECK(r.entries().at(kUid).keyframes.size() == 1);
}
static void test_owner_of() { CHECK(owner_of((20ull << 40) | 7) == 20); }

static void test_a_bin_keeps_the_best_thumbnail_across_lives()
{
    Repertory r(3000);
    Entry e; e.uid = 77; e.cls = "chair"; e.name = "chair_7";
    r.insert_loaded(e);
    r.clear_dirty();
    r.merge_thumb(77, 2, 10.f, {1});
    CHECK(r.dirty());
    CHECK(r.entries().at(77).thumbs.at(2).jpeg == std::vector<std::uint8_t>{1});
    r.clear_dirty();
    r.merge_thumb(77, 2, 5.f, {2});     // a new life starts from nothing: its first view must not replace a better one
    CHECK(not r.dirty());
    CHECK(r.entries().at(77).thumbs.at(2).jpeg == std::vector<std::uint8_t>{1});
    r.merge_thumb(77, 2, 20.f, {3});
    r.merge_thumb(77, 6, 1.f, {4});
    CHECK(r.dirty());
    CHECK(r.entries().at(77).thumbs.size() == 2 and r.entries().at(77).thumbs.at(2).score == 20.f);
    r.clear_dirty();
    r.merge_thumb(999, 0, 50.f, {5});   // not yet in the memory: nothing to attach it to
    CHECK(not r.dirty());
}

static void test_colour_is_kept_and_not_erased()
{
    Repertory r(kGrace);
    Sighting s = mk();
    s.color_name = "magenta"; s.color_prob = 0.9f;
    obs(r, {s}, kHere, 1000);
    CHECK(r.entries().at(kUid).color_name == "magenta" and r.entries().at(kUid).color_prob == 0.9f);
    obs(r, {mk()}, kHere, 2000);                       // a sighting with no colour measured keeps the remembered one
    CHECK(r.entries().at(kUid).color_name == "magenta");
    Sighting t = mk();
    t.color_name = "pink"; t.color_prob = 0.6f;
    obs(r, {t}, kHere, 3000);                          // the owner's belief is the fusion: the latest name wins
    CHECK(r.entries().at(kUid).color_name == "pink" and r.entries().at(kUid).color_prob == 0.6f);
}

// The owner's existence belief at the end of the life (FM1; RO3 pooled it, which stored a phantom that died at p 0.05 as 0.4):
// the latest statement is the memory's worth; a statement not made this time leaves the previous one standing.
static void test_existence_is_the_latest_statement()
{
    Repertory r(kGrace);
    Sighting s = mk();
    obs(r, {s}, kHere, 1000);
    CHECK(not r.entries().at(kUid).exist_prob.has_value());   // never stated
    s.exist_prob = 0.95f;
    obs(r, {s}, kHere, 2000);
    CHECK(r.entries().at(kUid).exist_prob == 0.95f);
    obs(r, {mk()}, kHere, 3000);                               // not stated this time: nothing pooled
    CHECK(r.entries().at(kUid).exist_prob == 0.95f and r.entries().at(kUid).exist_n == 1);
    s.exist_prob = 0.06f;
    obs(r, {s}, kHere, 4000);
    CHECK(std::abs(*r.entries().at(kUid).exist_prob - 0.06f) < 1e-6f);   // the belief at death, not the average 0.505

    Repertory p(kGrace);
    Sighting ph = mk();
    for (int i = 0; i < 10; ++i) { ph.exist_prob = 0.06f; obs(p, {ph}, kHere, 1000 + 100 * i); }
    CHECK(std::abs(*p.entries().at(kUid).exist_prob - 0.06f) < 1e-6f);
}

int main()
{
    test_existence_is_the_latest_statement();
    test_colour_is_kept_and_not_erased();
    test_a_bin_keeps_the_best_thumbnail_across_lives();
    test_new_uid_creates_entry_and_keyframe();
    test_resighting_counts_without_keyframe_when_still();
    test_moved_object_keyframes();
    test_room_change_keyframes();
    test_death_after_grace();
    test_owner_exit_after_graceful_cleanup_order();
    test_owner_absent_at_vanish_is_owner_exit();
    test_flap_within_grace_is_not_an_end();
    test_gap_then_same_uid_reopens();
    test_death_then_same_uid_is_new_life();
    test_present_but_unresolved_is_held();
    test_pending_cleared_when_present_again();
    test_yaw_wrap_no_keyframe();
    test_owner_of();
    if (failures) return 1;
    std::println("test_repertory: ok");
}
