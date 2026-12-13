// Offline test of src/repertory_io.h (JSON store of record + CSV view). Runs under the es_ES locale the agents use.
#include "../src/repertory_io.h"
#include "../src/human.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <print>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

using namespace ltom;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

static fs::path fresh_dir()
{
    static int k = 0;
    const fs::path d = fs::temp_directory_path() / ("ltom_io_test_" + std::to_string(::getpid()) + "_" + std::to_string(k++));
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}
static std::string read_file(const fs::path& p)
{
    std::ifstream f(p);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
static void write_file(const fs::path& p, const std::string& t) { std::ofstream f(p); f << t; }

constexpr std::uint64_t kBig = (20ull << 40) | 123456789ull;     // > 2^53
constexpr std::uint64_t kSmall = (21ull << 40) | 2;

static Repertory make_repertory()
{
    Repertory r(3000);
    Entry a;
    a.uid = kBig; a.cls = "chair"; a.name = "chair_1"; a.w = 0.5f; a.d = 0.45f; a.h = 1.25f; a.n_sightings = 42;
    a.color_name = "magenta"; a.color_prob = 0.875f;
    a.exist_prob = 0.0625f;
    a.lives = {Life{100, 200, 300, 400, End::death}, Life{500, 600, 700, 800, End::owner_exit},
               Life{900, 1000, 1100, 1100, End::gap}, Life{1200, 1300, 1400, -1, End::alive}};
    a.keyframes = {Keyframe{250, 1, Pose2{1.25, 2.5, 0.3, 0.0009, 0.0016, 0.01}},
                   Keyframe{1350, 2, Pose2{-0.75, 3.125, -1.5, 0.0025, 0.0036, 0.02}}};
    Entry b;
    b.uid = kSmall; b.cls = "table"; b.name = "table_3"; b.w = 1.5f; b.d = 0.75f; b.h = 0.75f; b.n_sightings = 3;
    b.lives = {Life{10, 20, 30, -1, End::alive}};
    b.keyframes = {Keyframe{25, 7, Pose2{0.5, 0.5, 0.0, 0.01, 0.01, 0.01}}};
    r.insert_loaded(a);
    r.insert_loaded(b);
    return r;
}

static void test_round_trip_preserves_entries()
{
    const auto f = fresh_dir() / "rep.json";
    const Repertory src = make_repertory();
    CHECK(save_repertory(f, src));
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded);
    CHECK(got.entries().size() == 2);
    const Entry& a = got.entries().at(kBig);
    CHECK(a.cls == "chair" and a.name == "chair_1" and a.w == 0.5f and a.d == 0.45f and a.h == 1.25f);
    CHECK(a.n_sightings == 42 and a.lives.size() == 4 and a.keyframes.size() == 2);
    CHECK(a.lives[0].end == End::death and a.lives[1].end == End::owner_exit
          and a.lives[2].end == End::gap and a.lives[3].end == End::alive);
    CHECK(a.lives[0].born_ms == 100 and a.lives[0].first_seen_ms == 200 and a.lives[0].last_seen_ms == 300
          and a.lives[0].end_ms == 400 and a.lives[3].end_ms == -1);
    CHECK(a.keyframes[0].t_ms == 250 and a.keyframes[0].room_key == 1);
    CHECK(a.keyframes[0].pose.x == 1.25 and a.keyframes[0].pose.y == 2.5 and a.keyframes[0].pose.yaw == 0.3);
    CHECK(a.keyframes[0].pose.vx == 0.0009 and a.keyframes[0].pose.vy == 0.0016 and a.keyframes[0].pose.vyaw == 0.01);
    CHECK(a.keyframes[1].pose.x == -0.75 and a.keyframes[1].room_key == 2);
    CHECK(got.entries().at(kSmall).cls == "table");
    CHECK(a.color_name == "magenta" and a.color_prob == 0.875f);
    CHECK(got.entries().at(kSmall).color_name.empty());   // never measured stays unknown
    CHECK(a.exist_prob == 0.0625f);
    CHECK(not got.entries().at(kSmall).exist_prob.has_value());   // never stated stays unknown
    CHECK(not got.dirty());
}

static void test_load_closes_open_lives_as_gap()
{
    const auto f = fresh_dir() / "rep.json";
    CHECK(save_repertory(f, make_repertory()));
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded);
    got.close_open_lives_as_gap();
    const Life& l = got.entries().at(kSmall).lives.back();
    CHECK(l.end == End::gap and l.end_ms == l.last_seen_ms and l.end_ms == 30);
}

static void test_corrupt_main_falls_back_to_prev()
{
    const auto f = fresh_dir() / "rep.json";
    CHECK(save_repertory(f, make_repertory()));
    CHECK(save_repertory(f, make_repertory()));       // second save rotates the first to .prev
    CHECK(fs::exists(fs::path(f).concat(".prev")));
    write_file(f, "{ this is not json");
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded_prev);
    CHECK(got.entries().size() == 2);
    // both bad: unreadable, bad main moved aside
    write_file(fs::path(f).concat(".prev"), "garbage");
    Repertory none(3000);
    CHECK(load_repertory(f, none) == LoadResult::unreadable);
    CHECK(none.entries().empty());
    CHECK(not fs::exists(f));
    int bad = 0;
    for (const auto& e : fs::directory_iterator(f.parent_path()))
        if (e.path().filename().string().starts_with("rep.json.bad.")) ++bad;
    CHECK(bad == 1);
}

static void test_missing_is_missing()
{
    Repertory r(3000);
    CHECK(load_repertory(fresh_dir() / "nope.json", r) == LoadResult::missing);
    CHECK(r.entries().empty());
}

static void test_csv_has_points_not_commas()
{
    const auto d = fresh_dir();
    CHECK(write_csv(d / "rep.csv", make_repertory()));
    const std::string t = read_file(d / "rep.csv");
    CHECK(t.find("1.25") != std::string::npos);
    CHECK(t.find("1,25") == std::string::npos);
}

static void test_csv_row_count_and_header()
{
    const auto d = fresh_dir();
    CHECK(write_csv(d / "rep.csv", make_repertory()));
    std::istringstream in(read_file(d / "rep.csv"));
    std::string line, header;
    std::getline(in, header);
    CHECK(header == "uid,owner,class,name,lives,state,born_ms,first_seen_ms,last_seen_ms,end_ms,room_key,x,y,yaw,sx,sy,w,d,h,n_sightings,n_keyframes");
    int rows = 0;
    while (std::getline(in, line)) if (not line.empty()) ++rows;
    CHECK(rows == 2);
}

static int count_prefix(const fs::path& dir, const std::string& pre)
{
    int n = 0;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().filename().string().starts_with(pre)) ++n;
    return n;
}

static void test_fallback_moves_bad_main_aside()
{
    const auto f = fresh_dir() / "rep.json";
    const fs::path prev = fs::path(f).concat(".prev");
    CHECK(save_repertory(f, make_repertory()));
    CHECK(save_repertory(f, make_repertory()));
    write_file(f, "{ broken");
    const std::string prev_before = read_file(prev);
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded_prev);
    CHECK(not fs::exists(f));
    CHECK(count_prefix(f.parent_path(), "rep.json.bad.") == 1);
    CHECK(read_file(prev) == prev_before);
    CHECK(save_repertory(f, got));
    Repertory a(3000), b(3000);
    CHECK(load_repertory(f, a) == LoadResult::loaded and a.entries().size() == 2);
    write_file(f, "x");
    CHECK(load_repertory(f, b) == LoadResult::loaded_prev and b.entries().size() == 2);
}

static void test_missing_main_bad_prev_moved_aside()
{
    const auto f = fresh_dir() / "rep.json";
    const fs::path prev = fs::path(f).concat(".prev");
    write_file(prev, "garbage");
    Repertory r(3000);
    CHECK(load_repertory(f, r) == LoadResult::unreadable);
    CHECK(not fs::exists(prev));
    CHECK(count_prefix(f.parent_path(), "rep.json.prev.bad.") == 1);
}

static void test_failed_move_aside_blocks_saving()
{
    if (::geteuid() == 0) return;   // root ignores the permission bits
    const auto d = fresh_dir();
    const auto f = d / "rep.json";
    const auto r0 = make_repertory();
    CHECK(save_repertory(f, r0));
    CHECK(save_repertory(f, r0));                     // main + .prev both good
    write_file(f, "garbage");                         // main torn
    ::chmod(d.c_str(), 0500);                         // rename out of d now fails
    Repertory r(3000);
    CHECK(load_repertory(f, r) == LoadResult::blocked);
    CHECK(r.entries().size() == 2);                   // the good .prev is still read
    ::chmod(d.c_str(), 0700);
    CHECK(fs::exists(f) and fs::exists(fs::path(f).concat(".prev")));   // nothing was lost or rotated
}

static void test_thumbnails_survive_a_round_trip()
{
    const fs::path f = fresh_dir() / "r.json";
    Repertory src(3000);
    Entry e; e.uid = kBig; e.cls = "chair"; e.name = "chair_1";
    e.thumbs[3] = Thumbnail{12.5f, {0, 255, 7, 128}};
    src.insert_loaded(e);
    CHECK(save_repertory(f, src));
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded);
    const auto& t = got.entries().at(kBig).thumbs;
    CHECK(t.size() == 1 and t.at(3).score == 12.5f and t.at(3).jpeg == (std::vector<std::uint8_t>{0, 255, 7, 128}));
}

static void test_a_file_without_thumbnails_still_loads()
{
    const fs::path f = fresh_dir() / "r.json";
    Repertory src(3000);
    Entry e; e.uid = kSmall; e.cls = "chair"; e.name = "chair_2";
    src.insert_loaded(e);
    CHECK(save_repertory(f, src));
    std::string text = read_file(f);
    const auto at = text.find("\"thumbs\"");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) { const auto end = text.find(']', at); text.erase(at, end - at + 1); const auto comma = text.rfind(',', at); if (text.find_first_not_of(" \n", at) != std::string::npos and text[text.find_first_not_of(" \n", at)] == '}') text.erase(comma, 1); else { const auto c2 = text.find(',', at); text.erase(c2, 1); } write_file(f, text); }
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded);
    CHECK(got.entries().at(kSmall).thumbs.empty());
}

// A thumbnail's bin number only means a direction under the binning it was stored with.
static void test_thumbnails_from_another_binning_are_dropped()
{
    const fs::path f = fresh_dir() / "r.json";
    Repertory src(3000);
    Entry e; e.uid = kBig; e.cls = "chair"; e.name = "chair_1";
    e.thumbs[3] = Thumbnail{12.5f, {0, 255, 7, 128}};
    src.insert_loaded(e);
    CHECK(save_repertory(f, src));
    std::string text = read_file(f);
    const auto at = text.find("\"of_bins\"");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) text.replace(at, std::string("\"of_bins\"").size(), "\"unrelated\"");
    write_file(f, text);
    Repertory got(3000);
    CHECK(load_repertory(f, got) == LoadResult::loaded);
    CHECK(got.entries().at(kBig).thumbs.empty());
}

static HumanBook make_book(Repertory& r)
{
    HumanBook b;
    b.apply(Claim{ClaimKind::name, "Pablo", 0, "my name is Pablo", 1}, r, 1794420000000);
    b.apply(Claim{ClaimKind::name, "Paul", 0, "call me \"Paul\", please", 2}, r, 1794420000500);
    b.apply(Claim{ClaimKind::owns, "", kBig, "that's my chair", 3}, r, 1794420100000);
    b.apply(Claim{ClaimKind::owns, "", kSmall, "chair_2 is mine", 4}, r, 1794420200000);
    b.apply(Claim{ClaimKind::disowns, "", kSmall, "that is not my chair", 5}, r, 1794420300000);
    b.apply(Claim{ClaimKind::names, "reading chair", kBig, "call it the reading chair", 6}, r, 1794420400000);
    b.apply(Claim{ClaimKind::names_room, "kitchen", 2, "this room is the kitchen", 7}, r, 1794420500000);
    b.apply(Claim{ClaimKind::names_room, "", 2, "forget that name", 8}, r, 1794420600000);
    return b;
}
static bool same_said(const Said& a, const Said& b) { return a.t_ms == b.t_ms and a.words == b.words; }
static void test_human_round_trip()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    const HumanBook b = make_book(r);
    CHECK(b.human().things.size() == 2 and b.human().names.size() == 2);
    CHECK(save_repertory(f, r, &b));
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    const Human& h = b.human();
    const Human& h2 = b2.human();
    CHECK(h2.id == h.id and h2.role == h.role);
    CHECK(h2.names.size() == h.names.size());
    for (std::size_t i = 0; i < std::min(h.names.size(), h2.names.size()); ++i)
        CHECK(h2.names[i].value == h.names[i].value and same_said(h2.names[i].said, h.names[i].said));
    CHECK(h2.things.size() == h.things.size());
    for (std::size_t i = 0; i < std::min(h.things.size(), h2.things.size()); ++i)
    {
        const auto& o = h.things[i]; const auto& o2 = h2.things[i];
        CHECK(o2.object_uid == o.object_uid and o2.cls == o.cls and o2.name_when_said == o.name_when_said);
        CHECK(same_said(o2.said, o.said));
        CHECK(o2.retracted.has_value() == o.retracted.has_value());
        if (o.retracted and o2.retracted) CHECK(same_said(*o2.retracted, *o.retracted));
    }
    CHECK(not h2.things.empty() and h2.things[0].object_uid == kBig);
    CHECK(b2.name() == std::optional<std::string>("Paul"));
    CHECK(h2.given.size() == 3 and h.given.size() == 3);
    for (std::size_t i = 0; i < std::min(h.given.size(), h2.given.size()); ++i)
        CHECK(h2.given[i].target == h.given[i].target and h2.given[i].id == h.given[i].id and
              h2.given[i].value == h.given[i].value and same_said(h2.given[i].said, h.given[i].said));
    CHECK(b2.given_name(Target::object, kBig) == std::optional<std::string>("reading chair"));
    CHECK(not b2.given_name(Target::room, 2).has_value());
    CHECK(not b2.dirty());
}
static void test_file_without_humans_loads()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    CHECK(save_repertory(f, r));                       // today's shape: no "humans" section
    CHECK(read_file(f).find("humans") == std::string::npos);
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    CHECK(not b2.name().has_value());
    CHECK(b2.human().things.empty());
    CHECK(r2.entries().size() == r.entries().size());
}
static void test_save_keeps_entries_with_humans()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    const HumanBook b = make_book(r);
    CHECK(save_repertory(f, r, &b));
    Repertory r2(3000);
    CHECK(load_repertory(f, r2) == LoadResult::loaded);   // an old reader ignores the section
    CHECK(r2.entries().size() == r.entries().size());
    // an empty human book is saved too, and loads back as no human
    HumanBook empty;
    CHECK(save_repertory(f, r, &empty));
    Repertory r3(3000);
    HumanBook b3;
    CHECK(load_repertory(f, r3, &b3) == LoadResult::loaded);
    CHECK(r3.entries().size() == r.entries().size());
    CHECK(not b3.name().has_value() and b3.human().things.empty());
}

static void test_session_preference_not_saved()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    HumanBook b;
    b.apply(Claim{ClaimKind::prefers, "avoid_room|room_3|never|always", 0, "never go into the bathroom", 1}, r, 1794420000000);
    b.apply(Claim{ClaimKind::prefers, "avoid_door|door_2|dont|now", 0, "not door_2 for now", 2}, r, 1794420001000);
    CHECK(save_repertory(f, r, &b));
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    const auto a = b2.active_preferences();
    CHECK(a.size() == 1);
    if (not a.empty())
        CHECK(a[0].kind == rc::pref::Kind::avoid_room and a[0].target == "room_3" and a[0].level == rc::pref::Level::never
              and a[0].scope == rc::pref::Scope::always and a[0].words == "never go into the bathroom" and a[0].said_ms == 1794420000000);
    CHECK(b2.human().preferences.size() == 1);
}

static void test_reports_survive_save_load()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    HumanBook b;
    b.apply(Claim{ClaimKind::observes, "door_shut|door_2", 0, "door_2 is shut", 1}, r, 1794420000000);
    b.apply(Claim{ClaimKind::observes, "gone|mem:41", 0, "the chair is gone", 2}, r, 1794420001000);
    b.apply(Claim{ClaimKind::observes, "door_open|door_2", 0, "door_2 is open now", 3}, r, 1794420002000);   // supersedes 1
    Human h = b.human();
    h.reports[1].outcome = 0.3f;
    HumanBook b1;
    b1.set(h);
    CHECK(save_repertory(f, r, &b1));
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    const auto& rs = b2.human().reports;
    CHECK(rs.size() == 3);
    if (rs.size() == 3)
    {
        CHECK(rs[0].superseded_by == 3 and not is_open(rs[0]) and rs[2].superseded_by == 0 and is_open(rs[2]));
        CHECK(rs[0].report.predicate == rc::reported::Predicate::door_shut and rs[0].report.target == "door_2");
        CHECK(not rs[0].outcome.has_value() and rs[0].stamp == 1 and rs[0].said.t_ms == 1794420000000 and rs[0].said.words == "door_2 is shut");
        CHECK(rs[1].report.predicate == rc::reported::Predicate::gone and rs[1].report.target == "mem:41");
        CHECK(rs[1].outcome.has_value() and std::abs(*rs[1].outcome - 0.3f) < 1e-6f);
    }
}

static void unknown_saved_report_skipped_rest_loads()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    HumanBook b;
    b.apply(Claim{ClaimKind::observes, "gone|mem:41", 0, "the chair is gone", 1}, r, 1794420000000);
    b.apply(Claim{ClaimKind::observes, "door_shut|door_2", 0, "door_2 is shut", 2}, r, 1794420001000);
    CHECK(save_repertory(f, r, &b));
    std::string txt = read_file(f);
    const auto at = txt.find("gone|mem:41");
    CHECK(at != std::string::npos);
    if (at == std::string::npos) return;
    txt.replace(at, 4, "colour");   // a newer build's predicate
    { std::ofstream o(f); o << txt; }
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    CHECK(r2.entries().size() == r.entries().size() and not r2.entries().empty());
    CHECK(b2.human().reports.size() == 1);
    if (b2.human().reports.size() == 1) CHECK(b2.human().reports[0].report.target == "door_2");
}

static void test_motion_pref_survives_save_load()
{
    std::setlocale(LC_ALL, "");
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    HumanBook b;
    b.apply(Claim{ClaimKind::prefers, "max_speed|self|dont|always|0.3", 0, "slower", 1}, r, 1794420000000);
    b.apply(Claim{ClaimKind::prefers, "max_speed|self|dont|always|0.15", 0, "even slower", 2}, r, 1794420001000);
    b.apply(Claim{ClaimKind::prefers, "slow_near|room_3|dont|always|0.2|1.5", 0, "slow near the bathroom", 3}, r, 1794420002000);
    CHECK(save_repertory(f, r, &b));
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    const auto a = b2.active_preferences();
    CHECK(a.size() == 2);
    for (const auto& p : a)
    {
        if (p.kind == rc::pref::Kind::max_speed) CHECK(std::abs(p.value - 0.15f) < 1e-6f and p.radius == 0.f);
        else if (p.kind == rc::pref::Kind::slow_near) CHECK(std::abs(p.value - 0.2f) < 1e-6f and std::abs(p.radius - 1.5f) < 1e-6f);
        else CHECK(false);
    }
}

static void test_session_motion_pref_not_saved()
{
    const fs::path f = fresh_dir() / "rep.json";
    Repertory r = make_repertory();
    HumanBook b;
    b.apply(Claim{ClaimKind::prefers, "max_speed|self|dont|now|0.15", 0, "slower for now", 1}, r, 1794420000000);
    CHECK(save_repertory(f, r, &b));
    Repertory r2(3000);
    HumanBook b2;
    CHECK(load_repertory(f, r2, &b2) == LoadResult::loaded);
    CHECK(b2.active_preferences().empty() and b2.human().preferences.empty());
}

int main()
{
    test_thumbnails_survive_a_round_trip();
    test_a_file_without_thumbnails_still_loads();
    test_thumbnails_from_another_binning_are_dropped();
    if (not std::setlocale(LC_ALL, "es_ES.UTF-8")) std::setlocale(LC_ALL, "");
    test_round_trip_preserves_entries();
    test_load_closes_open_lives_as_gap();
    test_corrupt_main_falls_back_to_prev();
    test_missing_is_missing();
    test_fallback_moves_bad_main_aside();
    test_missing_main_bad_prev_moved_aside();
    test_failed_move_aside_blocks_saving();
    test_csv_has_points_not_commas();
    test_csv_row_count_and_header();
    test_human_round_trip();
    test_file_without_humans_loads();
    test_save_keeps_entries_with_humans();
    test_session_preference_not_saved();
    test_motion_pref_survives_save_load();
    test_session_motion_pref_not_saved();
    test_reports_survive_save_load();
    unknown_saved_report_skipped_rest_loads();
    if (failures == 0) std::println("test_repertory_io: ok");
    return failures == 0 ? 0 : 1;
}
