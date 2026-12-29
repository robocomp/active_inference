// The trial: records on disk, standpoints, the spread of the size.
#include "../src/concept_trial.h"
#include <cstdio>
#include <cstdlib>
using namespace rc::chat;
namespace fs = std::filesystem;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static void put(const fs::path& d, const std::string& s) { fs::create_directories(d); std::ofstream(d / "trial.json") << s; }
static std::string js(const char* state, const char* label)
{ return std::string(R"({"state":")") + state + R"(","class":"x","label":")" + label + R"(","agent":"x_concept","agent_id":40,"files":[]})"; }

int main()
{
    const fs::path d = fs::temp_directory_path() / ("trials_" + std::to_string(::getpid()));
    CHECK(not find_trial(d) and rejected_labels(d).empty());        // no folder yet
    put(d / "20261228_100000_a", js("rejected", "bathtub"));
    put(d / "20261228_110000_b", js("trial", "desk"));
    put(d / "20261228_120000_c", js("trial", "sink"));
    put(d / "20261228_130000_d", "{broken");
    put(d / "20261228_130001_e", R"({"state":"trial"})");
    const auto t = find_trial(d);
    CHECK(t and t->label == "sink" and t->agent == "x_concept" and t->run_dir == (d / "20261228_120000_c").string());
    CHECK(rejected_labels(d) == std::set<std::string>{"bathtub"});
    CHECK(t->size_note.empty());                                    // a record without the reviewer's note
    fs::create_directories(d / "note");
    std::ofstream(d / "note/trial.json") << R"({"state":"trial","class":"a","label":"a","agent":"a_concept","size_note":"0.47 m \u2013 too high"})";
    const auto noted = read_trial(d / "note");
    CHECK(noted and noted->size_note == "0.47 m \u2013 too high");
    fs::remove_all(d / "note");
    put(d / "20261228_140000_f", js("permanent", "bathtub"));       // learned at a later try
    CHECK(rejected_labels(d).empty());
    fs::remove_all(d);

    const Eigen::Vector2f obj{0, 0};
    TrialViews v;
    for (int k = 0; k < 3600; ++k) v.look({2.f + 0.03f * std::sin(float(k)), 0.03f * std::cos(1.7f * float(k))}, obj, {1.7f, 0.75f, 0.58f});
    CHECK(v.count() == 1 and v.size_sd() == 0.f);                   // an hour parked, with 3 cm of pose jitter
    v.look({1.9f, 0.6f}, obj, {1.7f, 0.75f, 0.58f});
    CHECK(v.count() == 1);                                          // 17 degrees: less than the half-width it subtends (23)
    v.look({1.4f, 1.4f}, obj, {1.5f, 0.75f, 0.58f});
    CHECK(v.count() == 2 and std::abs(v.size_sd() - 0.1f) < 1e-3f);
    v.look({2.f, 0.f}, obj, {1.6f, 0.75f, 0.58f});                   // back at the first: not a third, its estimate is replaced
    CHECK(v.count() == 2 and std::abs(v.size_sd() - 0.05f) < 1e-3f);
    v.look(obj, obj, {1.6f, 0.75f, 0.58f});
    CHECK(v.count() == 2);
    std::printf("test_concept_trial: all passed\n");
}
