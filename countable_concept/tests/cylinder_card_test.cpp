// cylinder_card_test — Task 6 of the cylinder primitive: a card with [model] shape = "cylinder" carries its radius and height priors.
// bottle_card_loads_cylinder: the bottle loads through the real path (load_countable_config, then the agent's countable_belief_params):
//   params.cylinder, radius 0.031 ± 0.005, height 0.20 ± 0.03.
// box_cards_unchanged: every box card loads through the same path to the CountableBeliefParams recorded BEFORE this change
//   (data/<class>.params.txt, written by params_dump built at 32f42a95), compared field by field (numbers parsed with std::from_chars,
//   bit equality), and none is a cylinder (cylinder == false, radius prior −1: the two members the replay codec does not list).
// A cylinder card with no [prior.radius] is refused, naming the card.
// Run: LANG=es_ES.UTF-8 ./cylinder_card_test
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <locale>
#include <sstream>
#include <string>
#include <vector>
#include "params_text.h"
#include "cylinder_shape.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

static std::vector<std::string> lines_of(const std::string& s)
{
    std::vector<std::string> v; std::istringstream in(s); std::string l;
    while (std::getline(in, l)) v.push_back(l);
    return v;
}
// "path = v v v": the numbers compared as doubles through from_chars (bit equality), anything else as text
static bool same_line(const std::string& a, const std::string& b)
{
    if (a == b) return true;
    const auto split = [](const std::string& s) { std::vector<std::string> t; std::istringstream in(s); std::string w; while (in >> w) t.push_back(w); return t; };
    const auto ta = split(a), tb = split(b);
    if (ta.size() != tb.size()) return false;
    for (std::size_t i = 0; i < ta.size(); ++i)
    {
        double x = 0, y = 0;
        const auto ra = std::from_chars(ta[i].data(), ta[i].data() + ta[i].size(), x), rb = std::from_chars(tb[i].data(), tb[i].data() + tb[i].size(), y);
        const bool na = ra.ec == std::errc{} and ra.ptr == ta[i].data() + ta[i].size(), nb = rb.ec == std::errc{} and rb.ptr == tb[i].data() + tb[i].size();
        if (na != nb or (not na and ta[i] != tb[i]) or (na and std::memcmp(&x, &y, sizeof x) != 0)) return false;
    }
    return true;
}

int main()
{
    std::setlocale(LC_ALL, "");
    const std::string repo = REPO_DIR, dir = repo + "/common/concept_manifest/";

    // ── bottle_card_loads_cylinder, through the loader that fills CountableBeliefParams
    const auto tmpcfg = std::filesystem::temp_directory_path() / "cylinder_card_test_bottle.toml";
    {   // the bottle has no countable config of its own yet (bottle_concept/etc/config.toml is the legacy agent's, no Model.* keys):
        // a table's countable.toml (it sets no AI2PriorHeight*) re-labelled as the bottle
        std::ifstream t(repo + "/table_concept/etc/countable.toml");
        std::string c((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
        const auto sub = [&](const std::string& a, const std::string& b) { const auto i = c.find(a); CHECK(i != std::string::npos); if (i != std::string::npos) c.replace(i, a.size(), b); };
        sub("name = \"table_concept\"", "name = \"bottle_concept\"");
        sub("Class = \"table\"", "Class = \"bottle\"");
        std::ofstream o(tmpcfg); o.imbue(std::locale::classic()); o << c;
    }
    try
    {
        const auto cfg = ptext::load_cfg(repo, "bottle", tmpcfg.string());
        const auto p = ptext::card_params(cfg);
        CHECK(cfg.cylinder and p.cylinder);
        CHECK(near(p.prior_radius_m, 0.031f) and near(p.prior_radius_std, 0.005f));
        CHECK(near(p.prior_height_m, 0.20f) and near(p.prior_height_std, 0.03f));
    }
    catch (const std::exception& e) { std::printf("bottle REFUSED: %s\n", e.what()); CHECK(false); }

    // ── box_cards_unchanged: field by field against the pre-change fixture
    for (const auto& [cls, rel] : ptext::kBoxCards)
    {
        try
        {
            const auto cfg = ptext::load_cfg(repo, cls, rel);
            const auto p = ptext::card_params(cfg);
            CHECK(not p.cylinder and p.prior_radius_m < 0.0f and p.prior_radius_std < 0.0f);
            std::ifstream f(repo + "/countable_concept/tests/data/" + cls + ".params.txt");
            const std::string fixture((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const auto want = lines_of(fixture);
            auto got = lines_of(ptext::params_text(p));
            // the fixture predates the cylinder fields; their inert values are checked above
            const auto n_cyl = std::erase_if(got, [](const std::string& l)
                { return l.starts_with("cylinder") or l.starts_with("prior_radius_m") or l.starts_with("prior_radius_std"); });
            CHECK(n_cyl == 3);
            // so does the spread of a hanging object's own height (12-28): stated by no shipped class, so it is 0 in every one
            CHECK(std::erase_if(got, [](const std::string& l) { return l == "vertical_extent_var = 0"; }) == 1);
            CHECK(not want.empty() and want.size() == got.size());
            int diff = 0;
            for (std::size_t i = 0; i < std::min(want.size(), got.size()); ++i)
                if (not same_line(want[i], got[i])) { if (diff++ < 5) std::printf("%s: field differs\n  was: %s\n  now: %s\n", cls, want[i].c_str(), got[i].c_str()); }
            CHECK(diff == 0);
            std::printf("%s: %zu fields, %d differ\n", cls, got.size(), diff);
        }
        catch (const std::exception& e) { std::printf("%s REFUSED: %s\n", cls, e.what()); CHECK(false); }
    }
    // no other shipped card is a cylinder (cards with no loadable config included)
    for (const auto& e : std::filesystem::directory_iterator(dir))
    {
        const std::string name = e.path().filename().string();
        if (not name.ends_with(".concept.toml") or name == "bottle.concept.toml") continue;
        bool cyl = true;
        try { cyl = rc::manifest::cylinder_prior(e.path().string()).has_value(); } catch (...) { cyl = true; }
        CHECK(not cyl);
    }
    // a cylinder card with no [prior.radius] is refused, naming the card
    std::ifstream in(dir + "bottle.concept.toml");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto at = text.find("[prior.radius]");
    CHECK(at != std::string::npos);
    if (at != std::string::npos) text.replace(at, 14, "[prior.radiusX]");
    const auto tmp = std::filesystem::temp_directory_path() / "cyl_no_radius.concept.toml";
    { std::ofstream o(tmp); o.imbue(std::locale::classic()); o << text; }
    std::string why;
    try { (void) rc::manifest::cylinder_prior(tmp.string()); } catch (const std::exception& e) { why = e.what(); }
    CHECK(why.contains("cyl_no_radius.concept.toml") and why.contains("prior.radius"));
    std::printf(bad ? "FAILED (%d)\n" : "cylinder_card_test: OK\n", bad);
    return bad ? 1 : 0;
}
