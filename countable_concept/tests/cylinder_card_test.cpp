// cylinder_card_test — Task 6 of the cylinder primitive: a card with [model] shape = "cylinder" carries its radius and height priors.
// bottle_card_loads_cylinder: radius 0.031 ± 0.005, height 0.20 ± 0.03.  box_cards_unchanged: every other shipped card is not a
// cylinder (nullopt: the box load path reads nothing new).  A cylinder card without [prior.radius] is refused, naming the card.
// Run: ./cylinder_card_test
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <string>
#include "cylinder_shape.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

int main()
{
    const std::string dir = std::string(REPO_DIR) + "/common/concept_manifest/";
    // bottle_card_loads_cylinder
    const auto b = rc::manifest::cylinder_prior(dir + "bottle.concept.toml");
    CHECK(b.has_value());
    if (b)
    {
        CHECK(near(b->radius_m, 0.031f) and near(b->radius_std, 0.005f));
        CHECK(near(b->height_m, 0.20f) and near(b->height_std, 0.03f));
    }
    // box_cards_unchanged: no other card is a cylinder
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir))
    {
        const std::string name = e.path().filename().string();
        if (not name.ends_with(".concept.toml") or name == "bottle.concept.toml") continue;
        ++n;
        bool cyl = true;
        try { cyl = rc::manifest::cylinder_prior(e.path().string()).has_value(); } catch (...) { cyl = true; }
        if (cyl) std::printf("not a box card: %s\n", name.c_str());
        CHECK(not cyl);
    }
    CHECK(n >= 8);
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
