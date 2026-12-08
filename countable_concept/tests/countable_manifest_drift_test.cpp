// countable_manifest_drift_test — PR1c (review I6): the chair's and the toilet's size priors have ONE source, the manifest, and drift FAILS.
// For each class the agent's own loader reads its config (chair: etc/countable.toml, toilet: etc/config.toml) and every footprint / depth /
// height prior and the Tracker.Birth{Width,Depth,Height}M defaults must equal the manifest's value (rc::countable_size_prior_drift == 0).
// The chair legacy template's own top (z_top_m) must equal its seat_h + back_h (the legacy agent's pinned geometry), and the countable chair's
// H is the separate [prior.height] population value: both are pinned here so a change to one without the other is a visible decision.
#include <cmath>
#include <clocale>
#include <cstdio>
#include <filesystem>
#include <string>
#include "countable_config.h"
#include "manifest_toml.h"
#include <genericworker.h>
#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static rc::CountableConfig load(const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (cls + "_concept"));
    ConfigLoader cl; cl.load(rel);
    return rc::load_countable_config(cl);
}

int main()
{
    std::setlocale(LC_ALL, "");
    const std::string man = std::string(REPO_DIR) + "/common/concept_manifest/";
    for (const auto& [cls, rel] : {std::pair<std::string, std::string>{"chair", "etc/countable.toml"}, {"toilet", "etc/config.toml"}})
    {
        const auto c = load(cls, rel);
        const int d = rc::countable_size_prior_drift(c, man + cls + ".concept.toml");
        std::printf("%s: %d key(s) drift\n", cls.c_str(), d);
        CHECK(d == 0);
    }
    {   // the chair's two H values, stated: the legacy template top (seat_h + back_h = z_top_m) and the countable population H
        const auto m = rc::manifest::parse_manifest(man + "chair.concept.toml");
        const auto v = [&](const char* k) { return m.at_path(k).value<double>().value_or(-1.0); };
        CHECK(std::abs(v("model.geometry.z_top_m") - (v("prior.template.seat_h_m") + v("prior.template.back_h_m"))) < 1e-6);
        CHECK(std::abs(v("prior.height.mean_m") - 0.80) < 1e-9);
        CHECK(v("prior.height.band_top_m") > v("prior.height.mean_m") and v("prior.height.std_m") > 0.0);
    }
    std::printf(bad ? "countable_manifest_drift_test FAILED (%d)\n" : "countable_manifest_drift_test OK\n", bad);
    return bad ? 1 : 0;
}
