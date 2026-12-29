// manifest_load_test — the class manifest is LOADED by the calls the agent makes, from the agent's working directory.
//
// Live finding (objects_step0, objects_live15birth): every bed / nightstand / toilet run printed "[manifest] ★★<class>
// MANIFEST NOT LOADED (../common/concept_manifest/<class>.concept.toml) — THE DECLARATIVE GEOMETRY IS INERT" and ran its
// span on the agent fallback. The textual readers on the same path (back panel, shape parts, class prior) loaded, so the
// path was right; the whole-file TOML load in load_geometry was what failed.
//
// For each countable class this test does what countable_config.cpp does at startup, in the same conditions:
//   - cwd = <repo>/<class>_concept (the agent runs from its own folder; the manifest path is relative to it);
//   - the path from countable_manifest_path(class);
//   - LANG=es_ES.UTF-8 with std::setlocale(LC_ALL, "") (Qt does this in the agent; CLAUDE.md: a harness without it answers
//     a different question);
//   - rc::manifest::load_geometry and rc::manifest::adopt_span (concept_manifest.h, built against the real ConfigLoader.cpp
//     like the agent), then rc::manifest::layer_spread and load_back_panel (the textual readers).
// It requires the geometry to load (valid, floor_anchored, the manifest's z_top_m) and adopt_span to take it from the
// manifest, not from the fallback. Run: LANG=es_ES.UTF-8 ./manifest_load_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <optional>
#include <string>
#include <vector>

#include "concept_manifest.h"
#include "countable_config.h"   // countable_manifest_path
#include "permanence.h"
#include "wall_standoff.h"
#include "shape_parts.h"
#include "class_prior.h"
#include "manifest_toml.h"   // rc::manifest::parse_manifest

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main()
{
    std::setlocale(LC_ALL, "");
    // K1: refrigerator (floor-anchored, nominal) and hood (HANGS: span [z_top − extent, z_top], nominal) are countable classes too.
    struct Cls { const char* name; float z_top; bool panel; rc::manifest::Support support; float extent; rc::manifest::From from; };
    using S = rc::manifest::Support; using F = rc::manifest::From;
    const Cls classes[] = {{"bed", 0.65f, true, S::floor_anchored, 0.65f, F::measured},
                           {"nightstand", 0.62f, false, S::floor_anchored, 0.62f, F::measured},
                           {"toilet", 0.782f, false, S::floor_anchored, 0.782f, F::nominal}   /* PR1c: tank lid 0.778, manufacturer sheets; no longer the Webots measurement */,
                           {"refrigerator", 1.90f, false, S::floor_anchored, 1.90f, F::nominal},
                           {"hood", 2.05f, false, S::hangs, 0.50f, F::nominal}};
    for (const auto& c : classes)
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (std::string(c.name) + "_concept"));
        const std::string path = rc::countable_manifest_path(c.name);
        const auto g = rc::manifest::load_geometry(path, c.name);
        CHECK(g.valid);
        CHECK(g.support == c.support);
        CHECK(std::abs(g.z_top_m - c.z_top) < 1e-6f);   // a locale-truncated read would give 0
        CHECK(std::abs(g.extent_m - c.extent) < 1e-6f);
        CHECK(g.from == c.from);
        CHECK(rc::manifest::provenance_ok(path, c.name));   // the agent refuses to start on an inherited block
        const auto span = rc::manifest::adopt_span(path, c.name, c.support, c.z_top, c.extent);
        CHECK(span.from_manifest);
        CHECK(std::abs(span.z0 - (c.z_top - c.extent)) < 1e-6f and std::abs(span.z1 - c.z_top) < 1e-6f);
        // The countable loader's other manifest readers (countable_config.cpp): they throw on a malformed block.
        bool threw = false;
        try
        {
            const auto pm = rc::manifest::permanence(path);
            CHECK(pm.has_value() and pm->move_rate_per_day > 0.0f);
            const auto so = rc::manifest::wall_standoff(path);
            CHECK(so.has_value() and so->std_m > 0.0f);
            (void) rc::manifest::load_shape_parts(path);
            (void) rc::manifest::load_class_prior(path);
        }
        catch (const std::exception& e) { threw = true; std::printf("%s: %s\n", c.name, e.what()); }
        CHECK(not threw);
        const auto ls = rc::manifest::layer_spread(path, 6);
        CHECK(ls.delta_m.size() == 6 and not ls.source.empty());
        CHECK(rc::manifest::load_back_panel(path).has_value() == c.panel);
        std::printf("%s: geometry %s, z_top %.3f, span from %s, layer spread %zu values\n", c.name,
                    g.valid ? "LOADED" : "NOT loaded", g.z_top_m, span.from_manifest ? "manifest" : "FALLBACK", ls.delta_m.size());
    }
    // WD3 (owner 2026-12-04, the wall-parallel yaw term removed): every countable class DECLARES its alignment spread relative to the
    // room — [prior.alignment] std_deg (0 = it declares none) with a source that cites or flags "uncited convention" — since the
    // room-axis prior is now the only yaw prior relative to the room. The chair and the table declare none (kind "none", std_deg 0).
    for (const char* c : {"bed", "nightstand", "toilet", "refrigerator", "hood", "chair", "table"})
    {
        const std::string path = std::string(REPO_DIR) + "/common/concept_manifest/" + c + ".concept.toml";
        const toml::table m = rc::manifest::parse_manifest(path);
        const auto sd = m.at_path("prior.alignment.std_deg").value<double>();
        const auto src = m.at_path("prior.alignment.source").value<std::string>();
        const auto kind = m.at_path("prior.alignment.kind").value<std::string>();
        std::printf("%s: alignment %s std_deg %s, source %s\n", c, kind ? kind->c_str() : "MISSING", sd ? std::to_string(*sd).c_str() : "MISSING",
                    src ? (src->contains("uncited convention") ? "flagged uncited" : "cited") : "MISSING");
        CHECK(sd.has_value() and *sd >= 0.0);
        CHECK(src.has_value() and not src->empty());
        CHECK(kind.has_value() and ((*kind == "none") == (sd.value_or(-1.0) == 0.0)));
    }
    // ── OF1 Task 5: support = "rests_on" + [model.rests_on]; counter_top retired ──────────────────────────────────────────────────
    // The synthetic of1_cup fixture, read under es_ES (setlocale above): a locale-truncated read would give 0 for 0.80, so the value
    // must come back EXACTLY 0.80f (Review Focus 4 — toml++ parses numbers itself, locale-free; this pins it).
    {
        const std::string cup = std::string(REPO_DIR) + "/countable_concept/tests/fixtures/of1_cup/of1_cup.concept.toml";
        std::optional<rc::manifest::SupportBlock> sb;
        try { sb = rc::manifest::load_support_block(cup); }
        catch (const std::exception& e) { std::printf("of1_cup: REFUSED: %s\n", e.what()); }
        CHECK(sb.has_value());
        if (sb)
        {
            CHECK(sb->unmodelled_mean_m == 0.80f);
            CHECK(sb->unmodelled_sd_m == 0.40f and sb->floor_prior == 0.05f and sb->unmodelled_prior == 0.15f);
            CHECK(sb->own_height_mean_m == 0.10f and sb->own_height_sd_m == 0.03f and sb->switch_hazard_per_s == 0.05f);
            CHECK(sb->room_area_prior_m2 == 20.0f);
            CHECK((sb->on == std::vector<std::string>{"table", "cabinet", "nightstand", "desk"}));
            CHECK(std::abs(sb->on_class_prior() - (1.0f - 0.05f - 0.15f) / 4.0f) < 1e-7f);
            std::printf("of1_cup: [model.rests_on] on %zu classes, floor %.2f, unmodelled %.2f at %.2f ± %.2f, own height %.2f ± %.2f\n",
                        sb->on.size(), sb->floor_prior, sb->unmodelled_prior, sb->unmodelled_mean_m, sb->unmodelled_sd_m,
                        sb->own_height_mean_m, sb->own_height_sd_m);
        }
        // rests_on has NO class-level span: the geometry is declared (support parsed) but carries no band
        const auto g = rc::manifest::load_geometry(cup, "of1_cup");
        CHECK(g.support == rc::manifest::Support::rests_on and not g.valid);
        float z0 = -1.0f, z1 = -1.0f; g.z_span(z0, z1);
        CHECK(z0 == 0.0f and z1 == 0.0f);
        CHECK(rc::manifest::provenance_ok(cup, "of1_cup"));
        // every shipped class declares no rests_on, so the block is absent (ignored)
        for (const char* c : {"bed", "nightstand", "toilet", "refrigerator", "hood", "chair", "table", "bottle", "cabinet"})
            CHECK(not rc::manifest::load_support_block(std::string(REPO_DIR) + "/common/concept_manifest/" + c + ".concept.toml").has_value());

        // variants of the fixture, written to a temp file (decimal POINTS, classic locale)
        std::ifstream in(cup);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto tmp = std::filesystem::temp_directory_path() / "of1_support_variant.concept.toml";
        const auto variant = [&](const std::string& t)
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << t; };
        const auto replace_all = [](std::string t, const std::string& a, const std::string& b)
        { for (auto at = t.find(a); at != std::string::npos; at = t.find(a, at + b.size())) t.replace(at, a.size(), b); return t; };
        const auto refusal = [&](auto&& f) { std::string why; try { f(); } catch (const std::exception& e) { why = e.what(); } return why; };

        // (a) counter_top is RETIRED: refused, and the message names its replacement
        variant(replace_all(text, "\"rests_on\"", "\"counter_top\""));
        const std::string w1 = refusal([&] { (void) rc::manifest::load_geometry(tmp.string(), "of1_cup"); });
        const std::string w2 = refusal([&] { (void) rc::manifest::load_support_block(tmp.string()); });
        std::printf("counter_top: %s\n", w1.empty() ? "NOT refused" : w1.c_str());
        CHECK(w1.contains("counter_top") and w1.contains("rests_on"));
        CHECK(w2.contains("counter_top") and w2.contains("rests_on"));
        // (a2) the spread of a hanging object's own height (12-28): read when stated, 0 (a class constant) when not
        {
            const std::string hood_path = std::string(REPO_DIR) + "/common/concept_manifest/hood.concept.toml";
            CHECK(rc::manifest::load_geometry(hood_path, "hood").extent_std_m == 0.0f);
            std::ifstream hin(hood_path);
            const std::string hood((std::istreambuf_iterator<char>(hin)), std::istreambuf_iterator<char>());
            variant(replace_all(hood, "[model.geometry]\n", "[model.geometry]\nextent_std_m = 0.15\n"));
            const auto h = rc::manifest::load_geometry(tmp.string(), "hood");
            CHECK(h.valid and h.support == rc::manifest::Support::hangs and h.extent_std_m == 0.15f);
        }
        // (b) rests_on WITHOUT [model.rests_on]: refused, naming the block
        {
            const auto b = text.find("\n[model.rests_on]\n"), e = text.find("\n[prior.footprint]\n");
            CHECK(b != std::string::npos and e != std::string::npos);
            variant(text.substr(0, b) + text.substr(e));
            const std::string w = refusal([&] { (void) rc::manifest::load_support_block(tmp.string()); });
            std::printf("rests_on without [model.rests_on]: %s\n", w.empty() ? "NOT refused" : w.c_str());
            CHECK(w.contains("model.rests_on") and w.contains("rests_on"));
        }
        // (c) every key is required: dropping any one is refused, naming it
        for (const char* key : {"on", "floor_prior", "unmodelled_prior", "unmodelled_mean_m", "unmodelled_sd_m", "own_height_mean_m",
                                "own_height_sd_m", "room_area_prior_m2", "switch_hazard_per_s"})
        {
            const auto at = text.find(std::string("\n") + key + " ");
            CHECK(at != std::string::npos);
            if (at == std::string::npos) continue;
            const auto eol = text.find('\n', at + 1);
            variant(text.substr(0, at) + text.substr(eol));
            const std::string w = refusal([&] { (void) rc::manifest::load_support_block(tmp.string()); });
            if (not w.contains(key)) std::printf("missing %s: %s\n", key, w.empty() ? "NOT refused" : w.c_str());
            CHECK(w.contains(key));
        }
        // (d) the block on a class that does NOT rest on anything is ignored (floor_anchored + a stray block = absent)
        variant(replace_all(text, "\"rests_on\"", "\"floor_anchored\""));
        CHECK(not rc::manifest::load_support_block(tmp.string()).has_value());
        std::filesystem::remove(tmp);
    }
    std::printf(bad ? "manifest_load_test FAILED (%d)\n" : "manifest_load_test OK\n", bad);
    return bad ? 1 : 0;
}
