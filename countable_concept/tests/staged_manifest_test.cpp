// staged_manifest_test <path-to-<class>.concept.toml> — a STAGED class manifest (tools/class_gen/assemble_manifest.py) is read by
// the same calls countable_config.cpp makes at startup, in its order: provenance_ok, the retired-key refusal (parallel_precision),
// load_back_panel, load_shape_parts, load_solid_is_parts, load_shape_proportions, load_shape_symmetry, permanence, wall_standoff,
// placement_p_against_wall, layer_spread, load_class_prior, then load_geometry / adopt_span. Run under std::setlocale(LC_ALL, "") like the agent (Qt does this; with LANG=es_ES.UTF-8 a
// locale-bound number reader would truncate every point decimal). Exits non-zero and prints the reason on the first failure.
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

#include "concept_manifest.h"
#include "permanence.h"
#include "wall_standoff.h"
#include "shape_parts.h"
#include "class_prior.h"
#include "manifest_toml.h"
#include "layer_spread.h"
#include "countable_config.h"   // rc::load_countable_config
#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
#include <genericworker.h>        // the test stub: the real ConfigLoader

static int fail(const std::string& why) { std::printf("staged_manifest_test FAILED: %s\n", why.c_str()); return 1; }

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    if (argc != 2) return fail("usage: staged_manifest_test <path-to-manifest>");
    const std::string path = argv[1];
    const std::string cls = std::filesystem::path(path).filename().string().substr(0, std::filesystem::path(path).filename().string().find('.'));
    try
    {
        const toml::table m = rc::manifest::parse_manifest(path);
        if (m.at_path("concept.name").value_or(std::string{}) != cls) return fail("[concept].name is not the file's class " + cls);
        if (not rc::manifest::provenance_ok(path, cls)) return fail("an inherited block");

        // countable_config.cpp:81 refuses a manifest that declares the retired key
        if (m.at_path("prior.attachment.parallel_precision")) return fail("declares the retired [prior.attachment] parallel_precision");
        bool opened = false;
        (void) rc::manifest::load_back_panel(path, &opened);
        if (not opened) return fail("load_back_panel could not open the manifest");
        (void) rc::manifest::load_shape_proportions(path);
        (void) rc::manifest::load_shape_symmetry(path);
        (void) rc::manifest::placement_p_against_wall(path);
        const auto ls = rc::manifest::layer_spread(path, 6);
        if (not ls.delta_m.empty() and ls.delta_m.size() != 6) return fail("layer_spread has the wrong length");

        const auto g = rc::manifest::load_geometry(path, cls);
        const bool rests = g.support == rc::manifest::Support::rests_on;   // 12-29: no span of the class; the base is what the object stands on
        if (rests)
        {
            const auto sb = rc::manifest::load_support_block(path);   // throws on a missing key
            if (not sb or not (sb->own_height_mean_m > 0.01f and sb->own_height_mean_m < 3.0f)) return fail("[model.rests_on]: no plausible own height in metres");
            if (not (sb->unmodelled_mean_m > 0.1f and sb->unmodelled_mean_m < 3.0f)) return fail("[model.rests_on]: no plausible unmodelled surface height");
        }
        else if (not g.valid) return fail("load_geometry: not valid");
        if (not rests and not (g.z_top_m > 0.2f and g.z_top_m < 3.0f))   // locale truncation would give 0; sanity span of a piece of furniture
            return fail("load_geometry: z_top_m " + std::to_string(g.z_top_m) + " is not a plausible height in metres (a truncated read gives 0)");
        const auto span = rc::manifest::adopt_span(path, cls, g.support, g.z_top_m, g.extent_m);
        if (not rests and not span.from_manifest) return fail("adopt_span did not take the span from the manifest");

        const auto pm = rc::manifest::permanence(path);
        if (not pm or not (pm->move_rate_per_day > 0.0f)) return fail("[prior.permanence] missing or zero rate");
        (void) rc::manifest::wall_standoff(path);   // optional; throws on a malformed block

        const auto parts = rc::manifest::load_shape_parts(path);
        if (parts.empty()) return fail("no [[shape.part]]");
        for (const auto& p : parts)
            if (not (p.w_f > 0.0f and p.h_f > 0.0f and p.z1_f > p.z0_f)) return fail("part " + p.name + ": non-positive size or z1 <= z0");
        if (not rc::manifest::load_solid_is_parts(path)) return fail("[shape].solid is not \"parts\"");

        const auto cp = rc::manifest::load_class_prior(path);
        if (not cp or not std::isfinite(cp->p_label_true) or not (cp->p_label_true > 0.0f and cp->p_label_true <= 1.0f))
            return fail("[prior.class] p_label_true missing or not in (0,1]");

        // The numbers the toilet's height prior must carry through a point-decimal read under es_ES.
        const auto hm = m.at_path("prior.height.mean_m").value<double>();
        const auto hs = m.at_path("prior.height.std_m").value<double>();
        // a resting class has no class top: its height prior is its OWN height, the one [model.rests_on] states
        const double top = rests ? double(rc::manifest::load_support_block(path)->own_height_mean_m) : double(g.z_top_m);
        if (not hm or not hs or not (*hs > 0.0) or std::abs(*hm - top) > 1e-6) return fail(rests ? "[prior.height] mean_m/std_m inconsistent with own_height_mean_m" : "[prior.height] mean_m/std_m inconsistent with z_top_m");
        // The blocks verify_countable_manifest / the size-prior drift check read: every number must be a finite positive value, which a
        // locale-truncated or comma read would not give.
        for (const char* k : {"prior.footprint.mean_m", "prior.footprint.std_m", "prior.footprint.depth_mean_m", "prior.footprint.depth_std_m",
                              "prior.height.band_top_m", "prior.depth_observability.precision", "prior.top.precision",
                              "prior.alignment.std_deg", "prior.identity.height_min_m", "prior.identity.height_soft_m",
                              "prior.identity.aspect_scale", "prior.explaining_away.weight"})
        {
            if (rests and std::string_view(k) == "prior.alignment.std_deg")   // what stands on something is not aligned with the room: said, not left out
            {
                if (m.at_path("prior.alignment.kind").value<std::string>() != "none") return fail("a resting class must say [prior.alignment] kind = \"none\"");
                continue;
            }
            const auto v = m.at_path(k).value<double>();
            if (not v or not std::isfinite(*v) or not (*v > 0.0)) return fail(std::string(k) + " is missing or not a positive number");
        }
        if (not (*m.at_path("prior.height.band_top_m").value<double>() > *hm)) return fail("band_top_m is not above the height mean");
        // The agent's own loader on the staged etc/config.toml (always-countable layout), from a sandbox that has the agent's relative
        // layout: <sandbox>/<cls>_concept (cwd, with etc/config.toml) and <sandbox>/common/concept_manifest/<cls>.concept.toml.
        const std::filesystem::path staged = std::filesystem::path(path).parent_path(), cfgfile = staged / "etc" / "config.toml";
        bool config_loaded = false;
        if (std::filesystem::exists(cfgfile))
        {
            namespace fs = std::filesystem;
            const fs::path box = staged / "sandbox", agent = box / (cls + "_concept");
            fs::remove_all(box);
            fs::create_directories(agent / "etc");
            fs::create_directories(box / "common" / "concept_manifest");
            fs::copy_file(path, box / "common" / "concept_manifest" / (cls + ".concept.toml"));
            // class-independent shared files the loader reads from ../common/concept_manifest (the measured detector tables)
            for (const auto& e : fs::directory_iterator(fs::path(REPO_DIR) / "common" / "concept_manifest"))
                if (e.path().extension() == ".csv") fs::copy_file(e.path(), box / "common" / "concept_manifest" / e.path().filename());
            fs::copy_file(cfgfile, agent / "etc" / "config.toml");
            fs::current_path(agent);
            ConfigLoader cl;
            cl.load("etc/config.toml");
            const rc::CountableConfig c = rc::load_countable_config(cl);   // throws CountableConfigError on a refused start
            if (c.concept_class != cls or c.agent_name != cls + "_concept") return fail("load_countable_config: class/agent name mismatch");
            if (std::abs(c.ai2_prior_height_m - static_cast<float>(*hm)) > 1e-5f) return fail("load_countable_config: height prior is not the manifest's");
            config_loaded = true;
        }
        std::printf("config.toml via rc::load_countable_config: %s\n", config_loaded ? "LOADED" : "not present (manifest-only run)");
        std::printf("%s: geometry LOADED z_top %.4f, %zu parts, permanence %.5f/day, p_label_true %.2f\nstaged_manifest_test OK\n",
                    cls.c_str(), g.z_top_m, parts.size(), pm->move_rate_per_day, cp->p_label_true);
    }
    catch (const std::exception& e) { return fail(e.what()); }
    return 0;
}
