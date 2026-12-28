// config_load_test — K1: every countable class's config loads through the agent's OWN loader (rc::load_countable_config, the
// real ConfigLoader.cpp, from the class folder as the agent's cwd, under es_ES — CLAUDE.md), and the class facts arrive:
//   refrigerator (etc/countable.toml): floor-anchored (vertical_extent_m ≤ 0), its own fitted envelope, eps_px 0.066,
//                 permanence + stand-off from its manifest;
//   hood (etc/countable.toml): HANGS — vertical_extent_m = the manifest's extent_m 0.50, π_flush 0.98 (HB1), its own depth std;
//   bed / nightstand / toilet (etc/config.toml): still floor-anchored (unchanged by K1).
// A refused start (CountableConfigError: an inherited manifest block, a malformed [prior.*]) fails the test.
// Run: LANG=es_ES.UTF-8 ./config_load_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <locale>
#include <iterator>
#include <fstream>
#include <string>
#include <optional>
#include <string_view>

#include "countable_own_height.h"
#include "countable_config.h"
#include "countable_config_error.h"   // rc::CountableConfigError (OF1: the refusals are this type)
#include <genericworker.h>   // the test stub: the real ConfigLoader (manifest_stub/)

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

static std::optional<rc::CountableConfig> load(const std::string& cls, const std::string& rel)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / (cls + "_concept"));
    ConfigLoader cl;
    cl.load(rel);
    try { return rc::load_countable_config(cl); }
    catch (const std::exception& e) { std::printf("%s: REFUSED: %s\n", cls.c_str(), e.what()); return std::nullopt; }
}

int main()
{
    std::setlocale(LC_ALL, "");
    for (const char* cls : {"bed", "nightstand", "toilet"})
    {
        const auto c = load(cls, "etc/config.toml");
        CHECK(c.has_value());
        // PR1c: the toilet carries its own depth std (0.0125, manufacturer sheets); bed and nightstand do not
        if (c) CHECK(c->concept_class == cls and c->vertical_extent_m <= 0.0f and (cls == std::string("toilet") ? near(c->ai2_prior_depth_std, 0.0453f) : c->ai2_prior_depth_std <= 0.0f));
        // K2b: every other class keeps the pre-K2b channels (the defaults)
        if (c) CHECK(c->look_attrs == "table" and not c->appearance_enabled and not c->thumbnails_enabled
                     and c->approach_enabled and c->epistemic_offer_enabled and not c->changed_object_enabled and c->mesh_path.empty());
    }
    if (const auto c = load("refrigerator", "etc/countable.toml"); c)
    {
        CHECK(c->concept_class == "refrigerator" and c->agent_name == "refrigerator_concept");
        CHECK(c->vertical_extent_m <= 0.0f);
        CHECK(near(c->ai2_prior_footprint_m, 0.60f) and near(c->ai2_prior_height_m, 1.90f));
        CHECK(near(c->detect_min_fill, 0.0f) and near(c->detect_max_fill, 1.32f) and near(c->detect_soft, 0.26f));
        CHECK(near(c->mask_pixel_error_rate, 0.066f));
        CHECK(near(c->move_rate_per_day, 0.00021f) and near(c->wall_standoff_m, 0.05f) and near(c->wall_standoff_std_m, 0.02f));
        CHECK(near(c->ai2_wall_flush_prior, 0.0f) and c->front_detect_enabled);
        std::printf("refrigerator: LOADED, floor-anchored, H %.2f, stand-off %.3f ± %.3f\n", c->ai2_prior_height_m,
                    c->wall_standoff_m, c->wall_standoff_std_m);
    }
    else CHECK(false);
    if (const auto c = load("hood", "etc/countable.toml"); c)
    {
        CHECK(c->concept_class == "hood" and c->agent_name == "hood_concept");
        CHECK(near(c->vertical_extent_m, 0.50f));
        CHECK(c->birth_span().extent_var == 0.0f and not rc::countable::learns_own_height(c->birth_span()));   // 12-28: its own height stays the class constant
        CHECK(near(c->ai2_prior_footprint_m, 0.90f) and near(c->ai2_prior_footprint_std, 0.30f));
        CHECK(near(c->ai2_prior_depth_m, 0.50f) and near(c->ai2_prior_depth_std, 0.15f) and near(c->ai2_prior_height_m, 2.05f));
        CHECK(near(c->ai2_wall_flush_prior, 0.98f) and not c->front_detect_enabled);
        CHECK(near(c->existence_detection_prob, 0.55f));
        CHECK(near(c->move_rate_per_day, 0.000196f) and near(c->wall_standoff_m, 0.0f) and near(c->wall_standoff_std_m, 0.01f));
        std::printf("hood: LOADED, hangs [%.2f, %.2f]\n", c->ai2_prior_height_m - c->vertical_extent_m, c->ai2_prior_height_m);
    }
    else CHECK(false);
    // K2b: the chair, floor-anchored, the parts ARE its solid (seat, backrest, four legs) on one proportion, the seat top
    if (const auto c = load("chair", "etc/countable.toml"); c)
    {
        CHECK(c->concept_class == "chair" and c->agent_name == "chair_concept");
        CHECK(c->vertical_extent_m <= 0.0f);
        CHECK(c->solid_parts and c->shape_parts.size() == 6 and c->shape_proportions.size() == 1);
        if (c->shape_proportions.size() == 1)
            CHECK(c->shape_proportions[0].name == "seat_top" and near(c->shape_proportions[0].lo, 0.500f) and near(c->shape_proportions[0].hi, 0.676f));
        // θ.w, θ.h are the OVERALL width and depth (PR1c round 1): four sheets, order unknown, pooled for both, Student-t predictive
        CHECK(near(c->ai2_prior_footprint_m, 0.483f) and near(c->ai2_prior_footprint_std, 0.0926f));
        CHECK(near(c->ai2_prior_depth_m, 0.483f) and near(c->ai2_prior_depth_std, 0.0926f));
        CHECK(near(c->tracker_birth_width_m, 0.483f) and near(c->tracker_birth_depth_m, 0.483f));
        CHECK(near(c->ai2_prior_height_m, 0.80f) and near(c->ai2_prior_height_std, 0.070f));
        CHECK(near(c->ai2_wall_flush_prior, 0.5f) and c->ai2_room_axis_std_deg <= 0.0f and not c->front_detect_enabled);
        CHECK(near(c->move_rate_per_day, 3.0f) and near(c->wall_standoff_m, 0.05f) and near(c->wall_standoff_std_m, 0.05f));
        CHECK(near(c->layer_spread_m[3], 0.029f) and near(c->layer_spread_m[4], 0.056f) and c->layer_spread_m[2] == 0.0f);
        // the consumers' channels the legacy chair published, all on (K2b spike)
        CHECK(c->look_attrs == "chair" and c->appearance_enabled and c->thumbnails_enabled);
        CHECK(c->approach_enabled and c->epistemic_offer_enabled and c->changed_object_enabled);
        CHECK(c->mesh_path == "chair_concept/meshes/chair_back_plus_y.obj");
        CHECK(near(c->link_pi_move, 0.10f) and near(c->link_pi_gone, 0.10f) and near(c->link_lambda_new, 0.10f) and near(c->ghost_evidence_gain, 0.15f));
        CHECK(near(c->recall_pi_move, 0.5f) and near(c->tracker_birth_min_sep_m, 0.70f));
        CHECK(c->birth_model == "base" and c->tracker_birth_frames == 8);   // PMB1 A/B: base by default
        std::printf("chair: LOADED, floor-anchored, %zu parts on '%s', H %.3f\n", c->shape_parts.size(),
                    c->shape_proportions.empty() ? "-" : c->shape_proportions[0].name.c_str(), c->ai2_prior_height_m);
    }
    else CHECK(false);
    // K2c: the table, floor-anchored, symmetry c2v (every term invariant). TB1: the top + the base support region on the top_under
    // proportion, and the size prior as a type × swap mixture whose moments the Gaussian keys must equal
    if (const auto c = load("table", "etc/countable.toml"); c)
    {
        CHECK(c->concept_class == "table" and c->agent_name == "table_concept");
        CHECK(c->vertical_extent_m <= 0.0f);
        CHECK(c->solid_parts and c->shape_parts.size() == 2 and c->shape_proportions.size() == 1 and c->shape_symmetric);
        CHECK(c->shape_parts.size() == 2 and not c->shape_parts[0].region and c->shape_parts[1].region);
        CHECK(c->size_mixture.size() == 8 and near(c->ai2_depth_unobs_precision, 0.0f));   // 4 types × the w ↔ h swap; depth unpinned
        if (c->shape_proportions.size() == 1)
            CHECK(c->shape_proportions[0].name == "top_under" and near(c->shape_proportions[0].lo, 0.883f) and near(c->shape_proportions[0].hi, 0.975f));
        // θ.w, θ.h, H: the mixture's moments, DERIVED by the loader (round 1, Q5: the config no longer carries them); weights from
        // household ownership shares per type (round 1, Q2) — tools/tb1_table_size_mixture.py prints the same numbers
        // (the script's 6-decimal moments; the manifest rows are rounded to 4 decimals, so 1e-4 — a rounding tolerance)
        const auto near4 = [](float a, float b) { return std::fabs(a - b) < 1e-4f; };
        CHECK(near4(c->ai2_prior_footprint_m, 0.967115f) and near4(c->ai2_prior_footprint_std, 0.395574f));
        CHECK(near4(c->ai2_prior_depth_m, 0.967115f) and near4(c->ai2_prior_depth_std, 0.395574f));
        CHECK(near4(c->ai2_prior_height_m, 0.587299f) and near4(c->ai2_prior_height_std, 0.187216f));
        double w_coffee = 0.0; for (const auto& m : c->size_mixture) if (std::fabs(m.mean[0] - 0.3834) < 1e-6) w_coffee += m.weight;
        CHECK(std::abs(w_coffee - 0.925 / 2.125) < 1e-5);   // coffee's ownership share, both swap images
        CHECK(c->camera_visibility);                          // round 1, C1: the camera's free space
        CHECK(near(c->tracker_birth_width_m, 1.448f) and near(c->tracker_birth_depth_m, 1.448f) and near(c->tracker_birth_height_m, 0.762f));
        CHECK(near(c->ai2_wall_flush_prior, 0.0f) and c->ai2_room_axis_std_deg <= 0.0f and not c->front_detect_enabled);
        CHECK(near(c->move_rate_per_day, 0.14f) and c->wall_standoff_std_m <= 0.0f);
        CHECK(near(c->layer_spread_m[3], 0.10f) and near(c->layer_spread_m[4], 0.10f) and c->layer_spread_m[0] == 0.0f and c->layer_spread_m[5] == 0.0f);
        CHECK(near(c->mask_pixel_error_rate, 0.118f));
        // the consumers' channels the legacy table published (K2c spike); front-reading channels off (symmetry)
        CHECK(c->look_attrs == "table" and c->appearance_enabled and not c->thumbnails_enabled);
        CHECK(c->approach_enabled and c->epistemic_offer_enabled and not c->changed_object_enabled and c->mesh_path.empty());
        CHECK(rc::approach_sides(*c) == rc::pragmatic::ApproachSides::Frontless);
        CHECK(near(c->approach_value, 0.3f) and near(c->approach_arrival_m, 0.25f) and near(c->approach_sigma_k, 2.0f));   // the keys, with their defaults   // c2v: no front, so the box faces
        CHECK(near(c->recall_pi_move, 0.5f) and near(c->tracker_birth_min_sep_m, 0.60f));
        CHECK(rc::symmetric_config_violation(*c).empty());
        std::printf("table: LOADED, floor-anchored, %zu parts on '%s', symmetric, H %.3f\n", c->shape_parts.size(),
                    c->shape_proportions.empty() ? "-" : c->shape_proportions[0].name.c_str(), c->ai2_prior_height_m);
        // each non-invariant term is refused, by name (the check the loader runs on a c2v class)
        auto v = *c; v.ai2_prior_depth_m = 0.9f;       CHECK(rc::symmetric_config_violation(v).contains("AI2PriorDepthM"));
        v = *c; v.ai2_prior_depth_std = 0.3f;          CHECK(rc::symmetric_config_violation(v).contains("AI2PriorDepthStd"));
        v = *c; v.ai2_prior_depth_m = -1.0f; v.ai2_prior_depth_std = -1.0f; CHECK(rc::symmetric_config_violation(v).empty());
        v = *c; v.ai2_wall_flush_prior = 0.5f;         CHECK(rc::symmetric_config_violation(v).contains("WallFlushPrior"));
        v = *c; v.front_detect_enabled = true;         CHECK(rc::symmetric_config_violation(v).contains("FrontDetectEnabled"));
        v = *c; v.approach_enabled = true;             CHECK(rc::symmetric_config_violation(v).empty());   // AP1: the box-face approach is invariant under c2v
        v = *c; v.thumbnails_enabled = true;           CHECK(rc::symmetric_config_violation(v).contains("ThumbnailsEnabled"));
        // fix round 1 (I1): the back face's wall terms and the class box-fit errors
        CHECK(c->ai2_wall_precision == 0.0f and c->ai2_wall_no_cross_precision == 0.0f);
        v = *c; v.ai2_wall_precision = 400.0f;          CHECK(rc::symmetric_config_violation(v).contains("AI2WallPrecision"));
        v = *c; v.ai2_wall_no_cross_precision = 2000.0f; CHECK(rc::symmetric_config_violation(v).contains("WallNoCrossPrecision"));
        v = *c; v.wall_standoff_std_m = 0.05f;          CHECK(rc::symmetric_config_violation(v).contains("standoff_std_m"));
        v = *c; v.class_fit_w_m = 0.04f;                CHECK(rc::symmetric_config_violation(v).contains("fit_error_w_m"));
        v = *c; v.class_fit_w_m = 0.04f; v.class_fit_h_m = 0.04f; CHECK(rc::symmetric_config_violation(v).empty());
    }
    else CHECK(false);
    for (const char* cls : {"bed", "nightstand", "toilet"})   // the other classes stay asymmetric
        if (const auto c = load(cls, "etc/config.toml"); c) CHECK(not c->shape_symmetric);
    if (const auto c = load("chair", "etc/countable.toml"); c) CHECK(not c->shape_symmetric);
    // NI1 (task-3 review, R4): Model.NonInterpenetration is REQUIRED — every class states it. A config without it (the nightstand's
    // own, the key taken out) is refused naming the key, never read as a silent default.
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "nightstand_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("\nNonInterpenetration = ");
        CHECK(at != std::string::npos);
        if (at != std::string::npos) text.erase(at + 1, text.find('\n', at + 1) - at);   // the whole line, its comment included
        const auto tmp = std::filesystem::temp_directory_path() / "ni1_missing_key_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const rc::CountableConfigError& e) { why = e.what(); }
        std::printf("missing NonInterpenetration: %s\n", why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find("NonInterpenetration") != std::string::npos);
        std::filesystem::remove(tmp);
    }
    // WD3 (owner 2026-12-04, "Remove it"): a config that still sets the retired wall-parallel key is REFUSED, naming the key — not
    // read as if the term still acted. The nightstand's own config with the key put back into [Model].
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "nightstand_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[Model]\n");
        CHECK(at != std::string::npos);
        text.insert(at + 8, "AI2WallParallelPrecision = 200.0\n");
        const auto tmp = std::filesystem::temp_directory_path() / "wd3_retired_key_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const std::exception& e) { why = e.what(); }
        std::printf("retired key: %s\n", why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find("AI2WallParallelPrecision") != std::string::npos and why.find("retired") != std::string::npos);
        std::filesystem::remove(tmp);
        // and the shipped configs no longer set it (each loaded above without a refusal)
    }
    // BB2 (2026-12-06): the binary moving-frame gate's switch is refused the same way (the bed's own config, the key put back).
    // Round 3 (the split) restored the gate's AI2Still* / AI2MovingUpdateCenterRadius keys (live again, the update gate); its
    // switch is Model.BB2ContinuousUpdate. Round 4: MotionCm* / AI2AngLeverM are live again too (the default path is BASE's).
    for (const char* key : {"AI2MotionConfirmOnly = true"})
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "bed_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[Model]\n");
        CHECK(at != std::string::npos);
        text.insert(at + 8, std::string(key) + "\n");
        const auto tmp = std::filesystem::temp_directory_path() / "bb2_retired_key_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const std::exception& e) { why = e.what(); }
        const std::string name(key, std::string_view(key).find(' '));
        std::printf("retired key %s: %s\n", name.c_str(), why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find(name) != std::string::npos and why.find("BB2") != std::string::npos);
        std::filesystem::remove(tmp);
    }
    // Concept.Label: the detector's word for the class. Absent = the class name; another class's name is refused (that agent owns those masks).
    for (const auto& [label, want] : std::vector<std::pair<std::string, std::string>>{{"", "bed"}, {"bed", "bed"}, {"bunk bed", "bunk bed"}, {"sofa", ""}})
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "bed_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[Concept]\n");
        CHECK(at != std::string::npos);
        if (not label.empty()) text.insert(at + 10, "Label = \"" + label + "\"\n");
        const auto tmp = std::filesystem::temp_directory_path() / "concept_label_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string got, why;
        try { got = rc::load_countable_config(cl).mask_label; }
        catch (const rc::CountableConfigError& e) { why = e.what(); }
        std::printf("Concept.Label '%s' -> '%s' %s\n", label.c_str(), got.c_str(), why.c_str());
        CHECK(got == want and (want.empty() == why.contains("Concept.Label")));
        std::filesystem::remove(tmp);
    }
    // XP1 (owner 2026-12-09): the obj_exist_prob switch is retired — every class states P(exists), always. A config that still sets
    // it, either value, is refused naming the key (a `false` must not read as "this class states nothing"). The bed's own config.
    for (const char* key : {"PublishExistProb = false", "PublishExistProb = true"})
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "bed_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[Concept]\n");
        CHECK(at != std::string::npos);
        text.insert(at + 10, std::string(key) + "\n");
        const auto tmp = std::filesystem::temp_directory_path() / "xp1_retired_key_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const std::exception& e) { why = e.what(); }
        std::printf("retired key %s: %s\n", key, why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find("Concept.PublishExistProb") != std::string::npos and why.find("XP1") != std::string::npos);
        std::filesystem::remove(tmp);
    }
    // EG1 (2026-12-09): the verification floor is retired — a look's existence value is I(E;Y) from P(exists) and the face's
    // P(detect). A config that still sets its gain, its pixel-count trigger or that trigger's smoothing is refused naming the key.
    for (const char* key : {"ExistenceVerifyGain = 5.0", "ExistenceVerifySurprise = 20.0", "VerifySurpriseSmooth = 0.1"})
    {
        std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "bed_concept");
        std::ifstream in("etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[Model]\n");
        CHECK(at != std::string::npos);
        text.insert(at + 8, std::string(key) + "\n");
        const auto tmp = std::filesystem::temp_directory_path() / "eg1_retired_key_config.toml";
        { std::ofstream out(tmp); out.imbue(std::locale::classic()); out << text; }
        ConfigLoader cl;
        cl.load(tmp.string());
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const std::exception& e) { why = e.what(); }
        const std::string name = "Model." + std::string(key, std::string_view(key).find(' '));
        std::printf("retired key %s: %s\n", name.c_str(), why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find(name) != std::string::npos and why.find("EG1") != std::string::npos);
        std::filesystem::remove(tmp);
    }
    // WD3 fix round 3 (re-review 1, M6): a class MANIFEST that still declares [prior.attachment] parallel_precision is refused too,
    // naming the key. A temp tree <tmp>/nightstand_concept (cwd) + <tmp>/common/concept_manifest/nightstand.concept.toml = the shipped
    // manifest with the key put back into [prior.attachment]; the nightstand's own config (it names the class). The shipped manifest
    // loads (above) without a refusal.
    {
        const auto root = std::filesystem::temp_directory_path() / "wd3_retired_manifest_key";
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root / "nightstand_concept" / "etc");
        std::filesystem::create_directories(root / "common" / "concept_manifest");
        const auto repo = std::filesystem::path(REPO_DIR);
        std::ifstream in(repo / "common" / "concept_manifest" / "nightstand.concept.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("[prior.attachment]\n");
        CHECK(at != std::string::npos);
        text.insert(at + 19, "parallel_precision = 200.0\n");
        { std::ofstream out(root / "common" / "concept_manifest" / "nightstand.concept.toml"); out.imbue(std::locale::classic()); out << text; }
        std::filesystem::copy_file(repo / "nightstand_concept" / "etc" / "config.toml", root / "nightstand_concept" / "etc" / "config.toml");
        std::filesystem::current_path(root / "nightstand_concept");
        ConfigLoader cl;
        cl.load("etc/config.toml");
        std::string why;
        try { (void) rc::load_countable_config(cl); }
        catch (const std::exception& e) { why = e.what(); }
        std::printf("retired manifest key: %s\n", why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.find("parallel_precision") != std::string::npos and why.find("retired") != std::string::npos);
        std::filesystem::current_path(repo / "nightstand_concept");
        std::filesystem::remove_all(root);
    }
    // ── OF1 Task 5: the support block. Every shipped class loads with NO support block (floor-anchored or hanging: the path they
    // always ran) and no contact sigma; the synthetic of1_cup class (tests/fixtures/of1_cup, staged into a temp tree with the agent's
    // relative layout) loads with it set. A counter_top manifest is refused through the agent's own loader, naming rests_on.
    for (const char* cls : {"bed", "nightstand", "toilet"})
        if (const auto c = load(cls, "etc/config.toml"); c) CHECK(not c->support_block.has_value() and c->support_contact_sigma_m <= 0.0f);
    for (const char* cls : {"refrigerator", "hood", "chair", "table"})
        if (const auto c = load(cls, "etc/countable.toml"); c) CHECK(not c->support_block.has_value() and c->support_contact_sigma_m <= 0.0f);
    {
        const auto repo = std::filesystem::path(REPO_DIR);
        const auto fixture = repo / "countable_concept" / "tests" / "fixtures" / "of1_cup";
        const auto root = std::filesystem::temp_directory_path() / "of1_cup_staged";
        const auto stage = [&](const std::string& manifest_text, const std::string& config_text)
        {
            std::filesystem::remove_all(root);
            std::filesystem::create_directories(root / "of1_cup_concept" / "etc");
            std::filesystem::create_directories(root / "common" / "concept_manifest");
            for (const char* shared : {"mask_acf_by_time.csv", "lidar_acf_by_time.csv", "rgb_acf_by_time.csv"})
                std::filesystem::copy_file(repo / "common" / "concept_manifest" / shared, root / "common" / "concept_manifest" / shared);
            { std::ofstream o(root / "common" / "concept_manifest" / "of1_cup.concept.toml"); o.imbue(std::locale::classic()); o << manifest_text; }
            { std::ofstream o(root / "of1_cup_concept" / "etc" / "config.toml"); o.imbue(std::locale::classic()); o << config_text; }
            std::filesystem::current_path(root / "of1_cup_concept");
        };
        const auto slurp = [](const std::filesystem::path& p)
        { std::ifstream in(p); return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()); };
        const auto replace_all = [](std::string t, const std::string& a, const std::string& b)
        { for (auto at = t.find(a); at != std::string::npos; at = t.find(a, at + b.size())) t.replace(at, a.size(), b); return t; };
        const auto try_load = [&](std::string& why) -> std::optional<rc::CountableConfig>
        {
            ConfigLoader cl;
            cl.load("etc/config.toml");
            try { return rc::load_countable_config(cl); }
            catch (const rc::CountableConfigError& e) { why = e.what(); }
            catch (const std::exception& e) { why = std::string("NOT a CountableConfigError: ") + e.what(); }
            return std::nullopt;
        };
        const std::string man = slurp(fixture / "of1_cup.concept.toml"), cfg = slurp(fixture / "etc" / "config.toml");

        stage(man, cfg);
        std::string why;
        const auto c = try_load(why);
        if (not c) std::printf("of1_cup: REFUSED: %s\n", why.c_str());
        CHECK(c.has_value());
        if (c)
        {
            CHECK(c->concept_class == "of1_cup" and c->support_block.has_value());
            CHECK(c->support_contact_sigma_m == 0.005f);
            if (c->support_block)
                CHECK(c->support_block->unmodelled_mean_m == 0.80f and c->support_block->floor_prior == 0.05f
                      and c->support_block->own_height_mean_m == 0.10f and c->support_block->on.size() == 4);
            std::printf("of1_cup: LOADED, rests_on %zu support classes, contact sigma %.3f m\n",
                        c->support_block ? c->support_block->on.size() : 0, c->support_contact_sigma_m);
        }
        // counter_top: refused through the agent's loader as a CountableConfigError naming rests_on
        stage(replace_all(man, "\"rests_on\"", "\"counter_top\""), cfg);
        why.clear();
        CHECK(not try_load(why).has_value());
        std::printf("of1_cup as counter_top: %s\n", why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.contains("rests_on") and not why.starts_with("NOT a CountableConfigError"));
        // rests_on without Model.SupportContactSigmaM: refused, naming the key (the bottom face's contact σ has no default)
        stage(man, replace_all(cfg, "SupportContactSigmaM = 0.005", "# SupportContactSigmaM removed"));
        why.clear();
        CHECK(not try_load(why).has_value());
        std::printf("of1_cup without SupportContactSigmaM: %s\n", why.empty() ? "NOT refused" : why.c_str());
        CHECK(why.contains("SupportContactSigmaM") and not why.starts_with("NOT a CountableConfigError"));
        std::filesystem::current_path(repo / "nightstand_concept");
        std::filesystem::remove_all(root);
    }
    // Task 3 (spec one-question-same-object §4.1): Tracker.OneQuestion. On for six agents (toilet off after the live tour), through the file each one's countable
    // binary reads (bed, nightstand, toilet: etc/config.toml; chair, hood, refrigerator, table: etc/countable.toml); a key
    // that is absent means off.
    {
        for (const char* cls : {"bed", "nightstand"})
        { const auto c = load(cls, "etc/config.toml"); CHECK(c.has_value() and c->tracker_one_question); }
        { const auto c = load("toilet", "etc/config.toml"); CHECK(c.has_value() and not c->tracker_one_question); }   // off: live tourEU 12-26, its depth shrank
        for (const char* cls : {"chair", "hood", "refrigerator", "table"})
        { const auto c = load(cls, "etc/countable.toml"); CHECK(c.has_value() and c->tracker_one_question); }
        std::ifstream in(std::filesystem::path(REPO_DIR) / "bed_concept/etc/config.toml");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto at = text.find("OneQuestion");
        CHECK(at != std::string::npos);
        if (at != std::string::npos)
        {
            const auto eol = text.find('\n', at);
            text.replace(at, eol - at, "# OneQuestion removed");
            const auto tmp = std::filesystem::temp_directory_path() / "one_question_absent.toml";
            { std::ofstream o(tmp); o.imbue(std::locale::classic()); o << text; }
            const auto c = load("bed", tmp.string());
            CHECK(c.has_value() and not c->tracker_one_question);
            std::filesystem::remove(tmp);
        }
    }
    std::printf(bad ? "config_load_test FAILED (%d)\n" : "config_load_test OK\n", bad);
    return bad ? 1 : 0;
}
