// of1_wiring_test — OF1 Task 8: the agent-side sites of a RESTING body with a non-zero base b > 0 (plan 2026-12-09-on-furniture-support.md,
// Task 6 review (d) / Task 7 concern 7), and the agent's wiring of the support mixture into the tracker and the replay stream.
// Synthetic scene (truth ≠ prior): a table whose published top is 0.74 ± 0.03, 1.8 × 0.8 m, and a cup whose cloud spans [0.77, 0.855]
// (the table's TRUE top 0.77, own height 0.085) against the class's own-height prior 0.10 ± 0.03.
//   (1) the LiDAR select box stands on the base: [b − margin, b + birth top + margin]; b = 0 resting is the floor box bit for bit;
//   (2) the published mesh / RT origin: z ∈ [b, H] (origin z0 = b, height_m = H − b); b = 0 resting is the floor mesh bit for bit;
//   (3) the tracker's birth weighting of a resting class: with support candidates the per-frame plausibility is the marginalised one
//       (candidate_plausibility over the readout at the detection) — evidence FOR the class with the table present, against it on the
//       floor alone — and with none the class's single-span form exactly (the ratio of the two birth evidences is theirs);
//   (4) its claims test is the expectation over the support responsibilities with the support's own claim excluded under "rests on
//       it": a cup on the table is not claimed by the table (it is ON it), a floor-only reading of the same cup is;
//   (5) the tape carries the candidates (named-record round trip: every field, the Kind enum included);
//   (6) the replay stream carries the staged base (SpanEv): written once per change, re-applied by play().
// The silhouette (compute_silhouette_existence) needs a camera on a live graph and is NOT covered here (STATED).
// Run: LANG=es_ES.UTF-8 ./of1_wiring_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <unistd.h>
#include "countable_lidar_range_channel.h"
#include "countable_scene_graph.h"
#include "countable_tracker_core.h"
#include "countable_tracker_tape.h"
#include "countable_replay.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace sup = rc::countable::support;
using rc::countable::VerticalSpan;

namespace
{
constexpr float kPubTop = 0.74f, kPubSd = 0.03f, kTrueTop = 0.77f, kCupOwn = 0.085f;
const Eigen::Vector2f kTableC{1.0f, 2.0f};
constexpr std::uint64_t kTableId = 4242;

rc::manifest::SupportBlock block()
{
    rc::manifest::SupportBlock sb;   // the of1_cup fixture's numbers (synthetic, not a real class)
    sb.on = {"table", "cabinet", "nightstand", "desk"};
    sb.floor_prior = 0.05f; sb.unmodelled_prior = 0.15f;
    sb.unmodelled_mean_m = 0.80f; sb.unmodelled_sd_m = 0.40f;
    sb.own_height_mean_m = 0.10f; sb.own_height_sd_m = 0.03f;
    sb.room_area_prior_m2 = 25.0f;
    return sb;
}

std::vector<sup::Candidate> candidates(const rc::manifest::SupportBlock& sb)
{
    sup::Candidate t{sup::Kind::node, kTableId, kPubTop, kPubSd * kPubSd, kTableC, 0.2f, Eigen::Vector2f{0.9f, 0.4f}, false,
                     sup::node_prior(sb, 1)};
    t.xy_cov = 1e-4f * Eigen::Matrix2f::Identity();
    return {sup::floor_candidate(sb), sup::unmodelled_candidate(sb), t};
}

// The cup's cloud: its four sides and top on a 5 mm grid, ±2 mm noise, base at the table's TRUE top.
std::vector<Eigen::Vector3f> cup_cloud(const Eigen::Vector2f& c)
{
    std::mt19937 rng(7);
    std::normal_distribution<float> n(0.0f, 0.002f);
    std::vector<Eigen::Vector3f> pts;
    const float w = 0.07f, d = 0.09f, z0 = kTrueTop, z1 = kTrueTop + kCupOwn;
    for (float z = z0; z <= z1; z += 0.005f)
        for (float u = -0.5f; u <= 0.5f; u += 0.1f)
        {
            pts.push_back({c.x() + u * w + n(rng), c.y() - 0.5f * d + n(rng), z + n(rng)});
            pts.push_back({c.x() + 0.5f * w + n(rng), c.y() + u * d + n(rng), z + n(rng)});
        }
    for (float u = -0.5f; u <= 0.5f; u += 0.1f)
        for (float v = -0.5f; v <= 0.5f; v += 0.1f) pts.push_back({c.x() + u * w + n(rng), c.y() + v * d + n(rng), z1 + n(rng)});
    return pts;
}

rc::CountableBeliefParams cup_params(const rc::manifest::SupportBlock& sb)
{
    rc::CountableBeliefParams p;
    p.prior_height_m = sb.own_height_mean_m; p.prior_height_std = sb.own_height_sd_m;
    p.prior_footprint_m = 0.08f; p.prior_footprint_std = 0.02f;
    p.class_p_label_true = 0.8f;
    p.set_span({-1.0f, true, 0.0f, 0.0f});   // the class's birth span: rests_on, base not yet staged
    p.support_contact_sigma_m = 0.005f;
    return p;
}
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");
    const auto sb = block();
    const auto cands = candidates(sb);

    // ── (1) the LiDAR select box
    {
        rc::CountableConfig cfg;
        const rc::CountableLidarRangeChannel ch(cfg);
        const auto fl = ch.select_box(VerticalSpan{});
        const auto r0 = ch.select_box(VerticalSpan{-1.0f, true, 0.0f, 0.0f});
        const auto rb = ch.select_box(VerticalSpan{-1.0f, true, kPubTop, kPubSd * kPubSd});
        const float top = cfg.lidar_select_top_m > 0.0f ? cfg.lidar_select_top_m : cfg.tracker_birth_height_m;
        std::printf("(1) select box floor [%.3f, %.3f]  resting b=0.74 [%.3f, %.3f]\n", fl.z_lo, fl.z_hi, rb.z_lo, rb.z_hi);
        CHECK(std::memcmp(&fl, &r0, sizeof fl) == 0);                                    // b = 0 resting is the floor box
        CHECK(std::abs(rb.z_lo - (kPubTop - cfg.lidar_select_margin_m)) < 1e-6f);
        CHECK(std::abs(rb.z_hi - (kPubTop + top + cfg.lidar_select_margin_m)) < 1e-6f);
        CHECK(rb.rxy == fl.rxy);                                                          // the footprint radius does not move
    }
    // ── (2) the published mesh and RT origin
    {
        rc::CountableState s;
        s.cx = kTableC.x(); s.cy = kTableC.y(); s.yaw = 0.3f; s.w = 0.07f; s.h = 0.09f; s.countable_height = kTrueTop + kCupOwn;
        const VerticalSpan rest{-1.0f, true, kPubTop, kPubSd * kPubSd};
        const auto m = rc::CountableSceneGraph::make_countable_mesh(s, rest);
        float zmin = 1e9f, zmax = -1e9f;
        for (std::size_t i = 2; i < m.size(); i += 3) { zmin = std::min(zmin, m[i]); zmax = std::max(zmax, m[i]); }
        std::printf("(2) mesh z [%.4f, %.4f]  origin z0 %.3f  height_m %.4f\n", zmin, zmax, rest.z0(s.countable_height), rest.height(s.countable_height));
        CHECK(std::abs(zmin - kPubTop) < 1e-5f and std::abs(zmax - s.countable_height) < 1e-5f);
        CHECK(rest.z0(s.countable_height) == kPubTop);                                    // the RT origin z the publisher writes
        CHECK(std::abs(rest.height(s.countable_height) - (s.countable_height - kPubTop)) < 1e-7f);   // height_m = H − b̄
        CHECK(rc::CountableSceneGraph::make_countable_mesh(s, VerticalSpan{-1.0f, true, 0.0f, 0.0f})
              == rc::CountableSceneGraph::make_countable_mesh(s, VerticalSpan{}));        // b = 0 resting is the floor mesh
    }
    // ── (3)–(4) the tracker's birth weighting
    {
        namespace trk = rc::countable::trk;
        trk::CoreParams p;
        p.concept_class = "of1_cup";
        p.filter_enabled = true; p.filter_log = false; p.self_body = false; p.pmb = false;
        p.plaus = cup_params(sb);
        p.birth_width_m = 0.10f; p.birth_depth_m = 0.10f; p.band_z0 = 0.0f; p.band_z1 = 0.10f;   // the cup's birth box
        const Eigen::Vector2f at = kTableC + Eigen::Vector2f{0.1f, -0.05f};
        trk::SliceIn sl;
        sl.index = 0; sl.label = "of1_cup"; sl.confidence = 0.9f; sl.range = 1.5f;
        sl.support_ok = true; sl.may_fit = true; sl.frame_weight = 1.0f;
        sl.points = cup_cloud(at);
        sl.centroid = Eigen::Vector3f(at.x(), at.y(), kTrueTop + 0.5f * kCupOwn);
        trk::CycleIn plain;
        plain.pkt_valid = true; plain.new_observation = true; plain.stamp_ms = 1000;
        plain.slices = {sl};
        trk::CycleIn rest = plain;
        rest.support_cands = cands;
        rest.room_area_m2 = 20.0;
        const auto d0 = trk::build_detections(plain, p, true);
        const auto d1 = trk::build_detections(rest, p, true);
        CHECK(d0.size() == 1 and d1.size() == 1);
        sup::State r;
        const auto b = trk::resting_base(r, rest, p, at);
        const float pc = rc::CountableBelief::candidate_plausibility(sl.points, p.plaus);
        const float pm = rc::CountableBelief::candidate_plausibility(sl.points, p.plaus, cands, r);
        std::printf("(3) birth plausibility: class single span %.4f, marginalised %.4f (expected base %.3f); birth_ev %.4f vs %.4f\n",
                    pc, pm, b.mean, d0[0].birth_evidence, d1[0].birth_evidence);
        // The marginalised form scores the cloud's TOP: with the table among the surfaces it is evidence FOR the class (above the
        // bare label prior π_cls), while the same cloud weighed on the floor alone is not (only the outlier fraction explains a top
        // at 0.855 for a 0.10 m object). The single-span form scores the cloud's z-EXTENT instead, which an isolated cup also passes.
        const std::vector<sup::Candidate> floor_only{sup::floor_candidate(sb)};
        sup::State rf;
        trk::CycleIn fo = rest; fo.support_cands = floor_only;
        trk::resting_base(rf, fo, p, at);
        const float pf = rc::CountableBelief::candidate_plausibility(sl.points, p.plaus, floor_only, rf);
        std::printf("    floor-only marginalised %.4f, label prior %.2f\n", pf, p.plaus.class_p_label_true);
        CHECK(pm > p.plaus.class_p_label_true and pf < p.plaus.class_p_label_true);
        CHECK(std::abs(d1[0].birth_evidence / d0[0].birth_evidence - pm / pc) < 1e-5f);  // the only factor that changed
        // (4) the table claims [0, 0.74] over its footprint
        rc::exclusion::Claim tc;
        tc.node = "table_1"; tc.id = kTableId; tc.fp = {kTableC.x(), kTableC.y(), 1.8f, 0.8f, 0.2f}; tc.z0 = 0.0f; tc.z1 = kPubTop;
        plain.claims = {tc}; rest.claims = {tc};
        const auto c0 = trk::build_detections(plain, p, true);
        const auto c1 = trk::build_detections(rest, p, true);
        const float u0 = c0[0].birth_evidence / d0[0].birth_evidence, u1 = c1[0].birth_evidence / d1[0].birth_evidence;
        std::printf("(4) unclaimed by the table: floor band %.4f, over the support responsibilities %.4f (r_table %.4f)\n", u0, u1,
                    [&] { for (const auto& [k, v] : r.r) if (k == kTableId) return v; return -1.0f; }());
        CHECK(u0 < 0.5f);          // a floor-band reading: the cup "is inside" the table
        CHECK(u1 > 0.9f);          // resting on it, it is not
        // (5) the tape round trip of the candidates
        rc::replay::detail::Out o;
        rc::replay::detail::enc(o, rest);
        trk::CycleIn back;
        rc::replay::detail::In in{o.b.data(), o.b.data() + o.b.size()};
        rc::replay::detail::Diag dg;
        rc::replay::detail::dec(in, back, dg, "");
        bool same = back.support_cands.size() == rest.support_cands.size() and back.room_area_m2 == rest.room_area_m2;
        for (std::size_t i = 0; same and i < back.support_cands.size(); ++i)
        {
            const auto &a = back.support_cands[i], &e = rest.support_cands[i];
            same = a.kind == e.kind and a.id == e.id and a.top_mean == e.top_mean and a.top_var == e.top_var and a.centre == e.centre
                   and a.yaw == e.yaw and a.half_extent == e.half_extent and a.round == e.round and a.prior == e.prior and a.xy_cov == e.xy_cov;
        }
        std::printf("(5) tape round trip: %zu candidates, identical %d, missing %zu\n", back.support_cands.size(), int(same), dg.missing.size());
        CHECK(same and in.ok and dg.missing.empty());
    }
    // ── (6) the replay stream carries the staged base
    {
        const std::string path = (std::filesystem::temp_directory_path() / ("of1_wiring_" + std::to_string(::getpid()) + ".bin")).string();
        {
            auto w = rc::replay::Writer::open(path);
            CHECK(w != nullptr);
            w->seed("of1_cup_1", rc::CountableBeliefState{kTableC.x(), kTableC.y(), 0.86f, 0.08f, 0.08f, 0.0f}, cup_params(sb));
            w->support_base(kPubTop, 1.1e-3f);
            w->support_base(kPubTop, 1.1e-3f);    // unchanged: not written again
            w->support_base(0.0f, 0.0f);          // moved to the floor
        }
        rc::replay::Reader rd;
        CHECK(rd.open(path));
        int spans = 0;
        rc::replay::Event e;
        while (rd.next(e)) spans += std::holds_alternative<rc::replay::SpanEv>(e) ? 1 : 0;
        rc::replay::Reader rd2;
        CHECK(rd2.open(path));
        rc::CountableBelief b;
        float seen_base = -1.0f;
        const bool ok = rc::replay::play(rd2, b, [](auto&&...) {}, [](auto&&...) {},
                                         [&](const rc::CountableBelief& x) { if (seen_base < 0.0f) seen_base = x.params().support_base_m; });
        std::printf("(6) replay: %d SpanEv, first applied base %.3f, final base %.3f var %.3g\n", spans, seen_base,
                    b.params().support_base_m, b.params().support_base_var);
        CHECK(ok and spans == 2);
        CHECK(seen_base == kPubTop and b.params().support_base_m == 0.0f and b.params().support_base_var == 0.0f);
        std::filesystem::remove(path);
    }
    // ── (6b) and the own height of a hanging object (12-28), without disturbing its other numbers
    {
        const std::string path = (std::filesystem::temp_directory_path() / ("own_height_" + std::to_string(::getpid()) + ".bin")).string();
        {
            auto w = rc::replay::Writer::open(path);
            CHECK(w != nullptr);
            rc::CountableBeliefParams q;
            rc::countable::VerticalSpan s0{0.80f};
            s0.extent_var = 0.0225f;
            q.set_span(s0);
            w->seed("mirror_1", rc::CountableBeliefState{0.0f, 0.0f, 1.90f, 0.6f, 0.03f, 0.0f}, q);
            w->own_height(0.95f, 0.002f);
            w->own_height(0.95f, 0.002f);          // unchanged: not written again
        }
        rc::replay::Reader rd, rd2;
        CHECK(rd.open(path) and rd2.open(path));
        int n = 0;
        float var0 = -1.0f;
        rc::replay::Event e;
        while (rd.next(e))
        {
            n += std::holds_alternative<rc::replay::OwnHeightEv>(e) ? 1 : 0;
            if (const auto* sd = std::get_if<rc::replay::SeedEv>(&e)) var0 = sd->params.span().extent_var;
        }
        rc::CountableBelief b;
        const bool ok = rc::replay::play(rd2, b, [](auto&&...) {}, [](auto&&...) {}, [](auto&&...) {});
        CHECK(ok and n == 1 and var0 == 0.0225f);
        CHECK(b.params().span().extent_m == 0.95f and b.params().span().extent_var == 0.002f and b.state().H == 1.90f);
        std::filesystem::remove(path);
    }
    // ── (7) review I1: a cup born ON its table is not that table's junior, and its occupancy is not discounted by its own support.
    // Seniority and the occupancy weight are taken over the support responsibilities, each hypothesis k excluding k's own claim
    // (the per-frame claims test's rule, (4)). The old floor-referenced reading, shifted by the expected base b̄ (which sits just
    // under the top, pulled down by the floor and unmodelled mass), is shown alongside: it stamped the cup junior and scaled its
    // occupancy by ≈ 0.
    {
        const auto cands = candidates(sb);
        rc::exclusion::Claim tc;
        tc.node = "table_1"; tc.id = kTableId; tc.fp = {kTableC.x(), kTableC.y(), 1.8f, 0.8f, 0.2f}; tc.z0 = 0.0f; tc.z1 = kPubTop;
        const std::vector<rc::exclusion::Claim> claims{tc};
        const rc::geom::Footprint fp{kTableC.x(), kTableC.y(), 0.08f, 0.08f, 0.0f};
        const float birth_h = 0.12f;   // the class's birth band [0, birth_h] above its support (synthetic)
        constexpr double kArea = 20.0;
        const sup::ClassHeight ch = sup::class_height(sb);
        const Eigen::Matrix2f det_cov = 0.05f * 0.05f * Eigen::Matrix2f::Identity();
        // At birth: the prior-only readout at the detection (the agent's birth_base_at).
        sup::State r0;
        const sup::Base b0 = sup::candidate_base(r0, cands, ch, kTableC, det_cov, kArea);
        rc::exclusion::Seniority mix, old;
        mix.resolve_at_birth(sup::support_hypotheses(fp, claims, cands, r0, 0.0f, birth_h));
        old.resolve_at_birth(fp, claims, b0.mean, b0.mean + birth_h);
        std::printf("(7) birth: b̄ %.4f; over the supports junior %d (claimed %.3f), floor-referenced junior %d (claimed %.3f)\n",
                    b0.mean, int(mix.junior), mix.claimed, int(old.junior), old.claimed);
        CHECK(not mix.junior);
        CHECK(old.junior);                       // the defect the review found: this fixture reproduces it
        // Later cycles, the body's top at 0.74 + 0.085: the first update (no H data yet: the staging IS the prior readout, b̄ just under
        // the table's top) and one with the top seen. The floor-referenced reading flips on whether the staged base lands above or below
        // the table's claimed top by millimetres; the mixture's does not.
        const float H = kPubTop + kCupOwn;
        float w_old_min = 1.0f;
        for (const std::optional<std::pair<float, float>> hd : {std::optional<std::pair<float, float>>{}, std::optional{std::pair{H, 1e-4f}}})
        {
            sup::State r1;
            const VerticalSpan st = sup::stage_support(r1, cands, ch, sup::Evidence{kTableC, det_cov, hd}, kArea,
                                                       VerticalSpan{-1.0f, true, 0.0f, 0.0f});
            const float w_mix = mix.occupancy_weight(sup::support_hypotheses(fp, claims, cands, r1, 0.0f, H - st.base_m));
            const float w_old = old.occupancy_weight(fp, claims, st.base_m, H);
            w_old_min = std::min(w_old_min, w_old);
            float r_floor = 0.0f;
            for (const auto& [k, v] : r1.r) if (k == sup::key_of(cands[0])) r_floor = v;
            std::printf("    H data %d: occupancy weight over the supports %.4f (r_floor %.2e), floor-referenced %.4f (base %.4f)\n", int(hd.has_value()), w_mix,
                        r_floor, w_old, st.base_m);
            // Discounted by exactly the mass of "it stands on the floor, inside the table" (the floor band is wholly claimed; the
            // unmodelled surface's band clears the table's top; under "on the table" the table is not a competitor).
            CHECK(std::abs(w_mix - (1.0f - r_floor)) < 1e-6f);
        }
        CHECK(w_old_min < 0.5f);                 // the hinge the review found: reproduced
        // A floor-anchored class (one hypothesis, the floor, r = 1) reads exactly the old rule: same junior, same weight.
        const std::vector<sup::Candidate> fl{sup::floor_candidate(sb)};
        const sup::State rf{{{sup::key_of(fl[0]), 1.0f}}};
        rc::exclusion::Seniority a, c;
        a.resolve_at_birth(sup::support_hypotheses(fp, claims, fl, rf, 0.0f, birth_h));
        c.resolve_at_birth(fp, claims, 0.0f, birth_h);
        const float wa = a.occupancy_weight(sup::support_hypotheses(fp, claims, fl, rf, 0.0f, birth_h));
        const float wc = c.occupancy_weight(fp, claims, 0.0f, birth_h);
        std::printf("    floor-only: junior %d/%d weight %.4f/%.4f\n", int(a.junior), int(c.junior), wa, wc);
        CHECK(a.junior == c.junior and a.claimed == c.claimed and wa == wc);
    }

    std::printf(bad ? "of1_wiring_test: %d FAILED\n" : "of1_wiring_test: all passed\n", bad);
    return bad ? 1 : 0;
}
