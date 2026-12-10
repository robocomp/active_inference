// dining_set_class_test — CF1 (tour6w_p2: four real dining chairs round the kitchen table). Being a chair AMONG chairs must not
// lower a real chair's class factor, and a duplicate hypothesis on one chair's data must not survive beside it.
//
// The defect this pins (red before CF1): the class factor's SingletonInhibition (= 1 on chairs) subtracted the existence p_j of
// EVERY sibling with a larger shape evidence Λ, at any distance. Four real chairs round one table: the weakest lost ~3 nats for being
// the fourth chair, the third ~2, the second ~1. And a duplicate on the SAME cloud lost only its twin's p (~1 nat), so it stayed
// a confident chair. CF1 ports VO1's cardinality part: a per-room count prior N ~ zero-truncated Poisson(λ) (manifest
// [prior.cardinality], chair λ = 4) and an exclusion between hypotheses that claim the same data, weighted by the merge sweep's own
// P(one object) (rc::one_or_two).
//
// Generative process: each chair is a 0.80 x 0.48 x 0.48 box (the PR1c class mean), all four faces and the top seen, 1 cm point
// noise, 30 frames of its own mask; the duplicate is a second belief seeded 0.3 m off chair 0 and fitted to chair 0's masks. Λ is the
// agent's (class_log_evidence on each belief's size_likelihood()); the pair weights are the agent's (one_or_two on the beliefs, with
// the chair's tracker values: DetectionNoiseM 0.20, MergeSplitProb 0.0178, MergeLogPriorTwo 0; no detections, so the latest look is
// not weighed, and a 20 m² room). The existence products are iterated to the class step's fixed point with occupancy 0.99 (all seen).
//
// What is asserted, each from the model and not from a measured value:
//   (a) four chairs: every chair's L_cls in the set is >= its L_cls alone. Under a Poisson(4) count prior the odds of an (m+1)-th
//       chair are 4/(m+1) >= 1 for m <= 3, so no term of the model lowers it. Also P(class) > 1/2 (the Bayes decision) for each.
//   (b) the four plus the duplicate: of the pair (chair 0, duplicate) the weaker is argued against (P(class) < 1/2) and the
//       stronger is not; the other three keep P(class) > 1/2.
// Run: LANG=es_ES.UTF-8 ./dining_set_class_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "countable_belief.h"
#include "countable_class_evidence.h"
#include "countable_merge_explain.h"
#include "../../common/concept_manifest/cardinality.h"

using namespace rc;
static int bad = 0;
static void check(const char* name, bool c) { std::printf("%s %s\n", c ? "PASS" : "FAIL", name); if (not c) ++bad; }

// A box of size (H, w, h) centred at (cx, cy), yaw 0, all four faces and its top (as class_mixup_test's box_cloud).
static std::vector<Eigen::Vector3f> box_cloud(float H, float w, float h, std::mt19937& rng, float cx, float cy)
{
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<Eigen::Vector3f> pts;
    for (int i = 0; i < 1500; ++i)
    {
        const int face = i & 3;
        const float u = U(rng), z = U(rng) * H;
        float lx, ly;
        if (face == 0)      { lx =  0.5f * w; ly = (u - 0.5f) * h; }
        else if (face == 1) { lx = -0.5f * w; ly = (u - 0.5f) * h; }
        else if (face == 2) { ly =  0.5f * h; lx = (u - 0.5f) * w; }
        else                { ly = -0.5f * h; lx = (u - 0.5f) * w; }
        pts.emplace_back(cx + lx + noise(rng), cy + ly + noise(rng), z + noise(rng));
    }
    for (int i = 0; i < 400; ++i) pts.emplace_back(cx + (U(rng) - 0.5f) * w, cy + (U(rng) - 0.5f) * h, H + noise(rng));
    return pts;
}

// chair_concept's class (chair.concept.toml: footprint 0.483 x 0.483 ± 0.0926, H 0.80 ± 0.07, π_cls 0.8)
static CountableBeliefParams chair_params()
{
    CountableBeliefParams p;
    p.prior_height_m = 0.80f; p.prior_height_std = 0.07f;
    p.prior_footprint_m = 0.483f; p.prior_footprint_std = 0.0926f; p.prior_depth_m = 0.483f;
    p.class_p_label_true = 0.8f;
    return p;
}

struct Fitted { CountableBelief b; float lambda; };

static Fitted fit(const std::vector<std::vector<Eigen::Vector3f>>& frames, CountableBeliefState s0)
{
    const auto p = chair_params();
    CountableBelief b(s0, p);
    for (const auto& pts : frames) { CountableFrame f; f.points = pts; b.update(f); }
    return {b, countable::class_log_evidence(b.size_likelihood(), p.class_shape_prior(), 1.0f)};
}

static MergeTrack track_of(const CountableBelief& b)
{
    MergeTrack t;
    const auto& s = b.state();
    const auto& S = b.covariance();
    t.mu = {s.cx, s.cy};
    t.P = S.topLeftCorner<2, 2>();
    t.yaw = s.yaw; t.yaw_var = S(5, 5);
    t.w = s.w; t.h = s.h; t.w_var = S(3, 3); t.h_var = S(4, 4);
    return t;
}

// The class step at its fixed point: p_j = occupancy · σ(L_cls,j), iterated from occupancy · π_cls.
static std::vector<countable::ClassStep> class_steps(const std::vector<Fitted>& f, float rate, bool with_pairs)
{
    const std::size_t n = f.size();
    std::vector<float> lam(n), p_one;
    for (std::size_t i = 0; i < n; ++i) lam[i] = f[i].lambda;
    if (with_pairs and n > 1)
    {
        MergeModel mm;
        mm.R = 0.20f; mm.area_m2 = 20.0f;
        mm.width_m = mm.depth_m = 0.483f; mm.width_sd = mm.depth_sd = 0.0926f;
        mm.kappa = 0.0f; mm.p_split = 0.0178f; mm.log_prior_two = 0.0f;
        p_one.assign(n * n, 0.0f);
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t c = a + 1; c < n; ++c)
                p_one[a * n + c] = p_one[c * n + a] = float(one_or_two(track_of(f[a].b), track_of(f[c].b), {}, mm).p_one);
    }
    constexpr float occ = 0.99f;
    std::vector<float> pp(n, occ * 0.8f);
    std::vector<countable::ClassStep> s;
    for (int it = 0; it < 50; ++it)
    {
        s = countable::class_factor_step(lam, pp, 0.8f, rate, p_one);
        for (std::size_t i = 0; i < n; ++i) pp[i] = occ * countable::class_probability(s[i].L_cls);
    }
    if (not p_one.empty())
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t c = a + 1; c < n; ++c)
                if (p_one[a * n + c] > 1e-3f) std::printf("  P(one object | %zu, %zu) = %.3f\n", a, c, p_one[a * n + c]);
    return s;
}

int main()
{
    std::setlocale(LC_ALL, "");
    const auto card = manifest::cardinality(CHAIR_MANIFEST);
    const float rate = card ? card->rate : 0.0f;
    std::printf("chair cardinality rate %.2f\n", rate);
    check("chair_declares_a_cardinality_prior", rate > 0.0f);

    // four chairs at the corners of a 0.6 m square round the table (centres 0.6 m apart along each side)
    const std::vector<Eigen::Vector2f> at{{-0.3f, -0.3f}, {0.3f, -0.3f}, {0.3f, 0.3f}, {-0.3f, 0.3f}};
    std::mt19937 rng(21);
    std::vector<std::vector<std::vector<Eigen::Vector3f>>> clouds(at.size());
    for (std::size_t k = 0; k < at.size(); ++k)
        for (int t = 0; t < 30; ++t) clouds[k].push_back(box_cloud(0.80f, 0.48f, 0.48f, rng, at[k].x(), at[k].y()));
    std::vector<Fitted> chairs;
    for (std::size_t k = 0; k < at.size(); ++k) chairs.push_back(fit(clouds[k], {at[k].x(), at[k].y(), 0.80f, 0.483f, 0.483f, 0.0f}));
    const Fitted dup = fit(clouds[0], {at[0].x() + 0.3f, at[0].y(), 0.80f, 0.483f, 0.483f, 0.0f});

    // (a) the four real chairs
    std::printf("(a) four chairs\n");
    const auto s4 = class_steps(chairs, rate, true);
    for (std::size_t i = 0; i < chairs.size(); ++i)
    {
        const auto alone = class_steps({chairs[i]}, rate, true);
        std::printf("  chair %zu at (%.2f %.2f): Λ %+.2f  L_cls in the set %+.3f, alone %+.3f  P(class) %.3f\n", i, chairs[i].b.state().cx,
                    chairs[i].b.state().cy, chairs[i].lambda, s4[i].L_cls, alone[0].L_cls, countable::class_probability(s4[i].L_cls));
        check("a_chair_among_four_is_not_penalised_for_its_siblings", s4[i].L_cls >= alone[0].L_cls - 1e-5f);
        check("a_chair_among_four_is_a_chair", countable::class_probability(s4[i].L_cls) > 0.5f and not s4[i].argued_against);
    }

    // (b) the four plus a duplicate on chair 0's data
    std::printf("(b) four chairs + a duplicate of chair 0 (seeded 0.3 m off)\n");
    std::vector<Fitted> five = chairs;
    five.push_back(dup);
    const auto s5 = class_steps(five, rate, true);
    for (std::size_t i = 0; i < five.size(); ++i)
        std::printf("  %s %zu at (%.2f %.2f): Λ %+.3f  L_cls %+.3f  P(class) %.3f  argued %d\n", i == 4 ? "dup  " : "chair", i,
                    five[i].b.state().cx, five[i].b.state().cy, five[i].lambda, s5[i].L_cls, countable::class_probability(s5[i].L_cls),
                    int(s5[i].argued_against));
    const std::size_t weak = five[4].lambda > five[0].lambda ? 0 : 4, strong = weak == 0 ? 4 : 0;
    check("the_weaker_of_the_pair_on_one_cloud_is_argued_against",
          countable::class_probability(s5[weak].L_cls) < 0.5f and s5[weak].argued_against);
    check("the_stronger_of_the_pair_stays_a_chair", countable::class_probability(s5[strong].L_cls) > 0.5f and not s5[strong].argued_against);
    for (std::size_t i = 1; i < 4; ++i)
        check("the_other_chairs_stay_chairs_beside_the_duplicate", countable::class_probability(s5[i].L_cls) > 0.5f and not s5[i].argued_against);

    std::printf("dining_set_class_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
