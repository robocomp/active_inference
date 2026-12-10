// class_mixup_test — CM1 (tour6 live: a "bed" born on ARMCHAIR_0, a "chair" born on SOFA_0). An object of another class that the
// detector labels as this class, repeatedly, must not become a confident member of it: its own size has to count against the
// class through the class factor's shape evidence Λ (class_log_evidence on size_likelihood()). And a real member labelled as
// itself must stay one.
//
// The defect this pins (red before CM1): the likelihood-only (H, w, h) summary was linearised at the POSTERIOR, which carries the
// class size prior. When that posterior box is BIGGER than the cloud (a bed box around an armchair), the armchair's side faces lie
// deep inside it; the [box, clutter] mixture hands them to clutter, the frame's information on (w, h) is exactly 0, and Λ is the
// height's alone, which an armchair (0.75 m) shares with a mattress (0.65 m): P(bed) 0.96 after 30 frames. When the box is SMALLER
// than the cloud (a chair box on a sofa) the points beyond it are clutter the same way. The data said "0.85 m" all along; the
// summary was asked about it at the wrong place.
//
// CF1 round 2 (coordinator ruling 12-11): the summary is the posterior with the class prior divided out (Laplace about the posterior),
// and CM1's cloud-box linearisation is reverted. The two ARMCHAIR-labelled-bed cases are therefore KNOWN-FAILING (P(bed) 0.97): at
// the bed-sized posterior the [box, clutter] mixture hands the armchair's faces to clutter and the data carry ZERO (w, h) information
// there, so no summary taken at the posterior can score them. The MISSING TERM is NEGATIVE evidence: the mask silhouette or the free
// space bounding the box from OUTSIDE (a bed box 0.45 m wider than its cloud on every side is contradicted by the free space the
// camera sees there). That is the parked AE1 work (AE1_REPORT.md, worktree active_inference.worktrees/ae1, branch
// fix/ae1-anchors-once), not a summary change. Live, occupancy already kills that phantom within seconds.
// Split as motion_weight_*_known_failing: `class_mixup_test` runs the 5 cases that hold; `class_mixup_test --armchair` runs the 2
// armchair cases (ctest class_mixup_armchair_known_failing, label known_failing).
//
// Pure math (CountableBelief + countable_class_evidence.h), no Qt, no DSR. Run: LANG=es_ES.UTF-8 ./class_mixup_test [--armchair]
#include <clocale>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include "countable_belief.h"

using namespace rc;
static int bad = 0;
static void check(const char* name, bool c) { std::printf("%s %s\n", c ? "PASS" : "FAIL", name); if (not c) ++bad; }

// A box of size (H, w, h) centred at (cx, cy), yaw 0, faces selected by `faces` (bit 0 +x, 1 −x, 2 +y, 3 −y), plus its top.
static std::vector<Eigen::Vector3f> box_cloud(float H, float w, float h, int faces, std::mt19937& rng, float cx = 0.0f, float cy = 0.0f)
{
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<Eigen::Vector3f> pts;
    for (int i = 0; i < 1500; ++i)
    {
        const int face = i & 3;
        if (not (faces & (1 << face))) continue;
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

// bed_concept's class (bed.concept.toml: footprint 1.75 x 2.10 ± 0.20, mattress 0.65 ± 0.10, headboard 1.25, π_cls 0.8)
static CountableBeliefParams bed_params()
{
    CountableBeliefParams p;
    p.prior_height_m = 0.65f; p.prior_height_std = 0.10f;
    p.prior_footprint_m = 1.75f; p.prior_footprint_std = 0.20f; p.prior_depth_m = 2.10f;
    p.headboard_h_m = 1.25f; p.class_p_label_true = 0.8f;
    return p;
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

// The class factor after `frames` measured cycles of the same labelled cloud: L_cls = logit(π_cls) + Λ (class_factor_step with one
// instance), read as P(this is the class).
static float class_p_after(const CountableBeliefParams& p, const std::vector<Eigen::Vector3f>& pts, CountableBeliefState s0, int frames,
                           const char* name)
{
    CountableBelief b(s0, p);
    CountableFrame f; f.points = pts;
    const auto prior = p.class_shape_prior();
    float lam = 0.0f;
    for (int i = 0; i < frames; ++i)
    {
        b.update(f);
        lam = countable::class_log_evidence(b.size_likelihood(), prior, 1.0f);
    }
    const auto steps = countable::class_factor_step({lam}, {1.0f}, p.class_p_label_true, 1.0f);
    const float P = countable::class_probability(steps[0].L_cls);
    const auto& L = b.size_likelihood();
    std::printf("%-34s post (H,w,h)=(%.2f %.2f %.2f) lik (%.2f %.2f %.2f) info (%.3g %.3g %.3g) Λ=%+.2f P=%.4f\n", name,
                b.state().H, b.state().w, b.state().h, L.mean(0), L.mean(1), L.mean(2), L.info(0, 0), L.info(1, 1), L.info(2, 2), lam, P);
    return P;
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const bool armchair = argc > 1 and std::string_view(argv[1]) == "--armchair";
    constexpr int kFrames = 30;   // "repeatedly labelled": the same view, measured 30 times
    if (armchair)
    {   // KNOWN-FAILING (see the header: needs the negative evidence of AE1)
    {   // an ARMCHAIR (0.75 high, 0.85 x 0.85) labelled "bed", the bed box seeded at the class size (the posterior's pull)
        std::mt19937 rng(5);
        const float P = class_p_after(bed_params(), box_cloud(0.75f, 0.85f, 0.85f, 15, rng), {0, 0, 0.75f, 1.75f, 2.10f, 0}, kFrames,
                                      "armchair as bed, all faces");
        check("armchair_labelled_bed_is_not_a_confident_bed", P < 0.2f);
    }
    {   // the same armchair, seen from two sides (front + one side face, and the seat top)
        std::mt19937 rng(6);
        const float P = class_p_after(bed_params(), box_cloud(0.75f, 0.85f, 0.85f, 8 | 1, rng), {0, 0, 0.75f, 1.75f, 2.10f, 0}, kFrames,
                                      "armchair as bed, two faces");
        check("armchair_two_faces_is_not_a_confident_bed", P < 0.2f);
    }
    std::printf("class_mixup_test --armchair: %s\n", bad ? "FAILED (known: needs AE1's negative evidence)" : "OK");
    return bad ? 1 : 0;
    }
    {   // a SOFA (0.85 high, 2.0 x 0.9) labelled "chair", the chair box seeded at the class size, smaller than the cloud
        std::mt19937 rng(7);
        const float P = class_p_after(chair_params(), box_cloud(0.85f, 2.0f, 0.9f, 15, rng), {0, 0, 0.80f, 0.48f, 0.48f, 0}, kFrames,
                                      "sofa as chair, all faces");
        check("sofa_labelled_chair_is_not_a_confident_chair", P < 0.2f);
    }
    {   // a real BED labelled "bed", seeded at the class size and seeded at a wrong (small) size: it stays a bed
        std::mt19937 rng(8);
        const auto pts = box_cloud(0.65f, 1.75f, 2.10f, 15, rng);
        const float P0 = class_p_after(bed_params(), pts, {0, 0, 0.65f, 1.75f, 2.10f, 0}, kFrames, "bed as bed (seed: class)");
        const float P1 = class_p_after(bed_params(), pts, {0, 0, 0.65f, 1.10f, 1.00f, 0}, kFrames, "bed as bed (seed: small)");
        check("real_bed_stays_a_bed", P0 > 0.9f and P1 > 0.9f);
    }
    {   // a real bed seen from its FOOT only (front face + mattress top): the depth is unobserved, the width is seen; still a bed
        std::mt19937 rng(9);
        const float P = class_p_after(bed_params(), box_cloud(0.65f, 1.75f, 2.10f, 8, rng), {0, 0, 0.65f, 1.75f, 2.10f, 0}, kFrames,
                                      "bed as bed, foot face + top");
        check("real_bed_partial_view_stays_a_bed", P > 0.8f);
    }
    {   // a real bed HALF OCCLUDED sideways (its left half seen: foot face, left side, mattress top). No point bounds the right edge,
        // so the cloud's own box (half as wide) explains the points no better than the bed box: the summary must not take the half
        // width for the bed's width (the cloud box loses ties by construction)
        std::mt19937 rng(11);
        auto pts = box_cloud(0.65f, 1.75f, 2.10f, 8 | 2, rng);
        std::erase_if(pts, [](const Eigen::Vector3f& q) { return q.x() > 0.0f; });
        const float P = class_p_after(bed_params(), pts, {-0.1f, 0, 0.65f, 1.75f, 2.10f, 0}, kFrames, "bed as bed, half occluded");
        check("real_bed_half_occluded_stays_a_bed", P > 0.8f);
    }
    {   // a real CHAIR labelled "chair" stays a chair
        std::mt19937 rng(10);
        const float P = class_p_after(chair_params(), box_cloud(0.80f, 0.48f, 0.48f, 15, rng), {0, 0, 0.80f, 0.48f, 0.48f, 0}, kFrames,
                                      "chair as chair");
        check("real_chair_stays_a_chair", P > 0.9f);
    }
    std::printf("class_mixup_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
