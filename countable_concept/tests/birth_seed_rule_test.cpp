// birth_seed_rule_test — which classes the birth seeds on a wall (F1 round 9 a, rc::birth_on_wall).
// The rule: only a class that declares a back-face attachment (Model.WallFlushPrior > 0 or a [prior.attachment] stand-off) and
// is not c2v; every other class keeps its cold-start footprint seed. Checked on every shipped countable config loaded through
// rc::load_countable_config:
//   nightstand, bed, toilet (flush + stand-off), refrigerator (stand-off, flush 0), hood (flush + stand-off), chair (flush 0.5 +
//   stand-off) → on the wall, as before;  table (c2v, nothing declared) → NOT on the wall (k2c_table: the wall seed moved every
//   table 1.0–1.3 m off its detection cloud).
// And the contract: a c2v config that declared a flush prior is refused by rc::symmetric_config_violation AND is still not
// wall-seeded.
// Behaviour (rc::seed_birth, F1 round 9 fix round 1): a table cloud 1 m from a wall keeps its moment centre. With BASE's decision
// (the wall seed whenever room geometry is known) the table case fails.
// F2 (final fix wave): the chair's seed is its placement mixture's MAP — a chair cloud 1.5 m from a wall keeps its cloud seed, one
// at the wall is seeded flush. Fails at BASE (the 1.5 m chair was wall-seeded).
// XP1 (owner 2026-12-09): EVERY attaching class is that mixture, weighted by its own WallFlushPrior (bed 0.9, nightstand 0.9, toilet
// 0.95, hood 1, refrigerator 0) — no more "p = 1 implied". tour1 bed_28 (a 0.97 x 0.30 m low 'bed' cloud 2.5 m from the wall, a
// mislabelled armchair) was snapped 1.4 m onto the wall with p = 1 implied: here its evidence lowers P(flush) below the prior (the
// bed's own depth prior still finds it ambiguous); a whole bed whose back is 1.4 m off the wall keeps its centre at the cloud, one at
// the wall still goes flush, with and without a first view; a toilet seen front-only goes flush at the wall and free 1.4 m out; a
// nightstand cloud 1 m off the wall keeps its cloud seed (it was snapped before XP1); the hood (π = 1) is birth_on_priors bit for
// bit; the refrigerator (π = 0) is never wall-seeded.
// Run: LANG=es_ES.UTF-8 ./birth_seed_rule_test
#include <array>
#include <clocale>
#include <cstdio>
#include <filesystem>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <genericworker.h>   // the test stub: the real ConfigLoader (manifest_stub/)
#include "countable_birth_seed.h"
#include "countable_config.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static rc::CountableConfig load(const std::string& dir, const std::string& file)
{
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / dir);
    ConfigLoader cl;
    cl.load(file);
    return rc::load_countable_config(cl);
}

int main()
{
    std::setlocale(LC_ALL, "");
    std::printf("birth_seed_rule_test\n");
    struct Case { const char* dir; const char* file; bool wall; };
    const Case cases[] = {{"nightstand_concept", "etc/config.toml", true}, {"bed_concept", "etc/config.toml", true},
                          {"toilet_concept", "etc/config.toml", true}, {"refrigerator_concept", "etc/countable.toml", true},
                          {"hood_concept", "etc/countable.toml", true}, {"chair_concept", "etc/countable.toml", true},
                          {"table_concept", "etc/countable.toml", false}};
    for (const auto& k : cases)
    {
        const rc::CountableConfig c = load(k.dir, k.file);
        std::printf("  %-22s flush %.2f standoff_std %.3f c2v %d -> birth on wall %d (expected %d)\n", k.dir, c.ai2_wall_flush_prior,
                    c.wall_standoff_std_m, int(c.shape_symmetric), int(rc::birth_on_wall(c)), int(k.wall));
        CHECK(rc::birth_on_wall(c) == k.wall);
    }
    rc::CountableConfig t = load("table_concept", "etc/countable.toml");
    t.ai2_wall_flush_prior = 0.9f;                                   // a c2v class declaring a flush prior
    CHECK(not rc::symmetric_config_violation(t).empty());
    CHECK(not rc::birth_on_wall(t));
    // Behaviour (rc::seed_birth, the fitter's branch): a wall at y = 0 (normal +y into the room) and a box cloud whose front is
    // 1 m from it. The table keeps its cold-start seed (the cloud's moment centre) exactly; the nightstand is snapped onto the wall
    // (centre half its class depth in from it).
    const rc::NearestWall wall = [](const Eigen::Vector2f&) { rc::WallRef w; w.ok = true; w.p = {0.f, 0.f}; w.n = {0.f, 1.f}; w.length_m = 6.f; return w; };
    const auto cloud = [](float cx, float cy, float w, float h, float H)
    {
        std::vector<Eigen::Vector3f> pts;
        for (int i = 0; i <= 20; ++i) for (int j = 0; j <= 10; ++j)
            pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy - 0.5f * h + h * j / 10.f, H);   // the top
        for (int i = 0; i <= 20; ++i) for (int k = 0; k <= 10; ++k)
            pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy - 0.5f * h, H * k / 10.f);         // the front face
        return pts;
    };
    {
        const rc::CountableConfig tc = load("table_concept", "etc/countable.toml");
        rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = 1.4f; s0.w = 1.8f; s0.h = 0.8f; s0.H = 0.73f; s0.yaw = 0.f;
        const rc::CountableBeliefState before = s0;
        const auto pc = rc::seed_birth(s0, cloud(0.f, 1.4f, 1.8f, 0.8f, 0.73f), 0.f, 1.f, tc, true, wall, "table_test");
        std::printf("  table cloud 1 m off the wall: seed (%.3f, %.3f) -> (%.3f, %.3f), wall-placed %d\n", before.cx, before.cy, s0.cx,
                    s0.cy, int(pc.has_value()));
        CHECK(not pc.has_value());
        CHECK(s0.cx == before.cx and s0.cy == before.cy and s0.w == before.w and s0.h == before.h and s0.yaw == before.yaw);
    }
    {   // XP1: 1 m off the wall the nightstand keeps its cloud seed (before XP1 it was snapped onto the wall); at the wall it goes flush
        const rc::CountableConfig nc = load("nightstand_concept", "etc/config.toml");
        rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = 1.2f; s0.w = 0.5f; s0.h = 0.4f; s0.H = 0.55f; s0.yaw = 0.f;
        const rc::CountableBeliefState before = s0;
        const auto pc = rc::seed_birth(s0, cloud(0.f, 1.2f, 0.5f, 0.4f, 0.55f), 0.f, 1.f, nc, true, wall, "nightstand_test");
        std::printf("  nightstand cloud 1 m off the wall: seed -> (%.3f, %.3f), wall-placed %d (expected 0)\n", s0.cx, s0.cy, int(pc.has_value()));
        CHECK(not pc.has_value());
        CHECK(s0.cx == before.cx and s0.cy == before.cy and s0.w == before.w and s0.h == before.h and s0.yaw == before.yaw);
        const float class_d = nc.ai2_prior_depth_m > 0.f ? nc.ai2_prior_depth_m : nc.ai2_prior_footprint_m;
        const float cy = nc.wall_standoff_m + 0.5f * class_d;
        rc::CountableBeliefState s1; s1.cx = 0.f; s1.cy = cy; s1.w = 0.5f; s1.h = class_d; s1.H = 0.55f; s1.yaw = 0.f;
        const auto pw = rc::seed_birth(s1, cloud(0.f, cy, 0.5f, class_d, 0.55f), 0.f, 1.f, nc, true, wall, "nightstand_wall_test");
        std::printf("  nightstand cloud at the wall: seed -> (%.3f, %.3f), wall-placed %d; centre to wall %.4f = half the class depth %.4f\n",
                    s1.cx, s1.cy, int(pw.has_value()), s1.cy, 0.5f * class_d);
        CHECK(pw.has_value());
        CHECK(std::abs(s1.cy - 0.5f * class_d) <= 4.f * std::numeric_limits<float>::epsilon() * std::max(1.f, class_d));
    }
    // F2 (final fix wave): the chair declares a placement MIXTURE ([prior.placement] p_free 0.5, p_against_wall 0.5), so its seed
    // is the mixture's MAP, not the wall whenever a stand-off is declared. Its cloud is the seat top + the front face it shows the
    // room (the side away from the wall). At BASE every chair cloud was wall-seeded: the 1.5 m case fails there.
    const auto front_cloud = [](float cx, float cy, float w, float h, float H)
    {
        std::vector<Eigen::Vector3f> pts;
        for (int i = 0; i <= 20; ++i) for (int j = 0; j <= 10; ++j)
            pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy - 0.5f * h + h * j / 10.f, H);   // the top
        for (int i = 0; i <= 20; ++i) for (int k = 0; k <= 10; ++k)
            pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy + 0.5f * h, H * k / 10.f);         // the front face, room side
        return pts;
    };
    {
        const rc::CountableConfig cc = load("chair_concept", "etc/countable.toml");
        const float d = cc.ai2_prior_depth_m > 0.f ? cc.ai2_prior_depth_m : cc.ai2_prior_footprint_m;
        std::printf("  chair: p_against_wall %s %.2f, stand-off %.3f ± %.3f, class %.3f x %.3f\n",
                    cc.placement_p_against_wall ? "declared" : "ABSENT", cc.placement_p_against_wall.value_or(-1.f), cc.wall_standoff_m,
                    cc.wall_standoff_std_m, cc.ai2_prior_footprint_m, d);
        CHECK(cc.placement_p_against_wall.has_value());
        {   // free-standing: the cloud's centre 1.5 m from the wall → seeded AT its cloud (s0 unchanged)
            rc::CountableBeliefState s0; s0.cx = 0.3f; s0.cy = 1.5f; s0.w = 0.5f; s0.h = 0.465f; s0.H = 0.45f; s0.yaw = 0.f;
            const rc::CountableBeliefState before = s0;
            const auto pc = rc::seed_birth(s0, front_cloud(0.3f, 1.5f, 0.5f, 0.465f, 0.45f), 0.f, 1.f, cc, true, wall, "chair_free_test");
            std::printf("  chair cloud 1.5 m off the wall: seed (%.3f, %.3f) -> (%.3f, %.3f), wall-placed %d (expected 0)\n", before.cx,
                        before.cy, s0.cx, s0.cy, int(pc.has_value()));
            CHECK(not pc.has_value());
            CHECK(s0.cx == before.cx and s0.cy == before.cy and s0.w == before.w and s0.h == before.h and s0.yaw == before.yaw);
        }
        {   // at the wall: the back at the declared stand-off → seeded flush (centre h̄/2 in from the wall, as birth_on_priors)
            const float cy = cc.wall_standoff_m + 0.5f * d;
            rc::CountableBeliefState s0; s0.cx = 0.3f; s0.cy = cy; s0.w = 0.5f; s0.h = 0.465f; s0.H = 0.45f; s0.yaw = 0.f;
            const auto pc = rc::seed_birth(s0, front_cloud(0.3f, cy, 0.5f, d, 0.45f), 0.f, 1.f, cc, true, wall, "chair_wall_test");
            std::printf("  chair cloud at the wall (back %.3f m off it): seed -> (%.3f, %.3f), wall-placed %d (expected 1)\n",
                        cc.wall_standoff_m, s0.cx, s0.cy, int(pc.has_value()));
            CHECK(pc.has_value());
            CHECK(std::abs(s0.cy - 0.5f * d) <= 4.f * std::numeric_limits<float>::epsilon() * std::max(1.f, d));
        }
    }
    {   // XP1: π = 1 (the hood, the only class with WallFlushPrior 1) is birth_on_priors bit for bit — the free term has weight 0 —
        // even 1.5 m off the wall; π = 0 (the refrigerator) is never wall-seeded, even at the wall
        const rc::CountableConfig hc = load("hood_concept", "etc/countable.toml");
        CHECK(not hc.placement_p_against_wall.has_value() and rc::placement_prior(hc) == 1.0f);
        rc::CountableBeliefState a; a.cx = 0.f; a.cy = 1.5f; a.w = 0.5f; a.h = 0.4f; a.H = 0.55f; a.yaw = 0.f;
        rc::CountableBeliefState b = a;
        const auto pts = front_cloud(0.f, 1.5f, 0.5f, 0.4f, 0.55f);
        const auto pa = rc::seed_birth(a, pts, 0.f, 1.f, hc, true, wall, "hood_seed");
        const auto pb = rc::birth_on_priors(b, pts, 0.f, 1.f, hc, wall, "hood_priors");
        CHECK(pa.has_value() and pb.has_value() and *pa == *pb);
        CHECK(a.cx == b.cx and a.cy == b.cy and a.w == b.w and a.h == b.h and a.yaw == b.yaw);
        std::printf("  hood (pi 1) 1.5 m off the wall: seed (%.3f, %.3f) = birth_on_priors (%.3f, %.3f), wall-placed %d\n", a.cx, a.cy,
                    b.cx, b.cy, int(pa.has_value()));
        const rc::CountableConfig fc = load("refrigerator_concept", "etc/countable.toml");
        CHECK(rc::placement_prior(fc) == 0.0f);
        const float fd = fc.ai2_prior_depth_m > 0.f ? fc.ai2_prior_depth_m : fc.ai2_prior_footprint_m;
        const float fy = fc.wall_standoff_m + 0.5f * fd;
        rc::CountableBeliefState f0; f0.cx = 0.f; f0.cy = fy; f0.w = fc.ai2_prior_footprint_m; f0.h = fd; f0.H = 1.8f; f0.yaw = 0.f;
        const auto pf = rc::seed_birth(f0, front_cloud(0.f, fy, f0.w, fd, 1.8f), 0.f, 2.f, fc, true, wall, "refrigerator_seed");
        std::printf("  refrigerator (pi 0) at the wall: wall-placed %d (expected 0)\n", int(pf.has_value()));
        CHECK(not pf.has_value());
        for (const auto& k : cases)
            if (std::string(k.dir) != "chair_concept")
            {
                const rc::CountableConfig c = load(k.dir, k.file);
                std::printf("  %-22s placement mixture %s\n", k.dir, c.placement_p_against_wall ? "DECLARED" : "absent (p = 1 implied)");
                CHECK(not c.placement_p_against_wall.has_value());
            }
    }
    // XP1 test (b): the bed (WallFlushPrior 0.9, stand-off 0.02 ± 0.02, class 1.75 x 2.10). The truth is where the cloud came from.
    {
        const rc::CountableConfig bc = load("bed_concept", "etc/config.toml");
        CHECK(not bc.placement_p_against_wall.has_value() and std::abs(rc::placement_prior(bc) - 0.9f) < 1e-6f);
        const float d = bc.ai2_prior_depth_m > 0.f ? bc.ai2_prior_depth_m : bc.ai2_prior_footprint_m;
        // the room 6 m deep along the wall's normal, known with and without a first view (the camera inside the room looking at
        // the wall); the cloud-distance mixture needs the span, not the camera
        rc::BirthView span_only;
        span_only.room_span = [](const rc::WallRef&) { return 6.0f; };
        rc::BirthView view = span_only;
        view.have_cam = true; view.cam = Eigen::Vector3f(0.4f, 5.0f, 1.2f);
        const auto run = [&](const char* what, float cy, float w, float h, float H, const rc::BirthView* v)
        {
            rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = cy; s0.w = w; s0.h = h; s0.H = H; s0.yaw = 0.f;
            float p_wall = -1.f;
            const auto pc = rc::seed_birth(s0, front_cloud(0.f, cy, w, h, H), 0.f, 1.f, bc, true, wall, what, v, &p_wall);
            std::printf("  bed %-46s %s: cloud centre %.3f m off the wall -> seed (%.3f, %.3f), wall-placed %d, p(wall) %.3g\n", what,
                        v->have_cam ? "view" : "span only", cy, s0.cx, s0.cy, int(pc.has_value()), p_wall);
            return std::pair{pc.has_value(), s0};
        };
        for (const rc::BirthView* v : std::array<const rc::BirthView*, 2>{&span_only, &view})
        {
            {   // tour1 bed_28: a 0.97 x 0.30 m, 0.30 m high cloud (a mislabelled armchair) 2.47 m from the wall — snapped 1.4 m before,
                // with p = 1 implied. Under the BED's own priors this cloud is ambiguous, not free: its far end (2.62 m) is 0.5 m past a
                // flush bed's front, 2.5 sigma of the class depth (2.10 ± 0.20), and a cloud that short is what a view of a flush bed's
                // front part returns. What the evidence must do is speak against flush: Bayes factor < 1, i.e. the posterior falls BELOW
                // the class prior 0.9 (it was 1 by construction before XP1). Rejecting it outright is the class evidence's job (a 0.30 m
                // high, 0.38 m deep 'bed'), not the placement's.
                rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = 2.47f; s0.w = 0.97f; s0.h = 0.30f; s0.H = 0.30f; s0.yaw = 0.f;
                float p_wall = -1.f;
                (void) rc::seed_birth(s0, front_cloud(0.f, 2.47f, 0.97f, 0.30f, 0.30f), 0.f, 1.f, bc, true, wall, "bed_28", v, &p_wall);
                std::printf("  bed bed_28 (0.97x0.30 cloud, 2.47 m off): p(wall) %.3f < prior %.2f\n", p_wall, rc::placement_prior(bc));
                CHECK(p_wall >= 0.f and p_wall < rc::placement_prior(bc));
            }
            {   // a whole bed standing free: its back 1.4 m off the wall
                const float cy = 1.4f + 0.5f * d;
                const auto [placed, s] = run("free bed (back 1.40 m off the wall)", cy, 1.75f, d, 0.5f, v);
                CHECK(not placed);
                CHECK(std::abs(s.cy - cy) < 1e-6f);
            }
            {   // a bed against the wall: its back at the declared stand-off — still flush (centre half the class depth in)
                const float cy = bc.wall_standoff_m + 0.5f * d;
                const auto [placed, s] = run("flush bed (back at the stand-off)", cy, 1.75f, d, 0.5f, v);
                CHECK(placed);
                CHECK(std::abs(s.cy - 0.5f * d) <= 4.f * std::numeric_limits<float>::epsilon() * std::max(1.f, d));
            }
        }
    }
    // XP1: a FRONT-ONLY view (only the face toward the room returns: the depth is unseen) of a toilet flush on its wall still goes
    // flush; the same face 1.4 m further out is free. The truth is the generating scene.
    {
        const rc::CountableConfig tc = load("toilet_concept", "etc/config.toml");
        const float d = tc.ai2_prior_depth_m > 0.f ? tc.ai2_prior_depth_m : tc.ai2_prior_footprint_m;
        rc::BirthView span_only;
        span_only.room_span = [](const rc::WallRef&) { return 4.0f; };
        const auto face = [](float y, float w, float H)
        {
            std::vector<Eigen::Vector3f> pts;
            for (int i = 0; i <= 20; ++i) for (int k = 0; k <= 10; ++k) pts.emplace_back(-0.5f * w + w * i / 20.f, y, H * k / 10.f);
            return pts;
        };
        for (const float gap : {0.0f, 1.4f})
        {
            const float back = tc.wall_standoff_m + gap, cy = back + 0.5f * d;
            rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = back + d; s0.w = 0.5f; s0.h = 0.1f; s0.H = 0.78f; s0.yaw = 0.f;
            const rc::CountableBeliefState before = s0;
            float p_wall = -1.f;
            const auto pc = rc::seed_birth(s0, face(back + d, 0.5f, 0.78f), 0.f, 1.f, tc, true, wall, "toilet_front", &span_only, &p_wall);
            std::printf("  toilet front face only, back %.2f m off the wall: wall-placed %d, p(wall) %.3g, seed cy %.3f\n", back,
                        int(pc.has_value()), p_wall, s0.cy);
            if (gap == 0.0f) { CHECK(pc.has_value()); CHECK(std::abs(s0.cy - 0.5f * d) < 1e-5f); (void) cy; }
            else { CHECK(not pc.has_value()); CHECK(s0.cy == before.cy); }
        }
    }
    std::printf(bad ? "birth_seed_rule_test: %d FAILED\n" : "birth_seed_rule_test: OK\n", bad);
    return bad != 0;
}
