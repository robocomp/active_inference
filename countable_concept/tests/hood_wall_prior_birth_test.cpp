// hood_wall_prior_birth_test — HB1 (fable engine review 2026-12-10, 4.1 / item 8): a wall prior of 1 must not mean the cloud is ignored.
// Before: WallFlushPrior = 1 took `if (p >= 1) return birth_on_priors(...)`, the placement mixture never ran, and a hood cloud on no
// wall was born AT the wall (tour5 hood_30/31: 2.27 m from their own cloud). Now the hood is the same mixture as every attaching
// class, weighted by its declared prior (0.98: 2 % of "hood" detections are not wall-flush: island/ceiling-hung hoods, mislabels).
// (a) a hood cloud 3 m from the only wall (room span 6 m): the seed stays AT THE CLOUD (s0 untouched, no wall placement). The truth
//     (a cloud mid-room) is not the prior's MAP (flush at the wall). Tolerance: exact — the free hypothesis wins, nothing moves s0.
// (b) a hood cloud flush on the wall (back at the stand-off): wall-placed, centre half the class depth in from the wall, as before.
// Run: LANG=es_ES.UTF-8 ./hood_wall_prior_birth_test
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <genericworker.h>
#include "countable_birth_seed.h"
#include "countable_config.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static std::vector<Eigen::Vector3f> front_cloud(float cx, float cy, float w, float h, float H)
{
    std::vector<Eigen::Vector3f> pts;
    for (int i = 0; i <= 20; ++i) for (int j = 0; j <= 10; ++j)
        pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy - 0.5f * h + h * j / 10.f, H);
    for (int i = 0; i <= 20; ++i) for (int k = 0; k <= 10; ++k)
        pts.emplace_back(cx - 0.5f * w + w * i / 20.f, cy + 0.5f * h, H * k / 10.f);
    return pts;
}

int main()
{
    std::setlocale(LC_ALL, "");
    std::printf("hood_wall_prior_birth_test\n");
    std::filesystem::current_path(std::filesystem::path(REPO_DIR) / "hood_concept");
    ConfigLoader cl; cl.load("etc/countable.toml");
    const rc::CountableConfig hc = rc::load_countable_config(cl);
    std::printf("  hood placement prior %.4f\n", rc::placement_prior(hc));
    const float d = hc.ai2_prior_depth_m > 0.f ? hc.ai2_prior_depth_m : hc.ai2_prior_footprint_m;
    const rc::NearestWall wall = [](const Eigen::Vector2f&) { rc::WallRef w; w.ok = true; w.p = {0.f, 0.f}; w.n = {0.f, 1.f}; w.length_m = 6.f; return w; };
    rc::BirthView span; span.room_span = [](const rc::WallRef&) { return 6.0f; };
    {   // (a) no wall explains the cloud: born at the data
        const float cy = 3.0f;
        rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = cy; s0.w = 0.6f; s0.h = d; s0.H = 0.5f; s0.yaw = 0.f;
        const rc::CountableBeliefState before = s0;
        float p_wall = -1.f;
        const auto pc = rc::seed_birth(s0, front_cloud(0.f, cy, 0.6f, d, 0.5f), 0.f, 1.f, hc, true, wall, "hood_mid_room", &span, &p_wall);
        std::printf("  (a) cloud 3 m off the wall: seed (%.3f, %.3f) from (%.3f, %.3f), wall-placed %d, p(wall) %.3g\n", s0.cx, s0.cy,
                    before.cx, before.cy, int(pc.has_value()), p_wall);
        CHECK(not pc.has_value());
        CHECK(s0.cx == before.cx and s0.cy == before.cy and s0.w == before.w and s0.h == before.h and s0.yaw == before.yaw);
        CHECK(p_wall >= 0.f and p_wall < 0.5f);
    }
    {   // (b) flush cloud: wall-seeded
        const float cy = hc.wall_standoff_m + 0.5f * d;
        rc::CountableBeliefState s0; s0.cx = 0.f; s0.cy = cy; s0.w = 0.6f; s0.h = d; s0.H = 0.5f; s0.yaw = 0.f;
        float p_wall = -1.f;
        const auto pc = rc::seed_birth(s0, front_cloud(0.f, cy, 0.6f, d, 0.5f), 0.f, 1.f, hc, true, wall, "hood_flush", &span, &p_wall);
        std::printf("  (b) flush cloud: seed -> (%.3f, %.3f), wall-placed %d, p(wall) %.3g\n", s0.cx, s0.cy, int(pc.has_value()), p_wall);
        CHECK(pc.has_value());
        CHECK(std::abs(s0.cy - 0.5f * d) < 1e-4f);
        CHECK(p_wall > 0.5f);
    }
    std::printf(bad ? "FAILED\n" : "PASS\n");
    return bad ? 1 : 0;
}
