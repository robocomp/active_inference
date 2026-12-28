// A place a person gave to another class: no run is ever drawn over it, however long the run is (cabinet_kitchen.h, keep_free_side).
// Live run ncVanity1 (2026-12-28): the vanity's own points were dropped, but points left on its two sides and in front of it spanned 2.5 m of
// wall, and a run was born through the vanity 18 times in a minute. Numbers below are that run's. Run: ./taken_place_test
#include <algorithm>
#include <clocale>
#include <cstdio>
#include <vector>

#include "cabinet_kitchen.h"

using namespace rc;
static int fails = 0;
static void check(const char* what, bool ok) { if (not ok) { std::printf("FAIL %s\n", what); ++fails; } }

static const SceneObjectBox kVanity{1.05f, 3.26f, 0.0f, 1.17f, 0.46f, 0.0f, 1.45f};   // the place as the answer carries it: x in [0.465, 1.635]

struct Rig
{
    KitchenManager m;
    KitchenManagerParams mp;
    Rig()
    {
        const std::vector<KitchenWall> walls = { make_kitchen_wall({3.5f, 3.5f}, {-2.7f, 3.5f}, {0.0f, 2.0f}, 0) };
        const KitchenTier tiers[2] = { {0.0f, 0.87f, 0.55f, "base"}, {1.40f, 2.10f, 0.35f, "upper"} };
        const WallTierPrior tp[2] = { {0.55f, 0.10f, 0.0f, 0.02f, 0.85f, 0.06f}, {0.35f, 0.05f, 1.45f, 0.10f, 2.10f, 0.10f} };
        CabinetBeliefParams bp;
        bp.object_exclusion_precision = 800.0f; bp.object_exclusion_margin_m = 0.03f;   // etc/config.toml
        m.build(walls, tiers, tp, bp, 2.6f);
        mp.object_exclusion_enabled = true; mp.engulf_frac = 0.60f;
    }
};
// front-face points between x0 and x1, `off` metres off the wall, z in [z0, z1]
static void front(std::vector<Eigen::Vector3f>& v, float x0, float x1, float off, float z0, float z1, int n = 20)
{
    for (int i = 0; i <= n; ++i) for (int j = 0; j <= 4; ++j)
        v.emplace_back(x0 + (x1 - x0) * float(i) / float(n), 3.5f - off, z0 + (z1 - z0) * float(j) / 4.0f);
}
// metres of the place a base run covers along the wall
static float over(const KitchenManager& m)
{
    float worst = 0.0f;
    for (const auto& b : m.active_boxes())
        if (b.z0 < kVanity.z1 and b.z1 > kVanity.z0)
            worst = std::max(worst, std::min(b.cx + 0.5f * b.L, 1.635f) - std::max(b.cx - 0.5f * b.L, 0.465f));
    return worst;
}
static CabinetFrame answered() { CabinetFrame f; f.scene_objects = {kVanity}; f.taken_places = {kVanity}; return f; }

int main()
{
    std::setlocale(LC_ALL, "");
    std::vector<Eigen::Vector3f> leftovers;                      // what stayed after the vanity's own points were dropped
    front(leftovers, -0.92f, -0.80f, 0.50f, 0.03f, 0.79f, 4);
    front(leftovers, 0.50f, 1.60f, 0.52f, 0.10f, 0.79f, 12);     // knobs and counter edge, just in front of the place

    {   // the premise: without the answer those points do make one long run
        Rig r; for (int i = 0; i < 60; ++i) r.m.update(leftovers, r.mp, CabinetFrame{});
        check("premise: the leftovers alone make a run through the vanity", over(r.m) > 1.0f);
    }
    {
        Rig r; float worst = 0.0f;
        for (int i = 0; i < 200; ++i) { r.m.update(leftovers, r.mp, answered()); worst = std::max(worst, over(r.m)); }
        check("no run is ever drawn over the place", worst < 0.02f);
        check("points beside it that make no run leave none", r.m.active_boxes().empty());
    }
    {   // a real cabinet beside it stays a cabinet
        Rig r; auto pts = leftovers; front(pts, -1.30f, 0.35f, 0.55f, 0.0f, 0.80f, 40); float worst = 0.0f;
        for (int i = 0; i < 200; ++i) { r.m.update(pts, r.mp, answered()); worst = std::max(worst, over(r.m)); }
        const auto b = r.m.active_boxes();
        check("a real cabinet beside the place is found", b.size() == 1 and b[0].L > 1.4f and b[0].L < 1.9f);
        check("... and stops at the place", worst < 0.02f);
    }
    {   // cabinets on both sides: the wall cell holds one run; it takes the better seen side and stays there
        Rig r; std::vector<Eigen::Vector3f> pts; front(pts, -1.30f, 0.35f, 0.55f, 0.0f, 0.80f, 40); front(pts, 1.75f, 2.60f, 0.55f, 0.0f, 0.80f, 15);
        float worst = 0.0f; for (int i = 0; i < 200; ++i) { r.m.update(pts, r.mp, answered()); worst = std::max(worst, over(r.m)); }
        const auto b = r.m.active_boxes();
        check("with cabinets on both sides no run crosses the place", worst < 0.02f and b.size() == 1 and b[0].cx < 0.4f);
    }
    {   // the unit hanging above the place is not touched
        Rig r; auto pts = leftovers; front(pts, 0.40f, 1.70f, 0.35f, 1.45f, 2.05f, 30);
        for (int i = 0; i < 100; ++i) r.m.update(pts, r.mp, answered());
        const auto b = r.m.active_boxes();
        check("a hanging unit above the place stays", b.size() == 1 and b[0].tier == 1 and b[0].L > 1.1f);
    }
    {   // the answer comes when a long run is already there: it leaves the place and keeps the side it has
        Rig r; std::vector<Eigen::Vector3f> pts; front(pts, -1.80f, 1.60f, 0.55f, 0.0f, 0.80f, 60);
        for (int i = 0; i < 60; ++i) r.m.update(pts, r.mp, CabinetFrame{});
        check("premise: a long run is there", over(r.m) > 1.0f);
        for (int i = 0; i < 60; ++i) r.m.update(pts, r.mp, answered());
        const auto b = r.m.active_boxes();
        check("a run that was there leaves the place", over(r.m) < 0.02f);
        check("... and the rest of it stays", b.size() == 1 and b[0].L > 2.0f);
    }
    if (fails == 0) std::printf("taken_place_test: all passed\n");
    return fails != 0;
}
