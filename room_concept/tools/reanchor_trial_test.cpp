// Re-anchoring the room's frame while two outlines are on trial: the outlines move with the walls. Build and run:
//   make -C build reanchor_trial_test && ../bin/reanchor_trial_test     (from room_concept/)
#include "wall_map.h"

#include <print>

namespace
{
float worst_distance(const std::vector<Eigen::Vector2f>& a, const std::vector<Eigen::Vector2f>& b)
{
    if (a.size() != b.size() or a.empty()) return 1e9f;
    float worst = 0.f;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (a[i] - b[i]).norm());
    return worst;
}
}

int main()
{
    rc::wallmap::WallMap map;
    map.initialize_rect({{0.f, 0.f}, {6.f, 0.f}, {6.f, 4.f}, {0.f, 4.f}});
    const auto before = map.build_polygon();
    map.trial_.open = true;
    map.trial_.inc_verts = before.verts;
    map.trial_.cha_verts = before.verts;

    map.reanchor(Eigen::Vector2f(1.5f, -0.7f), 0.6f);

    const auto after = map.build_polygon();
    int failures = 0;
    const auto check = [&](bool ok, const char* what, float v) { std::println("{} {} ({:.4f} m)", ok ? "ok  " : "FAIL", what, v); failures += not ok; };
    const float moved = worst_distance(before.verts, after.verts);
    check(before.closed and after.closed and moved > 1.f and moved < 1e8f, "the walls moved to the new frame", moved);
    const float inc = worst_distance(map.trial_.inc_verts, after.verts), cha = worst_distance(map.trial_.cha_verts, after.verts);
    check(inc < 1e-3f, "the first outline on trial moved with them", inc);
    check(cha < 1e-3f, "the second outline on trial moved with them", cha);
    std::println("{}", failures == 0 ? "ALL OK" : "FAILED");
    return failures;
}
