// The wall against something else (wall_explanation.h).
#include "../src/wall_explanation.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static rc::WallModel room()   // 4 x 3 m, the pose uncertainty measured in run ncMirror1, robot 3 m from the far wall
{
    rc::WallModel w;
    w.outline = {{0, 0}, {4, 0}, {4, 3}, {0, 3}};
    for (int i = 0; i < 4; ++i) w.edge_cov.insert(w.edge_cov.end(), {0.02f * 0.02f, 0.0f, 0.01f * 0.01f});
    w.robot = {2.0f, 0.5f};
    w.var_pos = 0.033f * 0.033f; w.var_theta = 0.012f * 0.012f;
    return w;
}
/// Where the wall stops being the better explanation, walking in from (x, 3).
static float reach(const rc::WallModel& w, float x, float var_sensor)
{
    for (float d = 0.0f; d < 1.4f; d += 0.001f) if (w.probability({x, 3.0f - d}, var_sensor) <= 0.5f) return d;
    return 1.4f;
}

int main()
{
    const auto w = room();
    const float lidar = 0.03f * 0.03f, zed3m = 0.084f * 0.084f;
    CHECK(w.usable() and std::abs(w.density() - 14.0f / 12.0f) < 1e-5f);
    CHECK(w.probability({2, 3}, lidar) > 0.8f and w.probability({2, 2.4f}, lidar) < 1e-3f);
    float last = 1.0f;
    for (float d = 0.0f; d < 1.0f; d += 0.01f) { const float p = w.probability({2, 3 - d}, lidar); CHECK(p <= last + 1e-6f); last = p; }

    // the reach follows the uncertainty: sensor, pose, and the wall's own direction away from its middle
    const float r = reach(w, 2, lidar);
    std::printf("reach at the middle of the wall: lidar %.3f m, zed %.3f m\n", r, reach(w, 2, zed3m));
    CHECK(r > 0.05f and r < 0.20f and reach(w, 2, zed3m) > r);
    auto lost = w; lost.var_pos = 25 * w.var_pos;
    CHECK(reach(lost, 2, lidar) > 1.5f * r);
    auto turned = w; turned.edge_cov[3 * 2 + 2] = 0.05f * 0.05f;
    CHECK(reach(turned, 2, lidar) < r + 1e-3f and reach(turned, 3.2f, lidar) > reach(w, 3.2f, lidar) + 0.01f);
    // an edge's offset and direction can be correlated: one end is then better known than the other
    auto skew = w; skew.edge_cov[3 * 2] = 0.04f * 0.04f; skew.edge_cov[3 * 2 + 1] = 0.001f; skew.edge_cov[3 * 2 + 2] = 0.03f * 0.03f;
    CHECK(reach(skew, 1.0f, lidar) > reach(skew, 3.0f, lidar) + 0.005f);   // edge 2 runs from x = 4 to x = 0: t > 0 towards x = 0

    // a plant half a metre wide, 5 cm off the wall: the fixed 0.35 m leaves its front, the model all that stands out of the wall's reach
    int fixed = 0, model = 0, all = 0;
    for (float d = 0.075f; d < 0.55f; d += 0.05f) { ++all; fixed += d >= 0.35f; model += w.probability({2, 3 - d}, lidar) <= 0.5f; }
    std::printf("plant: %d rows of cells, %d left by the fixed margin, %d by the model\n", all, fixed, model);
    CHECK(fixed == 4 and model >= 7);

    // bare wall seen with exactly the stated variances: the share left unexplained is the Gaussian's own tail beyond the reach
    std::mt19937 g(1);
    const float s = std::sqrt(w.at({2, 3}).var + lidar);
    std::normal_distribution<float> n(0.0f, s);
    int in = 0, left = 0;
    for (int i = 0; i < 200000; ++i) { const float d = n(g); if (d < 0) continue; ++in; left += w.probability({2, 3 - d}, lidar) <= 0.5f; }
    const double tail = std::erfc(r / s / std::sqrt(2.0)), got = double(left) / in;
    std::printf("bare wall: %.4f of the points left unexplained, %.4f expected\n", got, tail);
    CHECK(std::abs(got - tail) < 0.15 * tail);

    // nothing published about the outline's uncertainty: not usable, never sharp
    auto none = w; none.edge_cov.clear();
    CHECK(not none.usable());
    none.edge_cov.assign(9, 0.0f);
    CHECK(not none.usable());
    std::printf("test_wall_explanation: all passed\n");
}
