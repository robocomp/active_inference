#include "support_top.h"
#include <cstdio>
#include <limits>
using namespace rc::support;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static bool near(float a, float b) { return std::abs(a - b) < 1e-6f; }
int main()
{
    using V = std::vector<float>;
    const auto a = size_var_from(V{0.01f, 0.02f, 0.03f}, V{9, 9, 9});
    CHECK(a and a->published and near(a->var[0], 1e-4f) and near(a->var[1], 4e-4f) and near(a->var[2], 9e-4f));
    const auto b = size_var_from(std::nullopt, V{1e-4f, 4e-4f, 9e-4f});
    CHECK(b and near(b->var[2], 9e-4f));
    CHECK(not size_var_from(V{0.1f, 0.1f}, std::nullopt));
    CHECK(not size_var_from(V{0.1f, std::numeric_limits<float>::quiet_NaN(), 0.1f}, std::nullopt));
    CHECK(not size_var_from(V{0.1f, -0.1f, 0.1f}, std::nullopt));
    CHECK(not size_var_from(std::nullopt, std::nullopt));
    SizeVar s3; s3.var = {0, 0, 9e-4f}; s3.published = true;
    SizeVar s2; s2.var = {0, 0, 4e-4f}; s2.published = true;
    const auto t1 = top_from(0.0f, 0.75f, 0.0f, s3);
    CHECK(t1 and near(t1->mean, 0.75f) and near(t1->var, 9e-4f));
    const auto t2 = top_from(0.85f, 0.70f, 4e-4f, s2);
    CHECK(t2 and near(t2->mean, 1.55f) and near(t2->var, 8e-4f));
    CHECK(not top_from(0.0f, 0.75f, std::nullopt, std::nullopt));
    const auto t4 = top_from(0.0f, 0.75f, 2.25e-4f, std::nullopt);
    CHECK(t4 and near(t4->mean, 0.75f) and near(t4->var, 2.25e-4f));
    // Task 3: cabinet writes size_std_m = sqrt of its three variances; the shared reader gives them back, var_h = 0 included.
    for (const std::array<float, 3> v : {std::array<float, 3>{4e-4f, 9e-4f, 1.6e-3f}, std::array<float, 3>{4e-4f, 9e-4f, 0.0f}})
    {
        const auto back = size_var_from(size_std_from_var(v), V{9, 9, 9});
        for (int i = 0; i < 3; ++i) CHECK(back and std::abs(back->var[i] - v[i]) <= 1e-7f * std::max(v[i], 1e-12f) + 1e-12f);
    }
    // Cabinet RT z-variance is the BASE's (z0), not the centre's. Top variance = var(z0) + var(H) -- counted once.
    // The old centre-z publication var_zc = (var_z0 + var_z1)/4 with a published size would add var_H again.
    {
        const float var_z0 = 1e-4f, var_H = 1.6e-3f;
        SizeVar sz; sz.var = {0, 0, var_H}; sz.published = true;
        CHECK(near(top_var_z(var_z0, sz, 4.0f), var_z0 + var_H));
        const auto tb = top_from(0.0f, 0.9f, var_z0, sz);
        CHECK(tb and near(tb->var, var_z0 + var_H));
    }
    std::printf(fails ? "FAILED\n" : "support_top_test: all passed\n");
    return fails;
}
