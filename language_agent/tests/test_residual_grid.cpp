// residual_grid.h: clusters of the residual grid node, persistent ids, "gone", pos_cov.
#include "../src/residual_grid.h"

#include <cstdio>
#include <cstdlib>

using namespace rc::chat::residual_grid;

#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
static constexpr float C = 0.1f;

// cell (i,j) centre at ((i+.5)C, (j+.5)C) with the lattice origin at 0
static void add(std::vector<float>& v, int i, int j, float z = 0.4f)
{ v.insert(v.end(), {(static_cast<float>(i) + 0.5f) * C, (static_cast<float>(j) + 0.5f) * C, z}); }
static void rect(std::vector<float>& v, int i0, int j0, int ni, int nj, float z = 0.4f)
{ for (int i = 0; i < ni; ++i) for (int j = 0; j < nj; ++j) add(v, i0 + i, j0 + j, z); }
static bool near(float a, float b, float t = 1e-4f) { return std::abs(a - b) < t; }

static void test_two_blobs()
{
    std::vector<float> v;
    rect(v, 0, 0, 4, 2, 0.3f);      // 0.4 x 0.2 m
    rect(v, 20, 10, 3, 3, 0.9f);    // 0.3 x 0.3 m, far apart
    add(v, 50, 50);                 // a lone cell: below kMinCells
    const auto cs = cluster(v, C);
    CHECK(cs.size() == 2);
    const auto& a = cs[0].n_cells == 8 ? cs[0] : cs[1];
    const auto& b = cs[0].n_cells == 8 ? cs[1] : cs[0];
    CHECK(a.n_cells == 8 and b.n_cells == 9);
    CHECK(near(a.centre.x(), 0.2f) and near(a.centre.y(), 0.1f));
    CHECK(near(a.w, 0.4f) and near(a.d, 0.2f) and near(a.h, 0.3f));
    CHECK(near(b.centre.x(), 2.15f) and near(b.centre.y(), 1.15f));
    CHECK(near(b.w, 0.3f) and near(b.d, 0.3f) and near(b.h, 0.9f));
}

static void test_l_shape_and_diagonal()
{
    std::vector<float> v;
    rect(v, 0, 0, 5, 1); rect(v, 0, 1, 1, 4);   // an L
    CHECK(cluster(v, C).size() == 1);
    std::vector<float> dg;                       // touching only at corners: 8-connectivity joins them
    add(dg, 0, 0); add(dg, 1, 1); add(dg, 2, 2);
    CHECK(cluster(dg, C).size() == 1);
    std::vector<float> gap; add(gap, 0, 0); add(gap, 0, 1); add(gap, 0, 3); add(gap, 0, 4);   // one empty cell between
    CHECK(cluster(gap, C).size() == 2);
}

static void test_ids_persist()
{
    Tracker tr;
    std::vector<float> v0;
    rect(v0, 0, 0, 4, 3); rect(v0, 30, 0, 3, 3);
    auto c0 = cluster(v0, C); tr.assign(c0);
    std::map<int, std::uint64_t> by_n; for (const auto& c : c0) by_n[c.n_cells] = c.id;
    CHECK(by_n[12] != by_n[9] and by_n[12] != 0 and by_n[9] != 0);
    std::vector<float> v1;   // both shifted by one cell
    rect(v1, 1, 0, 4, 3); rect(v1, 31, 0, 3, 3);
    auto c1 = cluster(v1, C); tr.assign(c1);
    for (const auto& c : c1) CHECK(c.id == by_n[c.n_cells]);
    std::vector<float> v2;   // the second blob goes away and comes back: it is new, never a reused id
    rect(v2, 1, 0, 4, 3);
    auto c2 = cluster(v2, C); tr.assign(c2);
    CHECK(c2.size() == 1 and c2[0].id == by_n[12]);
    std::vector<float> v3 = v2; rect(v3, 30, 0, 3, 3);
    auto c3 = cluster(v3, C); tr.assign(c3);
    for (const auto& c : c3) if (c.n_cells == 9) CHECK(c.id != by_n[9] and c.id != by_n[12]);
}

static void test_gone()
{
    std::vector<float> v; rect(v, 10, 10, 4, 4);
    const auto cs = cluster(v, C);
    const float x = cs[0].centre.x(), y = cs[0].centre.y();
    CHECK(not gone(cs, x, y));
    std::vector<float> other; rect(other, 40, 40, 3, 3);
    CHECK(gone(cluster(other, C), x, y));          // it vanished, something else is elsewhere
    CHECK(gone({}, x, y));
    // an L's centre can fall outside its cells; the oriented box still holds it
    std::vector<float> l; rect(l, 0, 0, 6, 1); rect(l, 0, 1, 1, 5);
    const auto lc = cluster(l, C);
    CHECK(not gone(lc, lc[0].centre.x(), lc[0].centre.y()));
}

static void test_cov_shrinks()
{
    // the same 0.8 x 0.8 m footprint sampled by more cells: the centre is known better
    float prev = 1e9f;
    for (const float cell : {0.4f, 0.2f, 0.1f, 0.05f})
    {
        const int n = static_cast<int>(std::lround(0.8f / cell));
        std::vector<float> v;
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
            v.insert(v.end(), {(static_cast<float>(i) + 0.5f) * cell, (static_cast<float>(j) + 0.5f) * cell, 0.5f});
        const auto cs = cluster(v, cell);
        CHECK(cs.size() == 1);
        const float var = cs[0].pos_cov(0, 0);
        CHECK(var < prev);
        prev = var;
    }
}

int main()
{
    test_two_blobs(); test_l_shape_and_diagonal(); test_ids_persist(); test_gone(); test_cov_shrinks();
    std::puts("test_residual_grid OK");
}
