// ResidualWatch: a residual cluster is raised once its own posterior says it is localised to within itself.
#include "../src/residual_watch.h"

#include <cstdio>
#include <cstdlib>

using rc::chat::ResidualObs;
using rc::chat::ResidualWatch;

#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static ResidualObs obs(std::uint64_t id, float sd, float w = 0.5f, float d = 0.8f)
{
    ResidualObs o{};
    o.id = id; o.name = "residual_" + std::to_string(id); o.w = w; o.d = d; o.h = 0.5f;
    o.pos_cov = Eigen::Matrix2f::Identity() * sd * sd;
    return o;
}

static void test_localised_twice_is_candidate()
{
    ResidualWatch w;
    w.update({obs(1, 0.1f)}, 1000);
    CHECK(not w.candidate().has_value());          // one update is not enough
    w.update({obs(1, 0.1f)}, 2000);
    CHECK(w.candidate().has_value() and w.candidate()->id == 1);
}

static void test_spread_is_not_candidate()
{
    ResidualWatch w;                                // std 0.6 m on a 0.5 m smaller side
    for (int i = 0; i < 5; ++i) w.update({obs(1, 0.6f, 0.5f, 0.8f)}, 1000 * (i + 1));
    CHECK(not w.candidate().has_value());
    // a spike in the middle resets the streak
    ResidualWatch v;
    v.update({obs(2, 0.1f)}, 1000);
    v.update({obs(2, 0.6f)}, 2000);
    v.update({obs(2, 0.1f)}, 3000);
    CHECK(not v.candidate().has_value());
}

static void test_parked_never_raised()
{
    ResidualWatch w;
    w.update({obs(1, 0.1f)}, 1000);
    w.update({obs(1, 0.1f)}, 2000);
    CHECK(w.candidate().has_value());
    w.park(1);
    CHECK(not w.candidate().has_value());
    w.update({obs(1, 0.1f)}, 3000);
    CHECK(not w.candidate().has_value());
}

static void test_busy_suppresses()
{
    ResidualWatch w;
    w.set_busy(true);
    w.update({obs(1, 0.1f)}, 1000);
    w.update({obs(1, 0.1f)}, 2000);
    CHECK(not w.candidate().has_value());
    w.set_busy(false);
    CHECK(w.candidate().has_value());
}

static void test_bigger_first()
{
    ResidualWatch w;                                // a 2-cell speckle seen first, a 200-cell blob seen later
    auto speckle = obs(1, 0.1f); speckle.n_cells = 2;
    auto blob = obs(2, 0.1f); blob.n_cells = 200;
    w.update({speckle}, 1000);
    w.update({speckle, blob}, 2000);
    w.update({speckle, blob}, 3000);
    CHECK(w.candidate().has_value() and w.candidate()->id == 2);
}

static void test_oldest_first()
{
    ResidualWatch w;
    w.update({obs(7, 0.1f)}, 1000);   // equal cell counts: the older one goes first
    w.update({obs(7, 0.1f), obs(3, 0.1f)}, 2000);
    w.update({obs(7, 0.1f), obs(3, 0.1f)}, 3000);
    CHECK(w.candidate().has_value() and w.candidate()->id == 7);   // 7 seen first, though id 3 is smaller
    w.park(7);
    CHECK(w.candidate().has_value() and w.candidate()->id == 3);
}

int main()
{
    test_localised_twice_is_candidate();
    test_spread_is_not_candidate();
    test_parked_never_raised();
    test_busy_suppresses();
    test_bigger_first();
    test_oldest_first();
    std::puts("test_residual_watch OK");
}
