// class_flip_replay_test — two live recordings on which one update turned the class factor of existence against a good object
// (12-27; LIKELIHOOD.md §4). Run: ./class_flip_replay_test FIXTURE_DIR
//  (1) offset_support_table_66 (tourET): the LiDAR channel measures θ + B_L b, and its shared size offset b took the depth it read
//      through 0 (0.57 m → −0.008 m). On a part of negative extent the beam's yaw gradient is not a derivative of anything (2e14);
//      the move statistic read it as a displacement of 1e10 m, the learned size volatility became e^42 m² per period, and the next
//      predict put the size back at the class prior. The support (extents > 0) must hold for what each channel measures.
//  (2) capped_mean_chair_342 (tourES): updates that stop at the iteration cap keep the moved mean and no information. Dividing the
//      class prior out of the next posterior read that move as data of almost no precision: Λ −5.0 on a chair.
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include "countable_replay.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct Seen { int updates = 0, against = 0; float worst = INFINITY, omega = -INFINITY; };
static Seen run(const std::string& path)
{
    Seen s;
    rc::replay::Reader r;
    if (not r.open(path)) { std::printf("FAIL cannot open %s\n", path.c_str()); ++bad; return s; }
    rc::CountableBelief b;
    rc::replay::play(r, b, [&](const rc::replay::UpdateEv&, const rc::CountableBelief& q, float)
    {
        ++s.updates;
        const float lam = rc::countable::class_log_evidence(q.size_likelihood(), q.params().class_shape_prior(), q.params().class_alt_std_m);
        s.worst = std::min(s.worst, lam);
        // the class factor removes when logit(0.8) + Λ < 0 (cardinality and exclusion are 0 for a lone object)
        if (q.last_gn_converged() and lam < -std::log(4.0f)) ++s.against;
        s.omega = std::max(s.omega, q.log_volatility().segment<3>(2).maxCoeff());
    }, [](const auto&, const auto&) {});
    return s;
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::string dir = argc > 1 ? argv[1] : "fixtures/class_flip";
    const Seen a = run(dir + "/offset_support_table_66.bin"), c = run(dir + "/capped_mean_chair_342.bin");
    std::printf("  table_66:  %d updates, worst class evidence %.2f, largest log size volatility %.2f\n", a.updates, a.worst, a.omega);
    std::printf("  chair_342: %d updates, worst class evidence %.2f, %d against\n", c.updates, c.worst, c.against);
    CHECK(a.updates == 27);
    CHECK(a.omega < 0.0f);      // above 0 the size would diffuse by more than 1 m² every 0.1 s
    CHECK(c.updates == 5);
    CHECK(c.against == 0);
    std::printf(bad ? "class_flip_replay_test: %d FAILED\n" : "class_flip_replay_test: OK\n", bad);
    return bad != 0;
}
