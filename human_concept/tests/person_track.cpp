// Where a person is, seen or not (person_track.h). Plain asserts: built with -UNDEBUG by cpp/CMakeLists.txt.
#include "person_track.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
using namespace rc::human;
using Eigen::Vector2f, Eigen::Matrix2f;

namespace
{
constexpr double kFrame = 0.05;                                  // 20 Hz skeletons
const Matrix2f kR = 0.12f * 0.12f * Matrix2f::Identity();
const View kFacing{.camera = {-3.f, 0.f}, .heading = 0.f, .half_fov = 0.9f};              // looks along +x, at the origin
const View kBehind{.camera = {-3.f, 0.f}, .heading = std::numbers::pi_v<float>, .half_fov = 0.9f};

struct Walk { PersonTrack track; double t; Eigen::Vector2f velocity_rms; };

// `seconds` at velocity v from the origin, observed with 0.05 m of noise. velocity_rms: error over the last 2 s, per axis.
Walk walk(Vector2f v, double seconds)
{
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.f, 0.05f);
    PersonTrack track;
    double t = 0.;
    Vector2f sum = Vector2f::Zero();
    int n = 0;
    for (; t < seconds; t += kFrame)
    {
        const Vector2f xy = v * static_cast<float>(t) + Vector2f(noise(rng), noise(rng));
        track.observe(t, xy, kR);
        if (t > seconds - 2.) { sum += (track.state(t).tail<2>() - v).cwiseAbs2(); ++n; }
    }
    return {track, t - kFrame, (sum / static_cast<float>(n)).cwiseSqrt()};
}

// Seconds of misses until the person counts as lost.
double seconds_until_lost(PersonTrack track, double t0, const View& view)
{
    double t = t0;
    while (track.here() >= 0.5f and t < t0 + 60.) { t += kFrame; track.miss(t, view); }
    return t - t0;
}
}

int main()
{
    // not started: nothing to say, and a miss of nobody is harmless
    PersonTrack none;
    none.miss(1., kFacing);
    assert(not none.started() and none.here() == 0.f);

    const auto w = walk({0.8f, 0.f}, 3.);
    std::cout << "walking: velocity rms " << w.velocity_rms.transpose() << '\n';
    assert(w.track.started() and w.velocity_rms.maxCoeff() < 0.2f);

    const auto s = walk({0.f, 0.f}, 5.);
    std::cout << "standing: velocity rms " << s.velocity_rms.transpose() << '\n';
    assert(s.velocity_rms.maxCoeff() < 0.15f);

    // The walk goes on for a while, not for ever.
    const float x0 = w.track.state(w.t).x();
    const float x1 = w.track.state(w.t + 1.).x() - x0, x20 = w.track.state(w.t + 20.).x() - x0;
    std::cout << "predicted advance: 1 s " << x1 << " m, 20 s " << x20 << " m\n";
    assert(x1 > 0.4f and x1 < 0.8f and x20 > x1 and x20 < 1.5f);

    // The uncertainty grows and stays a covariance.
    const auto c0 = w.track.covariance(w.t), c2 = w.track.covariance(w.t + 2.);
    assert(c2(0, 0) > c0(0, 0) and c2(1, 1) > c0(1, 1));
    assert(c2.isApprox(c2.transpose()));
    assert(Eigen::SelfAdjointEigenSolver<Eigen::Matrix4f>(c2).eigenvalues().minCoeff() > 0.f);

    // Lost: soon when the camera looks at the place, late when it looks away.
    const double facing = seconds_until_lost(s.track, s.t, kFacing), behind = seconds_until_lost(s.track, s.t, kBehind);
    std::cout << "lost after: facing " << facing << " s, looking away " << behind << " s\n";
    assert(s.track.here() == 1.f);
    assert(facing > 2. and facing < 5.);      // outlives the 1.9 s dropout measured in avatar run-01
    assert(behind > 5. and behind < 20.);

    // No camera frames at all (the detector died): the chance of leaving still counts. And counting it between two
    // frames, on a clock that runs ahead of them, does not hide the misses.
    auto blind = s.track, mixed = s.track, plain = s.track;
    blind.elapse(s.t + 5.);
    assert(blind.here() > 0.5f);
    blind.elapse(s.t + 20.);
    assert(blind.here() < 0.5f);
    for (int i = 1; i <= 40; ++i)
    {
        plain.miss(s.t + i * kFrame, kFacing);
        mixed.elapse(s.t + i * kFrame + 0.2);
        mixed.miss(s.t + i * kFrame, kFacing);
    }
    std::cout << "2 s of misses: " << plain.here() << ", with a clock 0.2 s ahead " << mixed.here() << '\n';
    assert(mixed.here() < plain.here() and mixed.here() > plain.here() - 0.06f);   // the extra 0.2 s of leaving, amplified by the misses

    // Seen again: here, and at the place seen.
    auto back = s.track;
    double t = s.t;
    for (int i = 0; i < 200; ++i) { t += kFrame; back.miss(t, kFacing); }
    assert(back.here() < 0.5f);
    t += kFrame;
    back.observe(t, {2.f, 1.f}, kR);
    assert(back.here() == 1.f and (back.state(t).head<2>() - Vector2f(2.f, 1.f)).norm() < 0.15f);

    // A repeated, earlier or broken observation changes nothing.
    auto same = s.track;
    same.observe(s.t, {5.f, 5.f}, kR);
    same.observe(s.t - 1., {5.f, 5.f}, kR);
    same.observe(s.t + 1., {std::numeric_limits<float>::quiet_NaN(), 0.f}, kR);
    same.miss(s.t, kFacing);
    same.miss(s.t - 1., kFacing);
    assert(same.state(s.t) == s.track.state(s.t) and same.here() == 1.f);
    assert(same.state(s.t - 5.).allFinite() and same.covariance(s.t).allFinite());
    std::cout << "person_track: all passed\n";
}
