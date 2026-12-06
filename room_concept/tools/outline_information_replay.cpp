// Build (from room_concept/):
//   g++ -std=c++23 -O2 -Isrc -I/usr/include/eigen3 tools/outline_information_replay.cpp -o /tmp/oir
// Run:  /tmp/oir <run>/refine_input.bin [model_sigma = 0.02]
//
// Replays the refiner's EXACT recorded inputs (step_layout_refiner's tmp/refine_input.bin: ts, published polygon, surface
// cells + posteriors, free cells + posteriors) through LayoutRefiner::edge_information and the rotation projection, and
// prints per record the per-edge published sigma (statistical + model term) as room_concept would write it.
#include "layout_refiner.h"

#include <cstdio>
#include <fstream>
#include <print>

namespace
{
template <class T> bool get(std::ifstream& f, T& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v))); }
bool pts(std::ifstream& f, std::vector<Eigen::Vector2f>& P, std::vector<float>* c)
{
    std::uint32_t n = 0; if (not get(f, n)) return false;
    P.resize(n); if (c) c->resize(n);
    for (std::uint32_t i = 0; i < n; ++i)
    {
        if (not get(f, P[i].x()) or not get(f, P[i].y())) return false;
        if (c and not get(f, (*c)[i])) return false;
    }
    return true;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) { std::println("usage: {} refine_input.bin [model_sigma]", argv[0]); return 2; }
    const float sm = argc > 2 ? std::strtof(argv[2], nullptr) : 0.02f, s2 = sm * sm;
    std::ifstream f(argv[1], std::ios::binary);
    rc::refine::LayoutRefiner R;
    std::int64_t ts = 0, t0 = -1; int rec = 0;
    std::println("rec  t_s  verts surf | per edge: L m, sigma_off cm (stat only), sigma_phi deg (stat only); '-' = no evidence");
    while (get(f, ts))
    {
        std::vector<Eigen::Vector2f> poly, surf, fr; std::vector<float> cs, cf;
        if (not pts(f, poly, nullptr) or not pts(f, surf, &cs) or not pts(f, fr, &cf)) break;
        if (t0 < 0) t0 = ts;
        const auto I = R.edge_information(poly, surf, cs);
        const auto C = rc::outline::covariance_without_rotation(poly, I);
        std::print("{:3d} {:5.0f} {:3d} {:5d} |", rec++, (ts - t0) / 1000.0, poly.size(), surf.size());
        for (std::size_t k = 0; k < poly.size(); ++k)
        {
            const float L = (poly[(k + 1) % poly.size()] - poly[k]).norm();
            if (not C[k].allFinite()) { std::print(" [{:.2f} -]", L); continue; }
            const float so = std::sqrt(std::max(0.f, C[k](0, 0))), sp = std::sqrt(std::max(0.f, C[k](1, 1)));
            std::print(" [{:.2f} {:.2f} {:.2f}]", L, 100.f * so, sp * 57.2958f);
        }
        std::println("   model: sigma_off {:.1f} cm", 100.f * sm);
        (void)s2;
    }
    return 0;
}
