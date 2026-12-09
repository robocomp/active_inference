// PF3: DoorBelief::phi_field_loglik's REACH PREFILTER is exact. The prefilter skips the per-cell slab test of a ray that the
// leaf hypothesis cannot meet in ANY cell of a block of nuisance cells (it bounds every cell's leaf box by one enclosing box);
// such a ray's density is the wall's, which is what the skipped test would have returned.
//
// Two checks (review I2):
//  (1) THE INVARIANT, directly: on the reference path (FieldNuisance::exhaustive_leaf) the field counts every (hypothesis,
//      cell, ray) whose slab test hits the leaf and those among them the bound had excluded (FieldResult::n_reach_hits /
//      n_reach_violations). The prefilter is exact iff violations == 0. Asserted on every scene.
//  (2) THE RESULT: the prefiltered result equals the reference — counts and MAP cells bit for bit, the curves up to the order
//      of the double additions (the fast path sums each cell's wall terms once and adds the candidates' corrections).
//
// Scenes: (a) the synthetic doorway of test_door_phi_stability (0.11 m wall, 1.0 m doorway, a 2.1 m leaf at several angles,
// both swings, both hinges), scanned by a bpearl-like dome from viewpoints far, near, inside the doorway and beyond it; the
// nuisances as DoorFitter::estimate_phi sets them, plus the room-wall common mode and the leaf-depth nuisance (DR1); the
// hinge/swing hypotheses on and off. (b) DETERMINISTIC GRAZING RAYS: aimed at the hinge lines (both jambs), the free edge of
// every hypothesis angle (both hinges, both swings), the top and bottom edges and the ±thickness faces, each at sub-mm to mm
// offsets — the rays a too-tight bound would drop. The nuisance grid places these edges at every block's boundary cells too.
//
// Build: CMake target test_door_phi_field_reach (tests/CMakeLists.txt). Run from door_concept/.
#include <limits>
#include <type_traits>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <print>
#include <random>
#include <string>
#include <vector>

#include "../src/door_belief.h"
#include "../src/door_phi_posterior.h"

using V2 = Eigen::Vector2f;
using V3 = Eigen::Vector3f;

namespace
{
int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what)
{
    ++g_checks;
    if (not ok) { ++g_fail; std::println("  [FAIL] {}", what); }
}

struct Box { V2 c; V2 ex; float hx, hy, z0, z1; };
Box aabb(float x0, float x1, float y0, float y1, float z0, float z1)
{ return {V2(0.5f * (x0 + x1), 0.5f * (y0 + y1)), V2(1, 0), 0.5f * (x1 - x0), 0.5f * (y1 - y0), z0, z1}; }
float ray_box(const V3& o, const V3& u, const Box& b)
{
    const V2 ey(-b.ex.y(), b.ex.x());
    const V3 c(b.c.x(), b.c.y(), 0.5f * (b.z0 + b.z1));
    const V3 ax[3] = {V3(b.ex.x(), b.ex.y(), 0), V3(ey.x(), ey.y(), 0), V3(0, 0, 1)};
    const float h[3] = {b.hx, b.hy, 0.5f * (b.z1 - b.z0)};
    const V3 d = c - o;
    float tmin = 0, tmax = 1e9f;
    for (int i = 0; i < 3; ++i)
    {
        const float e = ax[i].dot(d), f = ax[i].dot(u);
        if (std::abs(f) > 1e-7f)
        {
            float t1 = (e - h[i]) / f, t2 = (e + h[i]) / f;
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1); tmax = std::min(tmax, t2);
            if (tmin > tmax) return -1;
        }
        else if (-e - h[i] > 0 or -e + h[i] < 0) return -1;
    }
    return tmin > 0 ? tmin : -1;
}

struct Scene
{
    float T = 0.11f, W = 1.0f, H = 2.1f, phi = 1.2f, swing = -1.0f;
    bool hinge_far = false;
    std::vector<Box> boxes() const
    {
        std::vector<Box> b;
        b.push_back(aabb(-6, 0, -T, 0, 0, 3));
        b.push_back(aabb(W, 6, -T, 0, 0, 3));
        b.push_back(aabb(0, W, -T, 0, H, 3));
        b.push_back(aabb(-6, 6, -4.2f, -4.0f, 0, 3));
        b.push_back(aabb(-3.2f, -3.0f, -4.2f, -T, 0, 3));
        b.push_back(aabb(4.0f, 4.2f, -4.2f, -T, 0, 3));
        b.push_back(aabb(-3.2f, -3.0f, 0, 4.0f, 0, 3));   // room_2's side walls (the room walls of the field)
        b.push_back(aabb(4.0f, 4.2f, 0, 4.0f, 0, 3));
        const float y_h = swing < 0 ? -T : 0.0f;
        const V2 dir(hinge_far ? -std::cos(phi) : std::cos(phi), swing * std::sin(phi));
        const float lw = W - 0.01f;
        b.push_back({V2(hinge_far ? W : 0.0f, y_h) + 0.5f * lw * dir, dir, 0.5f * lw, 0.02f, 0.01f, H - 0.01f});
        return b;
    }
};

std::vector<V3> scan(const Scene& s, const V3& o, std::mt19937& rng)
{
    std::normal_distribution<float> n(0, 0.01f);
    const auto bx = s.boxes();
    std::vector<V3> pts;
    for (int a = 0; a < 360; ++a)
        for (int e = 0; e < 24; ++e)
        {
            const float az = static_cast<float>(a) * std::numbers::pi_v<float> / 180.f;
            const float el = -static_cast<float>(e) * (90.f / 23.f) * std::numbers::pi_v<float> / 180.f;
            const V3 u(std::cos(el) * std::cos(az), std::cos(el) * std::sin(az), std::sin(el));
            float t = 50;
            if (u.z() < -1e-6f) t = std::min(t, -o.z() / u.z());
            for (const auto& b : bx) { const float tb = ray_box(o, u, b); if (tb > 0) t = std::min(t, tb); }
            if (t > 8.0f) continue;
            pts.push_back(o + (t + n(rng)) * u);
        }
    return pts;
}

rc::DoorBelief make_belief(float slide, float swing, rc::door::HingeSide hinge, float recess)
{
    rc::DoorBeliefParams p;
    p.wall_O = {-2, 0}; p.wall_u = {1, 0}; p.thickness = 0.05f; p.floor_z = 0;
    p.leaf = {0, hinge, swing};
    rc::DoorBelief b({2.0f + slide, 1.0f, 2.1f}, p);
    if (recess != 0.0f) { auto st = b.state(); st.d = recess; b.set_state(st); }
    return b;
}

// The fast path regroups the double sum (base sum + candidate corrections), so its values equal the reference up to the
// order of double additions. Measured on these scenes and reported; asserted against a bound derived from double rounding:
// |Δ| ≤ 1e-9 · (1 + |value|) on every log-likelihood (the sums are ~1e3 nats; double rounding of 400 terms is ~1e-13 of that).
long g_hits = 0, g_viol = 0;   // reach invariant: slab hits / those outside the bound (reference path)
double g_max_abs = 0.0;
int g_bit_equal = 0, g_fields = 0;
template <class A, class B> bool close_curve(const std::vector<std::pair<A, B>>& x, const std::vector<std::pair<A, B>>& y)
{
    if (x.size() != y.size()) return false;
    bool ok = true;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        ++g_fields;
        const double a = static_cast<double>(x[i].second), b = static_cast<double>(y[i].second);
        if (x[i].first != y[i].first) ok = false;
        if (a == b) { ++g_bit_equal; continue; }
        const double d = std::abs(a - b);
        g_max_abs = std::max(g_max_abs, d);
        // a float curve value differs by at most a rounding step of the float it is cast to
        const double tol = 1e-9 * (1.0 + std::abs(b)) + (std::is_same_v<B, float> ? 2.0 * std::numeric_limits<float>::epsilon() * (1.0 + std::abs(b)) : 0.0);
        if (not (d <= tol)) ok = false;
    }
    return ok;
}
bool close_result(const rc::DoorBelief::FieldResult& a, const rc::DoorBelief::FieldResult& b)
{
    return close_curve(a.loglik, b.loglik) and close_curve(a.loglik_other, b.loglik_other) and close_curve(a.loglik_swing, b.loglik_swing)
       and close_curve(a.loglik_both, b.loglik_both) and close_curve(a.lat_loglik, b.lat_loglik)
       and a.n_inf == b.n_inf and a.beta == b.beta and a.rho == b.rho   // computed from the per-ray terms directly: bit-identical
       and a.lat_map == b.lat_map and a.depth_map == b.depth_map and a.n_rays == b.n_rays;
}
}  // namespace

int main()
{
    constexpr float PHI_MIN = 0.0f, PHI_MAX = 2.0944f;
    constexpr int NSTEP = 25;
    std::mt19937 rng(7);
    const std::vector<V3> origins = {{0.5f, 3.0f, 0.67f}, {1.6f, 1.2f, 0.67f}, {0.45f, 0.3f, 0.67f},   // far, oblique, at the doorway
                                     {0.5f, -0.05f, 0.67f}, {0.2f, -1.0f, 0.67f}, {-1.5f, 0.6f, 0.67f}}; // IN the doorway, beyond it, beside it
    double t_fast = 0.0, t_slow = 0.0;
    int cases = 0;
    for (const float phi : {0.0f, 0.6f, 1.57f, 2.0f})
        for (const float swing : {-1.0f, 1.0f})
            for (const bool hinge_far : {false, true})
                for (const auto& o : origins)
                {
                    Scene sc; sc.phi = phi; sc.swing = swing; sc.hinge_far = hinge_far;
                    const auto pts = scan(sc, o, rng);
                    for (const int variant : {0, 1, 2, 3})
                    {
                        // variant 0: the plain field; 1: + other hinge/swing; 2: + room walls with their common mode;
                        // 3: + the leaf-depth nuisance (DR1) and a slid, recessed belief.
                        const auto b = make_belief(variant == 3 ? 0.12f : 0.0f, swing, hinge_far ? rc::door::HingeSide::Far
                                                                                                  : rc::door::HingeSide::Near,
                                                   variant == 3 ? 0.08f : 0.0f);
                        auto nz = rc::door::phi_field_nuisance(b.aperture());
                        nz.lat_sigma = std::sqrt(std::max(1e-8f, b.covariance()(0, 0)));
                        nz.other_hinge = nz.other_swing = variant >= 1;
                        if (variant >= 2)
                        {
                            const std::vector<V2> poly = {{-3.0f, 0.0f}, {4.0f, 0.0f}, {4.0f, 4.0f}, {-3.0f, 4.0f}};
                            nz.room_walls = rc::door::room_walls_beside(b.aperture(), poly, nz.depth_lo, nz.depth_hi);
                            nz.room_wall_sigma = 0.03f;
                            std::tie(nz.wall_seg_lo, nz.wall_seg_hi) = rc::door::door_wall_segment(b.aperture(), poly, nz.depth_lo, nz.depth_hi);
                        }
                        if (variant == 3) { nz.leaf_depth_sd = 0.06f; nz.wall_depth_sd = 0.03f; }
                        const auto sel = rc::door::select_doorway_rays(b.aperture(), o, pts, std::max(-nz.lat_lo, nz.lat_hi), 1.0f);
                        if (sel.rays.endpoints.empty()) continue;
                        auto nz_ex = nz;
                        nz_ex.exhaustive_leaf = true;
                        auto t0 = std::chrono::steady_clock::now();
                        const auto fast = b.phi_field_loglik(sel.rays, PHI_MIN, PHI_MAX, NSTEP, nz);
                        t_fast += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        t0 = std::chrono::steady_clock::now();
                        const auto slow = b.phi_field_loglik(sel.rays, PHI_MIN, PHI_MAX, NSTEP, nz_ex);
                        t_slow += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        ++cases;
                        check(not fast.loglik.empty(), std::format("phi {} swing {} hinge_far {} origin ({},{}) variant {}: a curve",
                                                                   phi, swing, hinge_far, o.x(), o.y(), variant));
                        g_hits += slow.n_reach_hits; g_viol += slow.n_reach_violations;
                        check(slow.n_reach_violations == 0, std::format("phi {} swing {} hinge_far {} origin ({},{}) variant {}: no slab hit "
                                                                      "outside the reach bound ({} of {})", phi, swing, hinge_far, o.x(), o.y(),
                                                                      variant, slow.n_reach_violations, slow.n_reach_hits));
                        check(close_result(fast, slow), std::format("phi {} swing {} hinge_far {} origin ({},{}) variant {}: equal to the reference "
                                                                   "(rays {})", phi, swing, hinge_far, o.x(), o.y(), variant, fast.n_rays));
                    }
                }
    // ── (b) grazing rays ──
    int graze_calls = 0;
    long graze_hits = 0;
    {
        const float H = 2.1f, half_t = 0.025f;   // the belief's leaf height and half thickness (make_belief: thickness 0.05)
        const std::vector<float> dl = {-3e-3f, -1e-3f, -3e-4f, -1e-4f, 0.0f, 1e-4f, 3e-4f, 1e-3f, 3e-3f};
        std::vector<V3> targets;
        for (const float xj : {0.0f, 1.0f})   // hinge lines at both jambs, across the depth span and the faces
            for (const float y : {-0.08f, -half_t, 0.0f, half_t, 0.08f})
                for (const float z : {0.05f, 1.0f, H})
                    for (const float d : dl) targets.emplace_back(xj + d, y, z);
        for (int k = 0; k < NSTEP; ++k)   // each hypothesis angle's free edge, top/bottom corners and thickness faces
        {
            const float phi = PHI_MIN + (PHI_MAX - PHI_MIN) * static_cast<float>(k) / static_cast<float>(NSTEP - 1);
            for (const bool far : {false, true})
                for (const float sw : {-1.0f, 1.0f})
                {
                    const V2 hinge(far ? 1.0f : 0.0f, 0.0f);
                    const V2 a(far ? -std::cos(phi) : std::cos(phi), sw * std::sin(phi));
                    const V2 nrm(-a.y(), a.x());
                    for (const float along : {0.5f, 1.0f})
                        for (const float face : {-half_t, half_t})
                            for (const float z : {0.0f, 1.0f, H})
                                for (const float d : {-1e-3f, 0.0f, 1e-3f})
                                {
                                    const V2 p = hinge + (along + d) * a + (face + d) * nrm;
                                    targets.emplace_back(p.x(), p.y(), z + d);
                                }
                }
        }
        const std::vector<V3> g_origins = {{0.5f, 2.0f, 0.67f}, {0.5f, -0.05f, 0.67f}, {1.4f, 0.6f, 0.67f}, {0.3f, -1.5f, 0.67f}};
        for (const float swing : {-1.0f, 1.0f})
            for (const bool hinge_far : {false, true})
                for (const int variant : {1, 3})
                {
                    const auto b = make_belief(variant == 3 ? 0.12f : 0.0f, swing, hinge_far ? rc::door::HingeSide::Far
                                                                                              : rc::door::HingeSide::Near,
                                               variant == 3 ? 0.08f : 0.0f);
                    auto nz = rc::door::phi_field_nuisance(b.aperture());
                    nz.lat_sigma = std::sqrt(std::max(1e-8f, b.covariance()(0, 0)));
                    nz.other_hinge = nz.other_swing = true;
                    if (variant == 3) { nz.leaf_depth_sd = 0.06f; nz.wall_depth_sd = 0.03f; }
                    auto nz_ex = nz;
                    nz_ex.exhaustive_leaf = true;
                    for (const auto& o : g_origins)
                        for (std::size_t c0 = 0; c0 < targets.size(); c0 += 400)   // max_rays: no stride inside a chunk
                        {
                            rc::ai::LidarRays rays;
                            rays.origin = o;
                            for (std::size_t j = c0; j < std::min(targets.size(), c0 + 400); ++j)
                            {
                                const V3 v = targets[j] - o;
                                const float r = v.norm();
                                if (r < 0.05f) continue;
                                rays.endpoints.push_back(o + (r + 1.0f) / r * v);   // the return 1 m beyond the edge
                            }
                            const auto fast = b.phi_field_loglik(rays, PHI_MIN, PHI_MAX, NSTEP, nz);
                            const auto slow = b.phi_field_loglik(rays, PHI_MIN, PHI_MAX, NSTEP, nz_ex);
                            ++graze_calls; graze_hits += slow.n_reach_hits; g_viol += slow.n_reach_violations;
                            check(slow.n_reach_violations == 0, std::format("grazing swing {} hinge_far {} variant {} origin ({},{}) chunk {}: "
                                                                          "no slab hit outside the reach bound ({} of {})", swing, hinge_far,
                                                                          variant, o.x(), o.y(), c0 / 400, slow.n_reach_violations, slow.n_reach_hits));
                            check(close_result(fast, slow), std::format("grazing swing {} hinge_far {} variant {} origin ({},{}) chunk {}: "
                                                                      "equal to the reference", swing, hinge_far, variant, o.x(), o.y(), c0 / 400));
                        }
                }
        check(graze_hits > 0, "grazing rays do hit leaves (the invariant was exercised)");
    }
    check(g_hits > 0, "scene rays do hit leaves (the invariant was exercised)");
    std::println("reach invariant: scenes {} slab hits, grazing {} calls {} slab hits; violations {}", g_hits, graze_calls, graze_hits, g_viol);
    std::println("test_door_phi_field_reach: {} cases, {} checks, {} failures; curve values bit-equal {}/{}, max |diff| {:.3g}; "
                 "phi_field_loglik {:.2f} ms/case fast, {:.2f} reference", cases, g_checks, g_fail, g_bit_equal, g_fields, g_max_abs,
                 t_fast / std::max(1, cases), t_slow / std::max(1, cases));
    return g_fail == 0 and cases > 0 ? 0 : 1;
}
