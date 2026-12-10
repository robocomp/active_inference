// pose_uncertain_object_test.cpp — CS1(b): an object's POSITION uncertainty enters its occupancy.
// The model: object k exists with P = p, and given it exists its footprint sits at  mu + delta,  delta ~ N(0, Sigma).  So
//     P(cell c blocked by k) = p * q_c,   q_c = P(c inside footprint(mu + delta)) = (footprint * N(0, Sigma))(c)
// — the footprint CONVOLVED with the pose Gaussian — and the body touches k with probability p * max_{c covered} q_c
// (comonotone cells: one shifted rigid footprint), priced -log(1 - p q) by the same kernel OX1 uses. No cap, no gain k.
//   1. the soft occupancy's integral is conserved (the object does not shrink or grow, it is only smeared);
//   2. a larger sigma gives a wider, softer occupancy (more cells touched, fewer certain ones) and prices a body just outside
//      the box higher, a body on a small box lower — never a step;
//   3. sigma -> 0 reproduces today's hard footprint: p = 1 stamps the identical polygon, p < 1 prices the identical nats;
//   4. the anisotropy of Sigma (the off-diagonals the publisher now carries) decides WHICH side is smeared.
// Run: ./pose_uncertain_object_test
#include "../standpoint_oracle.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace
{
int failures = 0;
#define CHECK(cond, msg) do { const bool ok_ = (cond); std::printf("  [%s] %s\n", ok_ ? "ok" : "FAIL", msg); if (not ok_) ++failures; } while (0)

using V2 = Eigen::Vector2f;
using rc::standpoint::Oracle;
const rc::RobotFootprint kBody = rc::RobotFootprint::shadow();
std::vector<V2> rect(float x0, float y0, float x1, float y1) { return {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}; }

Eigen::Matrix2f iso(float sigma) { return Eigen::Matrix2f::Identity() * sigma * sigma; }

rc::ObjectObstacle obj(std::vector<V2> poly, float p, Eigen::Matrix2f cov)
{
    rc::ObjectObstacle o;
    o.polygon = std::move(poly);
    o.risk_nats = rc::object_existence_nats(p);
    o.pos_cov = cov;
    return o;
}

struct Stats { double integral = 0.0; int touched = 0, certain = 0; float peak = 0.f; };
Stats stats(const rc::standpoint::Raster& r)
{
    Stats s;
    if (r.unc_p.empty()) return s;
    const std::size_t K = r.unc_p.size();
    const std::size_t N = static_cast<std::size_t>(r.w) * r.h;
    for (std::size_t i = 0; i < N; ++i)
    {
        const float q = r.unc_q[i * K];
        s.integral += static_cast<double>(q) * r.cell * r.cell;
        s.touched += q > 1e-3f;
        s.certain += q > 0.999f;
        s.peak = std::max(s.peak, q);
    }
    return s;
}
}   // namespace

int main()
{
    const float cell = 0.05f;
    const auto room = rect(0, 0, 6, 6);
    const std::vector<std::vector<V2>> none;
    const auto box = rect(2.5f, 2.5f, 3.5f, 3.3f);          // 1.0 x 0.8 m
    const double area = 1.0 * 0.8;

    std::printf("1+2. the soft occupancy: integral conserved, wider and softer with sigma\n");
    {
        Stats prev;
        for (float sigma : {0.0f, 0.05f, 0.15f, 0.3f, 0.6f})
        {
            const rc::ObjectObstacle o = obj(box, 0.9f, iso(sigma));
            const std::vector<rc::ObjectObstacle> objs{o};
            const auto r = rc::standpoint::rasterise(room, none, none, {}, cell, 0.5f, objs);
            Stats s;
            if (sigma == 0.0f)
            {   // sigma = 0: the bit-plane path; its mass is the box's rasterisation
                std::size_t n = 0; const std::size_t N = static_cast<std::size_t>(r.w) * r.h;
                for (std::size_t i = 0; i < N; ++i) n += (r.obj_mask[i] & 1u) ? 1 : 0;
                s.integral = static_cast<double>(n) * cell * cell; s.touched = static_cast<int>(n); s.certain = static_cast<int>(n); s.peak = 1.f;
            }
            else s = stats(r);
            std::printf("      sigma %.2f: integral %.4f (box %.2f)  touched %d  certain %d  peak %.3f\n", sigma, s.integral, area, s.touched, s.certain, s.peak);
            CHECK(std::abs(s.integral - area) < 0.03 * area, "integral of the soft occupancy = the footprint's area (conserved)");
            if (sigma > 0.0f)
            {
                CHECK(s.touched > prev.touched, "wider: more cells carry some probability");
                CHECK(s.certain <= prev.certain, "softer: no more cells are certain than at the smaller sigma");
                CHECK(s.peak <= 1.0f + 1e-6f, "a probability: never above 1");
            }
            prev = s;
        }
    }

    std::printf("3. sigma -> 0 is today's hard footprint\n");
    {
        // p = 1 (hard): identical occupancy whatever pos_cov says is NOT asked for; with cov = 0 it is bit-identical to a plain obstacle.
        const std::vector<std::vector<V2>> as_obstacle{box};
        const auto a = rc::standpoint::rasterise(room, none, as_obstacle, {}, cell, 0.5f, {});
        const std::vector<rc::ObjectObstacle> hard{obj(box, 1.0f, Eigen::Matrix2f::Zero())};
        const auto b = rc::standpoint::rasterise(room, none, none, {}, cell, 0.5f, hard);
        CHECK(a.occ == b.occ, "p = 1, sigma = 0: occupancy bit-identical to the plain obstacle polygon");

        // p < 1: sigma = 1e-6 m prices exactly what sigma = 0 prices, at poses on, beside and clear of the box.
        Oracle o0(kBody, cell, 0.f), o1(kBody, cell, 0.f);
        o0.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, Eigen::Matrix2f::Zero())});
        o1.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, iso(1e-6f))});
        bool same = true;
        for (const V2& p : {V2{3.0f, 2.9f}, V2{3.0f, 2.0f}, V2{3.0f, 1.6f}, V2{2.2f, 2.9f}, V2{4.5f, 4.5f}, V2{3.9f, 2.9f}})
        {
            const float n0 = o0.nats_turning(p), n1 = o1.nats_turning(p);
            same = same and (std::isinf(n0) ? std::isinf(n1) : std::abs(n0 - n1) < 1e-4f * std::max(1.f, n0));
        }
        CHECK(same, "p = 0.9: a vanishing sigma prices the identical nats as no sigma (the old hard footprint x p)");
    }

    std::printf("2b. the price of a body beside / on the object moves continuously with sigma\n");
    {
        const V2 beside{3.0f, 2.0f};                    // clear of the box by a little more than the turn circle
        const V2 on{3.0f, 2.9f};                        // the box's centre
        const auto small_box = rect(2.85f, 2.75f, 3.15f, 3.05f);   // 0.3 x 0.3, smaller than the body
        float first_beside = -1.f, peak_beside = 0.f, last_beside = 0.f, max_on = 0.f;
        bool finite = true, below_hard = true;
        const float hard = rc::object_existence_nats(0.9f);
        for (float sigma : {1e-3f, 0.05f, 0.1f, 0.2f, 0.4f, 0.8f})
        {
            Oracle ob(kBody, cell, 0.f), oc(kBody, cell, 0.f);
            ob.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, iso(sigma))});
            oc.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(small_box, 0.9f, iso(sigma))});
            const float nb = ob.nats_turning(beside), nc = oc.nats_turning(on);
            std::printf("      sigma %.3f: beside the box %.4f nats; on the 0.3 m box %.4f nats\n", sigma, nb, nc);
            finite = finite and std::isfinite(nb) and std::isfinite(nc);
            below_hard = below_hard and nb <= hard + 1e-5f and nc <= hard + 1e-5f;
            if (first_beside < 0.f) first_beside = nb;
            peak_beside = std::max(peak_beside, nb); last_beside = nb; max_on = std::max(max_on, nc);
        }
        CHECK(finite, "soft all the way: no step to infinity at any sigma (p < 1)");
        CHECK(below_hard, "never dearer than the hard footprint's -log(1-p): sigma spreads the risk, it cannot add any");
        CHECK(peak_beside > first_beside + 0.1f, "a body beside the box starts to pay once the object might be nearer");
        CHECK(last_beside < peak_beside, "...and pays less again when sigma is so wide the mass is spread thin (no wall)");
        CHECK(max_on <= hard + 1e-5f, "a body on a small box is never priced above the hard value (it might be elsewhere)");
    }

    std::printf("4. the covariance's shape decides the side that is smeared\n");
    {
        Eigen::Matrix2f along_x; along_x << 0.25f, 0.f, 0.f, 1e-6f;   // sigma 0.5 in x only
        Eigen::Matrix2f along_y; along_y << 1e-6f, 0.f, 0.f, 0.25f;
        Oracle ox(kBody, cell, 0.f), oy(kBody, cell, 0.f);
        ox.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, along_x)});
        oy.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, along_y)});
        const V2 left{1.7f, 2.9f}, below{3.0f, 1.7f};
        std::printf("      left: x-smeared %.3f y-smeared %.3f ; below: x-smeared %.3f y-smeared %.3f\n",
                    ox.nats_turning(left), oy.nats_turning(left), ox.nats_turning(below), oy.nats_turning(below));
        CHECK(ox.nats_turning(left) > oy.nats_turning(left), "uncertainty along x reaches the body on the left, not the one below");
        CHECK(oy.nats_turning(below) > ox.nats_turning(below), "uncertainty along y reaches the body below, not the one on the left");
        // correlated: a diagonal ridge reaches the diagonal neighbour more than the axis-aligned one
        Eigen::Matrix2f diag; diag << 0.125f, 0.125f - 1e-6f, 0.125f - 1e-6f, 0.125f;
        Oracle od(kBody, cell, 0.f);
        od.set_world(room, none, none, {}, std::vector<rc::ObjectObstacle>{obj(box, 0.9f, diag)});
        const V2 diag_nb{1.95f, 1.85f}, anti_nb{4.05f, 1.85f};
        CHECK(od.nats_turning(diag_nb) > od.nats_turning(anti_nb), "an off-diagonal (x-y correlation) smears along the ridge, not across it");
    }

    std::printf("\n%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
