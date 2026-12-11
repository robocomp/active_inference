// interpenetration_test — NI1 task 1: the penetration of two unions of upright boxes and the profile term E = ½p²/(σ_s² + v)
// (countable_interpenetration.h). Every bound is exact geometry or a stated finite-difference rounding.
// Run: ./interpenetration_test MANIFEST_DIR
#include <clocale>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include "countable_interpenetration.h"
#include "concept_manifest/shape_parts.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using namespace rc::interp;
using Th = Eigen::Matrix<double, 6, 1>;
namespace parts = rc::ai::parts;
namespace mf = rc::manifest;

static Th theta(double cx, double cy, double H, double w, double h, double yaw) { Th t; t << cx, cy, H, w, h, yaw; return t; }

// A one-box class (solid = "parts", one row filling the body band).
static std::vector<mf::ShapePart> one_box_rows() { return {{"box", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f}}; }
static parts::Table one_box(const std::vector<mf::ShapePart>& rows) { parts::Table T; T.parts = rows; T.solid_is_parts = true; return T; }

// The footprint separation of two boxes (the smallest footprint SAT overlap): the more negative the more separated.
static double footprint_overlap(const PartBox& a, const PartBox& b)
{
    PartBox a2 = a, b2 = b;
    a2.z0 = b2.z0 = 0.0; a2.z1 = b2.z1 = 1.0;   // drop the z axis
    return penetration(a2, b2);
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::string dir = argc > 1 ? argv[1] : "../../../common/concept_manifest";
    const auto chair_rows = mf::load_shape_parts(dir + "/chair.concept.toml");
    // the chair's seat_top proportion: seat top at 0.45 of a 0.85 chair
    const std::vector<double> q{0.45 / 0.85};
    parts::Table chair; chair.parts = chair_rows; chair.solid_is_parts = true; chair.q = q; chair.n_q = 1;
    const auto top_rows = std::vector<mf::ShapePart>{{"top", 0.f, 0.f, 1.f, 1.f, 0.70f / 0.73f, 1.f}};
    const parts::Table top = one_box(top_rows);   // top 1.2 x 0.8 at z [0.70, 0.73]: H 0.73, z0 0
    const Th top_th = theta(0, 0, 0.73, 1.2, 0.8, 0);
    const Th std0 = Th::Zero();
    const double sig = 0.02;

    // solid_of: the chair is six solid boxes with seat top 0.45 and back top 0.85
    {
        const auto S = solid_of(theta(0, 0, 0.85, 0.5, 0.465, 0), chair, 0.0);
        CHECK(S.size() == 6);
        double zmax = 0, seat_top = 0;
        for (const auto& b : S) { zmax = std::max(zmax, b.z1); if (b.z0 > 0.2) seat_top = std::max(seat_top, b.z1); }
        CHECK(std::abs(zmax - 0.85) < 1e-6);
        CHECK(S.size() == 6 and std::abs(S[0].z1 - 0.45) < 1e-6);
        (void)seat_top;
    }
    // a region row is not solid
    {
        auto rows = one_box_rows(); rows.push_back({"base", 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, -1, -1, 0.f, 0.f, true});
        CHECK(solid_of(theta(0, 0, 1, 1, 1, 0), one_box(rows), 0.0).size() == 1);
    }

    // tucked_chair_zero: the backrest outside the top's footprint, the seat under it
    {
        const Term t = interpenetration_term(theta(0, 0.23, 0.85, 0.5, 0.465, 0), chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E == 0.0);
        CHECK(t.grad.isZero(0));
        CHECK(t.hess_gn.isZero(0));
    }
    // chair_through_top: the same chair centred under the top's centre
    {
        const Th own = theta(0, 0, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E > 0.0);
        // FINDING (R5 applied, see the report): the backrest vs the top has z depth min(0.85-0.70, 0.73-0.45) = 0.15, x depth 0.85 and
        // y depth 0.027 + 0.4 - 0.2055 = 0.2215 (the top CONTAINS the backrest's footprint, so its depth is the way out through the
        // top's far edge, not 0.054). z (0.15) is still the smallest axis: p does not depend on cx, cy there.
        // R7: z-only is the profile's correct answer here (moving the backrest top 0.15 is cheaper than the footprint 0.22)
        CHECK(t.grad(0) == 0.0 and t.grad(1) == 0.0 and t.grad(2) != 0.0);
    }
    // chair_through_top, the drift path (Task 0): the backrest STRADDLES the top's edge y = 0.4 (its centre on the edge), so the
    // footprint depth on the edge normal (0.027) is the smallest of the five axes and one GN step on (cx, cy) moves it out
    {
        const Th own = theta(0, 0.4 - 0.442 * 0.465, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, top_th, std0, top, 0.0, sig);
        CHECK(t.E > 0.0);
        const Eigen::Matrix2d Hxy = t.hess_gn.topLeftCorner<2, 2>();
        const Eigen::Vector2d g = t.grad.head<2>();
        CHECK(g.norm() > 0.0 and g(1) < 0.0);   // E falls as the chair moves +y, out across the edge
        // hess is rank 1 (only the edge-normal axis): the ridge gives the minimum-norm Newton step
        const Eigen::Vector2d step = -(Hxy + 1e-9 * Eigen::Matrix2d::Identity()).ldlt().solve(g);
        Th moved = own; moved.head<2>() += step;
        const auto B = solid_of(top_th, top, 0.0);
        auto sep = [&](const Th& th) { return footprint_overlap(solid_of(th, chair, 0.0)[1], B[0]); };   // the backrest
        CHECK(sep(own) > 0.0 and sep(moved) < sep(own));
        CHECK(step(1) > 0.0);   // out across the edge
    }
    // the same through a THICK slab (z [0.46, 0.84]): the footprint axis is the minimum, so p depends on cx, cy and one GN step
    // on (cx, cy) increases the footprint separation
    {
        const auto rows = std::vector<mf::ShapePart>{{"slab", 0.f, 0.f, 1.f, 1.f, 0.46f / 0.84f, 1.f}};
        const parts::Table slab = one_box(rows);
        const Th sth = theta(0, 0, 0.84, 1.2, 0.8, 0);
        const Th own = theta(0.1, 0.0, 0.85, 0.5, 0.465, 0);
        const Term t = interpenetration_term(own, chair, 0.0, sth, std0, slab, 0.0, sig);
        CHECK(t.E > 0.0);
        const Eigen::Matrix2d Hxy = t.hess_gn.topLeftCorner<2, 2>();
        const Eigen::Vector2d g = t.grad.head<2>();
        CHECK(g.norm() > 0.0);
        // the back-rest/slab pair alone is rank 1 in (cx,cy): a tiny ridge makes the step defined (the minimum-norm step)
        const Eigen::Vector2d step = -(Hxy + 1e-9 * Eigen::Matrix2d::Identity()).ldlt().solve(g);
        Th moved = own; moved.head<2>() += step;
        const auto A0 = solid_of(own, chair, 0.0), A1 = solid_of(moved, chair, 0.0);
        const auto B = solid_of(sth, slab, 0.0);
        double s0 = 0, s1 = 0;
        for (const auto& a : A0) s0 += footprint_overlap(a, B[0]) > 0 and penetration(a, B[0]) > 0 ? footprint_overlap(a, B[0]) : 0.0;
        for (const auto& a : A1) s1 += footprint_overlap(a, B[0]) > 0 and penetration(a, B[0]) > 0 ? footprint_overlap(a, B[0]) : 0.0;
        CHECK(s1 < s0);
    }

    // contained_interval_depth (R5): the depth is the separating translation, not the intersection length
    {
        CHECK(std::abs(axis_depth(0.45, 0.85, 0.70, 0.73) - 0.15) < 1e-12);
        CHECK(std::abs(axis_depth(0.70, 0.73, 0.45, 0.85) - 0.15) < 1e-12);
        CHECK(axis_depth(0.0, 1.0, 1.0, 2.0) == 0.0 and axis_depth(0.0, 1.0, 1.5, 2.0) == 0.0);
        // boxes with a huge footprint overlap: z is the only small axis
        const PartBox a{{0, 0}, 0.0, 5.0, 5.0, 0.45, 0.85}, b{{0, 0}, 0.0, 5.0, 5.0, 0.70, 0.73};
        CHECK(std::abs(penetration(a, b) - 0.15) < 1e-12);
    }
    // rotated_pairs: symmetric in a<->b and continuous in yaw
    {
        const double yaws[] = {0.0, std::numbers::pi / 4, std::numbers::pi / 2};
        double jump = 0.0;
        for (double ya : yaws)
            for (double yb : yaws)
            {
                const PartBox a{{0.0, 0.0}, ya, 0.4, 0.25, 0.0, 1.0}, b{{0.3, 0.2}, yb, 0.35, 0.15, 0.2, 0.9};
                const double p = penetration(a, b);
                CHECK(p > 0.0);
                CHECK(std::abs(p - penetration(b, a)) < 1e-12);
                for (double e : {1e-6, 1e-9})
                {
                    PartBox a2 = a; a2.yaw += e;
                    PartBox b2 = b; b2.yaw -= e;
                    const double j = std::max(std::abs(penetration(a2, b) - p), std::abs(penetration(a, b2) - p));
                    // Lipschitz: every axis overlap moves by at most (ra + rb + |d|)·e <= 4 m·e per rad (a jump would not shrink with e)
                    CHECK(j < 4.0 * e);
                    jump = std::max(jump, j);
                }
            }
        CHECK(jump < 4e-6);
        // apart on one axis: zero; touching: zero
        CHECK(penetration({{0, 0}, 0.3, 0.5, 0.5, 0, 1}, {{3, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
        CHECK(penetration({{0, 0}, 0.0, 0.5, 0.5, 0, 1}, {{1, 0}, 0.0, 0.5, 0.5, 0, 1}) == 0.0);
    }

    // partial_std: only the neighbour's position is uncertain
    {
        Th s = Th::Zero(); s(0) = s(1) = 0.05;
        const Term t = interpenetration_term(theta(0, 0, 0.85, 0.5, 0.465, 0), chair, 0.0, top_th, s, top, 0.0, sig);
        CHECK(std::isfinite(t.E) and t.grad.allFinite() and t.hess_gn.allFinite() and t.E > 0.0);
    }

    // hanging_over_base: a hood over [1.99, 2.28] above a worktop over [0.02, 0.76]
    {
        const auto rows = one_box_rows();
        const parts::Table T = one_box(rows);
        const Term t = interpenetration_term(theta(0, 0, 2.28, 0.6, 0.5, 0), T, 1.99, theta(0, 0, 0.76, 0.6, 0.5, 0), std0, T, 0.02, sig);
        CHECK(t.E == 0.0);
    }

    // soft_in_sigma: E strictly decreasing in s, no step
    {
        Th base; base << 0.05, 0.05, 0.02, 0.02, 0.02, 0.05;
        const Th own = theta(0, 0, 0.85, 0.5, 0.465, 0);
        double prev = std::numeric_limits<double>::infinity();
        for (double s : {0.0, 0.5, 1.0, 2.0, 4.0})
        {
            const Term t = interpenetration_term(own, chair, 0.0, top_th, s * base, top, 0.0, sig);
            CHECK(t.E > 0.0 and t.E < prev);
            prev = t.E;
        }
        // no step: a tiny s changes E by a tiny amount
        const double e0 = interpenetration_term(own, chair, 0.0, top_th, 0.0 * base, top, 0.0, sig).E;
        const double e1 = interpenetration_term(own, chair, 0.0, top_th, 1e-9 * base, top, 0.0, sig).E;
        CHECK(std::abs(e1 - e0) < 1e-9 * e0);
    }

    // the gradient equals an independent finite difference of the pair sum (v = 0): grad = Σ p ∂p/∂θ / σ_s²
    {
        const Th own = theta(0.1, 0.0, 0.85, 0.5, 0.465, 0.2);
        const auto rows = std::vector<mf::ShapePart>{{"slab", 0.f, 0.f, 1.f, 1.f, 0.46f / 0.84f, 1.f}};
        const parts::Table slab = one_box(rows);
        const Th sth = theta(0, 0, 0.84, 1.2, 0.8, 0);
        const Term t = interpenetration_term(own, chair, 0.0, sth, std0, slab, 0.0, sig);
        const auto B = solid_of(sth, slab, 0.0);
        auto E_of = [&](const Th& th)   // ½ Σ p²/σ² (p > 0)
        {
            double e = 0;
            for (const auto& a : solid_of(th, chair, 0.0)) { const double p = penetration(a, B[0]); e += 0.5 * p * p / (sig * sig); }
            return e;
        };
        for (int k = 0; k < 6; ++k)
        {
            Th up = own, dn = own; up(k) += 1e-5; dn(k) -= 1e-5;
            const double fd = (E_of(up) - E_of(dn)) / 2e-5;
            CHECK(std::abs(fd - t.grad(k)) <= 1e-6 * std::max(1.0, std::abs(fd)));
        }
    }

    // solid = "box" (no parts, or parts rows that are not the solid): one box over [z0, H]
    {
        auto rows = one_box_rows(); rows.push_back({"leg", 0.3f, 0.3f, 0.1f, 0.1f, 0.f, 0.5f});
        parts::Table T; T.parts = rows; T.solid_is_parts = false;
        const auto S = solid_of(theta(1, 2, 0.9, 0.6, 0.4, 0.3), T, 0.2);
        CHECK(S.size() == 1);
        CHECK(S.size() == 1 and S[0].c.isApprox(Eigen::Vector2d(1, 2), 1e-14) and S[0].yaw == 0.3);
        CHECK(S.size() == 1 and std::abs(S[0].hw - 0.3) < 1e-14 and std::abs(S[0].hh - 0.2) < 1e-14);
        CHECK(S.size() == 1 and S[0].z0 == 0.2 and S[0].z1 == 0.9);
    }
    // the back panel: an extra box over the ABSOLUTE height [0, panel_h_m] at local y = h/2 - t/2, whatever the body band
    // (a hanging class, z0 = 1.99, must not drag it up to its own band)
    {
        parts::Table T; T.solid_is_parts = false; T.panel_h_m = 1.0f; T.panel_t_m = 0.1f;
        const Th th = theta(1, 2, 2.28, 0.6, 0.4, 0.3);
        const auto S = solid_of(th, T, 1.99);
        CHECK(S.size() == 2);
        if (S.size() == 2)
        {
            CHECK(S[0].z0 == 1.99 and S[0].z1 == 2.28);
            const Eigen::Vector2d want = Eigen::Vector2d(1, 2) + Eigen::Vector2d(-std::sin(0.3), std::cos(0.3)) * (0.5 * 0.4 - 0.5 * double(0.1f));   // t is float
            CHECK(S[1].c.isApprox(want, 1e-12) and S[1].yaw == 0.3);
            CHECK(std::abs(S[1].hw - 0.3) < 1e-14 and std::abs(S[1].hh - 0.05) < 1e-7);   // t is float
            CHECK(S[1].z0 == 0.0 and std::abs(S[1].z1 - 1.0) < 1e-7);
        }
    }
    // the Jacobians against an ANALYTIC derivative of the active SAT axis (non-kink): own plate 2 x 2 at yaw 0.1, a 0.3 x 0.3 box
    // (yaw 0) just inside its +y face. The smallest axis is the plate's own y: p = hh_a + rb - s n.d, n = (-sin ya, cos ya),
    // rb = hw_b|sin ya| + hh_b cos ya, s = sign(n.d), d = c_b - c_a.
    {
        const double ya = 0.1, sy = std::sin(ya), cy = std::cos(ya);
        const Th own = theta(0.0, 0.0, 1.0, 2.0, 2.0, ya), nbt = theta(0.0, 1.1, 1.0, 0.3, 0.3, 0.0);
        const auto rows = one_box_rows();
        const parts::Table T = one_box(rows);
        const Eigen::Vector2d n(-sy, cy), d(nbt(0) - own(0), nbt(1) - own(1)), n_dyaw(-cy, -sy);
        const double s = n.dot(d) > 0 ? 1.0 : -1.0, hwb = 0.15, hhb = 0.15;
        const double p = 1.0 + hwb * sy + hhb * cy - s * n.dot(d);
        CHECK(std::abs(penetration(solid_of(own, T, 0.0)[0], solid_of(nbt, T, 0.0)[0]) - p) < 1e-12);   // the axis is the active one
        Th dpo = Th::Zero(), dpn = Th::Zero();
        dpo(0) = s * n(0); dpo(1) = s * n(1); dpo(4) = 0.5;
        dpo(5) = hwb * cy - hhb * sy - s * n_dyaw.dot(d);
        dpn(0) = -s * n(0); dpn(1) = -s * n(1); dpn(3) = 0.5 * sy; dpn(4) = 0.5 * cy;
        dpn(5) = -hwb * cy + hhb * sy;
        // own: grad = p dp/σ², hess = dp dpᵀ/σ² (v = 0)
        const Term t0 = interpenetration_term(own, T, 0.0, nbt, Th::Zero(), T, 0.0, sig);
        CHECK(std::abs(t0.E - 0.5 * p * p / (sig * sig)) <= 1e-9 * t0.E);
        for (int k = 0; k < 6; ++k)
            CHECK(std::abs(t0.grad(k) - p * dpo(k) / (sig * sig)) <= 1e-6 * std::max(1.0, std::abs(p * dpo(k) / (sig * sig))));
        CHECK((t0.hess_gn - dpo * dpo.transpose() / (sig * sig)).norm() <= 1e-6 * (dpo * dpo.transpose() / (sig * sig)).norm());
        // neighbour: v = Σ(∂p/∂θ_nb,k · std_k)², read back from E = ½p²/(σ²+v)
        Th sd; sd << 0.05, 0.05, 0.02, 0.02, 0.02, 0.05;
        const double v = (dpn.array() * sd.array()).square().sum();
        CHECK(v > 0.0);
        const Term t1 = interpenetration_term(own, T, 0.0, nbt, sd, T, 0.0, sig);
        CHECK(std::abs(t1.E - 0.5 * p * p / (sig * sig + v)) <= 1e-6 * t1.E);
        for (int k = 0; k < 6; ++k)
            CHECK(std::abs(t1.grad(k) - p * dpo(k) / (sig * sig + v)) <= 1e-6 * std::max(1.0, std::abs(p * dpo(k) / (sig * sig + v))));
    }

    // ── NI1 task 2: the neighbour's solid reaches the frame ──
    {
        namespace beam = rc::ai::beam;
        // neighbour_solid_from_manifest: a table at a known θ yields exactly one solid part (the top), z0 = top_under·H, z1 = H
        beam::ForeignBox tb;
        tb.c = {1.0f, 2.0f}; tb.H = 0.75f; tb.w = 1.2f; tb.h = 0.8f; tb.yaw = 0.3f; tb.cls = "table";
        tb.solid = load_neighbour_solid(dir + "/table.concept.toml");
        CHECK(tb.solid.known);
        const auto props = mf::load_shape_proportions(dir + "/table.concept.toml");
        CHECK(props.size() == 1);
        const double top_under = 0.5 * (double(props[0].lo) + double(props[0].hi));
        const auto bx = solid_of(theta(1.0, 2.0, 0.75, 1.2, 0.8, 0.3), table_of(tb), 0.0);
        CHECK(bx.size() == 1);
        if (bx.size() == 1)
        {
            CHECK(std::abs(bx[0].z0 - top_under * 0.75) < 1e-6 and std::abs(bx[0].z1 - 0.75) < 1e-12);
            CHECK(std::abs(bx[0].hw - 0.6) < 1e-12 and std::abs(bx[0].hh - 0.4) < 1e-12 and bx[0].yaw == 0.3);
        }
        // a manifest that does not exist: unknown, inert
        CHECK(not load_neighbour_solid(dir + "/no_such_class.concept.toml").known);
        // same_class_skipped / support_pair_skipped / an unknown solid is inert
        beam::ForeignBox ch = tb; ch.cls = "chair";
        const std::vector<std::uint64_t> sup{7, 9};
        CHECK(ni_pair("chair", tb, sup, 3));          // a table against a chair: a pair
        CHECK(not ni_pair("chair", ch, sup, 3));      // same class
        CHECK(not ni_pair("chair", tb, sup, 9));      // a support
        CHECK(ni_pair("chair", tb, std::span<const std::uint64_t>{}, 9));
        beam::ForeignBox unk = tb; unk.solid = {};
        CHECK(not ni_pair("chair", unk, sup, 3));     // an old dump / no manifest
    }

    std::printf(bad ? "FAILED: %d\n" : "interpenetration_test: all pass\n", bad);
    return bad ? 1 : 0;
}
