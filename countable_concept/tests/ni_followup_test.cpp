// ni_followup_test — the NI1 follow-ups the owner approved 12-13 (spec 2026-12-11 object non-interpenetration, "Follow-ups"):
//   1. round outlines: an outline-variant part (the table top) is the outline mixture's MEAN, a rounded box whose corner radius is
//      P(disc | size)·½·min(w, h), and its penetration is exact (countable_interpenetration.h, ROUND OUTLINES);
//   2. per-part shape error σ_s (added with follow-up 2);
//   4. the move's uncertainty for the [NI] log (added with follow-up 4).
// Every bound is exact geometry, a derived inequality, or the solver's stated resolution.
// Run: ./ni_followup_test MANIFEST_DIR
#include <clocale>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>
#include "countable_interpenetration.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

using namespace rc::interp;
using Th = Eigen::Matrix<double, 6, 1>;
using M6 = Eigen::Matrix<double, 6, 6>;
namespace parts = rc::ai::parts;
namespace mf = rc::manifest;

static Th theta(double cx, double cy, double H, double w, double h, double yaw) { Th t; t << cx, cy, H, w, h, yaw; return t; }
static M6 diag_P(double sxy, double sH, double swh, double syaw)
{
    M6 P = M6::Zero();
    P.diagonal() << sxy * sxy, sxy * sxy, sH * sH, swh * swh, swh * swh, syaw * syaw;
    return P;
}
static std::vector<mf::ShapePart> one_box_rows() { return {{"box", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f}}; }
static std::vector<mf::ShapePart> top_rows(bool variant)
{
    mf::ShapePart top{"top", 0.f, 0.f, 1.f, 1.f, 0.9f, 1.f};
    top.outline_variant = variant;
    return {top};
}
// the same footprint over the whole body band [z0, H] (the geometry tests: the z overlap never decides their depth)
static std::vector<mf::ShapePart> full_rows(bool variant)
{
    mf::ShapePart p{"top", 0.f, 0.f, 1.f, 1.f, 0.f, 1.f};
    p.outline_variant = variant;
    return {p};
}
static parts::Table table_of_rows(const std::vector<mf::ShapePart>& rows, double round_p = 0.0)
{
    parts::Table T; T.parts = rows; T.solid_is_parts = true; T.round_p = round_p; return T;
}

// ── 1. ROUND OUTLINES ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
static void test_manifest(const std::string& dir)
{
    const std::string path = dir + "/table.concept.toml";
    const auto rows = mf::load_shape_parts(path);
    int variant = 0;
    for (const auto& r : rows) variant += r.outline_variant ? 1 : 0;
    CHECK(variant == 1);                                                   // the top, and only the top
    CHECK(rows.front().name == "top" and rows.front().outline_variant);
    const auto types = mf::load_size_mixture(path);
    for (const auto& t : types) CHECK(t.round_frac == (t.name == "dining_square_round" ? 0.5f : 0.0f));
    const auto comps = mf::expand_swap(types, true);
    // the size prior's moments do not read round_frac: the recursion's class prior is unchanged
    auto no_round = types;
    for (auto& t : no_round) t.round_frac = 0.0f;
    const auto m0 = mf::moments(mf::expand_swap(no_round, true)), m1 = mf::moments(comps);
    CHECK(m0.mean == m1.mean and m0.std == m1.std);
    // P(disc | size): a probability, at most the pooled row's round share, larger for a square dining top than for a long one
    const double sq = mf::round_share(comps, {0.75, 1.2, 1.2}), lng = mf::round_share(comps, {0.75, 1.8, 0.9});
    std::printf("  round_share: 1.2 x 1.2 x 0.75 = %.4f, 1.2 x 0.8 x 0.75 = %.4f, 1.8 x 0.9 x 0.75 = %.4f\n", sq,
                mf::round_share(comps, {0.75, 1.2, 0.8}), lng);
    CHECK(sq > 0.0 and sq <= 0.5 and lng >= 0.0 and lng < sq);
    CHECK(mf::round_share({}, {0.75, 1.2, 1.2}) == 0.0);                   // no mixture: the box
    // the neighbour side reads the same rule from the same manifest
    const auto sol = load_neighbour_solid(path);
    CHECK(sol.known and sol.size_mixture.size() == comps.size());
    rc::ai::beam::ForeignBox nb;
    nb.H = 0.75f; nb.w = 1.2f; nb.h = 1.2f; nb.cls = "table"; nb.solid = sol;
    CHECK(table_of(nb).round_p == mf::round_share(comps, {double(nb.H), double(nb.w), double(nb.h)}));
    // a malformed share is refused
    {
        const std::string tmp = "/tmp/ni_followup_bad_round.toml";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        std::fputs("[[prior.size_mixture]]\nname = \"a\"\nweight = 1.0\nlong_mean_m = 1\nlong_std_m = 0.1\nshort_mean_m = 1\n"
                   "short_std_m = 0.1\nheight_mean_m = 0.7\nheight_std_m = 0.01\nsource = \"x\"\nround_frac = 1.5\n", f);
        std::fclose(f);
        bool threw = false;
        try { (void)mf::load_size_mixture(tmp); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
}

static void test_geometry()
{
    const double r = 0.6;
    // a disc (P(disc) = 1, w = h = 2r) and a box beside it, overlapping in z by more than any footprint depth here
    const auto rows = full_rows(true);
    const auto T1 = table_of_rows(rows, 1.0);
    const auto disc = solid_of(theta(0, 0, 0.75, 2 * r, 2 * r, 0.3), T1, 0.0);
    CHECK(disc.size() == 1 and disc[0].rho == r);
    // exact disc–box depth on a face: a box whose near face is at distance s from the centre along a face normal: p = r − s
    for (const double s : {0.1, 0.35, 0.59})
    {
        const PartBox b{{s + 0.2, 0.0}, 0.0, 0.2, 0.2, 0.0, 10.0};
        CHECK(std::abs(penetration(disc[0], b) - (r - s)) < 1e-12);
    }
    // disc–disc: r_a + r_b − |d|
    {
        const auto disc2 = solid_of(theta(0.5, 0.7, 0.75, 0.8, 0.8, -0.4), T1, 0.0);
        CHECK(std::abs(penetration(disc[0], disc2[0]) - (r + 0.4 - std::hypot(0.5, 0.7))) < 1e-12);
    }
    // a box at the square's corner: inside the box top, outside the disc ⇒ the square penetrates, the disc does not
    {
        const auto sq = solid_of(theta(0, 0, 0.75, 2 * r, 2 * r, 0.0), table_of_rows(rows, 0.0), 0.0);
        const auto dc = solid_of(theta(0, 0, 0.75, 2 * r, 2 * r, 0.0), T1, 0.0);
        const PartBox chair{{r + 0.18, r + 0.18}, 0.0, 0.25, 0.25, 0.0, 0.9};   // corner (r − 0.07, r − 0.07): |·| = 0.75 r√2 > r
        CHECK(penetration(sq[0], chair) > 0.0);
        CHECK(penetration(dc[0], chair) == 0.0);
        // the mean outline at P(disc) = ½ (ρ = ½r): a chair corner on the diagonal is a vertex–vertex contact of the inner boxes, depth
        // ρ − dist(inner corner, chair corner) exactly, below the square's 0.12
        const auto half = solid_of(theta(0, 0, 0.75, 2 * r, 2 * r, 0.0), table_of_rows(rows, 0.5), 0.0);
        const PartBox diag{{r + 0.13, r + 0.13}, 0.0, 0.25, 0.25, 0.0, 0.9};         // corner (r − 0.12, r − 0.12)
        const double inner = r - 0.5 * r;                                            // the inner box's corner at (inner, inner)
        const double want = 0.5 * r - std::sqrt(2.0) * ((r - 0.12) - inner);
        CHECK(want > 0.0);
        CHECK(std::abs(penetration(half[0], diag) - want) < 1e-12);
        CHECK(std::abs(penetration(sq[0], diag) - 0.12) < 1e-12 and want < 0.12);
    }
    // P(disc) = 0 and a non-variant part: the box's arithmetic, bit for bit, on random pairs
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> U(-1.0, 1.0);
        const auto plain = full_rows(false);
        for (int i = 0; i < 2000; ++i)
        {
            const Th ta = theta(U(rng), U(rng), 0.75, 0.6 + 0.5 * U(rng), 0.6 + 0.5 * U(rng), U(rng));
            const Th tb = theta(U(rng), U(rng), 0.80, 0.4 + 0.3 * U(rng), 0.4 + 0.3 * U(rng), U(rng));
            const auto a0 = solid_of(ta, table_of_rows(plain), 0.0), a1 = solid_of(ta, table_of_rows(rows, 0.0), 0.0);
            const auto b0 = solid_of(tb, table_of_rows(plain), 0.0);
            CHECK(a1[0].rho == 0.0);
            CHECK(penetration(a0[0], b0[0]) == penetration(a1[0], b0[0]));
        }
    }
    // continuity: a box swept across the disc's edge, around the corner and through it; the depth is 1-Lipschitz in the translation
    {
        const auto half = solid_of(theta(0, 0, 0.75, 2 * r, 2 * r, 0.2), table_of_rows(rows, 0.5), 0.0);
        const double hstep = 1e-4;
        double prev = -1.0, worst = 0.0;
        for (int k = 0; k <= 20000; ++k)
        {
            const double t = -1.0 + k * hstep;
            const PartBox b{{t, 0.55 + 0.3 * t}, -0.3, 0.15, 0.1, 0.0, 1.0};
            const double p = penetration(half[0], b);
            if (prev >= 0.0) worst = std::max(worst, std::abs(p - prev) / (hstep * std::hypot(1.0, 0.3)));
            prev = p;
        }
        std::printf("  continuity: worst |dp|/|dx| = %.6f (bound 1)\n", worst);
        CHECK(worst <= 1.0 + 1e-6);
    }
}

// A table (one top part, outline variant) at the origin and a chair box tucked at its corner: published pose and the global minimum.
static void test_projection()
{
    const double r = 0.6;
    const auto rows = top_rows(true);
    const Th th_hat = theta(0, 0, 0.75, 2 * r, 2 * r, 0.0);
    const M6 P = diag_P(0.03, 0.01, 0.02, 0.02);
    const auto chair_rows = one_box_rows();
    const auto chairT = table_of_rows(chair_rows);
    const Th chair = theta(r + 0.15, r + 0.15, 0.9, 0.5, 0.5, 0.0);   // its corner at (r − 0.1, r − 0.1): in the square, out of the disc
    const std::vector<FixedNeighbour> nbs{fixed_neighbour(chair, chairT, ZBase(0.0))};
    // a round top (P(disc) = 1): the tucked chair costs nothing, θ̂ bit for bit
    {
        const auto pr = project(th_hat, P, table_of_rows(rows, 1.0), ZBase(0.0), nbs, 0.01);
        CHECK(pr.pen_pairs == 0 and pr.theta == th_hat);
    }
    // a square top (P(disc) = 0): the same chair penetrates and the table moves
    {
        const auto pr = project(th_hat, P, table_of_rows(rows, 0.0), ZBase(0.0), nbs, 0.01);
        CHECK(pr.pen_pairs == 1 and pr.p_hat > 0.05 and (pr.theta.head<2>() - th_hat.head<2>()).norm() > 0.0);
    }
    // the mean outline at P(disc) = ½ against a chair deeper in the corner: the projection is the global minimum (a yaw-held LM
    // multistart: 300 Gaussian starts about θ̂ at 3σ plus a 41 × 41 grid of centres) — the vertex–arc piece has no face escape
    {
        const auto T = table_of_rows(rows, 0.5);
        const Th deep = theta(r + 0.05, r + 0.05, 0.9, 0.5, 0.5, 0.25);
        const std::vector<FixedNeighbour> nb2{fixed_neighbour(deep, chairT, ZBase(0.0))};
        const auto pr = project(th_hat, P, T, ZBase(0.0), nb2, 0.01);
        CHECK(pr.pen_pairs == 1);
        const M6 Pinv = P.inverse();
        const detail::Projector J(th_hat, Pinv, T, ZBase(0.0), nb2, 0.01);
        double best = J.F(th_hat);
        std::mt19937 rng(3);
        std::normal_distribution<double> N(0.0, 1.0);
        for (int i = 0; i < 300; ++i)
        {
            Th st = th_hat;
            for (int k = 0; k < 5; ++k) st(k) += 3.0 * std::sqrt(P(k, k)) * N(rng);
            best = std::min(best, J.lm(st, false).second);
        }
        for (int i = 0; i <= 40; ++i)
            for (int j = 0; j <= 40; ++j)
            {
                Th st = th_hat;
                st(0) += -0.4 + 0.02 * i; st(1) += -0.4 + 0.02 * j;
                best = std::min(best, J.lm(st, false).second);
            }
        std::printf("  projection vs brute force: E %.9f, brute %.9f\n", pr.E, best);
        CHECK(pr.E <= best + 1e-9);
        CHECK(pr.theta(5) == th_hat(5));                                   // R14: the yaw is the data's
    }
    // the memo keys the outline: the same inputs with another P(disc) are re-solved
    {
        ProjectionMemo memo;
        const auto a = project(th_hat, P, table_of_rows(rows, 0.0), ZBase(0.0), nbs, 0.01, memo);
        const auto b = project(th_hat, P, table_of_rows(rows, 1.0), ZBase(0.0), nbs, 0.01, memo);
        CHECK(not a.memo_hit and not b.memo_hit and b.theta == th_hat and a.theta != th_hat);
    }
}

// ── 2. PER-PART SHAPE ERROR σ_s ───────────────────────────────────────────────────────────────────────────────────────────────────
// The real table class (its manifest's parts and size mixture) at a near-square size, P(disc) ≈ ½. The top is the mean of its two
// outlines, so a pair's depth carries the outline mixture's spread at the contact, Var = P(1 − P)·(p_box − p_disc)², on top of the
// data's surface error σ_s: σ² = σ_s² + Var. On one linear pair the published move is the closed form −C n p̂ /(σ² + nᵀCn).
//   (a) a chair turned 45° pressing on the CORNER: the variants differ there, so the move is small against the table's σ (σ_s alone:
//       more than one σ);
//   (b) a chair pressing on the long EDGE: box and disc coincide there, Var = 0, and the contact keeps σ_s — the face contact is not
//       softened by the corner's uncertainty.
static void test_shape_error(const std::string& dir)
{
    const std::string path = dir + "/table.concept.toml";
    const auto rows = mf::load_shape_parts(path);
    const auto comps = mf::expand_swap(mf::load_size_mixture(path), true);
    const Th th_hat = theta(0, 0, 0.75, 1.20, 1.19, 0.0);   // w ≠ h: ρ = P·½·min(w, h) is smooth here
    auto T = table_of_rows(rows);
    T.solid_is_parts = mf::load_solid_is_parts(path);
    T.round_p = mf::round_share(comps, {th_hat(2), th_hat(3), th_hat(4)});
    const M6 P = diag_P(0.03, 0.01, 0.02, 0.02);
    const Eigen::Matrix<double, 5, 5> C = P.topLeftCorner<5, 5>();
    const double sig_s = 0.01, pd = T.round_p;
    const auto top = solid_of(th_hat, T, 0.0);
    CHECK(top.size() == 1 and top[0].pd == pd);
    const auto plain_rows = full_rows(false);
    CHECK(solid_of(th_hat, table_of_rows(plain_rows), 0.0)[0].pd == 0.0);   // a non-variant part carries no outline error
    const auto chair_rows = one_box_rows();                                  // the table's span views it: it must outlive chairT
    const auto chairT = table_of_rows(chair_rows);
    const double pen = 0.06, half = 0.25;
    const auto run = [&](const Th& chair, const char* what, bool corner)
    {
        const std::vector<FixedNeighbour> nbs{fixed_neighbour(chair, chairT, ZBase(0.0))};
        const PartBox& b = nbs[0].boxes[0];
        PartBox xb = top[0], xd = top[0];
        xb.rho = 0.0; xd.rho = std::min(top[0].hw, top[0].hh);
        const double dp = penetration(xb, b) - penetration(xd, b), var = pd * (1.0 - pd) * dp * dp;
        CHECK(outline_var(top[0], b) == var and outline_var(b, top[0]) == 0.0);
        const auto pr = project(th_hat, P, T, ZBase(0.0), nbs, sig_s);
        CHECK(pr.pen_pairs == 1 and std::abs(pr.p_hat - pen) < 1e-12);
        Eigen::Matrix<double, 5, 1> n;   // the depth's gradient over (cx, cy, H, w, h) at θ̂ (exact on the piece)
        for (int k = 0; k < 5; ++k)
        {
            Th up = th_hat, dn = th_hat;
            up(k) += 1e-6; dn(k) -= 1e-6;
            n(k) = (penetration(solid_of(up, T, 0.0)[0], b) - penetration(solid_of(dn, T, 0.0)[0], b)) / 2e-6;
        }
        const double g = n.dot(C * n), s2 = sig_s * sig_s + var;
        const Eigen::Matrix<double, 5, 1> want = -C * n * pr.p_hat / (s2 + g), got = (pr.theta - th_hat).head<5>();
        const double z = std::sqrt(got.dot(C.inverse() * got)), z_s = pr.p_hat * std::sqrt(g) / (sig_s * sig_s + g);
        std::printf("  %s: P(disc) %.3f, outline sigma %.4f m, p_hat %.3f m, move %.4f m = %.3f sigma (closed form %.4f m; sigma_s alone "
                    "%.3f sigma)\n", what, pd, std::sqrt(var), pr.p_hat, got.norm(), z, want.norm(), z_s);
        CHECK((got - want).cwiseAbs().maxCoeff() < 1e-6);                 // the solver's resolution (kLmTol, the exact piece)
        CHECK(std::abs(pr.share - g / (g + s2)) < 1e-6);                 // the contraction bound reads the same pair variance
        if (corner)
        {
            CHECK(var > 0.0);
            CHECK(z < 1.0);                                              // small against the table's own σ
            CHECK(z_s > 1.0);                                            // σ_s alone moved it more than one σ (what F2 removes)
        }
        else CHECK(var == 0.0 and s2 == sig_s * sig_s);                  // a face contact keeps σ_s
    };
    {   // (a) the corner: a chair turned 45° on the diagonal, its face pressed `pen` into the rounded corner
        const double rho = top[0].rho;
        const Eigen::Vector2d inner(top[0].hw - rho, top[0].hh - rho), u = Eigen::Vector2d(1.0, 1.0).normalized();
        const Eigen::Vector2d cc = (u.dot(inner) + rho - pen + half) * u;
        run(theta(cc.x(), cc.y(), 0.9, 2 * half, 2 * half, std::numbers::pi / 4), "corner", true);
    }
    // (b) the long edge: a chair centred on the +y face, its face pressed `pen` in
    run(theta(0.0, top[0].hh - pen + half, 0.9, 2 * half, 2 * half, 0.0), "edge", false);
}

// ── 4. THE MOVE'S UNCERTAINTY (the [NI] log) ────────────────────────────────────────────────────────────────────────────────────
// The published move Δ = θ_pub − θ̂ over (cx, cy, H, w, h), measured with C, the covariance of those five given the held yaw (what the
// projection's prior is): its length, the σ along it √(nᵀCn) with n = Δ/|Δ|, the length in that σ, and each coordinate's z-score
// Δ_k/√C_kk. A correlated P (the yaw coupled to cx) checks that C, not P's diagonal, is used. No move ⇒ all zero.
static void test_move_stats()
{
    const auto rows = one_box_rows();
    const auto T = table_of_rows(rows);
    M6 P = diag_P(0.03, 0.01, 0.02, 0.05);
    P(0, 5) = P(5, 0) = 0.6 * 0.03 * 0.05;
    P(0, 1) = P(1, 0) = 0.3 * 0.03 * 0.03;
    const Th th_hat = theta(0, 0, 0.8, 0.5, 0.5, 0.1);
    const std::vector<FixedNeighbour> nbs{fixed_neighbour(theta(0.45, 0.1, 0.9, 0.5, 0.5, 0.0), T, ZBase(0.0))};
    const auto pr = project(th_hat, P, T, ZBase(0.0), nbs, 0.01);
    CHECK(pr.pen_pairs == 1);
    const Eigen::Matrix<double, 5, 5> C = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
    const Eigen::Matrix<double, 5, 1> d = (pr.theta - th_hat).head<5>();
    const Eigen::Matrix<double, 5, 1> n = d / d.norm();
    const double sa = std::sqrt(n.dot(C * n));
    std::printf("  move %.4f m, sigma along %.4f m, %.3f sigma along the move; z", d.norm(), sa, d.norm() / sa);
    for (int k = 0; k < 5; ++k) std::printf(" %+.3f", d(k) / std::sqrt(C(k, k)));
    std::printf("\n");
    CHECK(std::abs(pr.move_m - d.norm()) < 1e-15);
    CHECK(std::abs(pr.move_sigma_along - sa) < 1e-15);
    CHECK(std::abs(pr.move_len_sigma - d.norm() / sa) < 1e-12);
    for (int k = 0; k < 5; ++k) CHECK(std::abs(pr.move_z[std::size_t(k)] - d(k) / std::sqrt(C(k, k))) < 1e-12);
    // apart: no move, nothing to report
    const std::vector<FixedNeighbour> far{fixed_neighbour(theta(3.0, 0.0, 0.9, 0.5, 0.5, 0.0), T, ZBase(0.0))};
    const auto q = project(th_hat, P, T, ZBase(0.0), far, 0.01);
    CHECK(q.move_m == 0.0 and q.move_sigma_along == 0.0 and q.move_len_sigma == 0.0 and q.move_z == (std::array<double, 5>{}));
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");   // the agents run under LANG=es_ES.UTF-8 (CLAUDE.md): parse as they do
    const std::string dir = argc > 1 ? argv[1] : "../../../common/concept_manifest";
    std::printf("[1] round outlines\n");
    test_manifest(dir);
    test_geometry();
    test_projection();
    std::printf("[2] per-part shape error\n");
    test_shape_error(dir);
    std::printf("[4] the move's uncertainty\n");
    test_move_stats();
    std::printf(bad == 0 ? "ni_followup_test: PASS\n" : "ni_followup_test: %d FAIL\n", bad);
    return bad == 0 ? 0 : 1;
}
