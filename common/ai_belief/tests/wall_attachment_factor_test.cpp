// wall_attachment_factor_test — WF1: the wall-attachment factor (common/ai_belief/wall_attachment.h) in isolation, no engine.
// The object is a back face: its centre p and width are the state (J = [I 0], J_w = (0 0 1)): the factor's message must be the derivative of its energy,
// the attachment must follow the gap and the SEGMENT, and the energy must be bounded.
//  (1) gradient = central difference of the energy in (back centre, face width) on the segment, past its end and at a corner region
//      (rel ≤ 1e-4), for a chair-wide face and a narrow one;
//  (2) r for a back centre (point support) at the stand-off on the segment = the mixture's closed form (0.82 at π 0.5 in an 18 m-perimeter, 20 m² room); r < 1e-3 at 0.4 m off (class σ_s 5 cm) and 0.3 m past the segment's end;
//  (3) the energy never exceeds −log((1 − π L/P)/A) anywhere (the bound that keeps the factor from buying errors elsewhere);
//  (4) π = 0 ⇒ r = 0, energy 0; the room unknown ⇒ no message (round 1, I1: never an unbounded pull);
//  (6) the curvature: hess_exact = the central difference of the gradient (everywhere); the GN's curvature (the EM majoriser's) is
//      PSD and exceeds the exact one by a PSD amount (the stated overstatement r(1 − r)∇log a∇log aᵀ plus the clipped part); deep in the
//      support's tail the message is finite;
//  (5) offset_in_state = false widens the gap's variance by the line's own (endpoints' n-variances) — r rises at a 15 cm gap.
// Run: ./wall_attachment_factor_test
#include <cmath>
#include <cstdio>
#include "ai_belief/wall_attachment.h"

using namespace rc::ai::attach;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main()
{
    std::printf("wall_attachment_factor_test\n");
    WallSegment w;                                   // a 0.6 m stub along x, room on +y
    w.a = {0.0, 0.0}; w.b = {0.6, 0.0}; w.n = {0.0, 1.0};
    w.cov_a = w.cov_b = 0.02 * 0.02 * Eigen::Matrix2d::Identity();
    const RoomExtent room{20.0, 18.0};
    const AttachmentPrior pr{0.5, 0.05, 0.05};
    // state x = (px, py, width): the back centre and the back face's width (0.45 m, a chair's)
    const auto atw = [&](double x, double y, double wd, const WallSegment& ws)
    {
        ObjectBack ob; ob.p = {x, y}; ob.J = Eigen::MatrixXd::Zero(2, 3); ob.J(0, 0) = 1.0; ob.J(1, 1) = 1.0;
        ob.width = wd; ob.Jw = Eigen::RowVectorXd::Zero(3); ob.Jw(2) = 1.0;
        return message(ws, room, pr, ob);
    };
    const auto at = [&](double x, double y, const WallSegment& ws = WallSegment{}, bool use = false) { return atw(x, y, 0.45, use ? ws : w); };
    // (1)
    double worst = 0.0;
    for (const auto& q : {Eigen::Vector2d(0.3, 0.06), Eigen::Vector2d(0.3, 0.2), Eigen::Vector2d(0.62, 0.05), Eigen::Vector2d(0.75, 0.04),
                          Eigen::Vector2d(-0.03, 0.08), Eigen::Vector2d(0.9, 0.3)})
    {
        for (const double wd : {0.45, 0.10})
        {
            const Message m = atw(q.x(), q.y(), wd, w);
            const Eigen::Vector3d x0(q.x(), q.y(), wd);
            for (int k = 0; k < 3; ++k)
            {
                const double e = 1e-6;
                Eigen::Vector3d xp = x0, xm = x0; xp(k) += e; xm(k) -= e;
                const double fd = (atw(xp(0), xp(1), xp(2), w).energy - atw(xm(0), xm(1), xm(2), w).energy) / (2.0 * e);
                const double rel = std::abs(fd - m.grad(k)) / std::max(1e-3, std::abs(fd));
                worst = std::max(worst, rel);
                if (rel > 1e-4) std::printf("  grad mismatch at (%.2f, %.2f, w %.2f) dim %d: fd %.6g factor %.6g (r %.3g)\n", q.x(), q.y(), wd, k, fd, m.grad(k), m.r);
            }
        }
    }
    std::printf("  (1) gradient vs central difference: worst rel %.2e\n", worst);
    CHECK(worst <= 1e-4);
    // (2)
    const double r_on = atw(0.3, 0.05, 0.0, w).r, r_off = at(0.3, 0.45).r, r_past = at(0.9, 0.05).r;
    std::printf("  (2) r on the segment at the stand-off %.3f; 0.4 m off %.2e; 0.3 m past the end %.2e\n", r_on, r_off, r_past);
    // the back CENTRE's point support (width 0) at the segment's middle: S = 1 to 1e-40: r is the closed form of the stated mixture, π N(0)/P vs (1 − π L/P)/A
    const double la = std::log(pr.pi / room.perimeter) - std::log(pr.standoff_std * std::sqrt(2.0 * M_PI));
    const double lf = std::log((1.0 - pr.pi * 0.6 / room.perimeter) / room.area);
    const double r_closed = 1.0 / (1.0 + std::exp(lf - la));
    std::printf("      closed form at the stand-off %.6f\n", r_closed);
    CHECK(std::abs(r_on - r_closed) <= 1e-9); CHECK(r_on > 0.5); CHECK(r_off < 1e-3); CHECK(r_past < 1e-3);
    {   // the FACE's share: centred on the stub's end, half the 0.45 m face is on it (S = 1/2 to the ends' σ); wholly on it, S → 1
        const Message half = atw(0.6, 0.05, 0.45, w), full = atw(0.3, 0.05, 0.45, w);
        std::printf("      face 0.45 m: S %.4f centred on the end, %.4f centred on the stub\n", half.S, full.S);
        CHECK(std::abs(half.S - 0.5) <= 1e-3); CHECK(full.S > 0.999);
    }
    // (3)
    const double bound = -std::log((1.0 - pr.pi * 0.6 / room.perimeter) / room.area);
    double emax = -1e30;
    for (int i = -20; i <= 40; ++i) for (int j = -5; j <= 40; ++j) emax = std::max(emax, at(0.05 * i, 0.05 * j).energy);
    std::printf("  (3) max energy %.4f, bound %.4f\n", emax, bound);
    CHECK(emax <= bound + 1e-9);
    // (4)
    {
        ObjectBack ob; ob.p = {0.3, 0.05}; ob.J = Eigen::MatrixXd::Identity(2, 2);
        const Message z = message(w, room, AttachmentPrior{0.0, 0.05, 0.05}, ob), u = message(w, RoomExtent{}, pr, ob);
        std::printf("  (4) pi = 0: r %.1f energy %.1f; room unknown: r %.1f (no message without the extent that bounds it)\n", z.r, z.energy, u.r);
        CHECK(z.r == 0.0 and z.energy == 0.0 and z.grad.isZero(0.0)); CHECK(u.r == 0.0 and u.grad.isZero(0.0));
    }
    // (5)
    {
        WallSegment wl = w; wl.offset_in_state = false; wl.cov_a = wl.cov_b = 0.10 * 0.10 * Eigen::Matrix2d::Identity();
        WallSegment ws = wl; ws.offset_in_state = true;
        const double r_state = at(0.3, 0.20, ws, true).r, r_line = at(0.3, 0.20, wl, true).r;
        std::printf("  (5) gap 0.20, endpoints sd 0.10: r %.3g with the offset in the state, %.3g with the line's own variance\n", r_state, r_line);
        CHECK(r_line > r_state);
    }
    {   // (6)
        double worst_exact = 0.0, worst_neg = 0.0, worst_major = 0.0;
        for (const auto& q : {Eigen::Vector3d(0.3, 0.06, 0.45), Eigen::Vector3d(0.3, 0.15, 0.45), Eigen::Vector3d(0.62, 0.05, 0.45),
                              Eigen::Vector3d(0.58, 0.09, 0.30), Eigen::Vector3d(-0.1, 0.05, 0.45), Eigen::Vector3d(0.3, 0.12, 0.10)})
        {
            const Message m = atw(q(0), q(1), q(2), w);
            Eigen::Matrix3d Hfd;
            for (int k = 0; k < 3; ++k)
            {
                const double e = 1e-5;
                Eigen::Vector3d xp = q, xm = q; xp(k) += e; xm(k) -= e;
                Hfd.col(k) = (atw(xp(0), xp(1), xp(2), w).grad - atw(xm(0), xm(1), xm(2), w).grad) / (2.0 * e);
            }
            Hfd = 0.5 * (Hfd + Hfd.transpose());
            worst_exact = std::max(worst_exact, (m.hess_exact - Hfd).norm() / std::max(1.0, Hfd.norm()));
            worst_neg = std::min(worst_neg, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(m.hess).eigenvalues().minCoeff());
            // the majoriser's overstatement is the mixture term and the clipped part: H − H_exact is PSD
            worst_major = std::min(worst_major, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(m.hess - m.hess_exact).eigenvalues().minCoeff()
                                                    / std::max(1.0, Hfd.norm()));
        }
        std::printf("  (6) curvature: exact vs FD of the gradient worst rel %.2e; the GN's (majoriser) min eigenvalue %.2e; H - H_exact min eig %.2e\n",
                    worst_exact, worst_neg, worst_major);
        CHECK(worst_exact <= 1e-3); CHECK(worst_neg >= -1e-9); CHECK(worst_major >= -1e-6);
        // deep in the support's tail (S ~ 1e-175: S² underflows) the message stays finite (round 1: a 0/0 there capped every update)
        bool finite = true;
        for (const double x : {1.2, 1.5, 2.0, -0.9}) { const Message t = atw(x, 0.35, 0.49, w); finite = finite and t.hess.allFinite() and t.grad.allFinite(); }
        std::printf("      deep tail (0.6–1.4 m past the end): message finite %d\n", int(finite));
        CHECK(finite);
    }
    // (7) round 2 (review I-D): the REPORTED variance along the gap is the true posterior's (≥ it, never less). A long wall (S = 1 at
    //     its middle), everything else on the gap N(g; g0, V_r), the factor's mixture as the likelihood; the true posterior variance by
    //     quadrature. Gaps from the stand-off to past the exact curvature's inflection, rest σ from σ_s to 3σ_s, including r ≈ ½.
    {
        WallSegment wl; wl.a = {-5.0, 0.0}; wl.b = {5.0, 0.0}; wl.n = {0.0, 1.0}; wl.cov_a = wl.cov_b = 0.02 * 0.02 * Eigen::Matrix2d::Identity();
        const RoomExtent rm{20.0, 18.0};
        double worst_under = 0.0, worst_rel = 0.0, r_half = 1.0;
        int n_cases = 0;
        for (const double pi_c : {0.5, 0.05})
            for (const double k_rest : {1.0, 3.0})
                for (const double g0 : {0.05, 0.10, 0.15, 0.20, 0.30})
                {
                    const AttachmentPrior pr2{pi_c, 0.05, 0.05};
                    const double Vr = (k_rest * 0.05) * (k_rest * 0.05);
                    ObjectBack ob; ob.p = {0.0, g0}; ob.J = Eigen::MatrixXd::Identity(2, 2); ob.var_gap_rest = Vr;
                    const Message m = message(wl, rm, pr2, ob);
                    const double v_rep = 1.0 / (1.0 / Vr + m.hess_report(1, 1));
                    // quadrature of N(g; g0, Vr)·[π/P N(g; s̄, v) + (1 − πL/P)/A] (S = 1 at the middle, 10 m of 18 m perimeter)
                    double z = 0.0, m1 = 0.0, m2 = 0.0;
                    for (int i = -40000; i <= 40000; ++i)
                    {
                        const double g = g0 + 12.0 * std::sqrt(Vr) * double(i) / 40000.0;
                        const double pr = std::exp(-0.5 * (g - g0) * (g - g0) / Vr);
                        const double lik = pi_c / rm.perimeter * std::exp(-0.5 * (g - 0.05) * (g - 0.05) / 0.0025) / std::sqrt(2.0 * M_PI * 0.0025)
                                         + (1.0 - pi_c * 10.0 / rm.perimeter) / rm.area;
                        z += pr * lik; m1 += pr * lik * g; m2 += pr * lik * g * g;
                    }
                    const double mean = m1 / z, v_true = m2 / z - mean * mean;
                    worst_under = std::max(worst_under, (v_true - v_rep) / v_true);
                    worst_rel = std::max(worst_rel, std::abs(v_rep - v_true) / v_true);
                    if (std::abs(m.r - 0.5) < std::abs(r_half - 0.5)) r_half = m.r;
                    ++n_cases;
                }
        std::printf("  (7) reported gap variance vs quadrature, %d cases (r nearest 1/2: %.3f): worst |rel| %.2e, worst under-report %.2e\n",
                    n_cases, r_half, worst_rel, worst_under);
        CHECK(worst_under <= 1e-4);        // never reports less variance than the posterior has (quadrature resolution)
        CHECK(std::abs(r_half - 0.5) < 0.15);
    }
    std::printf(bad ? "wall_attachment_factor_test: %d FAILED\n" : "wall_attachment_factor_test: OK\n", bad);
    return bad != 0;
}
