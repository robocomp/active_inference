/*
 * common/ai_belief/wall_attachment.h — the WALL-ATTACHMENT FACTOR (WF1, owner 12-06): a separable factor between ONE wall segment
 * and ONE object's back face. Pure (Eigen + std only): no concept, no engine, no DSR.
 *
 * ★DESIGN INTENT (owner amendment 12-06). This is a factor of a factor graph, written so it can leave the object agent:
 *   inputs   (a) the wall SEGMENT's posterior, as the room publishes it — the two endpoints, each with its 2×2 covariance — and the
 *                room's extent (floor area, perimeter of the outline);
 *            (b) the object's side: its back-face centre and that point's Jacobian in the object's state (any parameterisation);
 *            (c) the class's attachment prior: π = P(against a wall), the stand-off mean and std.
 *   output   a MESSAGE TO THE OBJECT: the factor's energy −log p, its gradient and the EM majoriser's (PSD) curvature in the object's state, and the
 *            attachment probability r (the posterior responsibility of "attached to THIS wall").
 *   Later it is meant to (1) move to a room/relation agent that owns the object↔wall relations, and (2) also send the REVERSE
 *   message, to the wall (the same energy differentiated in the endpoints, weighted by r). The reverse message is NOT implemented
 *   here; nothing in the factor assumes which side calls it. Today the countable belief calls it (CountableBelief::attachment) with the
 *   staged wall's line moved onto the wall latent's frame, so the wall's OFFSET uncertainty is carried by the engine's latent δ and
 *   is not added again here (WallSegment::offset_in_state = true); with offset_in_state = false the factor adds the line's own
 *   variance along n at the foot to the gap's variance (the room-agent use).
 *
 * The model. Two hypotheses about where the back-face centre p is (2-D densities over the floor):
 *   · attached to this wall k: wall k is chosen in proportion to its length (P(k) = π L_k / P), along it p is uniform over the segment
 *     (1/L_k) with soft ends (σ_a, σ_b the endpoints' std along the wall), and across it the gap
 *     g = (p − a)·n stands off by the class stand-off, N(g; s̄, σ_s² [+ σ_line²]). Density: π S N(g) / P, S the share of the back FACE (width w) on the
 *     segment (face_support).
 *   · not attached to this wall — free (1 − π) or attached to another wall (π (1 − L_k/P)): 1 − π L_k/P, spread over the floor, 1/A.
 *     ⚠ APPROXIMATION (flagged): the other walls' attachment bands are folded into a uniform density over the floor.
 *   r = the first's share; energy E = −log(sum); its exact gradient and the EM majoriser's curvature (see message()).
 * Nothing is a threshold: no reach, no gate. The energy is bounded above by −log((1 − π L_k/P)/A), so the factor can never pay more
 * than a few nats to attach — it cannot buy a several-σ error elsewhere in the object's state (task-RC1-report B.2).
 * Room unknown (area ≤ 0): no message (r = 0) — the factor never pulls without the room extent that bounds it (round 1, I1).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace rc::ai::attach
{

// ψ(z) = ∫_{−∞}^{z} Φ = zΦ(z) + φ(z), finite and accurate in the lower tail (the series φ(z)/z²·(1 − 3/z² + 15/z⁴) below −8,
// where the direct form cancels).
inline double norm_cdf(double z) { return 0.5 * std::erfc(-z * M_SQRT1_2); }
inline double norm_pdf(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI); }
inline double psi(double z)
{
    if (z < -8.0) { const double i2 = 1.0 / (z * z); return norm_pdf(z) * i2 * (1.0 - 3.0 * i2 + 15.0 * i2 * i2); }
    return z * norm_cdf(z) + norm_pdf(z);
}

// THE BACK FACE ON THE SEGMENT. "Attached" means the object's back face rests on the wall: the fraction of a face of width w,
// centred at along-coordinate u, that lies on the segment [0, L] whose ends are known to σa, σb (the endpoints' std along it):
//     S(u, w) = (1/w) ∫_{u−w/2}^{u+w/2} [Φ(x/σa) − Φ((x − L)/σb)] dx,
// a trapezoid with ramps of the face's width, its corners softened by the ends' σ. A face wholly past a stub's end has S ≈ 0; one
// wholly on a long wall S ≈ 1. w → 0 is the back centre's point support. Evaluated on the side of the segment's middle the face is
// on (the mirrored form past the middle), so S stays accurate (relative) far into either tail. Returned with ∂S/∂u, ∂S/∂w.
struct FaceSupport { double S = 1.0, dS_du = 0.0, dS_dw = 0.0, d2S_uu = 0.0, d2S_uw = 0.0, d2S_ww = 0.0; };
inline FaceSupport face_support(double u, double w, double L, double sa, double sb)
{
    const double a = sa > 0.0 ? sa : 1e-6, b = sb > 0.0 ? sb : 1e-6;
    FaceSupport o;
    // near side: F(x) = Φ(x/a) − Φ((x − L)/b); far side (mirrored): F(x) = Φ((L − x)/b) − Φ(−x/a)
    const bool near = u <= 0.5 * L;
    const auto F = [&](double x) { return near ? norm_cdf(x / a) - norm_cdf((x - L) / b) : norm_cdf((L - x) / b) - norm_cdf(-x / a); };
    // f = F′ and f′, the same function in either form
    const auto f  = [&](double x) { return norm_pdf(x / a) / a - norm_pdf((x - L) / b) / b; };
    const auto fp = [&](double x) { return -x / (a * a * a) * norm_pdf(x / a) + (x - L) / (b * b * b) * norm_pdf((x - L) / b); };
    if (not (w > 0.0))
    {
        o.S = F(u);
        o.dS_du = f(u);
        o.d2S_uu = fp(u);
        return o;
    }
    const double lo = u - 0.5 * w, hi = u + 0.5 * w;
    const double I = near ? a * (psi(hi / a) - psi(lo / a)) - b * (psi((hi - L) / b) - psi((lo - L) / b))
                          : b * (psi((L - lo) / b) - psi((L - hi) / b)) - a * (psi(-lo / a) - psi(-hi / a));
    o.S = std::max(0.0, I / w);
    // G(u, w) = I(u + w/2) − I(u − w/2), S = G/w: its first and second derivatives in (u, w)
    const double G = o.S * w, Fh = F(hi), Fl = F(lo), fh = f(hi), fl = f(lo);
    const double Gu = Fh - Fl, Gw = 0.5 * (Fh + Fl), Guu = fh - fl, Guw = 0.5 * (fh + fl), Gww = 0.25 * (fh - fl);
    o.dS_du = Gu / w;
    o.dS_dw = Gw / w - G / (w * w);
    o.d2S_uu = Guu / w;
    o.d2S_uw = Guw / w - Gu / (w * w);
    o.d2S_ww = Gww / w - 2.0 * Gw / (w * w) + 2.0 * G / (w * w * w);
    return o;
}

// (a) the wall segment's posterior: endpoints a, b with their covariances; n the unit normal INTO the room.
struct WallSegment
{
    Eigen::Vector2d a = Eigen::Vector2d::Zero(), b = Eigen::Vector2d::UnitX(), n = Eigen::Vector2d::UnitY();
    Eigen::Matrix2d cov_a = Eigen::Matrix2d::Zero(), cov_b = Eigen::Matrix2d::Zero();
    bool offset_in_state = true;   // the caller's state carries the line's offset (the engine's wall latent): not added to the gap
};
struct RoomExtent { double area = 0.0, perimeter = 0.0; };   // area ≤ 0: unknown
struct AttachmentPrior { double pi = 0.0, standoff_mean = 0.0, standoff_std = 0.05; };
// (b) the object's back-face centre and its Jacobian in the object's state (2 × n_state), and the back face's width with its
// Jacobian (1 × n_state; empty = the width is not a state variable). width 0 = the centre's point support.
// var_gap_rest (round 2, I-D; round 3, N1; round 4, N2): the variance of the back face's gap under everything EXCEPT this factor —
// for the engine the same update's data included — in the coordinate the factor measures (θ + B_w b, so the wall latent's variance
// and its cross terms included); > 0 makes
// the factor report the moment-matched second moment (Message::hess_report), else the PSD part of its local curvature. p must be the
// point the caller reports about (a stationary point of the posterior along the gap: the MAP).
struct ObjectBack { Eigen::Vector2d p = Eigen::Vector2d::Zero(); Eigen::MatrixXd J; double width = 0.0; Eigen::RowVectorXd Jw;
                    double var_gap_rest = -1.0; };

struct Message
{
    double r = 0.0;                 // P(attached to this wall | the object's back face here)
    double energy = 0.0;            // −log of the mixture density (constant offsets included)
    Eigen::VectorXd grad;           // ∂E/∂x (n_state)
    Eigen::MatrixXd hess;           // the EM majoriser's curvature, PSD (n_state × n_state; see message()) — what the GN takes
    Eigen::MatrixXd hess_exact;     // the energy's curvature in the factor's LOCAL coordinates (p, w): the Jacobians' own second
                                    // derivatives (∂²p/∂ψ²) are dropped; indefinite in general (diagnostics, tests, the report fallback)
    Eigen::MatrixXd hess_report;    // round 2 (I-D): the information the posterior REPORTS (see message()); may be negative along ∂g
    double var_post_gap = -1.0;     // round 3: the posterior's second moment of the gap about the reported point (var_gap_rest > 0)
    double gap = 0.0, along = 0.0, res = 0.0, var = 0.0, S = 1.0, log_S = 0.0;   // diagnostics
};

inline Message message(const WallSegment& w, const RoomExtent& room, const AttachmentPrior& pr, const ObjectBack& ob)
{
    const int ns = int(ob.J.cols());
    Message m;
    m.grad = Eigen::VectorXd::Zero(ns);
    m.hess = Eigen::MatrixXd::Zero(ns, ns);
    m.hess_exact = Eigen::MatrixXd::Zero(ns, ns);
    m.hess_report = Eigen::MatrixXd::Zero(ns, ns);
    const double pi = std::clamp(pr.pi, 0.0, 1.0);   // a probability's domain
    if (not (pi > 0.0)) return m;
    const Eigen::Vector2d ab = w.b - w.a;
    const double L = ab.norm();
    const Eigen::Vector2d t = L > 0.0 ? Eigen::Vector2d(ab / L) : Eigen::Vector2d(-w.n.y(), w.n.x());
    m.gap = (ob.p - w.a).dot(w.n);
    m.along = (ob.p - w.a).dot(t);
    m.res = m.gap - pr.standoff_mean;
    m.var = pr.standoff_std * pr.standoff_std;
    if (not w.offset_in_state and L > 0.0)
    {   // the line's own variance along n at the foot (the endpoints' n-variances, linearly interpolated, independent ends)
        const double f = std::clamp(m.along / L, 0.0, 1.0);
        m.var += (1.0 - f) * (1.0 - f) * w.n.dot(w.cov_a * w.n) + f * f * w.n.dot(w.cov_b * w.n);
    }
    const double la_gap = -0.5 * m.res * m.res / m.var - 0.5 * std::log(2.0 * M_PI * m.var);
    const Eigen::RowVectorXd Jg = w.n.transpose() * ob.J, Ju = t.transpose() * ob.J;
    // the support's derivatives in the state: ∂S/∂x = S_u ∂u/∂x + S_w ∂w/∂x, and ∂²S/∂x² through the same chain (the Jacobians'
    // own second derivatives dropped: the geometry is linearised, as everywhere in the GN)
    Eigen::RowVectorXd dS = Eigen::RowVectorXd::Zero(ns);
    Eigen::MatrixXd d2S = Eigen::MatrixXd::Zero(ns, ns);
    if (L > 0.0)
    {
        const FaceSupport fs = face_support(m.along, ob.width, L, std::sqrt(std::max(0.0, t.dot(w.cov_a * t))),
                                            std::sqrt(std::max(0.0, t.dot(w.cov_b * t))));
        m.S = fs.S;
        m.log_S = fs.S > 0.0 ? std::log(fs.S) : -std::numeric_limits<double>::infinity();
        const bool has_w = ob.Jw.size() == ns;
        const Eigen::RowVectorXd Jw = has_w ? ob.Jw : Eigen::RowVectorXd::Zero(ns);
        dS = fs.dS_du * Ju + fs.dS_dw * Jw;
        d2S = fs.d2S_uu * (Ju.transpose() * Ju) + fs.d2S_uw * (Ju.transpose() * Jw + Jw.transpose() * Ju) + fs.d2S_ww * (Jw.transpose() * Jw);
    }
    // The room's extent is what bounds the factor: the alternative's density (1 − π L/P)/A. A room with no stated extent gives NO
    // message (r = 0) — never an unbounded pull (WF1 round 2, ruling c: the caller passes the outline's, or nothing).
    if (not (room.area > 0.0 and room.perimeter > 0.0)) return m;
    const double log_P = std::log(room.perimeter);
    const double q = 1.0 - pi * std::min(1.0, L / room.perimeter);
    const double lf = q > 0.0 ? std::log(q) - std::log(room.area) : -std::numeric_limits<double>::infinity();
    const double la = std::log(pi) - log_P + m.log_S + la_gap;
    if (not std::isfinite(la)) { m.r = 0.0; m.energy = std::isfinite(lf) ? -lf : 0.0; return m; }
    if (not std::isfinite(lf)) { m.r = 1.0; m.energy = -la; }
    else
    {
        const double hi = std::max(la, lf);
        const double lse = hi + std::log(std::exp(la - hi) + std::exp(lf - hi));
        m.r = std::exp(la - lse);
        m.energy = -lse;
    }
    // E = −log(a + b), a = π S N / P (θ-dependent), b the alternative. ∇E = −r ∇log a (exact), with
    //   ∇log a = −(res/var) ∇g + ∇S/S.
    // The information handed to the GN is the curvature of the EM (MM) MAJORISER of E at the current responsibility r,
    //   Q(θ) = −r log a(θ) + const ≥ E(θ) − E(θ̂) + … ,  ∇²Q = r·(−∇²log a) = r·(∇g∇gᵀ/var + ∇S∇Sᵀ/S² − ∇²S/S),
    // its PSD part (−log S is not convex everywhere). Round 1 (review minor), measured and decided: the EXACT curvature
    // ∇²E = ∇²Q − r(1 − r)·∇log a ∇log aᵀ is smaller by the mixture's term — the majoriser overstates the information by exactly
    // r(1 − r)(∇log a)(∇log a)ᵀ, which is 0 at r ∈ {0, 1} and at the stand-off. Handing the GN the exact curvature (its PSD part, since
    // it is indefinite between the two basins) made the damped GN stall: wall_direction_test (1)(ii) capped 44 of 200 first updates
    // (σ_yaw 0.28 rad reported against 0.05 rad error). The majoriser is the curvature whose steps provably lower E (MM); it is the
    // STEP's metric only — what the posterior reports is hess_report below (round 2), which does not overstate.
    Eigen::VectorXd glog = (-m.res / m.var) * Jg.transpose();
    Eigen::MatrixXd Hneg = (1.0 / m.var) * (Jg.transpose() * Jg);
    if (m.S > 0.0)
    {   // in ratios to S (never S²: deep in a tail S² underflows to 0 while S does not, and 0/0 is a NaN)
        const Eigen::RowVectorXd dlogS = dS / m.S;
        glog += dlogS.transpose();
        Hneg += dlogS.transpose() * dlogS - d2S / m.S;
    }
    m.grad = -m.r * glog;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (Hneg + Hneg.transpose()));
    m.hess = m.r * (es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose());
    m.hess_exact = m.r * Hneg - m.r * (1.0 - m.r) * (glog * glog.transpose());
    // ── What the posterior REPORTS (round 2, review I-D; round 3, review N1). The majoriser above is the step's metric; it overstates
    // the information by r(1 − r)∇log a∇log aᵀ (×2 in variance at r = ½), and beyond the inflection the exact curvature is negative
    // (bimodal). The reported information makes the posterior's SECOND MOMENT about the point the caller reports (the MAP ĝ: the
    // engine linearises at θ_post, the posterior mode WITH this factor) equal to the two-component posterior's, with everything else
    // on the gap Gaussian, N(g; ĝ_r, V_r) (V_r = var_gap_rest):
    //   · the rest's mean from the MAP's stationarity: at ĝ the rest's pull (ĝ_r − ĝ)/V_r balances the factor's ∂E/∂g = r·res/v, so
    //     ĝ_r = ĝ + V_r·r·res/v. (Round 2 centred the rest at ĝ: where the factor had pulled the body toward the wall that inflated the
    //     attached weight and under-reported — NEES ×8 at σ_s 5 cm, ×19 at 2 cm, re-review N1.)
    //   · attached: N(ĝ_r; s̄, V_r + v)·πS/P → mean μ_a = (ĝ_r v + s̄ V_r)/(V_r + v), var V_a = V_r v/(V_r + v), weight w;
    //     not:      (1 − πL/P)/A             → mean ĝ_r, var V_r, weight 1 − w;
    //   · μ_post = w μ_a + (1 − w) ĝ_r, V_post = w V_a + (1 − w) V_r + w(1 − w)(μ_a − ĝ_r)², the second moment about the MAP
    //     M₂ = V_post + (μ_post − ĝ)², and λ = 1/M₂ − 1/V_r along ∂g (negative when the ambiguity widens it).
    // Exact for a Gaussian rest at any stationary point ĝ (the MAP or another local mode), at the segment's middle (S constant in g):
    // wall_attachment_factor_test (7) against quadrature. No information is reported along the wall (the support's term): dropping
    // information never overstates it. No V_r ⇒ the PSD part of hess_exact.
    // V_r must be the variance of the gap of the CHANNEL's coordinate (θ + B_w b: the wall latent δ included) under EVERYTHING ELSE the
    // caller's posterior holds — for the engine the data-conditioned rest of the same update, P̄ ⊕ every other channel (round 4,
    // re-review 3 N2): the caller adds λ to a joint that already holds those data, so its variance along the gap is 1/(1/V_rest + λ),
    // and that equals M₂ only when V_r = V_rest. Any other V_r misreports, in EITHER direction: P̄'s in place of the data-conditioned
    // rest was ×5 anti-conservative and ×3.6 over-wide on the birth regime (engine_wall_report_test). Not "larger is conservative".
    if (ob.var_gap_rest > 0.0)
    {
        const double Vr = ob.var_gap_rest, v = m.var;
        const double g_r = m.gap + Vr * m.r * m.res / v;                       // the rest's mean, from the MAP's stationarity
        const double res_r = g_r - pr.standoff_mean;
        const double la_m = std::log(pi) - log_P + m.log_S - 0.5 * res_r * res_r / (Vr + v) - 0.5 * std::log(2.0 * M_PI * (Vr + v));
        const double wa = std::isfinite(lf) ? 1.0 / (1.0 + std::exp(lf - la_m)) : 1.0;
        const double Va = Vr * v / (Vr + v), mu_a = (g_r * v + pr.standoff_mean * Vr) / (Vr + v);
        const double mu_post = wa * mu_a + (1.0 - wa) * g_r;
        const double V_post = wa * Va + (1.0 - wa) * Vr + wa * (1.0 - wa) * (mu_a - g_r) * (mu_a - g_r);
        m.var_post_gap = V_post + (mu_post - m.gap) * (mu_post - m.gap);
        const double lam = 1.0 / m.var_post_gap - 1.0 / Vr;
        m.hess_report = lam * (Jg.transpose() * Jg);
    }
    else
    {
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ee(0.5 * (m.hess_exact + m.hess_exact.transpose()));
        m.hess_report = ee.eigenvectors() * ee.eigenvalues().cwiseMax(0.0).asDiagonal() * ee.eigenvectors().transpose();
    }
    return m;
}

}  // namespace rc::ai::attach
