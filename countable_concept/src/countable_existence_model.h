// countable_existence_model.h — EX1 (2026-12-10): the ONE existence model of a countable node. Pure math (Eigen + the PMB's geometry);
// no Qt, no DSR — tests/existence_model_test.cpp runs this exact code.
//
// It replaces three that coexisted (Fable engine review 2026-12-10, finding 4 / §2.5 / §8.1): the tanh-saturated LiDAR / silhouette /
// contour log-odds with constant pd 0.85 / pc 0.05, a fitted range law min(1,(2.5/r)²), an out-of-room constant 1.5, binary
// observed / admissible switches, coverage = min(1, n/60), a ±4 clamp and a 0.12 / 15-look removal debounce
// (countable_existence.cpp + common/existence_belief); the PMB's Bernoulli (countable_pmb.h) is the model it is folded INTO.
//
// THE MODEL. A node is a Bernoulli: E = "an object of this class is at this node", log-odds L, no clamp.
//
//   PREDICT (every look, scene time Δt since the node's previous one). A real object leaves its place by a move of the class; the
//   class manifest's permanence states the move rate (moves/day) and its typical displacement s (per-axis σ, m). A move takes the
//   object out of the node when its displacement exceeds the footprint's inscribed radius R = short side / 2; for an isotropic
//   Gaussian displacement that is the Rayleigh tail e^(−R²/2s²). So E is an absorbing two-state process with hazard
//        h = move_rate / 86400 · e^(−R²/2s²)   [1/s],     r ← e^(−hΔt) · r.
//   This is the forgetting rate the clamp stood in for: after the predict the odds are at most p_S/(1 − p_S), so L is bounded by the
//   physics of the class (≈ log λ − log(hΔt)), finite and recoverable, with no constant of its own.
//
//   UPDATE (one look = one NEW mask frame). The observation is the tracker's association outcome Y ∈ {a mask of this class was
//   associated to the node, none was}. The mask's POSITION is the fitter's evidence; counting it again here would count it twice,
//   so existence sees only Y. Under each hypothesis Y is a two-state Markov chain on the outcome with stationary rate
//        P(Y=1 | E)  = q1 = P_D + (1 − P_D) p_f          (the detector, or clutter in the gate)
//        P(Y=1 | ¬E) = q0 = p_f                          (clutter in the gate only)
//   and lag correlation ρ(Δt) = the class's MEASURED detector ACF at the interval since the previous look (ET1), under both
//   hypotheses (pmb::p_det_given: P(1 | 1) = q + ρ(1 − q), P(1 | 0) = q(1 − ρ), no previous look: q). ⚠ That clutter persists
//   with the detector's ACF is BORROWED (as the PMB borrows it for its confusions; no clutter ACF was measured). The chain restarts
//   when the node is out of view (P_D = 0), as the PMB's does.
//     · P_D = E_{x ~ N(x̂, P), x in the room}[ table(visible share, range) ] — the MEASURED P_D-by-visibility table (or the generic
//       Jeffreys prior for an unmeasured class: Beta(½,½), detection_table_or_generic), its expectation over the node's POSE BELIEF
//       on the PMB's 3×3 Gauss–Hermite sigma points (pmb::P_D_marginal), line of sight blocked by the room's walls and the known
//       furniture (occlusion HOLDS: P_D = 0 ⇒ q1 = q0 ⇒ LR = 1, exactly). The visible share also loses what nearer masks of
//       OTHER classes cover (the silhouette's occluded share), so an unknown occluder holds too.
//     · p_f = 1 − exp(−κ · A_gate), κ = λ_fa / A_view: the class's residual false masks per frame (the table's Jeffreys clutter rate)
//       spread over the room area in view (the PMB's κ), and A_gate the tracker's association region for this node, the ellipse
//       {e : eᵀ(P + R)⁻¹e ≤ γ} (γ = Tracker.GateMahalanobis, R = DetectionNoiseM²) — the region in which a false mask WOULD have
//       been associated to it. Poisson clutter ⇒ the probability of at least one there. A_gate is capped by A_view (a gate larger
//       than the view cannot receive more than the view's clutter).
//   This is exactly the binary model the look gain prices (EG1, existence_information.h: I(E;Y) with P(Y=1|E) = 1 − (1 − P_D)(1 − p_f),
//   P(Y=1|¬E) = p_f): the update delivers what the offer promised, given the same P_D and p_f (review §3.4).
//
//   DECISION. Consumers read p and price it (the controller's OX1 weighs an obstacle by p). Keeping a node therefore costs a consumer
//   exactly its expected cost p·C, which is correct; deleting it replaces p by 0, which changes every consumer's expected cost by p·C
//   and throws away the geometry the node holds. The two differ by nothing only when p = 0 in the number consumers read — the
//   published float has UNDERFLOWED (L ≲ −88.7). That is the rule: delete iff the published p, times the node's in-room mass, is 0.
//   No 0.12, no debounce. The in-room mass is the share of the pose quadrature inside the room polygon: a node of THIS room whose
//   whole pose belief is outside it has P(an object of the class in this room at this node) = 0. (This replaces the out-of-room
//   constant 1.5; ⚠ resolution = the 3×3 quadrature, i.e. "outside" means beyond ±√3σ.)
//
// Removed and not replaced, with the reason (EX1_REPORT.md): the LiDAR carve and the RGB/depth contour as EXISTENCE channels. The
// LiDAR is class-agnostic: P(a return in the volume | no object of this class) is the probability that SOMETHING ELSE solid is
// there, which no table measures — that is how a cabinet's returns held a never-measured hood at p 0.95 (review §4.1). Its absence
// half needed the range law, the coverage ramp, the admissibility switch and the tanh to stop it deleting real objects through
// hollow or misregistered shapes. The contour channel was the cure for a detector that goes blind up close; the table's range
// axis now states P_D there, so a close miss is weighed by the detector's measured rate rather than overruled. Both still feed
// geometry (the fitter) and mutual exclusion; neither moves L.
#pragma once

#include "countable_pmb.h"   // pmb::View / ClassBox / P_D_marginal / p_det_given / UndetectedGrid — the PMB's observation geometry

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace rc::countable::existence
{
namespace pmb = rc::countable::pmb;

// ★A_view's quadrature resolution (flagged, numerical): the PMB grid at one cell per class short side (pmb::kRes = 3 is the birth's
// intensity resolution; A_view is only κ's support, and at kRes it costs 9× the LOS tests every frame). Each cell is still
// integrated on pmb::UndetectedGrid::kViewSub² points.
inline constexpr int kViewRes = 1;

// ── PREDICT ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// The existence hazard [1/s] from the class manifest's [prior.permanence]: rate (moves/day) × P(a move leaves the footprint).
// scale 0 ⇒ moves never leave ⇒ 0; rate 0 or no permanence block ⇒ 0 (no forgetting: L is then bounded by the data alone).
inline double hazard_per_s(double move_rate_per_day, double move_scale_m, double short_side_m)
{
    if (not (move_rate_per_day > 0.0) or not (move_scale_m > 0.0) or not std::isfinite(move_rate_per_day)) return 0.0;
    const double R = 0.5 * std::max(0.0, short_side_m);
    return move_rate_per_day / 86400.0 * std::exp(-0.5 * R * R / (move_scale_m * move_scale_m));
}

inline double log_sigmoid(double x) { return x >= 0.0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x)); }
inline double log_add_exp(double a, double b)
{
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}

// r ← e^(−hΔt) r, in log-odds, stable at both ends: log(1 − p_S r) = log((1 − r) + r(1 − p_S)).
inline double predict(double L, double hazard, double dt_s)
{
    if (not std::isfinite(L) or not (hazard > 0.0) or not (dt_s > 0.0)) return L;
    const double hd = hazard * dt_s;
    const double log_r = log_sigmoid(L), log_1mr = log_sigmoid(-L);
    const double log_den = log_add_exp(log_1mr, log_r + std::log(-std::expm1(-hd)));
    return (log_r - hd) - log_den;
}

// ── UPDATE ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// P(a false mask is associated to the node | it does not exist) — see the header comment. lambda_fa = false masks / frame in the view.
inline double p_false(double lambda_fa, double a_view, const Eigen::Matrix2f& S_gate, double gate_chi2)
{
    if (not (lambda_fa > 0.0) or not std::isfinite(lambda_fa)) return 0.0;
    if (not (a_view > 0.0)) return -std::expm1(-lambda_fa);   // nothing in view: no P_D either, so the LR is 1 whatever p_f is
    const double det = static_cast<double>(S_gate.determinant());
    const double a_gate = std::isfinite(det) ? M_PI * std::max(0.0, gate_chi2) * std::sqrt(std::max(0.0, det)) : a_view;
    return -std::expm1(-lambda_fa * std::min(a_gate, a_view) / a_view);
}

// log P(y | E, prev) − log P(y | ¬E, prev) for one look. pd = E_pose[P_D], pf = p_false, prev = +1/−1/0 (the outcome of the previous
// look of this run, 0 = none), rho = the detector ACF at the interval since that look. A likelihood that is 0 under BOTH hypotheses
// (a hit after a miss at ρ = 1) is no evidence either way: 0.
inline double look_log_lr(bool hit, double pd, double pf, int prev, double rho)
{
    pd = std::clamp(std::isfinite(pd) ? pd : 0.0, 0.0, 1.0);
    pf = std::clamp(std::isfinite(pf) ? pf : 0.0, 0.0, 1.0);
    const float r = static_cast<float>(std::clamp(std::isfinite(rho) ? rho : 0.0, 0.0, 1.0));
    const double q1 = pd + (1.0 - pd) * pf, q0 = pf;
    const double a = pmb::p_det_given(static_cast<float>(q1), prev, r), b = pmb::p_det_given(static_cast<float>(q0), prev, r);
    const double la = hit ? std::log(a) : std::log1p(-a), lb = hit ? std::log(b) : std::log1p(-b);
    if (not std::isfinite(la) and not std::isfinite(lb)) return 0.0;
    const double d = la - lb;
    return std::isnan(d) ? 0.0 : d;
}

// ── THE VIEW'S OWN DETECTABILITY (EX1 follow-up: the blind angle) ──────────────────────────────────────────────────────────
// The measured table has TWO axes only (visible share, range; mask_detection_table.h) — no aspect, no lighting, no background. It is
// the class's AVERAGE over the instances and views it was measured on, so one particular object seen from one particular place may
// sit far below it (a chair against a same-coloured wall, a back-lit chair, a chair seen edge-on by a detector trained on fronts).
// That is a SYSTEMATIC miss: it repeats every time the robot looks from there, and the frame-to-frame chain (ρ) does not model it —
// staring at it for minutes would read as minutes of independent absence and drive a real chair to underflow.
//   The model: each VIEW CELL k of a node (a bearing sector of the camera around the node × the table's range bin) has its own
// unknown full-view detection probability d_k ~ Beta(κ m_k, κ(1 − m_k)), m_k = the table at full visibility and the bin's range,
// independent between cells. The frame's P_D is d_k · s, s = (this frame's table P_D) / m_k its visible share relative to a full
// view of that cell, so the PRIOR predictive is exactly the table's P_D (a first look is the plain model's). Under E the outcome is
// the same chain with q1(d) = d s + (1 − d s) p_f; under ¬E d does not enter. Marginalising d EXACTLY (on a quadrature) gives
//        P(y | E, history) = Σ_g w_g(k) P(y | q1(d_g), prev),   w_g(k) ∝ prior_g · Π_{past looks from k} P(y | q1(d_g), prev),
// so repeated misses from ONE cell move that cell's d down — its P_D — and their total evidence against E is bounded by how much
// prior mass a near-blind cell has (it falls like N^(−κ m) in the number of looks, not like (1 − P_D)^N). A hit from ANOTHER cell is
// then judged at that cell's own prior. The cost, stated: a phantom seen from one place only is never deleted (p falls polynomially,
// consumers price it near 0); it is deleted once looked at from enough cells, which is what disambiguates a blind view from absence.
// ★kDetKappa (flagged, a model constant with no measurement): the prior's strength, in pseudo-looks, of the class table for ONE view
// of ONE object. The table measures the mean, not the spread between views; 2 is the weakest Beta whose mean is the table and which
// still has its mass near the table for a well-detected class (m 0.95 ⇒ Beta(1.9, 0.1)). Measurable: the per-(object, viewpoint)
// hit-rate dispersion in the FD1 dumps.
// ★kAspectSectors (flagged RESOLUTION): 8 bearing sectors of 45°. ★kDetGrid / kDetZ (flagged quadrature): 64 nodes uniform in
// logit(d) on ±16 (d from 1e-7 to 1 − 1e-7); the two end cells carry the Beta's tails to 0 and 1 in closed form.
inline constexpr double kDetKappa = 2.0;
inline constexpr int    kAspectSectors = 8;
inline constexpr int    kDetGrid = 64;
inline constexpr double kDetZ = 16.0;

// Σ log P(y | q1(d_g), prev) over a cell's past looks, per quadrature node (all 0 = no look yet; value-initialise it).
using ViewDetect = std::array<double, kDetGrid>;

namespace detail
{
inline double det_z(int g) { return -kDetZ + (g + 0.5) * (2.0 * kDetZ / kDetGrid); }
inline double det_node(int g) { return 1.0 / (1.0 + std::exp(-det_z(g))); }
// log prior mass of each logit cell under Beta(a, b): density in z is d^a (1 − d)^b / B(a, b); interior cells by the midpoint, the
// end cells (−∞, −Z + Δ] and [Z − Δ, ∞) by the tails' closed forms e^(a u)/a and e^(−b l)/b (d ≈ e^z, resp. 1 − d ≈ e^(−z) there).
inline std::array<double, kDetGrid> det_log_prior(double m, double kappa)
{
    m = std::clamp(m, 1e-6, static_cast<double>(pmb::kPdMax));
    const double a = kappa * m, b = kappa * (1.0 - m), dz = 2.0 * kDetZ / kDetGrid;
    std::array<double, kDetGrid> lp{};
    for (int g = 0; g < kDetGrid; ++g)
    {
        const double z = det_z(g);
        lp[g] = a * log_sigmoid(z) + b * log_sigmoid(-z) + std::log(dz);
    }
    lp[0] = a * (-kDetZ + dz) - std::log(a);
    lp[kDetGrid - 1] = -b * (kDetZ - dz) - std::log(b);
    double tot = -std::numeric_limits<double>::infinity();
    for (const double v : lp) tot = log_add_exp(tot, v);
    for (double& v : lp) v -= tot;
    return lp;
}
}  // namespace detail

// The view cell of a look from cam at a node at x: bearing sector of the camera around the node (room frame — the object does not
// turn while it stays) × the table's range bin. -1 when the table has no range axis.
inline int view_cell(const Eigen::Vector2f& cam, const Eigen::Vector2f& x, const pmb::DetectionTable& t)
{
    const int nr = t.nr();
    if (nr <= 0) return -1;
    const Eigen::Vector2f rel = cam - x;
    const float rng = rel.norm();
    int ri = nr - 1;
    for (int i = 0; i < nr; ++i) if (rng <= t.range_edges[static_cast<std::size_t>(i + 1)]) { ri = i; break; }
    const double ang = std::atan2(static_cast<double>(rel.y()), static_cast<double>(rel.x())) + M_PI;   // [0, 2π]
    const int sec = std::clamp(static_cast<int>(ang / (2.0 * M_PI) * kAspectSectors), 0, kAspectSectors - 1);
    return sec * nr + ri;
}
// m_k: the table at full visibility and the cell's range (the table's own range reading point for the bin).
inline double cell_reference_pd(const pmb::DetectionTable& t, int cell)
{
    const int nr = t.nr();
    if (cell < 0 or nr <= 0) return 0.0;
    const int ri = cell % nr;
    const float r = ri + 1 < nr ? 0.5f * (t.range_edges[static_cast<std::size_t>(ri)] + t.range_edges[static_cast<std::size_t>(ri + 1)])
                                : t.range_edges[static_cast<std::size_t>(ri)];
    return std::clamp(static_cast<double>(t(1.0f, r)), 0.0, static_cast<double>(pmb::kPdMax));
}

// The posterior predictive full-view detection probability of a cell, E[d | its looks] (what the look gain prices a look there at).
inline double cell_mean_d(const ViewDetect* vd, double m, double kappa = kDetKappa)
{
    if (not (m > 0.0)) return 0.0;
    const auto lp = detail::det_log_prior(m, kappa);
    double tot = -std::numeric_limits<double>::infinity(), num = tot;
    for (int g = 0; g < kDetGrid; ++g)
    {
        const double w = lp[g] + (vd ? (*vd)[g] : 0.0);
        tot = log_add_exp(tot, w);
        num = log_add_exp(num, w + std::log(detail::det_node(g)));
    }
    return std::isfinite(tot) ? std::exp(num - tot) : 0.0;
}
// The predictive P_D of a look whose table P_D is pd, from cell (m = its reference): E[d]·s with s = pd / m.
// ★min(1, pd/m) (flagged numerical guard): the table is bilinear in range, so a look nearer than the bin's reading point can read a
// little above m; the visible share of a full view is 1.
inline double cell_p_detect(double pd, double m, const ViewDetect* vd, double kappa = kDetKappa)
{
    if (not (pd > 0.0) or not (m > 0.0)) return 0.0;
    return cell_mean_d(vd, m, kappa) * std::min(1.0, pd / m);
}

// One look from cell k: log P(y | E, history of k, prev) − log P(y | ¬E, prev), and k's history absorbs the look. pd = the frame's
// table P_D (pose-marginal, occlusion-scaled); m = the cell's reference. pd = 0 (out of view, occluded) ⇒ 0 and no update: a look
// that could not have detected says nothing about the cell either. Same conventions as look_log_lr.
inline double look_log_lr_cell(bool hit, double pd, double m, double pf, int prev, double rho, ViewDetect& vd, double kappa = kDetKappa)
{
    pd = std::clamp(std::isfinite(pd) ? pd : 0.0, 0.0, 1.0);
    if (not (pd > 0.0) or not (m > 0.0)) return 0.0;
    pf = std::clamp(std::isfinite(pf) ? pf : 0.0, 0.0, 1.0);
    const float r = static_cast<float>(std::clamp(std::isfinite(rho) ? rho : 0.0, 0.0, 1.0));
    const double s = std::min(1.0, pd / m);
    const auto lp = detail::det_log_prior(m, kappa);
    std::array<double, kDetGrid> ll{};
    double num = -std::numeric_limits<double>::infinity(), den = num;
    for (int g = 0; g < kDetGrid; ++g)
    {
        const double de = detail::det_node(g) * s;
        const double a = pmb::p_det_given(static_cast<float>(de + (1.0 - de) * pf), prev, r);
        ll[g] = hit ? std::log(a) : std::log1p(-a);
        const double w = lp[g] + vd[g];
        den = log_add_exp(den, w);
        num = log_add_exp(num, w + ll[g]);
    }
    const double b = pmb::p_det_given(static_cast<float>(pf), prev, r);
    const double lb = hit ? std::log(b) : std::log1p(-b);
    const double la = num - den;
    if (not std::isfinite(la) and not std::isfinite(lb)) return 0.0;   // impossible under both: no evidence, and k keeps its history
    for (int g = 0; g < kDetGrid; ++g) vd[g] += ll[g];
    const double d = la - lb;
    return std::isnan(d) ? 0.0 : d;
}

// The class factor's forgetting (EX1 follow-up): the SAME hazard, but a move replaces the object, and the class of whatever is at
// the node afterwards is the class prior π — so the label belief relaxes to π rather than to 0: p ← e^(−hΔt) p + (1 − e^(−hΔt)) π.
inline double predict_to_prior(double L, double L_prior, double hazard, double dt_s)
{
    if (not std::isfinite(L) or not std::isfinite(L_prior) or not (hazard > 0.0) or not (dt_s > 0.0)) return L;
    const double hd = hazard * dt_s, lmix = std::log(-std::expm1(-hd));
    const double lp  = log_add_exp(-hd + log_sigmoid(L),  lmix + log_sigmoid(L_prior));
    const double lq  = log_add_exp(-hd + log_sigmoid(-L), lmix + log_sigmoid(-L_prior));
    return lp - lq;
}

// The next look's chain state: the outcome when the node was in view, else the chain restarts.
inline int next_run(bool hit, double pd) { return pd > 0.0 ? (hit ? 1 : -1) : 0; }

// ── DECISION ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// The share of the pose belief inside the room, on the same 3×3 Gauss–Hermite nodes P_D is averaged on (nodes 0, ±√3σ along P's
// principal axes; weights 2/3, 1/6, 1/6 — a quadrature, not a model term). No polygon ⇒ 1 (nothing known to be outside).
inline float in_room_mass(const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& m, const Eigen::Matrix2f& P)
{
    if (poly.size() < 3) return 1.0f;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(0.5f * (P + P.transpose()));
    const Eigen::Vector2f sd = es.eigenvalues().cwiseMax(0.0f).cwiseSqrt();
    const float k = std::sqrt(3.0f), wq[3] = {2.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f}, nq[3] = {0.0f, k, -k};
    float in = 0.0f;
    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c)
    {
        const Eigen::Vector2f x = m + es.eigenvectors().col(0) * (nq[a] * sd(0)) + es.eigenvectors().col(1) * (nq[c] * sd(1));
        if (pmb::inside(poly, x)) in += wq[a] * wq[c];
    }
    return std::clamp(in, 0.0f, 1.0f);
}

// p as consumers read it: the float rc::exist::ExistenceBelief::p_exists computes, 1/(1 + e^(−L)), exactly 0 once e^(−L) overflows
// a float (L ≲ −88.7).
inline float p_of(double L) { return 1.0f / (1.0f + std::exp(-static_cast<float>(L))); }

// Keep the node iff the probability consumers read is not 0 (see DECISION above).
inline bool keep(float p_room) { return p_room > 0.0f; }

}  // namespace rc::countable::existence
